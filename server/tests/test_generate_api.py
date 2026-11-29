"""Generation and chat: token-by-token streams from a trained model."""

import asyncio
import json

import pytest
import torch

from modellab.kinds import registry
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.training.runs import RunStore
from test_kinds import DummyKind

PROMPT = "The quick brown fox"
STEP_KEYS = {"index", "token", "candidates", "ms", "cache_used", "computed_positions", "reused_positions"}


@pytest.fixture
def lab(trained_lab):
    """The shared app with a trained run (see conftest)."""
    return trained_lab


@pytest.fixture
def run(trained_run) -> dict:
    return trained_run


def events(response) -> list[dict]:
    """The JSON object on each `data:` line of an SSE response."""
    assert response.status_code == 200, response.json()
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


def ok_stream(response) -> list[dict]:
    stream = events(response)
    assert "error" not in stream[-1], stream[-1]
    return stream


def generate(lab, run, **body) -> list[dict]:
    body = {"run_id": run["id"], "text": PROMPT, "max_new_tokens": 8, "seed": 1, **body}
    return events(lab.client.post("/api/generate", json=body))


def chat(lab, run, messages, **body):
    return lab.client.post("/api/chat", json={"run_id": run["id"], "messages": messages, "seed": 1, **body})


def error_code(response, status: int = 400) -> str:
    assert response.status_code == status, response.text
    return response.json()["error"]["code"]


def encode(lab, run, text: str) -> list[int]:
    """`text` encoded by the run's tokeniser, whole (not cut to the context)."""
    response = lab.client.post(f"/api/tokenisers/{run['config']['tokeniser_id']}/encode", json={"text": text})
    return [token["id"] for token in response.json()["tokens"]]


def token_id(lab, run, text: str) -> int:
    response = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": text})
    return response.json()["tokens"][0]["id"]


def test_stream_yields_each_step_then_done(lab, run):
    stream = generate(lab, run, max_new_tokens=6)
    steps, done = stream[:-1], stream[-1]
    assert [step["index"] for step in steps] == list(range(6))
    assert all(set(step) == STEP_KEYS for step in steps)
    assert len(steps[0]["candidates"]) == 20
    assert set(done) == {"done", "text", "total_ms", "ablated"} and done["done"] is True
    assert done["ablated"] is False
    # The prompt and every token picked, in order.
    assert done["text"] == PROMPT + "".join(step["token"]["text"] for step in steps)
    assert done["total_ms"] == pytest.approx(sum(step["ms"] for step in steps), abs=0.01)


def test_cache_on_and_off_give_the_same_text(lab, run):
    cached = generate(lab, run, max_new_tokens=60, use_cache=True)
    uncached = generate(lab, run, max_new_tokens=60, use_cache=False)
    assert cached[-1]["text"] == uncached[-1]["text"]
    assert cached[1]["cache_used"] and not uncached[1]["cache_used"]


def test_forced_changes_the_token_at_that_index(lab, run):
    free = generate(lab, run)
    picked = free[2]["token"]["id"]
    other = next(c["id"] for c in free[2]["candidates"] if c["id"] != picked)
    forced = generate(lab, run, forced={"2": other})
    assert forced[2]["token"]["id"] == other
    assert [step["token"] for step in forced[:2]] == [step["token"] for step in free[:2]]


def test_a_prompt_longer_than_the_context_is_allowed(lab, run):
    stream = generate(lab, run, text="abcdefghij" * 10, max_new_tokens=2)
    assert stream[0]["computed_positions"] == 64 and stream[-1]["done"]


def test_bad_requests_are_refused_before_the_stream(lab, run):
    def post(**body):
        return lab.client.post("/api/generate", json={"run_id": run["id"], "text": PROMPT, **body})

    assert error_code(post(text="")) == "empty_prompt"
    for count in (0, 501):
        assert error_code(post(max_new_tokens=count), 422) == "invalid_request"
    assert error_code(post(temperature=-0.1), 422) == "invalid_request"
    assert error_code(post(top_k=-1), 422) == "invalid_request"
    assert error_code(post(temperature=100.1), 422) == "invalid_request"
    # The JSON parser accepts Infinity and NaN, though httpx will not send them.
    for word in ("Infinity", "NaN"):
        raw = f'{{"run_id": "{run["id"]}", "text": "{PROMPT}", "temperature": {word}}}'
        response = lab.client.post("/api/generate", content=raw, headers={"content-type": "application/json"})
        assert error_code(response, 422) == "invalid_request"
    assert ok_stream(post(temperature=1e-40, max_new_tokens=2))[-1]["done"]
    for seed in (-1, 2**63):
        assert error_code(post(seed=seed), 422) == "invalid_request"
    assert ok_stream(post(seed=2**63 - 1, max_new_tokens=1))[-1]["done"]
    # Spaces are real tokens, so a prompt of spaces is fine.
    assert ok_stream(post(text="   ", max_new_tokens=1))[-1]["done"]
    assert error_code(post(max_new_tokens=3, forced={"3": 0})) == "bad_position"
    assert error_code(post(max_new_tokens=3, forced={"-1": 0})) == "bad_position"
    vocab_size = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": "a"}).json()["arch"]["vocab_size"]
    response = post(forced={"0": vocab_size})
    assert error_code(response) == "bad_token" and str(vocab_size) in response.json()["error"]["message"]
    response = lab.client.post("/api/generate", json={"run_id": "0123456789ab", "text": PROMPT})
    assert error_code(response, 404) == "run_not_found"


def test_an_error_mid_stream_ends_it_with_an_error_event(lab, run, monkeypatch):
    real = GPTAdapter.generate

    def failing(self, ids, **options):
        steps = real(self, ids, **options)
        yield next(steps)
        raise RuntimeError("the model fell over")

    monkeypatch.setattr(GPTAdapter, "generate", failing)
    stream = generate(lab, run, max_new_tokens=5)
    assert len(stream) == 2 and stream[0]["index"] == 0
    error = stream[1]["error"]
    assert error["code"] == "generation_failed" and "the model fell over" in error["message"]
    assert error["hint"]


def test_generation_stops_when_the_client_goes(lab, run, monkeypatch):
    real = GPTAdapter.generate
    made: list[int] = []

    def counting(self, ids, **options):
        for step in real(self, ids, **options):
            made.append(step["index"])
            yield step

    monkeypatch.setattr(GPTAdapter, "generate", counting)
    body = json.dumps({"run_id": run["id"], "text": PROMPT, "max_new_tokens": 500}).encode()

    async def call() -> None:
        sent_body = False
        chunks = asyncio.Event()

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            await chunks.wait()  # the client leaves once the first step has arrived
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                chunks.set()

        scope = {"type": "http", "method": "POST", "path": "/api/generate", "headers": [
            (b"host", b"testserver"), (b"content-type", b"application/json")], "query_string": b"", "root_path": ""}
        await lab.app(scope, receive, send)

    asyncio.run(call())
    assert 1 <= len(made) < 500


def test_chat_shows_its_prompt_and_replies_on_one_line(lab, run):
    newline = token_id(lab, run, "\n")
    messages = [{"role": "you", "text": "Hello"}, {"role": "model", "text": "Hi"}, {"role": "you", "text": "How?"}]
    stream = events(chat(lab, run, messages, max_new_tokens=50, forced={"3": newline}))
    assert stream[0]["prompt"] == "You: Hello\nModel: Hi\nYou: How?\nModel:"
    steps, done = stream[1:-1], stream[-1]
    # Generation ends at the newline the model writes.
    assert len(steps) == 4 and steps[-1]["token"]["text"] == "\n"
    assert done["done"] is True and "\n" not in done["text"]
    written = "".join(step["token"]["text"] for step in steps[:-1])
    assert done["text"] == written.removeprefix(" ")


def test_chat_without_a_newline_stops_at_the_limit(lab, run):
    letters = {str(index): token_id(lab, run, letter) for index, letter in enumerate("abc")}
    stream = events(chat(lab, run, [{"role": "you", "text": "Hello"}], max_new_tokens=3, forced=letters))
    steps, done = stream[1:-1], stream[-1]
    assert len(steps) == 3
    assert done["text"] == "abc"


def test_chat_reply_is_empty_when_the_model_starts_a_new_line_at_once(lab, run):
    newline = token_id(lab, run, "\n")
    stream = events(chat(lab, run, [{"role": "you", "text": "Hello"}], forced={"0": newline}))
    assert len(stream) == 3 and stream[-1]["text"] == ""


def test_chat_keeps_each_message_on_one_line(lab, run):
    messages = [{"role": "you", "text": "one\ntwo"}, {"role": "model", "text": "a\r\nb"}, {"role": "you", "text": "x"}]
    stream = events(chat(lab, run, messages, max_new_tokens=1))
    assert stream[0]["prompt"] == "You: one two\nModel: a b\nYou: x\nModel:"


def test_chat_needs_your_message_last(lab, run):
    assert error_code(chat(lab, run, [])) == "empty_prompt"
    assert error_code(chat(lab, run, [{"role": "you", "text": ""}])) == "empty_prompt"
    assert error_code(chat(lab, run, [{"role": "you", "text": " \n "}])) == "empty_prompt"
    response = chat(lab, run, [{"role": "you", "text": "Hi"}, {"role": "model", "text": "Hello"}])
    assert error_code(response) == "bad_messages"
    assert error_code(chat(lab, run, [{"role": "them", "text": "Hi"}]), 422) == "invalid_request"


@pytest.fixture
def dummy_run(lab):
    registry.register(DummyKind())
    store = RunStore(lab.data_dir)
    run = store.create("dummy", {"steps": 3})
    torch.save({"table": torch.zeros(26, 4)}, store.checkpoint_path(run.id, 3))
    yield {"id": run.id}
    registry.unregister("dummy")


def test_a_model_that_cannot_generate_is_refused(lab, dummy_run):
    response = lab.client.post("/api/generate", json={"run_id": dummy_run["id"], "text": "cab"})
    assert error_code(response) == "not_a_generator"
    assert error_code(chat(lab, dummy_run, [{"role": "you", "text": "cab"}])) == "not_a_generator"


def test_a_prompt_can_be_given_as_ids(lab, run):
    ids = [token["id"] for token in lab.client.post("/api/inspect", json={"run_id": run["id"], "text": PROMPT}).json()["tokens"]]
    by_text = ok_stream(lab.client.post("/api/generate", json={"run_id": run["id"], "text": PROMPT, "max_new_tokens": 6, "seed": 3}))
    by_ids = ok_stream(lab.client.post("/api/generate", json={"run_id": run["id"], "ids": ids, "max_new_tokens": 6, "seed": 3}))
    assert [step["token"] for step in by_ids[:-1]] == [step["token"] for step in by_text[:-1]]
    assert by_ids[-1]["text"] == by_text[-1]["text"]


def test_generate_takes_text_or_ids_but_not_both_or_neither(lab, run):
    body = {"run_id": run["id"], "max_new_tokens": 2}
    assert error_code(lab.client.post("/api/generate", json={**body, "text": "Hi", "ids": [1]})) == "bad_prompt"
    assert error_code(lab.client.post("/api/generate", json=body)) == "bad_prompt"
    assert error_code(lab.client.post("/api/generate", json={**body, "ids": [10_000]})) == "bad_token"
    assert error_code(lab.client.post("/api/generate", json={**body, "ids": []})) == "empty_prompt"


def test_generating_from_ids_reads_them_as_they_are(lab, bpe_run):
    merge = bpe_run["merges"][0]
    left, right = merge["left"]["id"], merge["right"]["id"]
    halves = {"run_id": bpe_run["id"], "max_new_tokens": 3, "seed": 2, "use_cache": True}
    stream = ok_stream(lab.client.post("/api/generate", json={**halves, "ids": [left, right]}))
    # Two tokens went in, as sent: the text would have been one merged token.
    assert stream[0]["computed_positions"] == 2
    new = [step["token"]["id"] for step in stream[:-1]]
    # The text is the decode of every id together, prompt included.
    assert stream[-1]["text"].startswith(merge["new"]["text"])
    # Continuing from those ids gives the same step as asking for it in the first request.
    again = ok_stream(lab.client.post("/api/generate", json={**halves, "ids": [left, right], "max_new_tokens": 1}))
    assert again[0]["token"]["id"] == new[0]


def test_chat_gives_the_prompt_and_each_reply_as_ids(lab, run):
    newline = token_id(lab, run, "\n")
    letters = {str(index): token_id(lab, run, letter) for index, letter in enumerate(" Hi")}
    stream = events(chat(lab, run, [{"role": "you", "text": "Hello"}], max_new_tokens=8, forced={**letters, "3": newline}))
    prompt, done = stream[0], stream[-1]
    assert prompt["ids"] == encode(lab, run, prompt["prompt"])
    # The reply's own tokens, the leading space included and the line's end left out.
    assert done["text"] == "Hi" and done["ids"] == list(letters.values())


def test_with_a_character_tokeniser_a_reply_as_ids_reads_the_same_as_its_text(lab, run):
    reply_ids = [token_id(lab, run, letter) for letter in " Hi"]
    as_text = [{"role": "you", "text": "Hello"}, {"role": "model", "text": "Hi"}, {"role": "you", "text": "How?"}]
    as_ids = [as_text[0], {"role": "model", "text": "Hi", "ids": reply_ids}, as_text[2]]
    first = events(chat(lab, run, as_text, max_new_tokens=1))[0]
    second = events(chat(lab, run, as_ids, max_new_tokens=1))[0]
    assert first == second


def test_a_reply_given_as_ids_is_read_exactly_as_the_model_wrote_it(lab, bpe_run):
    # A merged token's two halves, as a model may write them: encoding the text would
    # give the one merged token instead.
    merge = next(m for m in bpe_run["merges"] if "\n" not in m["new"]["text"])
    halves = [merge["left"]["id"], merge["right"]["id"]]
    messages = [
        {"role": "you", "text": "Hi"},
        {"role": "model", "text": merge["new"]["text"], "ids": halves},
        {"role": "you", "text": "Go"},
    ]
    prompt = events(chat(lab, bpe_run, messages, max_new_tokens=1))[0]
    model_colon = encode(lab, bpe_run, "Model:")
    expected = (
        encode(lab, bpe_run, "You: Hi\n") + model_colon + halves + encode(lab, bpe_run, "\n")
        + encode(lab, bpe_run, "You: Go\n") + model_colon
    )
    assert prompt["ids"] == expected
    assert prompt["ids"] != encode(lab, bpe_run, prompt["prompt"])
    assert prompt["prompt"] == f"You: Hi\nModel:{merge['new']['text']}\nYou: Go\nModel:"


def test_reply_ids_are_checked(lab, run):
    newline = token_id(lab, run, "\n")
    base = [{"role": "you", "text": "Hello"}, None, {"role": "you", "text": "How?"}]
    for reply, code in [
        ({"role": "model", "text": "x", "ids": [10**6]}, "bad_token"),
        ({"role": "model", "text": "x", "ids": [newline]}, "bad_messages"),
    ]:
        assert error_code(chat(lab, run, [base[0], reply, base[2]])) == code
    assert error_code(chat(lab, run, [{"role": "you", "text": "Hi", "ids": [1]}])) == "bad_messages"
