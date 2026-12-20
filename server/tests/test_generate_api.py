"""Generation and chat: token-by-token streams from a trained model."""

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch

from modellab.chat.routes import GenerateOptions, Message, context, prepare_chat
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


# What the model reads: the prompt event's segments, window and dropped count


def _prompt_event(lab, run, messages) -> dict:
    return events(chat(lab, run, messages, max_new_tokens=1))[0]


def test_the_prompt_events_segments_tile_the_prompt_in_order(lab, run):
    messages = [{"role": "you", "text": "Hello"}, {"role": "model", "text": "Hi"}, {"role": "you", "text": "How?"}]
    prompt = _prompt_event(lab, run, messages)
    segments = prompt["segments"]
    assert [(s["kind"], s["turn"]) for s in segments] == [("you", 0), ("model", 1), ("you", 2), ("cue", 3)]
    # Each starts where the last ended, and together they are every token of the prompt.
    assert [s["start"] for s in segments] == [0, *[s["start"] + s["tokens"] for s in segments[:-1]]]
    assert sum(s["tokens"] for s in segments) == prompt["total"] == len(prompt["ids"])
    # Each segment is the tokens of its own line of the script.
    lines = ["You: Hello\n", "Model: Hi\n", "You: How?\n", "Model:"]
    for segment, line in zip(segments, lines, strict=True):
        assert prompt["ids"][segment["start"] : segment["start"] + segment["tokens"]] == encode(lab, run, line)
    assert prompt["window"] == run["config"]["block_size"] == 64
    assert prompt["dropped"] == 0


def test_a_reply_given_as_ids_is_one_segment_with_its_line(lab, bpe_run):
    merge = next(m for m in bpe_run["merges"] if "\n" not in m["new"]["text"])
    halves = [merge["left"]["id"], merge["right"]["id"]]
    messages = [{"role": "you", "text": "Hi"}, {"role": "model", "text": merge["new"]["text"], "ids": halves}, {"role": "you", "text": "Go"}]
    prompt = _prompt_event(lab, bpe_run, messages)
    model = prompt["segments"][1]
    expected = encode(lab, bpe_run, "Model:") + halves + encode(lab, bpe_run, "\n")
    assert model["kind"] == "model" and prompt["ids"][model["start"] : model["start"] + model["tokens"]] == expected
    assert sum(s["tokens"] for s in prompt["segments"]) == prompt["total"] == len(prompt["ids"])


@pytest.mark.parametrize("extra, dropped", [(-1, 0), (0, 0), (1, 1), (30, 30)])
def test_dropped_is_what_the_window_cannot_hold_at_the_front(lab, run, extra, dropped):
    # "You: " + text + "\n" + "Model:" is 12 characters around the text; with the
    # character tokeniser each character is one token.
    text = "a" * (64 - 12 + extra)
    prompt = _prompt_event(lab, run, [{"role": "you", "text": text}])
    assert prompt["total"] == len(encode(lab, run, f"You: {text}\nModel:")) == 64 + extra
    assert prompt["dropped"] == dropped == max(0, prompt["total"] - prompt["window"])


def test_system_lines_come_first_as_segments_of_their_own(lab, run):
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(data_dir=lab.data_dir)))
    options = GenerateOptions(run_id=run["id"])
    adapter, prompt, ids, segments = prepare_chat(
        request, options, [Message(role="you", text="Hi")], ["Be brief.", " ", "Be\nkind."]
    )
    assert prompt == "Be brief.\nBe kind.\nYou: Hi\nModel:"
    # Blank system texts are left out; `turn` is each one's place among those given.
    assert [(s["kind"], s["turn"]) for s in segments] == [("system", 0), ("system", 2), ("you", 0), ("cue", 1)]
    assert [s["start"] for s in segments] == [0, 10, 19, 27]
    found = context(segments, adapter.describe()["block_size"])
    assert found == {"segments": segments, "window": 64, "total": len(ids), "dropped": 0}


def test_system_lines_encoded_one_at_a_time_are_the_preamble_encoded_whole(lab, bpe_run):
    # Byte-pair merges are learned within chunks, and a newline is always a chunk of its
    # own (`tokenisers/bpe.py` CHUNK_PATTERN), so no merge can cross a line's end.
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(data_dir=lab.data_dir)))
    options = GenerateOptions(run_id=bpe_run["id"])
    system = ["The quick brown fox.", "jumps over\nthe lazy dog,", "and then: the end"]
    adapter, prompt, ids, segments = prepare_chat(request, options, [Message(role="you", text="Hi")], system)
    preamble = "The quick brown fox.\njumps over the lazy dog,\nand then: the end\n"
    expected = adapter.tokeniser.encode(preamble) + adapter.tokeniser.encode("You: Hi\nModel:")
    assert prompt == preamble + "You: Hi\nModel:" and ids == expected
    assert sum(s["tokens"] for s in segments) == len(ids)


def test_a_snapshot_step_reports_its_context_too(lab):
    from test_one_step import train_by_hand

    trained = train_by_hand(lab, steps=2, checkpoint_interval=2, snapshot_interval=1)
    assert 1 not in RunStore(lab.data_dir).get(trained["id"], measure=False).checkpoints
    stream = events(chat(lab, {"id": trained["id"]}, [{"role": "you", "text": "Hello"}], step=1, max_new_tokens=1))
    prompt = stream[0]
    assert prompt["window"] == trained["config"]["block_size"]
    assert prompt["total"] == len(prompt["ids"]) and prompt["dropped"] == 0


# Generation's multiply-add limit (`generation_limits.py GENERATION_MAX_MACS`, 1.2 trillion),
# estimated with `generation_macs` as the sampler will run it (owner's decisions of 19 December 2026).

def build_of(lab, run) -> SimpleNamespace:
    arch = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": "a"}).json()["arch"]
    return SimpleNamespace(n_layer=arch["n_layer"], n_embd=arch["n_embd"], vocab_size=arch["vocab_size"],
                           block_size=arch["block_size"], use_mlp=arch["has_mlp"])


def never_generate(monkeypatch):
    def refused(self, ids, **options):
        pytest.fail("A request over the multiply-add limit reached the model.")
    monkeypatch.setattr(GPTAdapter, "generate", refused)


def test_generation_over_the_multiply_add_limit_is_refused_before_the_model_writes(lab, run, monkeypatch):
    from modellab.chat import routes
    from modellab.inspect.model_prompt_forward import generation_macs

    build, length = build_of(lab, run), len(encode(lab, run, PROMPT))
    monkeypatch.setattr(routes, "GENERATION_MAX_MACS", generation_macs(build, length, 6, use_cache=True))
    assert len(generate(lab, run, max_new_tokens=6)) == 7
    never_generate(monkeypatch)
    response = lab.client.post("/api/generate", json={"run_id": run["id"], "text": PROMPT, "max_new_tokens": 7})
    assert error_code(response, 413) == "generation_work_limit"
    error = response.json()["error"]
    assert "7 new tokens" in error["message"] and f"{length}-token input" in error["message"]
    assert "multiply-adds" in error["message"] and "at most 6 new tokens" in error["hint"]
    assert "smaller model" in error["hint"]


def test_a_model_larger_than_the_presets_is_refused_before_any_work(lab, run, monkeypatch):
    """With the real limit: the trained run's checkpoint, reshaped (on PyTorch's "meta"
    device, so nothing is computed) to 8 layers of width 384, larger than the Medium preset,
    is refused 500 tokens past its context before the model is asked for anything."""
    from modellab.chat import routes
    from modellab.model.gpt import GPT, GPTConfig

    real = routes.load_adapter

    def larger(*args, **kwargs):
        adapter = real(*args, **kwargs)
        config = GPTConfig(vocab_size=adapter.model.config.vocab_size, n_layer=8, n_head=2, n_embd=384, block_size=256)
        with torch.device("meta"):
            return GPTAdapter(GPT(config), adapter.tokeniser)

    monkeypatch.setattr(routes, "load_adapter", larger)
    never_generate(monkeypatch)
    response = lab.client.post("/api/generate", json={"run_id": run["id"], "text": PROMPT * 20, "max_new_tokens": 500,
                                                       "use_cache": False})
    assert error_code(response, 413) == "generation_work_limit"
    error = response.json()["error"]
    assert error["message"].startswith("Writing 500 new tokens after this ")
    assert "about 2.1 trillion estimated multiply-adds on this model, more than the lab's limit of 1.2 trillion" in error["message"]
    assert error["hint"].startswith("Ask for at most ")


def test_without_the_cache_the_estimate_is_the_whole_window_each_step(lab, run, monkeypatch):
    from modellab.chat import routes
    from modellab.inspect.model_prompt_forward import generation_macs

    build, length = build_of(lab, run), len(encode(lab, run, PROMPT))
    monkeypatch.setattr(routes, "GENERATION_MAX_MACS", generation_macs(build, length, 6, use_cache=True))
    body = {"run_id": run["id"], "text": PROMPT, "max_new_tokens": 6}
    assert error_code(lab.client.post("/api/generate", json={**body, "use_cache": False}), 413) == "generation_work_limit"
    # Switching parts off writes without the cache too (`GPTAdapter.generate`).
    ablation = {"components": [{"kind": "head", "layer": 0, "head": 0}], "mode": "zero"}
    assert error_code(lab.client.post("/api/generate", json={**body, "ablation": ablation}), 413) == "generation_work_limit"


def test_chat_is_not_limited_past_the_context_on_a_medium_shaped_model(lab, run, monkeypatch):
    """Chat keeps no multiply-add limit (owner's decision of 19 December 2026): a reply is a
    ceiling that ends at its first line break, and a long conversation would otherwise stop
    working on larger models. A conversation past the context of a Medium-shaped model
    needs more than the limit for even one token; with the limit set lower than any
    request needs, the trained run still replies in full, and the first event says
    nothing of a lowered limit."""
    from modellab.chat import routes
    from modellab.inspect.model_prompt_forward import generation_macs
    from modellab.model.gpt import PRESETS

    medium = SimpleNamespace(**{key: PRESETS["medium"][key] for key in ("n_layer", "n_embd", "block_size")},
                             vocab_size=300, use_mlp=True)
    assert generation_macs(medium, medium.block_size + 1, 1, use_cache=True) > 600_000_000  # the old chat limit
    monkeypatch.setattr(routes, "GENERATION_MAX_MACS", 1)
    messages = [{"role": "you", "text": "The quick brown fox jumps. " * 4}]
    stream = ok_stream(chat(lab, run, messages, max_new_tokens=20, temperature=0, inspect_reply=True))
    first = stream[0]
    assert first["total"] > first["window"]  # past the context
    assert not {"output_lowered_from", "estimated_multiply_adds", "max_new_tokens"} & set(first)
    assert first["generation"]["max_new_tokens"] == 20
    assert stream[-1]["done"]


def test_generation_says_when_not_even_one_token_fits(lab, run, monkeypatch):
    from modellab.chat import routes

    monkeypatch.setattr(routes, "GENERATION_MAX_MACS", 1)
    never_generate(monkeypatch)
    response = lab.client.post("/api/generate", json={"run_id": run["id"], "text": PROMPT, "max_new_tokens": 1})
    assert error_code(response, 413) == "generation_work_limit"
    assert response.json()["error"]["hint"].startswith("Not even one new token fits after this input")
    assert response.json()["error"]["message"].startswith("Writing 1 new token after this ")
