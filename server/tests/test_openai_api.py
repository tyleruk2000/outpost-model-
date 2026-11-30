"""The OpenAI-compatible chat API under /v1: models, completions, streaming and errors."""

import asyncio
import json
import logging

import pytest
import torch
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab.app import create_app
from modellab.kinds import registry
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.chat.routes import GenerateOptions
from modellab.openai import routes as openai_routes
from modellab.openai.routes import CompletionRequest, Finished, _options, reply_pieces
from modellab.training.runs import RunStore
from test_generate_api import chat, encode, events
from test_kinds import DummyKind

HELLO = [{"role": "user", "content": "Hello"}]


@pytest.fixture
def lab(trained_lab):
    """The shared app with a trained run (see conftest), with the API switched on."""
    trained_lab.client.put("/api/settings", json={"openai_api": True})
    return trained_lab


@pytest.fixture
def run(trained_run) -> dict:
    return trained_run


def model_of(run: dict) -> str:
    return f"lab-{run['id']}"


def complete(lab, run, messages=HELLO, **body):
    return lab.client.post("/v1/chat/completions", json={"model": model_of(run), "messages": messages, "seed": 1, **body})


def completion(lab, run, messages=HELLO, **body) -> dict:
    response = complete(lab, run, messages, **body)
    assert response.status_code == 200, response.text
    return response.json()


def text_of(lab, run, messages=HELLO, **body) -> str:
    return completion(lab, run, messages, **body)["choices"][0]["message"]["content"]


def chunks(response) -> list:
    """Each `data:` line of a stream: a parsed object, or the text "[DONE]"."""
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    # Framed as server-sent events: blocks of one `data: ...` line, each ended by a blank line.
    raw = response.text
    assert raw.endswith("\n\n")
    blocks = raw[: -len("\n\n")].split("\n\n")
    assert all(block.startswith("data: ") and "\n" not in block for block in blocks), raw
    lines = [block[len("data: ") :] for block in blocks]
    # Nothing comes after [DONE].
    assert "[DONE]" not in lines[:-1]
    return [line if line == "[DONE]" else json.loads(line) for line in lines]


def openai_error(response, status: int) -> dict:
    """The error in OpenAI's shape, checked to be one."""
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["message"]
    return error


def lab_chat_reply(lab, run, messages, **body) -> tuple[str, int]:
    """`/api/chat`'s reply to the same conversation, and how many tokens it wrote."""
    stream = events(chat(lab, run, messages, **body))
    return stream[-1]["text"], len(stream) - 2  # less the prompt event and the done event


# --- The switch -----------------------------------------------------------------------


def test_every_route_is_refused_while_the_api_is_off(lab, run):
    lab.client.put("/api/settings", json={"openai_api": False})
    try:
        for response in (
            lab.client.get("/v1/models"),
            lab.client.get(f"/v1/models/{model_of(run)}"),
            complete(lab, run),
            complete(lab, run, stream=True),
            lab.client.get("/v1/anything"),
            lab.client.post("/v1/chat/completions", content="not json"),
        ):
            error = openai_error(response, 403)
            assert error["type"] == "permission_error" and error["code"] == "api_switched_off"
            assert "Settings" in error["message"] and "PUT" not in error["message"]
    finally:
        lab.client.put("/api/settings", json={"openai_api": True})


# --- Models ---------------------------------------------------------------------------


def test_models_lists_each_trained_run(lab, run):
    listing = lab.client.get("/v1/models").json()
    assert listing["object"] == "list"
    model = next(model for model in listing["data"] if model["id"] == model_of(run))
    assert set(model) == {"id", "object", "created", "owned_by"}
    assert model["object"] == "model" and model["owned_by"] == "model-lab"
    assert isinstance(model["created"], int) and model["created"] > 1_700_000_000
    assert lab.client.get(f"/v1/models/{model_of(run)}").json() == model


def test_a_run_without_a_checkpoint_or_that_cannot_write_is_not_a_model(lab):
    store = RunStore(lab.data_dir)
    untrained = store.create("gpt", {"steps": 3})
    registry.register(DummyKind())
    try:
        dummy = store.create("dummy", {"steps": 3})
        torch.save({"table": torch.zeros(26, 4)}, store.checkpoint_path(dummy.id, 3))
        listed = {model["id"] for model in lab.client.get("/v1/models").json()["data"]}
        for run_id in (untrained.id, dummy.id):
            assert f"lab-{run_id}" not in listed
            for response in (complete(lab, {"id": run_id}), lab.client.get(f"/v1/models/lab-{run_id}")):
                assert openai_error(response, 404)["code"] == "model_not_found"
    finally:
        registry.unregister("dummy")
        store.delete(untrained.id)
        store.delete(dummy.id)


def test_an_unknown_model_is_a_404_in_openai_shape(lab, run):
    for name in ("lab-0123456789ab", "gpt-4o", run["id"], "lab-../../etc"):
        response = lab.client.post("/v1/chat/completions", json={"model": name, "messages": HELLO})
        error = openai_error(response, 404)
        assert error["type"] == "invalid_request_error" and error["code"] == "model_not_found"
        assert name in error["message"] and "/v1/models" in error["message"]
        assert openai_error(lab.client.get(f"/v1/models/{name}"), 404)["code"] == "model_not_found"


# --- Completions ----------------------------------------------------------------------


def test_a_completion_is_lab_chats_reply(lab, run):
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "How are you?"},
    ]
    result = completion(lab, run, messages, max_tokens=40)
    assert result["object"] == "chat.completion" and result["model"] == model_of(run)
    assert result["id"].startswith("chatcmpl-") and isinstance(result["created"], int)
    [choice] = result["choices"]
    assert choice["index"] == 0 and choice["message"]["role"] == "assistant"
    lab_messages = [{"role": "you", "text": "Hello"}, {"role": "model", "text": "Hi there"}, {"role": "you", "text": "How are you?"}]
    reply, written = lab_chat_reply(lab, run, lab_messages, max_new_tokens=40)
    assert choice["message"]["content"] == reply
    # The usage is real: the script's tokens, and every token the model wrote.
    script = "You: Hello\nModel: Hi there\nYou: How are you?\nModel:"
    prompt_tokens = len(encode(lab, run, script))
    assert result["usage"] == {"prompt_tokens": prompt_tokens, "completion_tokens": written, "total_tokens": prompt_tokens + written}
    assert choice["finish_reason"] == ("length" if written == 40 and "\n" not in reply else "stop")


def test_system_messages_come_first_as_plain_lines(lab, run):
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "system", "content": "Be\nbrief."},
        {"role": "developer", "content": "Be kind."},
    ]
    result = completion(lab, run, messages, max_tokens=20)
    # The same script given to /api/generate writes the same tokens.
    script = "Be brief.\nBe kind.\nYou: Hello\nModel:"
    generated = events(lab.client.post("/api/generate", json={"run_id": run["id"], "text": script, "max_new_tokens": 20, "seed": 1}))
    written = generated[-1]["text"].removeprefix(script)
    assert result["choices"][0]["message"]["content"] == written.split("\n", 1)[0].removeprefix(" ")
    assert result["usage"]["prompt_tokens"] == len(encode(lab, run, script))


def test_a_conversation_longer_than_the_context_is_read_from_its_end(lab, run):
    # The run's context is 64 tokens; this script is far longer.
    messages = [{"role": "user", "content": "abcdefghij" * 10}]
    result = completion(lab, run, messages, max_tokens=3)
    assert result["usage"]["prompt_tokens"] == 64
    reply, _ = lab_chat_reply(lab, run, [{"role": "you", "text": "abcdefghij" * 10}], max_new_tokens=3)
    assert result["choices"][0]["message"]["content"] == reply


def test_prompt_tokens_are_what_lab_chats_prompt_event_says_the_model_reads(lab, run):
    # Below, at and past the context: usage counts what the model reads, as the lab's
    # own chat reports it (every token of the script, less those dropped at the front).
    for text in ["Hi", "a" * 52, "abcdefghij" * 10]:
        result = completion(lab, run, [{"role": "user", "content": text}], max_tokens=1)
        prompt = events(chat(lab, run, [{"role": "you", "text": text}], max_new_tokens=1))[0]
        assert result["usage"]["prompt_tokens"] == prompt["total"] - prompt["dropped"] == min(prompt["total"], 64)


def test_a_multi_line_system_preamble_on_a_byte_pair_model_counts_as_encoded_whole(lab, bpe_run):
    from modellab.kinds.registry import load_adapter

    system = ["The quick brown fox.", "jumps over\nthe lazy dog,"]
    messages = [{"role": "system", "content": system[0]}, {"role": "system", "content": system[1]}, *HELLO]
    result = completion(lab, bpe_run, messages, max_tokens=1)
    tokeniser = load_adapter(lab.data_dir, bpe_run["id"], None, "cpu").tokeniser
    expected = tokeniser.encode("The quick brown fox.\njumps over the lazy dog,\n") + tokeniser.encode("You: Hello\nModel:")
    assert result["usage"]["prompt_tokens"] == min(len(expected), bpe_run["config"]["block_size"])


def test_max_tokens_is_honoured(lab, run):
    for field in ("max_tokens", "max_completion_tokens"):
        result = completion(lab, run, **{field: 2})
        assert result["usage"]["completion_tokens"] <= 2
        reply, written = lab_chat_reply(lab, run, [{"role": "you", "text": "Hello"}], max_new_tokens=2)
        assert result["choices"][0]["message"]["content"] == reply
        assert result["usage"]["completion_tokens"] == written
    # More than the lab writes at once is read as its limit, not refused.
    assert _options(CompletionRequest(model="m", messages=HELLO, max_tokens=100_000), "r").max_new_tokens == 500
    assert _options(CompletionRequest(model="m", messages=HELLO), "r").max_new_tokens == 100
    assert openai_error(complete(lab, run, max_tokens=0), 400)["param"] == "max_tokens"


def test_sampling_settings_are_those_of_lab_chat(lab, run):
    body = {"temperature": 0.5, "top_k": 3, "seed": 7}
    reply, _ = lab_chat_reply(lab, run, [{"role": "you", "text": "Hello"}], max_new_tokens=30, **body)
    assert text_of(lab, run, max_tokens=30, **body) == reply
    # Without a seed, each request has its own.
    request = CompletionRequest(model="m", messages=HELLO)
    assert _options(request, "r").seed != _options(request, "r").seed


def test_content_as_a_list_of_text_parts_is_accepted(lab, run):
    parts = [{"role": "user", "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]}]
    # One part per line, and a line break inside a message is a space.
    assert text_of(lab, run, parts, max_tokens=20) == text_of(lab, run, [{"role": "user", "content": "Hel lo"}], max_tokens=20)


def test_stop_sequences_end_the_reply_before_them(lab, run):
    for seed in range(20):
        reply = text_of(lab, run, max_tokens=40, seed=seed)
        if len(reply) >= 6:
            break
    else:
        pytest.fail("no reply long enough to cut")
    stop = reply[3:5]
    expected = reply[: reply.find(stop)]
    result = completion(lab, run, max_tokens=40, seed=seed, stop=[stop, "never written ☃"])
    assert result["choices"][0]["message"]["content"] == expected
    assert result["choices"][0]["finish_reason"] == "stop"
    streamed = chunks(complete(lab, run, max_tokens=40, seed=seed, stop=stop, stream=True))
    assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in streamed[:-1]) == expected


# --- Streaming ------------------------------------------------------------------------


def test_a_stream_gives_the_same_text_in_chunks_then_done(lab, run):
    whole = completion(lab, run, max_tokens=30)
    stream = chunks(complete(lab, run, max_tokens=30, stream=True))
    assert stream[-1] == "[DONE]"
    body = stream[:-1]
    assert all(chunk["object"] == "chat.completion.chunk" and chunk["model"] == model_of(run) for chunk in body)
    assert len({chunk["id"] for chunk in body}) == 1 and body[0]["id"].startswith("chatcmpl-")
    assert "usage" not in body[0]
    assert body[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    pieces = [chunk["choices"][0]["delta"]["content"] for chunk in body[1:-1]]
    assert all(pieces) and all(chunk["choices"][0]["finish_reason"] is None for chunk in body[:-1])
    assert "".join(pieces) == whole["choices"][0]["message"]["content"]
    assert body[-1]["choices"][0] == {"index": 0, "delta": {}, "logprobs": None, "finish_reason": whole["choices"][0]["finish_reason"]}


def test_a_stream_can_end_with_its_usage(lab, run):
    whole = completion(lab, run, max_tokens=10)
    stream = chunks(complete(lab, run, max_tokens=10, stream=True, stream_options={"include_usage": True}))
    assert stream[-1] == "[DONE]"
    usage_chunk = stream[-2]
    assert usage_chunk["choices"] == [] and usage_chunk["usage"] == whole["usage"]
    assert all(chunk["usage"] is None for chunk in stream[:-2])


def test_an_error_mid_stream_is_sent_as_an_error(lab, run, monkeypatch):
    real = GPTAdapter.generate

    def failing(self, ids, **options):
        steps = real(self, ids, **options)
        yield next(steps)
        raise RuntimeError("the model fell over")

    monkeypatch.setattr(GPTAdapter, "generate", failing)
    stream = chunks(complete(lab, run, max_tokens=5, stream=True))
    assert "[DONE]" not in stream
    error = stream[-1]["error"]
    assert error["code"] == "generation_failed" and "the model fell over" in error["message"]


def endless_steps(monkeypatch) -> list[int]:
    """Make the model write "a" at every step, so a reply never ends on its own, and
    return the list of step indices written so far."""
    real = GPTAdapter.generate
    made: list[int] = []

    def endless(self, ids, **options):
        letter = {"id": self.tokeniser.encode("a")[0], "text": "a"}
        for step in real(self, ids, **options):
            made.append(step["index"])
            yield {**step, "token": letter}

    monkeypatch.setattr(GPTAdapter, "generate", endless)
    return made


def call_and_leave(lab, body: dict, made: list[int]) -> None:
    """Send `body` to the completions route and leave once the model has written a token."""
    raw = json.dumps(body).encode()

    async def call() -> None:
        sent_body = False
        bodies = 0
        some_text = asyncio.Event()

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": raw, "more_body": False}
            if body["stream"]:
                await some_text.wait()  # the client leaves once the first piece of text has arrived
            elif not made:
                # Not gone yet. As a server does once the client has gone, the next call
                # answers at once; until then this waits (and a poll gives up on it).
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal bodies
            if message["type"] == "http.response.body" and message.get("body"):
                bodies += 1
                if bodies == 2:  # the first chunk only says who is speaking
                    some_text.set()

        headers = [(b"host", b"testserver"), (b"content-type", b"application/json")]
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers, "query_string": b"", "root_path": ""}
        await lab.app(scope, receive, send)

    asyncio.run(call())


@pytest.mark.parametrize("stream", [True, False])
def test_generation_stops_when_the_client_goes(lab, run, monkeypatch, stream):
    made = endless_steps(monkeypatch)
    call_and_leave(lab, {"model": model_of(run), "messages": HELLO, "max_tokens": 500, "stream": stream}, made)
    # At most a step or two after the client left, of the 500 it asked for.
    assert 1 <= len(made) <= 3


# --- What is honoured, ignored and refused --------------------------------------------


def test_fields_the_lab_has_no_use_for_are_ignored(lab, run):
    plain = text_of(lab, run, max_tokens=20)
    extras = {"top_p": 0.5, "frequency_penalty": 1.0, "presence_penalty": 1.0, "user": "outpost", "logit_bias": {"1": 5}, "n": 1, "tool_choice": "none", "response_format": {"type": "text"}, "logprobs": False}
    named = [{"role": "user", "content": "Hello", "name": "alice"}]
    assert text_of(lab, run, named, max_tokens=20, **extras) == plain


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"n": 2}, "n"),
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        ({"functions": [{"name": "f"}]}, "functions"),
        ({"tool_choice": "required"}, "tool_choice"),
        ({"tool_choice": {"type": "function", "function": {"name": "f"}}}, "tool_choice"),
        ({"function_call": {"name": "f"}}, "function_call"),
        ({"logprobs": True}, "logprobs"),
        ({"top_logprobs": 2}, "top_logprobs"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "messages.0.content"),
        ({"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}, *HELLO]}, "messages.0.tool_calls"),
    ],
)
def test_what_the_lab_cannot_do_is_refused(lab, run, body, param):
    error = openai_error(complete(lab, run, **body), 400)
    assert error["type"] == "invalid_request_error" and error["code"] == "unsupported_parameter"
    assert error["param"] == param


def test_bad_requests_are_400s_in_openai_shape(lab, run):
    for body, param in (
        ({"temperature": -1}, "temperature"),
        ({"temperature": 100.5}, "temperature"),
        ({"seed": -1}, "seed"),
        ({"top_k": -1}, "top_k"),
        ({"messages": [{"role": "tool", "content": "42"}]}, "messages.0.role"),
        ({"messages": [{"role": "user", "content": None}]}, "messages.0.content"),
        ({"stop": 3}, "stop"),
    ):
        error = openai_error(complete(lab, run, **body), 400)
        assert error["code"] == "invalid_request" and error["param"] == param, error
    error = openai_error(lab.client.post("/v1/chat/completions", content="{not json", headers={"content-type": "application/json"}), 400)
    assert error["code"] == "invalid_request"
    assert openai_error(lab.client.post("/v1/chat/completions", json={"messages": HELLO}), 400)["param"] == "model"
    # The lab's own chat rules hold: a conversation must end with the person's message.
    for messages, code in (
        ([], "empty_prompt"),
        ([{"role": "system", "content": "Be brief."}], "empty_prompt"),
        ([{"role": "user", "content": "  "}], "empty_prompt"),
        ([*HELLO, {"role": "assistant", "content": "Hi"}], "bad_messages"),
    ):
        assert openai_error(complete(lab, run, messages), 400)["code"] == code


# --- Addresses, and the web app -------------------------------------------------------


def test_the_loopback_checks_still_apply(lab):
    response = lab.client.get("/v1/models", headers={"Host": "evil.example"})
    assert response.status_code == 400 and response.json()["error"]["code"] == "bad_host"
    response = lab.client.get("/v1/models", headers={"Host": "127.0.0.1:8321", "Origin": "http://evil.example"})
    assert response.status_code == 403 and response.json()["error"]["code"] == "bad_origin"
    # A program on this machine sends no Origin, and a browser page of the lab its own.
    assert lab.client.get("/v1/models", headers={"Host": "127.0.0.1:8321"}).status_code == 200
    response = lab.client.get("/v1/models", headers={"Host": "localhost:8321", "Origin": "http://localhost:8321"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_no_v1_path_is_answered_by_the_web_app(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<html>the web app</html>")
    with TestClient(create_app(tmp_path / "data", web_dist=web, allowed_hosts=TEST_HOSTS)) as client:
        assert client.get("/runs").text == "<html>the web app</html>"  # the page, for the app's own paths
        for on in (False, True):
            client.put("/api/settings", json={"openai_api": on})
            for method, path in (("GET", "/v1"), ("GET", "/v1/x"), ("GET", "/v1/chat"), ("POST", "/v1/models"), ("DELETE", "/v1/x/y")):
                response = client.request(method, path)
                error = openai_error(response, 404 if on else 403)
                assert "the web app" not in response.text
                if on:
                    assert error["code"] == "not_found" and path in error["message"]


@pytest.mark.parametrize("stream", [True, False])
def test_a_reply_cut_at_max_tokens_ends_with_length(lab, run, monkeypatch, stream):
    endless_steps(monkeypatch)
    body = {"max_tokens": 3, "stream": stream, "stream_options": {"include_usage": True}}
    response = complete(lab, run, **body)
    if stream:
        streamed = chunks(response)
        reason, usage = streamed[-3]["choices"][0]["finish_reason"], streamed[-2]["usage"]
    else:
        result = response.json()
        reason, usage = result["choices"][0]["finish_reason"], result["usage"]
    assert reason == "length" and usage["completion_tokens"] == 3


def test_max_tokens_above_the_limit_ends_with_length_at_the_limit(lab, run, monkeypatch):
    # A limit of 4 stands in for the lab's 500, which would be slow to reach.
    monkeypatch.setattr(openai_routes, "MAX_NEW_TOKENS", 4)
    endless_steps(monkeypatch)
    result = completion(lab, run, max_tokens=100)
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"]["completion_tokens"] == 4
    assert result["choices"][0]["message"]["content"] == "aaaa"


def test_an_authorization_header_is_accepted_and_ignored(lab, run):
    plain = text_of(lab, run, max_tokens=20)
    response = lab.client.post(
        "/v1/chat/completions",
        json={"model": model_of(run), "messages": HELLO, "seed": 1, "max_tokens": 20},
        headers={"Authorization": "Bearer anything"},
    )
    assert response.status_code == 200 and response.json()["choices"][0]["message"]["content"] == plain
    assert lab.client.get("/v1/models", headers={"Authorization": "Bearer anything"}).status_code == 200


def test_temperature_zero_always_writes_the_same(lab, run):
    first = text_of(lab, run, max_tokens=20, temperature=0, seed=1)
    assert text_of(lab, run, max_tokens=20, temperature=0, seed=2) == first
    assert text_of(lab, run, max_tokens=20, temperature=0) == first


class ChangingTokeniser:
    """A decode double whose text for more tokens does not begin with its text for fewer,
    as no real tokeniser's should."""

    texts = {(1,): " ab", (1, 2): " xy", (1, 2, 3): " xyz"}

    def decode(self, ids: list[int]) -> str:
        return self.texts.get(tuple(ids), "")


class ChangingAdapter:
    tokeniser = ChangingTokeniser()

    def generate(self, ids, **options):
        for index in range(options["max_new_tokens"]):
            yield {"index": index, "token": {"id": index + 1, "text": "t"}, "ms": 0.0}


def test_a_reply_whose_text_changes_under_what_was_sent_sends_no_more(caplog):
    options = GenerateOptions(run_id="r", max_new_tokens=3)
    with caplog.at_level(logging.WARNING, logger="modellab"):
        pieces = list(reply_pieces(ChangingAdapter(), [0], options, []))
    assert pieces == ["ab", Finished("length", 3)]
    assert len([record for record in caplog.records if "changed after part of it was sent" in record.message]) == 1


def test_chunked_completion_stops_reading_at_the_limit(lab, monkeypatch):
    import httpx

    monkeypatch.setattr(openai_routes, "MAX_COMPLETION_BYTES", 128)

    async def check():
        consumed = []

        async def body():
            for size in (80, 49, 12):
                consumed.append(size)
                yield b" " * size

        transport = httpx.ASGITransport(app=lab.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            reply = await api.post("/v1/chat/completions", content=body(), headers={"Content-Type": "application/json"})
            assert openai_error(reply, 413)["code"] == "request_too_large"
            assert consumed == [80, 49]
            reply = await api.post("/v1/chat/completions", content=b"{}" + b" " * 126, headers={"Content-Type": "application/json"})
            assert openai_error(reply, 400)["code"] == "invalid_request"

    asyncio.run(check())
