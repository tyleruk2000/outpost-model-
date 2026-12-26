"""The exact requests the lab's synchronous Ollama clients put on the wire.

Outpost chat's replay and the agents lab send their bodies through the shared transport
(`knowledge/ollama_transport.py`). These tests pin every request they make, byte for
byte: method, address, every header in order and the body. They were written against the
clients as they were before the move and must pass unchanged after it.
"""

import base64
import json
from uuid import uuid4

import httpx
import pytest

from modellab.agents.ollama_tools import AgentOllama
from modellab.errors import LabError
from modellab.outpost_chat.replay import OutpostChat, replay_body
from fakes.ollama import FakeOllama, tag
from outpost_chat_fakes import reply_bytes, request

AGENT = f"python-httpx/{httpx.__version__}"


def common(host="127.0.0.1:11434"):
    return [(b"Host", host.encode()), (b"Accept", b"*/*"), (b"Connection", b"keep-alive"),
            (b"User-Agent", AGENT.encode()), (b"Accept-Encoding", b"identity")]


def posted(body: bytes, host="127.0.0.1:11434"):
    return common(host) + [(b"Content-Type", b"application/json"), (b"Content-Length", str(len(body)).encode())]


REPLY = reply_bytes("The answer [1].", {"prompt_eval_count": 5, "eval_count": 3})


def daemon() -> FakeOllama:
    """Keeps every request as sent. A chat with ``stream: false`` (a warm-up, or an agents
    call) gets one JSON object; any other chat the authored streamed reply."""
    return FakeOllama(entry=lambda name: tag(name, size=1), show={"capabilities": ["completion", "tools"]},
                      script=lambda body: {"load_duration": 1000} if body.get("stream") is False else REPLY)


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)


def compact(name, model="qwen3:0.6b") -> bytes:
    # As Outpost writes a request (JavaScript's JSON.stringify: no spaces).
    return json.dumps({**request(name), "model": model}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def replay(tmp_path, wire):
    return OutpostChat(tmp_path, recorder=None, transport=httpx.MockTransport(wire))


@pytest.mark.parametrize("name", ["grounded_request", "tool_round_request", "unanswerable_request"])
def test_a_replay_sends_the_recorded_bytes_with_only_the_model_changed(tmp_path, local, name):
    saved = compact(name)
    wire = daemon()
    service = replay(tmp_path, wire)
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = service._one({"id": uuid4().hex, "results": []}, case, "qwen3:1.7b")
    expected = saved.replace(b'"model":"qwen3:0.6b"', b'"model":"qwen3:1.7b"', 1)
    assert expected != saved and replay_body(saved, "qwen3:1.7b") == expected
    assert wire.sent == [("POST", "http://127.0.0.1:11434/api/chat", posted(expected), expected)]
    assert result["state"] == "complete" and result["request_matches_recorded"] is True
    assert result["reply"]["content"] == "The answer [1]."


def test_a_replay_to_the_recorded_model_sends_the_recorded_bytes_exactly(tmp_path, local):
    saved = compact("grounded_request")
    wire = daemon()
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    replay(tmp_path, wire)._one({"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert wire.sent == [("POST", "http://127.0.0.1:11434/api/chat", posted(saved), saved)]


def test_a_replay_of_a_lone_surrogate_escape_sends_the_escape_as_recorded(tmp_path, local):
    # lab-5rj.7: half of a UTF-16 pair, as JavaScript's JSON.stringify writes it.
    saved = b'{"model":"qwen3:0.6b","messages":[{"role":"user","content":"a\\ud800b"}],"stream":true}'
    wire = daemon()
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = replay(tmp_path, wire)._one({"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert wire.sent == [("POST", "http://127.0.0.1:11434/api/chat", posted(saved), saved)]
    assert result["state"] == "complete" and result["request_matches_recorded"] is True


def test_a_warm_up_keeps_a_lone_surrogate_escape_in_the_fields_it_sends(tmp_path, local):
    # lab-5rj.7, on the loading request: its fields other than messages and tools are sent.
    saved = b'{"model":"qwen3:0.6b","messages":[],"options":{"stop":["\\ud800"]},"stream":true}'
    wire = daemon()
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii")}
    warmed = replay(tmp_path, wire)._warm_up({"id": uuid4().hex}, case, 1, "qwen3:0.6b")
    loading = b'{"model":"qwen3:0.6b","options":{"stop":["\\ud800"]},"stream":false,"messages":[]}'
    assert warmed["error"] is None and wire.sent[0][3] == loading


def test_replay_discovery_memory_and_warm_up_requests(tmp_path, local, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:18611")
    host = "127.0.0.1:18611"
    wire = daemon()
    service = replay(tmp_path, wire)
    listed = service.installed()
    assert listed["address"] == "http://127.0.0.1:18611" and [m["name"] for m in listed["models"]] == ["qwen3:0.6b"]
    assert service._memory("qwen3:0.6b") is None
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii")}
    warmed = service._warm_up({"id": uuid4().hex}, case, 1, "qwen3:1.7b")
    assert warmed["error"] is None and warmed["load_duration_ms"] == 0.0
    loading = {k: v for k, v in json.loads(saved).items() if k not in ("messages", "tools", "format")}
    loading.update(model="qwen3:1.7b", messages=[], stream=False)
    loading = json.dumps(loading, ensure_ascii=False, separators=(",", ":")).encode()
    assert [(method, url) for method, url, _, _ in wire.sent] == [
        ("GET", f"http://{host}/api/tags"), ("GET", f"http://{host}/api/version"),
        ("GET", f"http://{host}/api/ps"), ("POST", f"http://{host}/api/chat")]
    assert [headers for _, _, headers, _ in wire.sent[:3]] == [common(host)] * 3
    assert wire.sent[3][2:] == (posted(loading, host), loading)


def test_the_agents_client_sends_its_json_once_and_lists_models(local):
    wire = daemon()
    client = AgentOllama(transport=httpx.MockTransport(wire))
    listed = client.models()
    assert [m["name"] for m in listed["models"]] == ["qwen3:0.6b"] and listed["models"][0]["tools"] is True
    body = {"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "é 😀"}], "stream": False,
            "tools": [], "options": {"num_ctx": 1024}}
    called = client.chat(body)
    sent = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert called["request"] == sent and called["status"] == 200 and called["error"] is None
    show = b'{"model":"qwen3:0.6b"}'
    assert wire.sent == [
        ("GET", "http://127.0.0.1:11434/api/version", common(), b""),
        ("GET", "http://127.0.0.1:11434/api/tags", common(), b""),
        ("POST", "http://127.0.0.1:11434/api/show",
         common() + [(b"Content-Length", b"22"), (b"Content-Type", b"application/json")], show),
        ("POST", "http://127.0.0.1:11434/api/chat", posted(sent), sent),
    ]


class Chunks(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


MIB = 1024 * 1024
LINE = b'{"message":{"role":"assistant","content":"' + b"x" * (MIB - 64) + b'"},"done":false}\n'


def refuse(req):
    raise httpx.ConnectError("refused", request=req)


def test_a_replay_reply_over_its_budget_keeps_every_byte_read_and_fails_the_case(tmp_path, local):
    saved = compact("grounded_request")
    chunks = [LINE.ljust(MIB, b" ")] * 9  # 9 MiB, one MiB at a time: the budget is 8 MiB
    service = OutpostChat(tmp_path, recorder=None, transport=httpx.MockTransport(
        lambda req: httpx.Response(200, stream=Chunks(chunks), headers={"Content-Type": "application/x-ndjson"})))
    run = uuid4().hex
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = service._one({"id": run, "results": []}, case, "qwen3:0.6b")
    assert result["state"] == "failed" and result["http_status"] == 200 and result["reply"] is None
    assert result["error"] == {"code": "outpost_chat_large", "message": "Ollama's reply is larger than the lab keeps.",
                               "hint": None}
    assert result["response_bytes"] == 9 * MIB and result["first_byte_ms"] is not None
    assert (tmp_path / "outpost_chat" / "runs" / run / "1.response").read_bytes() == b"".join(chunks)


def test_a_replay_to_an_ollama_that_is_not_running_fails_the_case(tmp_path, local):
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = OutpostChat(tmp_path, recorder=None, transport=httpx.MockTransport(refuse))._one(
        {"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert result["state"] == "failed" and result["error"]["code"] == "ollama_connection"
    assert result["error"]["message"] == "Ollama is not answering at http://127.0.0.1:11434."
    assert result["response_bytes"] == 0 and result["http_status"] is None


def test_an_agents_reply_over_its_budget_is_refused(local):
    chunks = [LINE.ljust(MIB, b" ")] * 3  # the budget is 2 MiB
    client = AgentOllama(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, stream=Chunks(chunks), headers={"Content-Type": "application/json"})))
    with pytest.raises(LabError) as refused:
        client.chat({"model": "qwen3:0.6b", "messages": []})
    assert refused.value.code == "ollama_reply_large" and refused.value.status == 502


def test_an_agents_refusal_from_ollama_is_kept_as_a_reply(local):
    error = b'{"error":"request (1788 tokens) exceeds the available context size (1024 tokens), try increasing it"}'
    client = AgentOllama(transport=httpx.MockTransport(
        lambda req: httpx.Response(400, content=error, headers={"Content-Type": "application/json"})))
    called = client.chat({"model": "qwen3:0.6b", "messages": []})
    assert called["status"] == 400 and called["response"] == error and called["reply"] is None
    assert called["error"].startswith("request (1788 tokens)")


LOCAL_ONLY = ("ollama_local_only", "Ollama generation requires local-only configuration.",
              "Disable cloud features in your Ollama and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab.", 403)
NOT_RUNNING_HINT = "Start Ollama on this computer (for example, open the Ollama app), then try again."


def test_every_screen_refuses_generation_without_the_local_only_statement_in_the_same_words(tmp_path, monkeypatch):
    from modellab.knowledge.ollama import OllamaProvider
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    wire = daemon()
    attempts = [
        lambda: OllamaProvider(transport=httpx.MockTransport(wire)).generate("qwen3:0.6b", "d" * 64, [], {}),
        lambda: replay(tmp_path, wire).start("anything", ["qwen3:0.6b"]),
        lambda: AgentOllama(transport=httpx.MockTransport(wire)).chat({"model": "qwen3:0.6b"}),
    ]
    for attempt in attempts:
        with pytest.raises(LabError) as refused:
            attempt()
        error = refused.value
        assert (error.code, error.message, error.hint, error.status) == LOCAL_ONLY
    assert wire.sent == []


def test_outpost_chat_and_the_agents_lab_say_ollama_is_not_running_in_the_same_words(tmp_path, local):
    for call in (replay(tmp_path, refuse).installed,
                 AgentOllama(transport=httpx.MockTransport(refuse)).models):
        with pytest.raises(LabError) as refused:
            call()
        assert refused.value.hint == NOT_RUNNING_HINT


def test_an_agents_call_to_an_ollama_that_is_not_running_is_refused(local):
    client = AgentOllama(transport=httpx.MockTransport(refuse))
    for call in (client.models, lambda: client.chat({"model": "qwen3:0.6b"})):
        with pytest.raises(LabError) as refused:
            call()
        assert refused.value.code == "ollama_connection" and refused.value.status == 502
        assert refused.value.message == "Ollama is not answering at http://127.0.0.1:11434."


# ---- the guards each synchronous client is built with (a reviewer's additions) ----

def test_each_synchronous_client_waits_as_before_never_follows_a_redirect_and_ignores_proxy_settings(tmp_path, local):
    for made, read in ((replay(tmp_path, daemon())._client(), 120), (AgentOllama()._client(), 180)):
        timeout = made.timeout
        assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (5, read, read, read)
        assert made.follow_redirects is False and made._trust_env is False
        assert made.headers["Accept-Encoding"] == "identity"


def test_a_redirect_from_ollama_is_kept_as_a_reply_and_not_followed(tmp_path, local):
    seen = []

    def moved(req):
        seen.append(str(req.url))
        return httpx.Response(307, headers={"Location": "http://203.0.113.9/api/chat"}, content=b"moved")
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    run = uuid4().hex
    result = replay(tmp_path, moved)._one({"id": run, "results": []}, case, "qwen3:0.6b")
    assert result["http_status"] == 307
    assert (tmp_path / "outpost_chat" / "runs" / run / "1.response").read_bytes() == b"moved"
    called = AgentOllama(transport=httpx.MockTransport(moved)).chat({"model": "qwen3:0.6b"})
    assert called["status"] == 307 and called["error"] == "Ollama answered with HTTP status 307."
    assert seen == ["http://127.0.0.1:11434/api/chat"] * 2


@pytest.mark.parametrize("extra", [0, 1])
def test_each_reply_budget_holds_its_last_byte_and_refuses_one_more(tmp_path, local, extra):
    def answer(total):
        chunks = [b" " * (total // 2), b" " * (total - total // 2)]
        return lambda req: httpx.Response(200, stream=Chunks(chunks))
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = OutpostChat(tmp_path, recorder=None, transport=httpx.MockTransport(answer(8 * MIB + extra)))._one(
        {"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert result["response_bytes"] == 8 * MIB + extra
    assert ((result["error"] or {}).get("code") == "outpost_chat_large") is bool(extra)
    client = AgentOllama(transport=httpx.MockTransport(answer(2 * MIB + extra)))
    if extra:
        with pytest.raises(LabError) as refused:
            client.chat({"model": "qwen3:0.6b", "messages": []})
        assert refused.value.code == "ollama_reply_large"
    else:
        assert len(client.chat({"model": "qwen3:0.6b", "messages": []})["response"]) == 2 * MIB


def test_a_cloud_alias_with_a_local_looking_tag_is_left_out_of_both_lists(tmp_path, local):
    from fakes.ollama import cloud
    wire = FakeOllama(["qwen3:0.6b", cloud("gpt-oss:120b")], entry=lambda name: tag(name, size=1),
                      show={"capabilities": ["completion", "tools"]})
    assert [m["name"] for m in replay(tmp_path, wire).installed()["models"]] == ["qwen3:0.6b"]
    assert [m["name"] for m in AgentOllama(transport=httpx.MockTransport(wire)).models()["models"]] == ["qwen3:0.6b"]


# ---- the overall limit on one request (lab-zsv) ----

class Clock:
    """The transport's monotonic clock, moved on only by the fake daemon."""
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Drip(httpx.SyncByteStream):
    """A daemon that sends one byte at a time, each just inside the read wait."""
    def __init__(self, clock, gap, data):
        self.clock, self.gap, self.data, self.sent = clock, gap, data, 0

    def __iter__(self):
        for byte in self.data:
            self.clock.now += self.gap
            self.sent += 1
            yield bytes([byte])


@pytest.fixture
def clock(monkeypatch):
    from modellab.knowledge import ollama_transport
    made = Clock()
    monkeypatch.setattr(ollama_transport, "monotonic", made)
    return made


def drip(clock, gap, data=b"x" * 100_000, content_type="application/x-ndjson"):
    stream = Drip(clock, gap, data)
    return stream, httpx.MockTransport(lambda req: httpx.Response(200, stream=stream, headers={"Content-Type": content_type}))


def test_a_replay_from_a_daemon_that_drips_bytes_is_ended_at_its_overall_limit_with_the_bytes_kept(tmp_path, local, clock):
    from modellab.knowledge.ollama_transport import REPLAY
    stream, wire = drip(clock, REPLAY.read_seconds - 1)
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    run = uuid4().hex
    result = OutpostChat(tmp_path, recorder=None, transport=wire)._one({"id": run, "results": []}, case, "qwen3:0.6b")
    # 15 minutes at one byte every 119 s: the eighth byte arrives after the limit and ends it.
    assert REPLAY.overall_seconds == 15 * 60 and stream.sent == 8
    assert result["state"] == "failed" and result["http_status"] == 200
    assert result["error"] == {"code": "ollama_timeout",
                               "message": "Ollama did not finish this reply within 15 minutes, the lab's limit.",
                               "hint": "Check that Ollama is still answering, or compare a smaller model. "
                                       "The bytes that arrived are saved with this comparison."}
    assert (tmp_path / "outpost_chat" / "runs" / run / "1.response").read_bytes() == b"x" * 8
    assert result["response_bytes"] == 8


def test_a_replay_that_finishes_just_inside_its_overall_limit_is_kept_whole(tmp_path, local, clock):
    from modellab.knowledge.ollama_transport import REPLAY
    lines = REPLY.splitlines(keepends=True)
    gap = REPLAY.overall_seconds / len(lines)

    class Paced(httpx.SyncByteStream):
        def __iter__(self):
            for line in lines:
                clock.now += gap - 0.001
                yield line
    wire = httpx.MockTransport(lambda req: httpx.Response(200, stream=Paced(), headers={"Content-Type": "application/x-ndjson"}))
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = OutpostChat(tmp_path, recorder=None, transport=wire)._one({"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert result["state"] == "complete" and result["reply"]["content"] == "The answer [1]."


def test_a_reply_whose_headers_come_after_the_limit_is_ended_before_any_byte_is_read(local, clock):
    from modellab.knowledge.ollama_transport import AGENTS

    def late(req):
        clock.now += AGENTS.overall_seconds + 1
        return httpx.Response(200, content=b'{"done":true}', headers={"Content-Type": "application/json"})
    with pytest.raises(LabError) as ended:
        AgentOllama(transport=httpx.MockTransport(late)).chat({"model": "qwen3:0.6b", "messages": []})
    assert ended.value.code == "ollama_timeout" and ended.value.status == 504


def test_an_agents_call_from_a_daemon_that_drips_bytes_is_ended_at_its_overall_limit(local, clock):
    from modellab.knowledge.ollama_transport import AGENTS
    stream, wire = drip(clock, AGENTS.read_seconds - 1, content_type="application/json")
    with pytest.raises(LabError) as ended:
        AgentOllama(transport=wire).chat({"model": "qwen3:0.6b", "messages": []})
    error = ended.value
    assert AGENTS.overall_seconds == 4 * 60 and stream.sent == 2
    assert (error.code, error.message, error.hint, error.status) == (
        "ollama_timeout", "Ollama did not finish this model call within 4 minutes, the lab's limit.",
        "Check that Ollama is still answering, or try a smaller model or context size.", 504)


def test_model_lists_from_a_daemon_that_drips_bytes_are_ended_too(tmp_path, local, clock):
    from modellab.knowledge.ollama_transport import AGENTS, REPLAY
    for call, limits in ((lambda wire: OutpostChat(tmp_path, recorder=None, transport=wire).installed(), REPLAY),
                         (lambda wire: AgentOllama(transport=wire).models(), AGENTS)):
        _, wire = drip(clock, limits.read_seconds - 1, content_type="application/json")
        with pytest.raises(LabError) as ended:
            call(wire)
        assert ended.value.code == "ollama_timeout"


def test_a_warm_up_from_a_daemon_that_drips_bytes_is_ended_at_its_own_limit(tmp_path, local, clock):
    from modellab.knowledge.ollama_transport import WARM_UP
    stream, wire = drip(clock, WARM_UP.read_seconds - 1, content_type="application/json")
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii")}
    run = uuid4().hex
    warmed = OutpostChat(tmp_path, recorder=None, transport=wire)._warm_up({"id": run}, case, 1, "qwen3:0.6b")
    assert WARM_UP.overall_seconds == 3 * 60 and stream.sent == 2
    assert warmed["error"] == {"code": "ollama_timeout",
                               "message": "Ollama did not finish loading the model within 3 minutes, the lab's limit.",
                               "hint": "Check that Ollama is still answering; the cases were sent without waiting longer."}
    assert warmed["http_status"] == 200
    assert (tmp_path / "outpost_chat" / "runs" / run / "warmup-1.response").read_bytes() == b"xx"


def test_a_warm_up_reads_no_more_than_its_budget(tmp_path, local):
    from modellab.knowledge.ollama_transport import WARM_UP
    read = []

    class Counted(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(1000):  # 4 MB offered; the budget is 64 KiB
                read.append(4096)
                yield b" " * 4096
    wire = httpx.MockTransport(lambda req: httpx.Response(200, stream=Counted(), headers={"Content-Type": "application/json"}))
    saved = compact("grounded_request")
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii")}
    run = uuid4().hex
    warmed = OutpostChat(tmp_path, recorder=None, transport=wire)._warm_up({"id": run}, case, 1, "qwen3:0.6b")
    assert WARM_UP.max_reply_bytes == 64 * 1024 and sum(read) == 64 * 1024 + 4096
    assert warmed["error"] == {"code": "outpost_chat_large",
                               "message": "Ollama's reply to the warm-up is larger than the lab keeps.", "hint": None}
    assert len((tmp_path / "outpost_chat" / "runs" / run / "warmup-1.response").read_bytes()) == 64 * 1024 + 4096
