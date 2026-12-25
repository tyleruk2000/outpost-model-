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
from outpost_chat_fakes import reply_bytes, request

AGENT = f"python-httpx/{httpx.__version__}"


def common(host="127.0.0.1:11434"):
    return [(b"Host", host.encode()), (b"Accept", b"*/*"), (b"Connection", b"keep-alive"),
            (b"User-Agent", AGENT.encode()), (b"Accept-Encoding", b"identity")]


def posted(body: bytes, host="127.0.0.1:11434"):
    return common(host) + [(b"Content-Type", b"application/json"), (b"Content-Length", str(len(body)).encode())]


class Wire:
    """Keeps every request as sent and answers with the authored replies."""

    def __init__(self, chat=None):
        self.sent = []
        self.chat = chat or reply_bytes("The answer [1].", {"prompt_eval_count": 5, "eval_count": 3})

    def __call__(self, req: httpx.Request):
        self.sent.append((req.method, str(req.url), list(req.headers.raw), req.read()))
        path = req.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:0.6b", "model": "qwen3:0.6b", "digest": "d" * 64,
                                                         "size": 1, "details": {}}]})
        if path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/api/chat":
            if json.loads(req.content).get("stream") is False:
                return httpx.Response(200, json={"load_duration": 1000})
            return httpx.Response(200, content=self.chat, headers={"Content-Type": "application/x-ndjson"})
        return httpx.Response(404)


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
    wire = Wire()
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
    wire = Wire()
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    replay(tmp_path, wire)._one({"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert wire.sent == [("POST", "http://127.0.0.1:11434/api/chat", posted(saved), saved)]


def test_a_replay_of_a_lone_surrogate_escape_sends_the_escape_as_recorded(tmp_path, local):
    # lab-5rj.7: half of a UTF-16 pair, as JavaScript's JSON.stringify writes it.
    saved = b'{"model":"qwen3:0.6b","messages":[{"role":"user","content":"a\\ud800b"}],"stream":true}'
    wire = Wire()
    case = {"id": "c1", "request_base64": base64.b64encode(saved).decode("ascii"), "outpost_rule": None}
    result = replay(tmp_path, wire)._one({"id": uuid4().hex, "results": []}, case, "qwen3:0.6b")
    assert wire.sent == [("POST", "http://127.0.0.1:11434/api/chat", posted(saved), saved)]
    assert result["state"] == "complete" and result["request_matches_recorded"] is True


def test_replay_discovery_memory_and_warm_up_requests(tmp_path, local, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:18611")
    host = "127.0.0.1:18611"
    wire = Wire()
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
    wire = Wire(chat=None)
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
    wire = Wire()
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
