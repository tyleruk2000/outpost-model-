import asyncio
import json
import threading
import time

import httpx
import pytest

from modellab.errors import LabError


MODEL = "qwen3:0.6b"
DIGEST = "a" * 64
OTHER_DIGEST = "b" * 64
CHECKED_QWEN_DIGEST = "6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f"
MESSAGES = [{"role": "system", "content": "Use the supplied passages."},
            {"role": "user", "content": "Private question with é."}]
DETAILS = {"family": "qwen3", "parameter_size": "0.6B", "quantization_level": "Q4_K_M"}
TAG = {"name": MODEL, "model": MODEL, "digest": DIGEST, "details": DETAILS}
SHOW = {"capabilities": ["completion", "thinking"], "details": DETAILS,
        "template": "{{ .Messages }}", "model_info": {"general.architecture": "qwen3", "qwen3.context_length": 40960}}


def make_provider(monkeypatch, handler, *, attested=True, address=None):
    from modellab.knowledge.ollama import OllamaProvider

    if attested:
        monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    else:
        monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    if address is None:
        monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    else:
        monkeypatch.setenv("MODELLAB_OLLAMA_URL", address)
    return OllamaProvider(transport=httpx.MockTransport(handler))


class OllamaReply:
    def __init__(self, *, tags=None, show=None, chat=None, version="0.40.16"):
        self.tags = [dict(TAG)] if tags is None else tags
        self.show = dict(SHOW) if show is None else show
        self.chat = chat if chat is not None else frame(done=True, content="The answer.")
        self.calls = []
        self.payload = None
        self.version = version

    def __call__(self, request):
        path = request.url.path
        self.calls.append((request.method, path))
        if path == "/api/version":
            return httpx.Response(200, json={"version": self.version, "secret": "ignored"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.tags})
        if path == "/api/show":
            assert json.loads(request.content) == {"model": MODEL}
            return httpx.Response(200, json=self.show)
        if path == "/api/chat":
            self.payload = json.loads(request.content)
            return httpx.Response(200, stream=Chunks(self.chat), headers={"content-type": "application/x-ndjson"})
        pytest.fail(f"Unexpected API path {path}")


class Chunks(httpx.AsyncByteStream):
    def __init__(self, body):
        chunks = [body] if isinstance(body, bytes) else body
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def frame(*, done=False, content="", thinking=None, **fields):
    message = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return json.dumps({"model": MODEL, "message": message, "done": done, **fields}).encode() + b"\n"


def test_construction_is_offline_and_discovery_has_bounded_observed_identity(monkeypatch):
    daemon = OllamaReply(show={**SHOW, "template": "x" * 65000, "parameters": "ignore me"})
    provider = make_provider(monkeypatch, daemon, attested=False, address="http://[::1]:11435/")
    assert daemon.calls == []
    # Configuration is fixed when the provider is constructed.
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://192.0.2.1:11434")
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    found = provider.discover()
    assert found["endpoint"] == "http://[::1]:11435"
    assert found["version"] == "0.40.16"
    assert found["local_only_attested"] is False
    assert len(found["models"]) == 1
    model = found["models"][0]
    assert (model["model"], model["digest"], model["context_length"]) == (MODEL, DIGEST, 40960)
    assert model["template"] is None
    assert "parameters" not in model
    assert daemon.calls == [("GET", "/api/version"), ("GET", "/api/tags"), ("POST", "/api/show")]


@pytest.mark.parametrize("address", [
    "http://localhost:11434", "http://2130706433:11434", "http://127.000.0.1:11434",
    "http://[::ffff:7f00:1]:11434", "http://192.168.1.2:11434", "http://0.0.0.0:11434",
    "http://user:secret@127.0.0.1:11434", "http://127.0.0.1:11434/api/chat",
    "http://127.0.0.1:11434?", "http://127.0.0.1:11434/#", "http://127.0.0.1:65536",
    "http://127.0.0.1:0", "http://127.0.0.1:11434\\evil", "http://127.0.0.1:11434\n",
])
def test_destination_must_be_a_numeric_loopback_root_url(monkeypatch, address):
    daemon = OllamaReply()
    with pytest.raises(LabError, match="loopback"):
        make_provider(monkeypatch, daemon, address=address).discover()
    assert daemon.calls == []


def test_http_client_disables_proxies_and_never_follows_redirects(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:8080")
    monkeypatch.setenv("NO_PROXY", "")
    client_options = []
    original_client = httpx.AsyncClient

    def client(**options):
        client_options.append(options)
        return original_client(**options)

    def redirect(request):
        seen.append(str(request.url))
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(302, headers={"location": "http://192.0.2.1/secret"})

    seen = []
    monkeypatch.setattr(httpx, "AsyncClient", client)
    provider = make_provider(monkeypatch, redirect)
    with pytest.raises(LabError):
        provider.discover()
    assert seen == ["http://127.0.0.1:11434/api/version"]
    assert client_options[0]["trust_env"] is False
    assert client_options[0]["timeout"].connect == 5
    assert client_options[0]["timeout"].read == 60


def test_generation_without_operator_attestation_sends_nothing(monkeypatch):
    daemon = OllamaReply()
    provider = make_provider(monkeypatch, daemon, attested=False)
    with pytest.raises(LabError, match="local-only"):
        provider.generate(MODEL, DIGEST, MESSAGES, {})
    assert daemon.calls == []


@pytest.mark.parametrize("tags,show", [
    ([{**TAG, "remote_model": "qwen3:cloud"}], SHOW),
    ([TAG], {**SHOW, "remote_host": "https://ollama.com"}),
    ([TAG], {**SHOW, "details": {**DETAILS, "remote_host": "http://127.0.0.1"}}),
    ([TAG], {**SHOW, "capabilities": ["embedding"]}),
    ([TAG], {**SHOW, "capabilities": ["completion", "cloud"]}),
    ([TAG], {**SHOW, "model": "qwen3:cloud"}),
    ([{**TAG, "model": "qwen3:cloud"}], SHOW),
    ([TAG, TAG], SHOW),
])
def test_discovery_omits_ineligible_tags_and_generation_sends_no_private_text(monkeypatch, tags, show):
    daemon = OllamaReply(tags=tags, show=show)
    provider = make_provider(monkeypatch, daemon)
    assert provider.discover()["models"] == []
    with pytest.raises(LabError):
        provider.generate(MODEL, DIGEST, MESSAGES, {})
    assert ("POST", "/api/chat") not in daemon.calls


@pytest.mark.parametrize("remote_name", ["qwen3:cloud", "qwen3:6b-cloud", "https://ollama.com/qwen3:0.6b",
                                         "ollama.com/qwen3:0.6b"])
def test_remote_shorthand_and_urls_cannot_enter_chat(monkeypatch, remote_name):
    daemon = OllamaReply(tags=[{"name": remote_name, "model": remote_name, "digest": DIGEST}])
    provider = make_provider(monkeypatch, daemon)
    assert provider.discover()["models"] == []
    with pytest.raises(LabError):
        provider.generate(remote_name, DIGEST, MESSAGES, {})
    assert ("POST", "/api/chat") not in daemon.calls


def test_an_exact_tag_digest_must_match_before_private_submission(monkeypatch):
    daemon = OllamaReply(tags=[{**TAG, "digest": OTHER_DIGEST}])
    provider = make_provider(monkeypatch, daemon)
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {})
    assert problem.value.code == "ollama_model_changed"
    assert ("POST", "/api/chat") not in daemon.calls


def test_describe_returns_local_metadata_without_chat_or_permission_to_send_text(monkeypatch):
    daemon = OllamaReply()
    provider = make_provider(monkeypatch, daemon, attested=False)
    result = provider.describe(MODEL, DIGEST)
    assert (result["kind"], result["model"], result["digest"], result["template"]) == (
        "ollama", MODEL, DIGEST, "{{ .Messages }}")
    assert daemon.calls == [("GET", "/api/version"), ("GET", "/api/tags"), ("POST", "/api/show"),
                            ("GET", "/api/tags")]


def test_replacement_after_stream_invalidates_completed_generation(monkeypatch):
    daemon = OllamaReply()

    def replace_after_piece(piece):
        assert piece == {"content": "The answer.", "thinking": ""}
        daemon.tags = [{**TAG, "digest": OTHER_DIGEST}]

    provider = make_provider(monkeypatch, daemon)
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {}, on_piece=replace_after_piece)
    assert problem.value.code == "ollama_model_changed"
    assert daemon.calls[-2:] == [("POST", "/api/chat"), ("GET", "/api/tags")]


def test_replacement_during_show_is_caught_before_private_submission(monkeypatch):
    daemon = OllamaReply()

    def replace_during_show(request):
        response = daemon(request)
        if request.url.path == "/api/show":
            daemon.tags = [{**TAG, "digest": OTHER_DIGEST}]
        return response

    provider = make_provider(monkeypatch, replace_during_show)
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {})
    assert problem.value.code == "ollama_model_changed"
    assert ("POST", "/api/chat") not in daemon.calls


def test_native_chat_payload_output_and_metrics_preserve_distinct_evidence(monkeypatch):
    stream = frame(thinking="Review this.") + frame(content="hé") + frame(done=True, content="llo", done_reason="length",
              prompt_eval_count=0, eval_count=2, total_duration=49200, eval_duration=10900)
    split = stream.index(b"llo") + 1
    daemon = OllamaReply(chat=[stream[:split], stream[split:]])
    provider = make_provider(monkeypatch, daemon)
    pieces = []
    result = provider.generate(MODEL, DIGEST, MESSAGES, {"max_new_tokens": 8, "top_k": 11, "temperature": 0,
                               "seed": 0, "num_ctx": 1024}, on_piece=pieces.append)
    expected = {"model": MODEL, "messages": MESSAGES, "stream": True, "think": False,
                "options": {"num_predict": 8, "top_k": 11, "temperature": 0, "seed": 0, "num_ctx": 1024}}
    assert daemon.payload == result["payload"] == expected
    assert [piece["thinking"] for piece in pieces] == ["Review this.", "", ""]
    assert [piece["content"] for piece in pieces] == ["", "hé", "llo"]
    assert (result["thinking"], result["output"], result["done_reason"]) == ("Review this.", "héllo", "length")
    assert result["metrics"] == {"prompt_eval_count": 0, "eval_count": 2, "total_duration": 49200,
                                 "eval_duration": 10900, "load_duration": None, "prompt_eval_duration": None}
    assert result["identity"]["digest"] == DIGEST
    assert result["identity"]["version"] == "0.40.16"
    assert result["context"] == {"fit": "unverified", "configured_num_ctx": 1024, "reported_truncation": None,
                                 "truncate_disabled": False, "shift_disabled": False}


@pytest.mark.parametrize("version,digest,guarded", [
    ("0.40.16", CHECKED_QWEN_DIGEST, True), ("0.40.17", CHECKED_QWEN_DIGEST, False), ("0.40.16", DIGEST, False),
])
def test_context_guards_are_used_only_for_the_checked_runtime_and_weights(monkeypatch, version, digest, guarded):
    daemon = OllamaReply(tags=[{**TAG, "digest": digest}], version=version,
                         chat=frame(done=True, truncated=False, prompt_eval_count=9))
    provider = make_provider(monkeypatch, daemon)
    result = provider.generate(MODEL, digest, MESSAGES, {})
    assert result["context"]["fit"] == "unverified"
    assert result["context"]["reported_truncation"] is False
    assert result["context"]["truncate_disabled"] is guarded
    assert result["context"]["shift_disabled"] is guarded
    if guarded:
        assert daemon.payload["truncate"] is False
        assert daemon.payload["shift"] is False
    else:
        assert "truncate" not in daemon.payload
        assert "shift" not in daemon.payload


def test_offline_chat_preview_matches_the_request_sent_to_the_described_model(monkeypatch):
    from modellab.knowledge.ollama import chat_payload

    daemon = OllamaReply(tags=[{**TAG, "digest": CHECKED_QWEN_DIGEST}])
    provider = make_provider(monkeypatch, daemon)
    identity = provider.describe(MODEL, CHECKED_QWEN_DIGEST)
    metadata_calls = daemon.calls.copy()
    preview = chat_payload(MODEL, MESSAGES, {"seed": 42}, identity)
    assert daemon.calls == metadata_calls
    assert preview == {"model": MODEL, "messages": MESSAGES, "stream": True, "think": False,
                       "truncate": False, "shift": False, "options": {"num_predict": 256, "seed": 42}}
    result = provider.generate(MODEL, CHECKED_QWEN_DIGEST, MESSAGES, {"seed": 42})
    assert preview == daemon.payload == result["payload"]


@pytest.mark.parametrize("changed", ["template", "large_template", "runtime", "payload"])
def test_new_identity_or_payload_requires_a_new_preview_before_chat(monkeypatch, changed):
    from modellab.knowledge.ollama import chat_payload

    daemon = OllamaReply(tags=[{**TAG, "digest": CHECKED_QWEN_DIGEST}])
    if changed == "large_template":
        daemon.show["template"] = "x" * 17000
    provider = make_provider(monkeypatch, daemon)
    identity = provider.describe(MODEL, CHECKED_QWEN_DIGEST)
    expected_payload = chat_payload(MODEL, MESSAGES, {}, identity)
    messages = MESSAGES
    if changed == "template":
        daemon.show["template"] = "New template"
    elif changed == "large_template":
        daemon.show["template"] += "Different unseen tail"
    elif changed == "runtime":
        daemon.version = "0.40.17"
    else:
        messages = [*MESSAGES, {"role": "user", "content": "Different private text"}]
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, CHECKED_QWEN_DIGEST, messages, {}, expected_payload=expected_payload,
                          expected_identity=identity)
    assert problem.value.code == "ollama_preview_changed"
    assert ("POST", "/api/chat") not in daemon.calls


@pytest.mark.parametrize("status", [400, 200])
def test_a_confirmed_context_overflow_has_a_specific_safe_error(monkeypatch, status):
    daemon = OllamaReply()

    def handler(request):
        if request.url.path == "/api/chat":
            error = {"error": "request (390 tokens) exceeds the available context size (256 tokens), try increasing it"}
            if status == 200:
                return httpx.Response(status, stream=Chunks(json.dumps(error).encode() + b"\n"),
                                      headers={"content-type": "application/x-ndjson"})
            return httpx.Response(status, json=error)
        return daemon(request)

    with pytest.raises(LabError) as problem:
        make_provider(monkeypatch, handler).generate(MODEL, DIGEST, MESSAGES, {})
    assert problem.value.code == "ollama_context_overflow"
    assert "390" not in str(problem.value)


@pytest.mark.parametrize("settings", [{"max_new_tokens": 0}, {"max_new_tokens": 2049}, {"seed": True},
                                      {"temperature": float("nan")}, {"top_k": -1}, {"num_ctx": 0},
                                      {"tools": []}, {"truncate": False}, {"shift": False}])
def test_only_bounded_sampling_settings_can_be_forwarded(monkeypatch, settings):
    daemon = OllamaReply()
    provider = make_provider(monkeypatch, daemon)
    with pytest.raises(LabError):
        provider.generate(MODEL, DIGEST, MESSAGES, settings)
    assert daemon.calls == []


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "💬" * 16400}],
    [{"role": "user", "content": "Hi", "images": ["secret"]}],
    [{"role": "tool", "content": "No external tools."}],
    [{"role": "user", "content": "\ud800"}],
])
def test_prompt_limit_and_role_content_schema_apply_before_network(monkeypatch, messages):
    daemon = OllamaReply()
    provider = make_provider(monkeypatch, daemon)
    with pytest.raises(LabError):
        provider.generate(MODEL, DIGEST, messages, {})
    assert daemon.calls == []


@pytest.mark.parametrize("tail", [b"", b"{bad secret line}\n", b"\xff\n", b" " * (256 * 1024 + 1),
                                 b'{"error":"private upstream text"}\n', frame(done=True, eval_count=float("nan")),
                                 frame(done=True) + frame(content="after terminal")])
def test_bad_streams_end_safely_after_delivering_real_partial_output(monkeypatch, tail):
    daemon = OllamaReply(chat=[frame(content="Partial α"), tail])
    provider = make_provider(monkeypatch, daemon)
    pieces = []
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {}, on_piece=pieces.append)
    assert "secret" not in str(problem.value)
    assert "private upstream" not in str(problem.value)
    assert pieces == [{"content": "Partial α", "thinking": ""}]


def test_a_lone_surrogate_escape_in_a_reply_is_read_as_a_replacement_character(monkeypatch):
    # lab-bl5: "\ud800" is valid JSON but no character UTF-8 can hold. The owner's decision
    # (26 December 2026): such a reply is kept and shown with U+FFFD, not refused.
    lone = frame(content="Opens at XX", thinking="XX").replace(b"XX", b"\\ud800")
    daemon = OllamaReply(chat=[lone, frame(done=True, eval_count=3)])
    provider = make_provider(monkeypatch, daemon)
    pieces = []
    result = provider.generate(MODEL, DIGEST, MESSAGES, {}, on_piece=pieces.append)
    assert result["output"] == "Opens at �" and result["thinking"] == "�"
    assert pieces == [{"content": "Opens at �", "thinking": "�"}]
    result["output"].encode("utf-8")


def test_decoded_output_and_thinking_share_the_output_bound(monkeypatch):
    pieces = []
    daemon = OllamaReply(chat=[frame(content="x" * 120000, thinking="y" * 120000)] * 5 + [frame(done=True)])
    provider = make_provider(monkeypatch, daemon)
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {}, on_piece=pieces.append)
    assert problem.value.code == "ollama_reply_large"
    assert len(pieces) == 4


def test_metadata_body_is_bounded_and_rejects_compressed_replies(monkeypatch):
    def response(request):
        return httpx.Response(200, stream=Chunks([b"a" * 1024 * 1024] * 3),
                              headers={"content-type": "application/json"})

    with pytest.raises(LabError) as problem:
        make_provider(monkeypatch, response).discover()
    assert problem.value.code == "ollama_reply_large"

    def compressed(request):
        return httpx.Response(200, stream=Chunks(b"ignored"),
                              headers={"content-encoding": "gzip", "content-type": "application/json"})

    with pytest.raises(LabError) as problem:
        make_provider(monkeypatch, compressed).discover()
    assert problem.value.code == "ollama_reply"


class Stall(httpx.AsyncByteStream):
    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()

    async def __aiter__(self):
        yield frame(content="Partial α")
        self.started.set()
        await asyncio.sleep(30)

    async def aclose(self):
        self.closed.set()


def stalled_provider(monkeypatch, stall):
    daemon = OllamaReply()

    def handler(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, stream=stall, headers={"content-type": "application/x-ndjson"})
        return daemon(request)

    return make_provider(monkeypatch, handler)


def test_stop_interrupts_a_stalled_response_and_closes_the_client(monkeypatch):
    class ComparisonStopped(Exception):
        pass

    stall = Stall()
    provider = stalled_provider(monkeypatch, stall)
    stop = threading.Event()

    def stop_once_stalled():
        if stall.started.wait(timeout=2):
            stop.set()

    def check_stop():
        if stop.is_set():
            raise ComparisonStopped

    pieces = []
    thread = threading.Thread(target=stop_once_stalled)
    thread.start()
    started = time.monotonic()
    try:
        with pytest.raises(ComparisonStopped):
            provider.generate(MODEL, DIGEST, MESSAGES, {}, check_stop=check_stop, on_piece=pieces.append,
                              deadline=time.monotonic() + 2)
    finally:
        thread.join()
    assert time.monotonic() - started < 1
    assert stall.closed.is_set()
    assert pieces == [{"content": "Partial α", "thinking": ""}]


def test_shared_overall_deadline_closes_a_stalled_connection(monkeypatch):
    stall = Stall()
    provider = stalled_provider(monkeypatch, stall)
    with pytest.raises(LabError) as problem:
        provider.generate(MODEL, DIGEST, MESSAGES, {}, deadline=time.monotonic() + 0.3)
    assert problem.value.code == "ollama_timeout"
    assert stall.closed.is_set()


@pytest.mark.parametrize("error,error_code", [(httpx.ReadTimeout("private"), "ollama_timeout"),
                                             (OSError("private"), "ollama_connection")])
def test_http_read_failures_do_not_echo_exception_text(monkeypatch, error, error_code):
    def handler(request):
        raise error

    with pytest.raises(LabError) as problem:
        make_provider(monkeypatch, handler).discover()
    assert problem.value.code == error_code
    assert "private" not in str(problem.value)
