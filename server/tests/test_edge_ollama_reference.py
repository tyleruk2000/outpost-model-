"""One reply timed in the local Ollama for reference, beside the person's GPT (lab-4gh.9, phase 3).

Against the scripted fake daemon (`fakes/ollama.py`), with one opt-in test against the
real local Ollama. What is checked: the calls made and only those, in order; the exact
body sent; whole replies; each refusal; the transport's overall limit; that opening the
screen's routes contacts nothing; and that a bench and a reference refuse each other.
"""

import json
import socket
import threading

import httpx
import pytest

from fakes.ollama import FakeOllama, ndjson
from modellab.edge import bench, ollama_reference
from modellab.hosts import PAGE_HEADER
from modellab.knowledge import ollama_transport
from prerequisites import needs_local_ollama_qwen3

MODEL = "qwen3:0.6b"
SHOW = {"capabilities": ["completion", "thinking"],
        "details": {"family": "qwen3", "format": "gguf", "parameter_size": "751.63M", "quantization_level": "Q4_K_M"},
        "modelfile": "FROM x", "template": "{{ .Prompt }}"}
DONE = {"model": MODEL, "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "length",
        "total_duration": 900_000_000, "load_duration": 600_000_000, "prompt_eval_count": 12,
        "prompt_eval_duration": 50_000_000, "eval_count": 64, "eval_duration": 200_000_000}
PS_ROW = {"name": MODEL, "model": MODEL, "size": 1_500_000_000, "size_vram": 1_400_000_000, "context_length": 4096,
          "expires_at": "2026-12-27T03:00:00Z"}


def streamed(*pieces, done=DONE):
    return ndjson(*({"model": MODEL, "message": {"role": "assistant", "content": piece}, "done": False}
                    for piece in pieces), done)


def reply_script(body):
    return streamed("The ", "rest")


@pytest.fixture
def reference(lab, monkeypatch):
    """The lab's reference with the fake daemon behind it, local-only attested."""
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)

    def use(fake):
        lab.app.state.edge_ollama.transport = httpx.MockTransport(fake)
        return fake
    return use


PAGE = {PAGE_HEADER: "1"}


def _post(lab, model=MODEL, prompt="Being ready means"):
    return lab.client.post("/api/edge/ollama-reference", json={"model": model, "prompt": prompt}, headers=PAGE)


def test_only_the_labs_own_page_may_ask_for_a_reference(lab, reference):
    fake = reference(FakeOllama(show=SHOW, script=reply_script))
    response = lab.client.post("/api/edge/ollama-reference", json={"model": MODEL, "prompt": "x"})
    assert response.status_code == 403 and response.json()["error"]["code"] == "page_request_required"
    assert fake.requests == []


def test_a_reference_reply_makes_four_calls_and_reports_what_ollama_reported(lab, reference):
    loaded = []
    fake = reference(FakeOllama(show=SHOW, ps=lambda names: list(loaded), script=lambda body: (
        loaded.append(PS_ROW), streamed("The ", "rest"))[1]))
    response = _post(lab)
    assert response.status_code == 200, response.text
    body = response.json()

    # The show, whether it was loaded, the reply, what it holds now: nothing else, nothing unloaded or pulled.
    assert fake.requests == ["/api/show", "/api/ps", "/api/chat", "/api/ps"]
    assert json.loads(fake.sent[0][3]) == {"model": MODEL}
    sent = {"model": MODEL, "messages": [{"role": "user", "content": "Being ready means"}], "stream": True,
            "think": False, "options": {"temperature": 0, "num_predict": bench.MAX_NEW_TOKENS}}
    assert fake.chats == [sent]
    assert all(url.startswith("http://127.0.0.1:11434/") for _, url, _, _ in fake.sent)

    lab_clock = body.pop("lab_clock")
    conditions = body.pop("conditions")
    made_at = body.pop("made_at")
    assert body == {
        "version": 1, "address": "http://127.0.0.1:11434", "model": MODEL, "request": sent,
        "capabilities": ["completion", "thinking"],
        "details": {"family": "qwen3", "format": "gguf", "parameter_size": "751.63M", "quantization_level": "Q4_K_M"},
        "loaded_before": False, "memory_before": None,
        "memory_after": {"size": 1_500_000_000, "size_vram": 1_400_000_000, "context_length": 4096},
        "metrics": {"prompt_eval_count": 12, "eval_count": 64, "total_duration": 900_000_000,
                    "load_duration": 600_000_000, "prompt_eval_duration": 50_000_000, "eval_duration": 200_000_000},
        "done_reason": "length", "reply": {"content": "The rest", "thinking": ""},
    }
    assert made_at.endswith("+00:00")
    # The lab's own clock over the loopback: measured, so only their order is checked, never their size.
    assert set(lab_clock) == {"first_byte_ms", "first_token_ms", "total_ms"}
    assert 0 <= lab_clock["first_byte_ms"] <= lab_clock["first_token_ms"] <= lab_clock["total_ms"]
    assert set(conditions) == {"load_before", "load_after", "platform", "machine", "cpu_count", "overlap"}
    assert len(conditions["load_before"]) == 3 and len(conditions["load_after"]) == 3
    assert conditions["overlap"] == {"before": {"training": False, "knowledge": False, "tree": False},
                                     "after": {"training": False, "knowledge": False, "tree": False}}


def test_a_model_already_in_memory_is_reported_as_loaded_and_a_model_without_thinking_gets_no_think_field(lab, reference):
    fake = reference(FakeOllama(show={"capabilities": ["completion"], "details": {}}, ps=[PS_ROW, {"name": "other:1b"}],
                                script=reply_script))
    body = _post(lab).json()
    assert body["loaded_before"] is True
    assert body["memory_before"] == {"size": 1_500_000_000, "size_vram": 1_400_000_000, "context_length": 4096}
    assert "think" not in fake.chats[0]
    assert body["details"] == {"family": None, "format": None, "parameter_size": None, "quantization_level": None}


@pytest.mark.parametrize("model", ["registry.ollama.ai/library/qwen3:0.6b", "library/qwen3:0.6b"])
def test_a_model_asked_for_by_its_full_name_is_found_in_what_ollama_lists_by_its_short_name(lab, reference, model):
    # Ollama's /api/ps lists a library model by its short name, whichever name the request used.
    reference(FakeOllama(show=SHOW, ps=[PS_ROW], script=reply_script))
    body = _post(lab, model=model).json()
    assert body["loaded_before"] is True and body["memory_after"]["size"] == 1_500_000_000


def test_a_model_in_another_namespace_is_not_taken_for_the_library_model(lab, reference):
    reference(FakeOllama(show=SHOW, ps=[PS_ROW], script=reply_script))
    assert _post(lab, model="someone/qwen3:0.6b").json()["loaded_before"] is False


def test_generation_needs_the_local_only_statement_and_contacts_nothing_without_it(lab, reference, monkeypatch):
    fake = reference(FakeOllama(show=SHOW, script=reply_script))
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    response = _post(lab)
    assert response.status_code == 403 and response.json()["error"]["code"] == "ollama_local_only"
    assert fake.requests == []


@pytest.mark.parametrize("model", ["qwen3", "qwen3:0.6b-cloud", "../x:1", "", "a" * 300 + ":1"])
def test_only_a_full_local_tag_is_asked_for(lab, reference, model):
    fake = reference(FakeOllama(show=SHOW, script=reply_script))
    response = _post(lab, model=model)
    assert response.status_code == 422
    assert fake.requests == []


@pytest.mark.parametrize("body", [{"model": MODEL}, {"model": MODEL, "prompt": ""}, {"model": MODEL, "prompt": 3},
                                  {"model": MODEL, "prompt": "x" * (bench.MAX_PROMPT_CHARACTERS + 1)},
                                  {"model": MODEL, "prompt": "x", "keep_alive": 0}])
def test_a_bad_request_is_refused_before_anything_is_sent(lab, reference, body):
    fake = reference(FakeOllama(show=SHOW, script=reply_script))
    assert lab.client.post("/api/edge/ollama-reference", json=body, headers=PAGE).status_code == 422
    assert fake.requests == []


def test_a_cloud_alias_is_refused_after_its_show_and_before_any_generation(lab, reference):
    fake = reference(FakeOllama(show={**SHOW, "remote_host": "https://ollama.com:443"}, script=reply_script))
    response = _post(lab)
    assert response.status_code == 422 and response.json()["error"]["code"] == "edge_ollama_remote"
    assert fake.requests == ["/api/show"]


def test_a_model_ollama_does_not_have_is_named_and_nothing_is_pulled(lab, reference):
    class Missing(FakeOllama):
        def __call__(self, request):
            if request.url.path == "/api/show":
                self.requests.append("/api/show")
                return httpx.Response(404, json={"error": f"model '{MODEL}' not found"})
            return super().__call__(request)
    fake = reference(Missing(script=reply_script))
    response = _post(lab)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "edge_ollama_missing" and MODEL in response.json()["error"]["message"]
    assert fake.requests == ["/api/show"]


def test_ollama_not_running_is_said_in_words(lab, reference):
    reference(FakeOllama(running=False))
    response = _post(lab)
    assert response.status_code == 502 and response.json()["error"]["code"] == "ollama_connection"
    assert "127.0.0.1:11434" in response.json()["error"]["message"]


def test_a_refused_chat_reports_ollamas_own_words(lab, reference):
    reference(FakeOllama(show=SHOW, script=lambda body: httpx.Response(400, json={"error": "model is too large"})))
    response = _post(lab)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "edge_ollama_refused" and "model is too large" in response.json()["error"]["message"]


@pytest.mark.parametrize("reply, code", [
    (b"not json\n", "ollama_reply"),
    (ndjson({"model": MODEL, "message": {"role": "assistant", "content": "x"}, "done": False}), "edge_ollama_unfinished"),
    (ndjson({"error": "something broke"}), "edge_ollama_refused"),
])
def test_a_broken_or_unfinished_reply_is_not_reported_as_a_measurement(lab, reference, reply, code):
    reference(FakeOllama(show=SHOW, script=lambda body: reply))
    response = _post(lab)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == code


def test_a_metric_that_is_not_a_whole_number_is_left_out_rather_than_trusted(lab, reference):
    reference(FakeOllama(show=SHOW, script=lambda body: streamed("x", done={**DONE, "eval_count": 6.5,
                                                                             "eval_duration": -1})))
    metrics = _post(lab).json()["metrics"]
    assert metrics["eval_count"] is None and metrics["eval_duration"] is None and metrics["load_duration"] == 600_000_000


def test_a_reply_over_its_byte_budget_is_refused(lab, reference, monkeypatch):
    monkeypatch.setattr(ollama_reference, "EDGE_REFERENCE", ollama_transport.Limits(
        read_seconds=5, max_reply_bytes=64, overall_seconds=60,
        too_large=ollama_transport.EDGE_REFERENCE.too_large, too_slow=ollama_transport.EDGE_REFERENCE.too_slow))
    reference(FakeOllama(show=SHOW, script=lambda body: streamed("x" * 200)))
    response = _post(lab)
    assert response.status_code == 502 and response.json()["error"]["code"] == "edge_ollama_large"


def test_a_large_metadata_reply_is_refused(lab, reference, monkeypatch):
    monkeypatch.setattr(ollama_reference, "MAX_METADATA_BYTES", 100)
    reference(FakeOllama(show={**SHOW, "license": "x" * 500}, script=reply_script))
    response = _post(lab)
    assert response.status_code == 502 and response.json()["error"]["code"] == "ollama_reply_large"


def test_the_transports_overall_limit_ends_a_reply_that_takes_too_long(lab, reference, monkeypatch):
    now = [0.0]

    def clock():
        return now[0]
    monkeypatch.setattr(ollama_transport, "monotonic", clock)

    def slow(body):
        # Ollama answers, then the reply's bytes arrive past the overall limit.
        now[0] += ollama_transport.EDGE_REFERENCE.overall_seconds + 1
        return streamed("x")
    reference(FakeOllama(show=SHOW, script=slow))
    response = _post(lab)
    assert response.status_code == 504 and response.json()["error"]["code"] == "ollama_timeout"
    assert "4 minutes" in response.json()["error"]["message"]


def test_the_reference_has_its_own_named_limits_in_the_transport():
    limits = ollama_transport.EDGE_REFERENCE
    assert ollama_reference.EDGE_REFERENCE is limits
    assert (limits.read_seconds, limits.overall_seconds, limits.max_reply_bytes) == (120, 4 * 60, 1024 * 1024)
    assert ollama_transport.EDGE_METADATA.overall_seconds == 60


def test_opening_the_lessons_routes_contacts_no_ollama(lab, reference, monkeypatch):
    fake = reference(FakeOllama(show=SHOW, script=reply_script))

    def refuse(*args, **kwargs):
        raise AssertionError("a route connected out")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    for path in ("/api/edge/overview", "/api/edge/benches"):
        assert lab.client.get(path).status_code == 200
    assert fake.requests == []


def test_a_bench_and_a_reference_refuse_each_other(lab, reference, monkeypatch):
    release, entered = threading.Event(), threading.Event()

    def held(body):
        entered.set()
        assert release.wait(30)
        return streamed("x")
    reference(FakeOllama(show=SHOW, script=held))
    results = {}
    worker = threading.Thread(target=lambda: results.setdefault("reply", _post(lab)))
    worker.start()
    try:
        assert entered.wait(30)
        assert lab.app.state.edge_ollama.busy()
        started = lab.client.post("/api/edge/benches", json={"run_ids": ["0123456789ab"]})
        assert started.status_code == 409 and started.json()["error"]["code"] == "edge_excluded"
        assert "Ollama" in started.json()["error"]["message"]
        second = _post(lab)
        assert second.status_code == 409 and second.json()["error"]["code"] == "edge_reference_busy"
    finally:
        release.set()
        worker.join(30)
    assert results["reply"].status_code == 200
    assert not lab.app.state.edge_ollama.busy()

    fake = reference(FakeOllama(show=SHOW, script=reply_script))
    monkeypatch.setattr(lab.app.state.edge, "busy", lambda: True)
    refused = _post(lab)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "edge_excluded"
    assert fake.requests == []


def test_what_else_was_working_is_recorded_not_refused(lab, reference, monkeypatch):
    reference(FakeOllama(show=SHOW, script=reply_script))
    monkeypatch.setattr(lab.app.state.model_tree, "busy", lambda: True)
    monkeypatch.setattr(lab.app.state.knowledge, "busy", lambda: True)
    overlap = _post(lab).json()["conditions"]["overlap"]
    assert overlap["before"] == {"training": False, "knowledge": True, "tree": True}
    assert overlap["after"] == overlap["before"]


@needs_local_ollama_qwen3
def test_the_real_local_ollama_times_one_reply(lab, monkeypatch):
    """Opt-in: one reply from the local qwen3:0.6b. Asserts the shape and the order of the lab's own times only."""
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    response = _post(lab, prompt="Say the rest of this sentence: being ready means")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["details"]["parameter_size"] and body["details"]["quantization_level"]
    assert 0 < body["metrics"]["eval_count"] <= bench.MAX_NEW_TOKENS
    assert body["metrics"]["eval_duration"] > 0 and body["memory_after"]["size"] > 0
    assert body["lab_clock"]["first_token_ms"] <= body["lab_clock"]["total_ms"]
