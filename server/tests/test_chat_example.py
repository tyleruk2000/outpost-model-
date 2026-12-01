"""Run the terminal Chat example through a real loopback practice lab."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_lifecycle_example import ROOT, practice, real_lab, request

EXAMPLE = "examples/lab_chat.py"
COMMAND = (
    'python3 examples/lab_chat.py --port "$port" --data-dir "$practice" '
    '--run "$run_id" --step "$step" --message "$message" --temperature "$temperature" --evidence "$evidence"'
)
RUN_ID = "abcdef123456"
STEP = 24


def invoke(port, folder, *, run_id=RUN_ID, step=STEP, message="Hello", temperature="1", evidence=None,
           stream_timeout=None):
    destination = folder / "learner's chat.json" if evidence is None else evidence
    values = {"port": str(port), "practice": str(folder), "run_id": run_id, "step": str(step),
              "message": message, "temperature": temperature, "evidence": str(destination)}
    env = {**os.environ, **values, "http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1",
           "all_proxy": "http://127.0.0.1:1", "ALL_PROXY": "http://127.0.0.1:1", "no_proxy": "", "NO_PROXY": ""}
    if stream_timeout is None:
        args = ["/bin/sh", "-c", COMMAND]
    else:
        args = [
            sys.executable, "-c",
            "import runpy, sys; sys.path.insert(0, 'examples'); "
            "main = runpy.run_path(sys.argv.pop(1))['main']; "
            "main.__globals__['STREAM_SECONDS'] = float(sys.argv.pop(1)); sys.exit(main())",
            EXAMPLE, str(stream_timeout), "--port", values["port"], "--data-dir", values["practice"],
            "--run", run_id, "--step", values["step"], "--message", message, "--temperature", temperature,
            "--evidence", values["evidence"],
        ]
    return subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=125)


def copy_run(trained_files, practice):
    source, run_id = trained_files
    for folder in ("datasets", "tokenisers", "runs"):
        shutil.copytree(source / folder, practice / folder, dirs_exist_ok=True)
    checkpoints = practice / "runs" / run_id / "checkpoints"
    step = max(int(path.stem.removeprefix("step_")) for path in checkpoints.glob("step_*.pt"))
    return run_id, step


def test_chat_example_same_input_two_temperatures(real_lab, practice, trained_files):
    run_id, step = copy_run(trained_files, practice)
    message = "Hello from the learner's practice lab. " * 4
    result = invoke(real_lab, practice, run_id=run_id, step=step, message=message, temperature="1.5")
    assert result.returncode == 0, (result.stdout, result.stderr)

    destination = practice / "learner's chat.json"
    evidence = json.loads(destination.read_text())
    assert str(destination) in result.stdout
    assert evidence["status"] == "complete" and evidence["comparison"] == "verified"
    assert evidence["schema_version"] == 1 and evidence["data_dir"] == str(practice)
    expected_request = {"run_id": run_id, "step": step, "seed": 0, "top_k": None, "max_new_tokens": 24,
                        "use_cache": True, "inspect_reply": True, "messages": [{"role": "you", "text": message}]}
    zero, positive = evidence["arms"]
    for arm, temperature in ((zero, 0), (positive, 1.5)):
        assert arm["status"] == "complete"
        assert arm["request"] == {**expected_request, "temperature": temperature}
        prompt, first, *_, final = arm["events"]
        assert prompt["prompt"] == f"You: {message}\nModel:"
        assert prompt["window"] > 0 and prompt["dropped"] > 0
        assert final["done"] is True
        assert arm["text"] == final["text"] and arm["reply_ids"] == final["ids"]
        assert arm["stop_reason"] == final["stop_reason"] in {"newline", "token_limit"}
        recorded = prompt["generation"]
        assert re.fullmatch("[a-f0-9]{64}", arm["revision"]) and arm["revision"] == recorded["revision"]
        assert arm["context_window"] == prompt["window"]
        assert arm["initial_retained_ids"] == prompt["ids"][prompt["dropped"]:]
        assert arm["generated_pieces"] == [event["token"] for event in arm["events"][1:-1]]

        decision = arm["first_decision"]
        assert decision["selected"] == first["token"]
        assert decision["candidates"] == first["candidates"]
        assert decision["selected_base_prob"] == first["sampling_evidence"]["base_prob"]
        assert decision["selected_adjusted_prob"] == first["sampling_evidence"]["prob"]
        assert 0 < decision["selected_base_prob"] <= 1 and 0 < decision["selected_adjusted_prob"] <= 1
        reconstruction = arm["reconstruction"]
        expected = {"run_id": run_id, "step": step, "revision": arm["revision"], "ids": arm["initial_retained_ids"]}
        assert reconstruction["status"] == "reconstructed"
        assert reconstruction["request"] == expected
        trace = reconstruction["result"]
        assert trace == request(real_lab, "/api/chat/inspect-token", expected)
        assert trace["position"] == len(expected["ids"]) - 1
        assert [token["id"] for token in trace["tokens"]] == expected["ids"]
        assert {"tok_emb", "qkv", "mlp_down", "unembed"} <= {stage["id"] for stage in trace["steps"]}
    assert zero["revision"] == positive["revision"]
    assert zero["initial_retained_ids"] == positive["initial_retained_ids"]
    assert zero["first_decision"]["selected_adjusted_prob"] == 1


def test_chat_example_refuses_a_private_run(real_lab, practice, trained_files):
    run_id, step = copy_run(trained_files, practice)
    path = practice / "runs" / run_id / "config.json"
    run = json.loads(path.read_text())
    run["config"]["trained_on"] = {"dataset_private": True, "dataset_name": "Authored private test"}
    path.write_text(json.dumps(run))
    result = invoke(real_lab, practice, run_id=run_id, step=step)
    assert result.returncode == 1 and "private" in result.stderr.lower() and "public sample" in result.stderr.lower()
    assert not (practice / "learner's chat.json").exists()


def frame(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def recorded(body, *, revision="a" * 64, ids=(1, 2, 3), window=2, forced=None):
    generation = {key: body[key] for key in ("run_id", "step", "seed", "temperature", "top_k",
                                              "max_new_tokens", "use_cache")}
    generation.update(revision=revision, forced={} if forced is None else forced)
    start = {"prompt": "You: Hello\nModel:", "ids": list(ids), "segments": [], "window": window,
             "total": len(ids), "dropped": max(0, len(ids) - window), "generation": generation}
    token = {"id": 0, "text": "\n"}
    first = {"index": 0, "token": token, "candidates": [{**token, "logit": 3.0, "prob": 1.0}],
             "ms": 1.0, "cache_used": True, "computed_positions": 2, "reused_positions": 0,
             "sampling_evidence": {"point": 0.5, "lower": 0, "upper": 1, "sampled_id": 0, "logit": 3.0,
                                   "prob": 1.0, "base_prob": 0.8, "forced": bool(forced)}}
    final = {"done": True, "text": "", "ids": [], "total_ms": 1.0, "stop_reason": "newline"}
    return [start, first, final]


def json_response(payload, status=200, **headers):
    return status, "application/json", [json.dumps(payload).encode()], headers


def stream_response(*chunks):
    return 200, "text/event-stream; charset=utf-8", chunks, {}


@contextmanager
def scripted_lab(respond):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if size else None
            calls.append((self.command, self.path, body))
            status, content_type, chunks, headers = respond(self.path, body)
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                for chunk in chunks:
                    if isinstance(chunk, float):
                        time.sleep(chunk)
                    else:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = reply
        do_POST = reply

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server.server_port, calls
        finally:
            server.shutdown()
            thread.join(timeout=3)


def system(practice, network=False):
    return json_response({"network": network, "data_dir": str(practice)})


@pytest.mark.parametrize(("failure", "comparison"), [
    ("ended-after-decision", "verified"),
    ("ended-before-decision", "missing_evidence"),
    ("mismatched-revision", "different_conditions"),
    ("missing-revision", "missing_evidence"),
    ("different-input", "different_conditions"),
    ("different-window", "different_conditions"),
    ("forced", "different_conditions"),
])
def test_chat_example_explains_missing_stream_or_revision(practice, failure, comparison):
    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        assert path == "/api/chat"
        changes = {}
        if body["temperature"] > 0:
            changes = {
                "mismatched-revision": {"revision": "b" * 64},
                "missing-revision": {"revision": None},
                "different-input": {"ids": (1, 4, 3)},
                "different-window": {"window": 1},
                "forced": {"forced": {"0": 0}},
            }.get(failure, {})
        events = recorded(body, **changes)
        if body["temperature"] > 0 and failure.startswith("ended-"):
            events = events[:2] if failure == "ended-after-decision" else events[:1]
        # Split the framing delimiter across writes.
        chunks = [part for event in events for part in (frame(event)[:-1], b"\n")]
        return stream_response(*chunks)

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1, (result.stdout, result.stderr)
    data = json.loads((practice / "learner's chat.json").read_text())
    assert data["status"] == "incomplete" and data["comparison"] == comparison
    assert "incomplete" in result.stderr.lower()
    assert [path for method, path, _ in calls if method == "POST"] == ["/api/chat", "/api/chat"]
    for arm in data["arms"]:
        assert arm["reconstruction"]["status"] == "skipped"
    if failure.startswith("ended-"):
        partial = data["arms"][1]
        assert partial["status"] == "incomplete"
        assert "ended before" in partial["error"]
        assert partial["text"] is None and partial["stop_reason"] is None
        assert not any(event.get("done") is True for event in partial["events"])
        if failure == "ended-after-decision":
            assert partial["generated_pieces"] == [{"id": 0, "text": "\n"}]


def test_chat_example_keeps_recorded_draw_if_inspection_is_stale(practice):
    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        if path == "/api/chat":
            return stream_response(*(frame(event) for event in recorded(body)))
        assert path == "/api/chat/inspect-token"
        assert body == {"run_id": RUN_ID, "step": STEP, "revision": "a" * 64, "ids": [2, 3]}
        return json_response({"error": {"code": "chat_checkpoint_changed", "message": "Checkpoint changed."}}, 409)

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "stale" in result.stdout.lower()
    data = json.loads((practice / "learner's chat.json").read_text())
    assert data["status"] == "incomplete" and data["comparison"] == "verified"
    assert [path for method, path, _ in calls if method == "POST"] == [
        "/api/chat", "/api/chat", "/api/chat/inspect-token", "/api/chat/inspect-token"]
    for arm in data["arms"]:
        assert arm["status"] == "complete"
        assert arm["reconstruction"]["status"] == "stale"
        assert arm["reconstruction"].get("result") is None


@pytest.mark.parametrize("newline_at", [0, 23])
def test_chat_example_refuses_a_newline_in_a_token_limit_stream(practice, newline_at):
    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        if path == "/api/chat/inspect-token":
            return json_response({"error": {"code": "chat_trace_busy", "message": "Trace unavailable."}}, 409)
        prompt, newline, final = recorded(body)
        if body["temperature"] == 0:
            return stream_response(frame(prompt), frame(newline), frame(final))
        token = {"id": 1, "text": "x"}
        letter = {**newline, "token": token, "candidates": [{**token, "logit": 3.0, "prob": 1.0}],
                  "sampling_evidence": {**newline["sampling_evidence"], "sampled_id": token["id"]}}
        decisions = [{**(newline if index == newline_at else letter), "index": index} for index in range(24)]
        false_final = {**final, "text": "x" * 23, "ids": [event["token"]["id"] for event in decisions],
                       "stop_reason": "token_limit"}
        return stream_response(*(frame(event) for event in [prompt, *decisions, false_final]))

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1
    evidence = json.loads((practice / "learner's chat.json").read_text())
    assert evidence["status"] == "incomplete" and evidence["comparison"] == "verified"
    good, incomplete = evidence["arms"]
    assert good["status"] == "complete" and good["stop_reason"] == "newline"
    assert incomplete["status"] == "incomplete" and "newline" in incomplete["error"]
    assert incomplete["text"] is None and incomplete["stop_reason"] is None
    assert incomplete["generated_pieces"] == [{"id": 1, "text": "x"}] * newline_at + [{"id": 0, "text": "\n"}]
    # Keep the actual rejected frame for diagnosis and close the stream there.
    rejected = incomplete["events"][-1]
    if newline_at == 0:
        assert rejected["index"] == 1
    else:
        assert rejected["done"] is True and rejected["stop_reason"] == "token_limit"
    assert all(arm["reconstruction"]["status"] == "skipped" for arm in evidence["arms"])
    assert [path for method, path, _ in calls if method == "POST"] == ["/api/chat", "/api/chat"]


@pytest.mark.parametrize(("kwargs", "diagnostic"), [
    ({"run_id": "../abcdef123456"}, "--run"),
    ({"step": -1}, "--step"),
    ({"step": "2.0"}, "--step"),
    ({"temperature": "0"}, "--temperature"),
    ({"temperature": "1.0"}, "--temperature"),
    ({"temperature": "nan"}, "--temperature"),
    ({"message": " "}, "--message"),
    ({"message": "🫖" * 161}, "--message"),
])
def test_chat_example_validates_arguments_before_http(practice, kwargs, diagnostic):
    with scripted_lab(lambda *_: system(practice)) as (port, calls):
        result = invoke(port, practice, **kwargs)
    assert result.returncode == 2 and diagnostic in result.stderr
    assert calls == []


@pytest.mark.parametrize("port", [0, 65536, "localhost:18321"])
def test_chat_example_requires_a_numeric_port(practice, port):
    result = invoke(port, practice)
    assert result.returncode == 2 and "--port" in result.stderr


@pytest.mark.parametrize(("wrong", "diagnostic"), [("folder", "data directory"), ("network", "network mode")])
def test_chat_example_checks_practice_identity(practice, wrong, diagnostic):
    folder = practice.parent if wrong == "folder" else practice
    with scripted_lab(lambda *_: system(folder, wrong == "network")) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1 and diagnostic in result.stderr
    assert calls == [("GET", "/api/system", None)]
    assert not (practice / "learner's chat.json").exists()


@pytest.mark.parametrize(("payload", "diagnostic"), [
    (b"data: {broken}\n\n", "invalid JSON"),
    (b"data: {}\n", "incomplete frame"),
    (b"data: " + b" " * (1024 * 1024), "exceeded"),
    (frame({"error": {"code": "generation_failed", "message": "Generation failed."}}), "Generation failed"),
])
def test_chat_example_preserves_prompt_when_stream_fails(practice, payload, diagnostic):
    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        return stream_response(frame(recorded(body)[0]), payload)

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1
    data = json.loads((practice / "learner's chat.json").read_text())
    assert data["status"] == "incomplete" and data["comparison"] == "missing_evidence"
    assert [path for method, path, _ in calls if method == "POST"] == ["/api/chat", "/api/chat"]
    for arm in data["arms"]:
        assert arm["events"][0]["prompt"] == "You: Hello\nModel:"
        assert arm["status"] == "incomplete" and diagnostic in arm["error"]
        assert arm["reconstruction"]["status"] == "skipped"


def test_chat_example_deadline_preserves_partial_evidence_even_with_trickle(practice):
    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        prompt = frame(recorded(body)[0])
        return stream_response(prompt, *((0.035, b"x") * 15))

    started = time.monotonic()
    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice, stream_timeout=0.15)
    assert time.monotonic() - started < 1.5
    assert result.returncode == 1
    data = json.loads((practice / "learner's chat.json").read_text())
    for arm in data["arms"]:
        assert len(arm["events"]) == 1 and "deadline" in arm["error"].lower()
    assert [path for method, path, _ in calls if method == "POST"] == ["/api/chat", "/api/chat"]


@pytest.mark.parametrize("existing", ["file", "symlink", "linked folder"])
def test_chat_example_refuses_occupied_or_linked_evidence_before_http(practice, existing):
    target = practice.parent / "sentinel"
    target.write_text("keep me")
    destination = practice / "learner's chat.json"
    if existing == "file":
        destination.write_text("keep me")
    elif existing == "symlink":
        destination.symlink_to(target)
    else:
        linked = practice / "linked"
        linked.symlink_to(target.parent, target_is_directory=True)
        destination = linked / target.name
    with scripted_lab(lambda *_: system(practice)) as (port, calls):
        result = invoke(port, practice, evidence=destination)
    assert result.returncode == 1 and "evidence destination" in result.stderr
    assert calls == []
    assert target.read_text() == "keep me" and destination.read_text() == "keep me"
    if existing == "symlink":
        assert destination.is_symlink()


def test_chat_example_validates_identity_again_before_publication(practice):
    chat_calls = []

    def respond(path, body):
        if path == "/api/system":
            return system(practice.parent if len(chat_calls) == 2 else practice)
        assert path == "/api/chat"
        chat_calls.append(body)
        return stream_response(*(frame(event) for event in recorded(body)[:1]))

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1 and "data directory" in result.stderr
    assert len(chat_calls) == 2 and calls[-1] == ("GET", "/api/system", None)
    assert not (practice / "learner's chat.json").exists()


def test_chat_example_preserves_replacement_during_stream(practice):
    destination = practice / "learner's chat.json"

    def respond(path, body):
        if path == "/api/system":
            return system(practice)
        assert path == "/api/chat"
        destination.write_text("keep me")
        return stream_response(frame(recorded(body)[0]))

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1 and "evidence destination" in result.stderr
    assert [path for method, path, _ in calls if method == "POST"] == ["/api/chat"]
    assert destination.read_text() == "keep me"


@pytest.mark.parametrize("path", ["/api/system", "/api/chat"])
def test_chat_example_refuses_redirects(practice, path):
    def respond(route, _body):
        assert route in ("/api/system", path)
        return json_response({}, 307, Location="/leave-the-lab") if route == path else system(practice)

    with scripted_lab(respond) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode == 1 and "redirect" in result.stderr.lower()
    assert [called for _, called, _ in calls] == (["/api/system"] if path == "/api/system"
                                                    else ["/api/system", "/api/chat"])
    assert not (practice / "learner's chat.json").exists()
