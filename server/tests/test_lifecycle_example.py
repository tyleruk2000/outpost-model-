"""Run the terminal lesson through HTTP on data owned by the test."""

import json
import os
import runpy
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import uvicorn

from modellab.app import create_app

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = "examples/lab_lifecycle.py"
COMMAND = 'python3 examples/lab_lifecycle.py --port "$port" --data-dir "$practice" --evidence "$evidence"'
DATASET_ID = "123456789abc"
TOKENISER_ID = "0123456789ab"
RUN_ID = "abcdef123456"


def request(port, path, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET" if body is None else "POST", path,
                           None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            assert response.status == 200, (path, response.status, response.read())
            return json.load(response)
    finally:
        connection.close()


def invoke(port, folder, *, evidence=None, deadline=None):
    evidence = folder / "lesson.json" if evidence is None else evidence
    env = {**os.environ, "port": str(port), "practice": str(folder), "evidence": str(evidence),
           "http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1", "no_proxy": "", "NO_PROXY": ""}
    if deadline is None:
        args = ["/bin/sh", "-c", COMMAND]
    else:
        # Exercise the same entry point with a shorter clock for a stalled response.
        args = [sys.executable, "-c", "import runpy, sys; main = runpy.run_path(sys.argv.pop(1))['main']; "
                "main.__globals__['DEADLINE_SECONDS'] = float(sys.argv.pop(1)); sys.exit(main())",
                EXAMPLE, str(deadline), "--port", str(port), "--data-dir", str(folder), "--evidence", str(evidence)]
    return subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=132)


@pytest.fixture
def practice(tmp_path):
    folder = tmp_path / "learner's practice lab"
    folder.mkdir(mode=0o700)
    return folder.resolve()


@pytest.fixture
def real_lab(practice):
    app = create_app(practice)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", proxy_headers=False, access_log=False))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline, "practice lab did not start"
                time.sleep(0.02)
            system = request(port, "/api/system")
            assert system["network"] is False and Path(system["data_dir"]).resolve() == practice
            yield port
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive(), "owned practice lab did not stop"


def test_lifecycle_reproduces_saved_comparison(real_lab, practice):
    destination = practice / "learner's evidence.json"
    result = invoke(real_lab, practice, evidence=destination)
    assert result.returncode == 0, (result.stdout, result.stderr)

    evidence = json.loads(destination.read_text())
    dataset_id, tokeniser_id, run_id = (evidence[key] for key in ("dataset_id", "tokeniser_id", "run_id"))
    assert all(saved_id in result.stdout for saved_id in (dataset_id, tokeniser_id, run_id))
    assert "belong to this run" in result.stdout
    assert evidence["steps"] == [0, 12, 24] and evidence["prompt"] == "Water"

    dataset = request(real_lab, f"/api/datasets/{dataset_id}")
    assert dataset["status"] == "ready" and [source["type"] for source in dataset["sources"]] == ["sample"]
    assert evidence["dataset"]["ready"] == dataset
    for split in ("train", "val"):
        page = request(real_lab, f"/api/datasets/{dataset_id}/data?split={split}&with_origin=true")
        assert page["text"] and page["segments"]
        assert evidence["dataset"]["split_pages"][split] == page
    assert evidence["dataset"]["pipeline"]["fingerprint"] == dataset["fingerprint"]
    assert {stage["stage"] for stage in evidence["dataset"]["pipeline"]["stages"]} >= {"sources", "cleaning", "records"}

    editable = {"corpus": "hello\nhello\nhello\nhelp help", "text": "hello heloo"}
    assert evidence["tokeniser_lesson"]["request"] == editable
    assert evidence["tokeniser_lesson"]["result"] == request(real_lab, "/api/tokenisers/lesson", editable)
    tokenisers = request(real_lab, "/api/tokenisers")
    assert len(tokenisers) == 1 and tokenisers[0] == evidence["tokeniser"]
    assert tokenisers[0]["id"] == tokeniser_id and tokenisers[0]["dataset_id"] == dataset_id
    assert tokenisers[0]["type"] == "char" and tokenisers[0]["status"] == "ready"

    run_path = f"/api/runs/{run_id}"
    run = request(real_lab, run_path)
    assert run["status"] == "finished" and run["step"] == run["total_steps"] == 24
    assert run["checkpoints"] == [0, 12, 24]
    for step in run["checkpoints"]:
        assert (practice / "runs" / run_id / "checkpoints" / f"step_{step}.pt").stat().st_size > 0
    comparison = request(real_lab, f"{run_path}/training-lesson", {"earlier_step": 0, "later_step": 24, "text": "Water"})
    encoded = request(real_lab, f"/api/tokenisers/{tokeniser_id}/encode", {"text": "Water"})
    assert evidence["comparison"] == comparison
    assert evidence["retained_ids"] == [piece["id"] for piece in encoded["tokens"]]
    assert evidence["retained_ids"] == [piece["id"] for piece in comparison["prompt"]["tokens"]]
    assert evidence["input_identity"] == comparison["inputs"]
    assert comparison["inputs"]["dataset_id"] == dataset_id and comparison["inputs"]["tokeniser_id"] == tokeniser_id
    for side in ("earlier", "later"):
        step = comparison[side]["step"]
        top = next(piece for piece in comparison["candidates"] if piece[f"{side}_rank"] == 1)
        assert f"Step {step} leading piece: {top['text']!r} ({top[f'{side}_prob']:.2%})" in result.stdout
    assert f"Weight change: {comparison['weight']['delta']:+.6g}" in result.stdout


def test_lifecycle_refuses_different_data_folder(real_lab, practice):
    other = practice.parent / "some other lab"
    other.mkdir()
    result = invoke(real_lab, other)
    assert result.returncode != 0
    assert "data directory" in result.stderr and "check practice lab" in result.stderr
    for collection in ("datasets", "tokenisers", "runs"):
        assert request(real_lab, f"/api/{collection}") == []
    assert not (other / "lesson.json").exists()


def test_lifecycle_refuses_a_nonempty_real_catalogue(real_lab, practice):
    original = request(real_lab, "/api/datasets", {"name": "Owned fixture", "sources": [{"type": "sample"}]})
    result = invoke(real_lab, practice)
    assert result.returncode != 0 and "datasets catalogue is not empty" in result.stderr
    assert [row["id"] for row in request(real_lab, "/api/datasets")] == [original["id"]]
    assert request(real_lab, "/api/tokenisers") == request(real_lab, "/api/runs") == []
    assert not (practice / "lesson.json").exists()


@contextmanager
def scripted_lab(answer):
    """Inject a response that cannot reliably be made by a healthy lab."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            size = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(size)) if size else None
            calls.append((self.command, self.path, body))
            response = answer(self.command, self.path)
            if response is None:  # The server received the request before the receipt was lost.
                self.close_connection = True
                return
            status, payload, headers = response
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
            except (BrokenPipeError, ConnectionResetError):
                pass  # the deadline closed the client socket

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


def healthy_prefix(practice, method, path):
    dataset = {"id": DATASET_ID, "status": "ready", "sources": [{"type": "sample"}],
               "train_chars": 10, "val_chars": 5, "fingerprint": "a" * 64}
    tokeniser = {"id": TOKENISER_ID, "status": "ready", "dataset_id": DATASET_ID, "type": "char", "vocab_size": 16}
    lesson = {"rounds": [], "merges": [], "source_occurrences": [], "final_chunks": [],
              "outcome": "no_repeated_pair", "vocabulary": {"char": [], "bpe": []},
              "encoding": {kind: {"tokens": [{"id": 1, "text": "h"}], "decoded": "h"} for kind in ("char", "bpe")}}
    page = {"text": "hello", "segments": [{"start": 0, "end": 5}], "start": 0, "next": None}
    base = f"/api/datasets/{DATASET_ID}"
    routes = {
        ("GET", "/api/system"): {"network": False, "data_dir": str(practice)},
        ("GET", "/api/datasets"): [],
        ("GET", "/api/tokenisers"): [],
        ("GET", "/api/runs?read_only=true"): [],
        ("POST", "/api/datasets"): dataset,
        ("GET", base): dataset,
        ("GET", f"{base}/pipeline"): {"dataset_id": DATASET_ID, "fingerprint": "a" * 64,
                                    "stages": [{"stage": stage} for stage in ("sources", "cleaning", "records")]},
        ("GET", f"{base}/data?split=train&with_origin=true"): page,
        ("GET", f"{base}/data?split=val&with_origin=true"): page,
        ("POST", "/api/tokenisers/lesson"): lesson,
        ("POST", "/api/tokenisers"): tokeniser,
        ("GET", f"/api/tokenisers/{TOKENISER_ID}"): tokeniser,
    }
    return 200, routes[method, path], {}


def run_record(**changes):
    return {"id": RUN_ID, "kind": "gpt", "status": "finished", "step": 24, "total_steps": 24,
            "checkpoints": [0, 12, 24], "config": {"dataset_id": DATASET_ID, "tokeniser_id": TOKENISER_ID}, **changes}


@pytest.mark.parametrize("network", [True, 0, None])
def test_lifecycle_requires_an_explicit_local_system(practice, network):
    with scripted_lab(lambda *_: (200, {"network": network, "data_dir": str(practice)}, {})) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode != 0 and "network mode" in result.stderr
    assert calls == [("GET", "/api/system", None)]
    assert not (practice / "lesson.json").exists()


def test_lifecycle_refuses_redirects(practice):
    with scripted_lab(lambda *_: (302, {}, {"Location": "/should-not-be-opened"})) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode != 0 and "redirect" in result.stderr.lower()
    assert calls == [("GET", "/api/system", None)]


@pytest.mark.parametrize("shape", ["occupied", "linked-file", "linked-folder", "outside"])
def test_lifecycle_refuses_an_unsafe_evidence_destination(practice, shape):
    destination = practice / "lesson.json"
    outside = practice.parent / "untouched"
    outside.mkdir()
    sentinel = outside / "lesson.json"
    sentinel.write_text("keep me")
    if shape == "occupied":
        destination.write_text("keep me")
    elif shape == "linked-file":
        destination.symlink_to(sentinel)
    elif shape == "linked-folder":
        link = practice / "link"
        link.symlink_to(outside, target_is_directory=True)
        destination = link / "lesson.json"
    else:
        destination = outside / "new.json"
    with scripted_lab(lambda m, p: healthy_prefix(practice, m, p)) as (port, calls):
        result = invoke(port, practice, evidence=destination)
    assert result.returncode != 0 and "evidence destination" in result.stderr
    assert all(method == "GET" for method, *_ in calls)
    assert sentinel.read_text() == "keep me"


def test_lifecycle_reports_missing_step_without_evidence_file(practice):
    def answer(method, path):
        if path == "/api/training-lesson/runs":
            return 200, run_record(status="queued", step=0, checkpoints=[]), {}
        if path == f"/api/runs/{RUN_ID}":
            return 200, run_record(checkpoints=[0, 24]), {}
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode != 0
    assert "check saved checkpoints" in result.stderr and "12" in result.stderr and RUN_ID in result.stderr
    assert not (practice / "lesson.json").exists()
    assert not any(path.endswith("/training-lesson") for _, path, _ in calls)


def test_lifecycle_preserves_failed_run_identity(practice):
    def answer(method, path):
        if path == "/api/training-lesson/runs":
            return 200, run_record(status="queued", step=0, checkpoints=[]), {}
        if path == f"/api/runs/{RUN_ID}":
            return 200, run_record(status="failed", error={"message": "Fixture training failure."}), {}
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, _calls):
        result = invoke(port, practice)
    assert result.returncode != 0
    assert "wait for training" in result.stderr and "failed" in result.stderr and RUN_ID in result.stderr
    assert "Fixture training failure." in result.stderr
    assert not (practice / "lesson.json").exists()


@pytest.mark.parametrize("fault", ["rejected", "lost", "malformed", "unknown status"])
def test_lifecycle_does_not_retry_a_failed_admission_receipt(practice, fault):
    def answer(method, path):
        if path == "/api/training-lesson/runs":
            return {"rejected": (409, {"error": {"message": "Queue full."}}, {}), "lost": None,
                    "malformed": (200, {"id": "unusable"}, {}),
                    "unknown status": (200, run_record(status="made up"), {})}[fault]
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode != 0 and "admit training run" in result.stderr
    assert ("Queue full." if fault == "rejected" else "uncertain") in result.stderr
    if fault == "unknown status":
        assert RUN_ID in result.stderr and "made up" in result.stderr
    assert calls[-1] == ("POST", "/api/training-lesson/runs", {"dataset_id": DATASET_ID, "tokeniser_id": TOKENISER_ID})
    assert sum(path == "/api/training-lesson/runs" for _, path, _ in calls) == 1
    assert not (practice / "lesson.json").exists()


def test_lifecycle_bounds_a_stalled_http_response(practice):
    def answer(method, path):
        if path == "/api/training-lesson/runs":
            return 200, run_record(status="queued", step=0, checkpoints=[]), {}
        if path == f"/api/runs/{RUN_ID}":
            time.sleep(3)
            return 200, run_record(), {}
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, calls):
        started = time.monotonic()
        result = invoke(port, practice, deadline=0.5)
        assert time.monotonic() - started < 2
    assert result.returncode != 0 and "wait for training" in result.stderr and "deadline" in result.stderr
    assert RUN_ID in result.stderr
    assert calls[-1][:2] == ("GET", f"/api/runs/{RUN_ID}")
    assert not (practice / "lesson.json").exists()


def test_lifecycle_refuses_an_evidence_path_created_during_work(practice):
    destination = practice / "lesson.json"

    def answer(method, path):
        if path == "/api/training-lesson/runs":
            destination.write_text("another process's file")
            return 200, run_record(status="queued", step=0, checkpoints=[]), {}
        if path == f"/api/runs/{RUN_ID}":
            return 200, run_record(), {}
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, calls):
        result = invoke(port, practice)
    assert result.returncode != 0 and "evidence destination" in result.stderr and RUN_ID in result.stderr
    assert destination.read_text() == "another process's file"
    assert not any(path.endswith("/training-lesson") for _, path, _ in calls)


def test_lifecycle_refuses_a_replaced_evidence_directory(practice):
    parent = practice / "saved lessons"
    parent.mkdir()
    previous_parent = practice / "previous lessons"

    def answer(method, path):
        if path == "/api/training-lesson/runs":
            parent.rename(previous_parent)
            parent.mkdir()
            return 200, run_record(status="queued", step=0, checkpoints=[]), {}
        if path == f"/api/runs/{RUN_ID}":
            return 200, run_record(), {}
        return healthy_prefix(practice, method, path)

    with scripted_lab(answer) as (port, calls):
        result = invoke(port, practice, evidence=parent / "lesson.json")
    assert result.returncode != 0 and "directory changed" in result.stderr and RUN_ID in result.stderr
    assert list(parent.iterdir()) == list(previous_parent.iterdir()) == []
    assert not any(path.endswith("/training-lesson") for _, path, _ in calls)


def comparison_result():
    digests = {"train": "b" * 64, "val": "c" * 64}
    return {
        "run_id": RUN_ID,
        "inputs": {"dataset_id": DATASET_ID, "tokeniser_id": TOKENISER_ID,
                   "tokeniser_sha256": "d" * 64, "split_ids_sha256": digests},
        "earlier": {"step": 0, "revision": "e" * 64, "evaluation": {
            "train_loss": 4.0, "val_loss": 4.1, "sample": "Earlier sample", "sample_settings": {"prompt": "\n"}}},
        "later": {"step": 24, "revision": "f" * 64, "evaluation": {
            "train_loss": 3.0, "val_loss": 3.1, "sample": "Later sample", "sample_settings": {"prompt": "\n"}}},
        "prompt": {"tokens": [{"id": index, "text": char} for index, char in enumerate("Water")],
                   "retained_length": 5, "dropped_prefix": 0},
        "loss_windows": {"matched": True, "reason": None, "recipe": {"split_ids_sha256": digests}},
        "candidates": [{"id": 4, "text": "r", "earlier_rank": 1, "later_rank": 1,
                        "earlier_prob": 0.2, "later_prob": 0.3}],
        "weight": {"name": "tok_emb.weight", "row": 4, "column": 0, "earlier": 0.1, "later": 0.2, "delta": 0.1},
    }


def lab_with_comparison(practice, comparison):
    inputs = comparison["inputs"]
    config = {"dataset_id": DATASET_ID, "tokeniser_id": TOKENISER_ID,
              "input_evidence": {"tokeniser_sha256": inputs["tokeniser_sha256"],
                                 "splits": {split: {"ids_sha256": digest}
                                            for split, digest in inputs["split_ids_sha256"].items()}}}

    def answer(method, path):
        if path in ("/api/training-lesson/runs", f"/api/runs/{RUN_ID}"):
            return 200, run_record(config=config), {}
        if path == f"/api/runs/{RUN_ID}/training-lesson":
            return 200, comparison, {}
        return healthy_prefix(practice, method, path)

    return scripted_lab(answer)


@pytest.mark.parametrize("race", ["move folder", "replace file"])
def test_lifecycle_verifies_the_intended_file_at_publication(practice, monkeypatch, capsys, race):
    parent = practice / "saved lessons"
    parent.mkdir()
    destination = parent / "lesson.json"
    displaced_parent = practice.parent / "displaced lessons"
    real_link = os.link

    def racing_link(source, target, **options):
        assert target == destination.name
        if race == "move folder":
            parent.rename(displaced_parent)
            parent.mkdir()
        real_link(source, target, **options)
        if race == "replace file":
            destination.rename(parent / "displaced evidence.json")
            destination.write_text("another process's file")

    monkeypatch.setattr(os, "link", racing_link)
    with lab_with_comparison(practice, comparison_result()) as (port, _):
        monkeypatch.setattr(sys, "argv", [EXAMPLE, "--port", str(port), "--data-dir", str(practice),
                                         "--evidence", str(destination)])
        status = runpy.run_path(str(ROOT / EXAMPLE))["main"]()

    output = capsys.readouterr()
    assert status != 0
    assert f"save evidence destination (run {RUN_ID})" in output.err
    assert "changed during publication" in output.err and "may remain" in output.err
    assert "Evidence:" not in output.out
    if race == "move folder":
        assert not destination.exists()
        assert json.loads((displaced_parent / "lesson.json").read_text())["run_id"] == RUN_ID
    else:
        assert destination.read_text() == "another process's file"
        assert json.loads((parent / "displaced evidence.json").read_text())["run_id"] == RUN_ID


@pytest.mark.parametrize(("section", "changes", "message"), [
    ("evaluation", {"train_loss": "wrong", "val_loss": True}, "training loss"),
    ("evaluation", {"val_loss": False}, "validation loss"),
    ("evaluation", {"train_loss": -1.0}, "training loss"),
    ("evaluation", {"train_loss": 10**400}, "training loss"),
    ("evaluation", {"sample": []}, "saved sample"),
    ("evaluation", {"train_loss": None}, "Matched loss windows require"),
    ("loss_windows", {"matched": False}, "unmatched loss windows"),
    ("weight", {"delta": 10**400}, "selected weight"),
], ids=["string loss", "boolean loss", "negative loss", "oversized loss", "list sample", "missing matched loss",
        "unexplained unmatched loss", "oversized weight"])
def test_lifecycle_rejects_malformed_comparison_measurements(practice, section, changes, message):
    comparison = comparison_result()
    record = comparison["earlier"]["evaluation"] if section == "evaluation" else comparison[section]
    record.update(changes)
    with lab_with_comparison(practice, comparison) as (port, _):
        result = invoke(port, practice)
    assert result.returncode != 0
    assert f"compare saved checkpoints (run {RUN_ID})" in result.stderr and message in result.stderr
    assert "Traceback" not in result.stderr and "Evidence:" not in result.stdout
    assert not (practice / "lesson.json").exists()


def test_lifecycle_records_legitimately_unavailable_saved_measurements(practice):
    comparison = comparison_result()
    comparison["earlier"]["evaluation"].update(train_loss=None, sample=None, sample_settings=None)
    comparison["loss_windows"] = {"matched": False, "reason": "A saved loss is unavailable.", "recipe": None}
    with lab_with_comparison(practice, comparison) as (port, _):
        result = invoke(port, practice)
    assert result.returncode == 0, result.stderr
    assert "Matched loss windows: no. A saved loss is unavailable." in result.stdout
    assert "Step 0 saved loss: training unavailable, validation 4.1000." in result.stdout
    assert "Step 0 saved sample: unavailable." in result.stdout
    receipt = json.loads((practice / "lesson.json").read_text())
    assert receipt["comparison"] == comparison
