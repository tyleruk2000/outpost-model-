"""Exercise isolated stdin commands over the normal optional interpreter."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

WORKER = Path(__file__).resolve().parents[1] / "session.py"
RUN = "123456789abc"
CONFIG = {"steps": 2, "checkpoint_interval": 1, "batch_queries": 1, "temperature": 0.2,
          "learning_rate": 0.00002, "dropout": 0.1, "seed": 7}


def _frame(op, step, arguments, request_id=1, run=RUN):
    return {"version": 1, "op": op, "expected_step": step, "arguments": arguments,
            "run_id": run, "request_id": f"{request_id:032x}"}


def _settings(root):
    return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
            "HF_HOME": str(root / "cache"), "XDG_CACHE_HOME": str(root / "cache"),
            "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}


def _start(root, base):
    return subprocess.Popen(
        [sys.executable, "-I", "-B", str(WORKER), str(base)], cwd=root, env=_settings(root),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def _send(child, request):
    child.stdin.write((json.dumps(request) + "\n").encode())
    child.stdin.flush()
    raw = child.stdout.readline()
    assert raw, child.stderr.read().decode()
    reply = json.loads(raw)
    assert all(reply[key] == request[key] for key in request.keys() - {"arguments"})
    return reply


def _round_trip(child, op, step, arguments, request_id):
    reply = _send(child, _frame(op, step, arguments, request_id))
    assert reply["status"] == "ok", reply
    return reply["result"]


def _close(child, step, request_id):
    assert _round_trip(child, "close", step, {}, request_id) == {}
    assert child.wait(timeout=10) == 0
    assert child.stdout.read() == b"" and child.stderr.read() == b""


def _projection(source, root):
    destination = root / "projection"
    destination.mkdir(mode=0o700)
    for name in ("bundle.jsonl", "selection.json"):
        shutil.copyfile(source / name, destination / name)
    return destination


def _fixtures():
    base = os.getenv("MODELLAB_MINILM_TEST_ASSETS")
    source = os.getenv("MODELLAB_MINILM_TEST_INPUT")
    if not base or not source:
        pytest.skip("Select the local pinned base and canonical projected corpus.")
    return Path(base), Path(source)


def test_readiness_separates_optional_runtime_from_missing_base(tmp_path):
    tmp_path.chmod(0o700)
    missing = tmp_path / "base"
    with _start(tmp_path, missing) as child:
        result = _round_trip(child, "ready", 0, {"require_assets": False}, 1)
        assert result["runtime"]["python"].startswith("3.13.")
        assert result["runtime"]["torch"].split("+")[0] == "2.15.0"
        assert result["base"] is None
        _close(child, 0, 2)
    with _start(tmp_path, missing) as child:
        assert _send(child, _frame("ready", 0, {"require_assets": True}))["result"] == {"code": "assets"}
        assert child.wait(timeout=10) == 2


@pytest.mark.parametrize("op,step,arguments", [
    ("ready", 0, {"require_assets": 0}), ("update", 0, {"trace": False}), ("prepare", 1, {}),
    ("close", 0, {"path": "arbitrary"}),
])
def test_worker_refuses_invalid_commands_without_untyped_errors(tmp_path, op, step, arguments):
    tmp_path.chmod(0o700)
    with _start(tmp_path, tmp_path / "base") as child:
        assert _send(child, _frame(op, step, arguments))["result"] == {"code": "protocol"}
        assert child.wait(timeout=10) == 2
        assert child.stderr.read() == b""


def test_pinned_prepare_verifies_the_actual_selection_and_rules(tmp_path):
    base, source = _fixtures()
    tmp_path.chmod(0o700)
    projection = _projection(source, tmp_path)
    with _start(tmp_path, base) as child:
        ready = _round_trip(child, "ready", 0, {"require_assets": True}, 1)
        assert ready["base"]["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        prepared = _round_trip(child, "prepare", 0, {"config": CONFIG, "confirm_private": False}, 2)
        identity = prepared["identity"]
        assert identity["selection_sha256"] == hashlib.sha256((projection / "selection.json").read_bytes()).hexdigest()
        assert identity["base_weights_sha256"] == ready["base"]["sha256"]["model.safetensors"]
        assert prepared["counts"]["retained_training_queries"] > 0
        _close(child, 0, 3)


def test_worker_rejects_a_replayed_command_or_another_run(tmp_path):
    tmp_path.chmod(0o700)
    for changed in (_frame("ready", 0, {"require_assets": False}), _frame("ready", 0, {"require_assets": False}, 2, "a" * 12)):
        with _start(tmp_path, tmp_path / "base") as child:
            _round_trip(child, "ready", 0, {"require_assets": False}, 1)
            assert _send(child, changed)["result"] == {"code": "protocol"}
            assert child.wait(timeout=10) == 2


@pytest.mark.skipif(os.getenv("MODELLAB_MINILM_TEST_SESSION") != "1", reason="Run the explicit pinned bridge acceptance.")
def test_pinned_step_saves_and_restores_without_original_base_or_projection(tmp_path):
    base, source = _fixtures()
    tmp_path.chmod(0o700)
    first = tmp_path / "first"
    first.mkdir(mode=0o700)
    _projection(source, first)
    with _start(first, base) as child:
        prepared = _round_trip(child, "prepare", 0, {"config": CONFIG, "confirm_private": False}, 1)
        started = _round_trip(child, "start", 0, {"config": CONFIG, "confirm_private": False,
                              "expected_prepared_sha256": prepared["identity"]["prepared_sha256"]}, 2)
        assert prepared["identity"] == started["identity"]
        update = _round_trip(child, "update", 0, {"trace": True}, 3)
        assert update["metrics"]["step"] == 1 and update["metrics"]["gradient_parameter_elements"] == 22_565_376
        assert (first / "update-trace.json").stat().st_size == update["trace"]["size"]
        saved = _round_trip(child, "save", 1, {}, 4)
        _close(child, 1, 5)
    expected = saved["checkpoint"]
    checkpoint = first / "write-checkpoint.safetensors"
    with checkpoint.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == expected["sha256"]
    raw_eval = (first / "evaluation.json").read_bytes()
    assert hashlib.sha256(raw_eval).hexdigest() == expected["evaluation_sha256"]
    assert json.loads(raw_eval)["step"] == 1
    second = tmp_path / "second"
    second.mkdir(mode=0o700)
    shutil.copyfile(checkpoint, second / "read-checkpoint.safetensors")
    with _start(second, tmp_path / "missing-base") as resumed:
        restore = _round_trip(resumed, "restore", 1, {"identity": expected["identity"], "sha256": expected["sha256"],
                              "confirm_private": False}, 1)
        assert restore["identity"] == expected["identity"]
        assert (second / "embedded-projection" / "bundle.jsonl").read_bytes() == (source / "bundle.jsonl").read_bytes()
        second_update = _round_trip(resumed, "update", 1, {"trace": False}, 2)
        assert second_update["metrics"]["step"] == 2
        _close(resumed, 2, 3)


def test_base_inspection_refuses_missing_assets_with_specific_reason(tmp_path):
    tmp_path.chmod(0o700)
    (tmp_path / "inspect-input.json").write_text('{"text":"Short input"}')
    with _start(tmp_path, tmp_path / "base") as child:
        issue = _send(child, _frame("inspect_base", 0, {"trace": [0, 1, 2, 1, 3]}))
        assert issue["result"] == {"code": "assets"}
        assert child.wait(timeout=10) == 2


def test_pinned_base_inspection_measures_real_shape_mask_and_vector(tmp_path):
    from math import fsum

    base, _ = _fixtures()
    tmp_path.chmod(0o700)
    (tmp_path / "inspect-input.json").write_text('{"text":"The quick fox jumped."}')
    with _start(tmp_path, base) as child:
        result = _round_trip(child, "inspect_base", 0, {"trace": [0, 5, 11, 1, 383]}, 1)
        _close(child, 0, 2)
    raw = (tmp_path / "inspection.json").read_bytes()
    assert result["artifact"] == {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    report = json.loads(raw)
    architecture = report["architecture"]
    assert (architecture["layers"], architecture["heads"], architecture["width"], architecture["max_stretch_tokens"]) == (6, 12, 384, 256)
    observed = report["observation"]
    assert (observed["encoding"]["ids"][0], observed["encoding"]["ids"][-1]) == (101, 102)
    assert observed["stretches"][0]["attention_mask"] == [1] * len(observed["encoding"]["ids"])
    assert len(observed["trace"]["hidden_coordinates"]) == 7
    assert fsum(observed["trace"]["attention_row"]) == pytest.approx(1.0, abs=0.000001)
    assert fsum(v * v for v in observed["final"]["vector"]) == pytest.approx(1.0, abs=0.000001)


@pytest.mark.skipif(os.getenv("MODELLAB_MINILM_TEST_SESSION") != "1", reason="Run the explicit pinned bridge acceptance.")
def test_pinned_fresh_child_matches_uninterrupted_through_an_epoch_with_dropout(tmp_path):
    import torch
    from safetensors import safe_open

    base, source = _fixtures()
    config = {**CONFIG, "steps": 4, "checkpoint_interval": 3, "batch_queries": 4}
    first = tmp_path / "uninterrupted"
    first.mkdir(mode=0o700)
    _projection(source, first)
    with _start(first, base) as child:
        preparation = _round_trip(child, "prepare", 0, {"config": config, "confirm_private": False}, 1)
        assert 8 < preparation["counts"]["retained_training_queries"] <= 12
        _round_trip(child, "start", 0, {"config": config, "confirm_private": False,
                    "expected_prepared_sha256": preparation["identity"]["prepared_sha256"]}, 2)
        for index in range(3):
            _round_trip(child, "update", index, {"trace": False}, index + 3)
        before = _round_trip(child, "save", 3, {}, 6)["checkpoint"]
        split = first / "split.safetensors"
        (first / "write-checkpoint.safetensors").rename(split)
        (first / "evaluation.json").unlink()
        next_uninterrupted = _round_trip(child, "update", 3, {"trace": False}, 7)["metrics"]
        _round_trip(child, "save", 4, {}, 8)
        _close(child, 4, 9)

    resumed = tmp_path / "resumed"
    resumed.mkdir(mode=0o700)
    shutil.copyfile(split, resumed / "read-checkpoint.safetensors")
    with _start(resumed, tmp_path / "missing-base") as child:
        _round_trip(child, "restore", 3, {"identity": before["identity"], "sha256": before["sha256"],
                    "confirm_private": False}, 1)
        next_resumed = _round_trip(child, "update", 3, {"trace": False}, 2)["metrics"]
        _round_trip(child, "save", 4, {}, 3)
        _close(child, 4, 4)
    for metric in (next_uninterrupted, next_resumed):
        metric.pop("duration_seconds")
    assert next_uninterrupted == next_resumed

    def record(archive):
        raw = bytes(archive.get_tensor("record.json").tolist())
        state = json.loads(raw)
        assert state["sampler"]["epoch"] == 1
        state["last_metrics"].pop("duration_seconds")
        return state

    with (safe_open(first / "write-checkpoint.safetensors", framework="pt") as uninterrupted,
          safe_open(resumed / "write-checkpoint.safetensors", framework="pt") as restored):
        assert uninterrupted.keys() == restored.keys()
        assert record(uninterrupted) == record(restored)
        assert all(torch.equal(uninterrupted.get_tensor(key), restored.get_tensor(key))
                   for key in uninterrupted.keys() if key != "record.json")
