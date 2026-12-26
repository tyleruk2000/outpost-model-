"""The edge bench on real trained runs, each variant measured in a real child process."""

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

import pytest
import torch

from conftest import TINY_RUN_CONFIG, copy_trained_run, train_to_completion
from modellab import child_exchange
from modellab.edge import bench, host, protocol, quality, store, variants
from modellab.edge.service import EdgeBenchService
from modellab.errors import LabError
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.model.sampling import generate
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import Job
from modellab.training.runs import RunStore
from prerequisites import needs_quantised_engine
from test_native_fine_tuning import inventory


def new_job() -> Job:
    return Job(threading.Lock(), "opening", None)


def run_files(data_dir, run_id):
    return inventory(data_dir / "runs" / run_id)


@pytest.fixture(scope="module")
def second_run(trained_run, trained_lab) -> dict:
    """A shorter-context run on the same dataset and tokeniser, for the size comparison."""
    config = {**TINY_RUN_CONFIG, "dataset_id": trained_run["config"]["dataset_id"],
              "tokeniser_id": trained_run["config"]["tokeniser_id"], "steps": 6, "warmup_steps": 1,
              "eval_interval": 6, "block_size": 32, "n_embd": 32}
    run_id = train_to_completion(trained_lab, config)
    return trained_lab.client.get(f"/api/runs/{run_id}").json()


@pytest.fixture(scope="module")
def made(trained_run, second_run, trained_lab):
    """One bench of the two runs, through the service, and the run files before it."""
    data_dir = trained_lab.data_dir
    before = {run["id"]: run_files(data_dir, run["id"]) for run in (trained_run, second_run)}
    service = EdgeBenchService(data_dir)
    job_id = service.start({"run_ids": [trained_run["id"], second_run["id"]]})
    service.wait(600)
    status = service.status(job_id)
    assert status["state"] == "completed", status
    return store.read_bench(data_dir, status["bench_id"]), before


def test_every_variant_has_a_file_whose_size_is_measured_and_worked_out(made, trained_lab):
    saved, _ = made
    folder = store.root(trained_lab.data_dir) / saved["id"]
    rows = {row["id"]: row for row in saved["variants"]}
    assert list(rows) == [variant.id for variant in variants.VARIANTS]
    for row in rows.values():
        if not row["available"]:
            assert row["id"] == "int8-dynamic" and row["reason"] == variants.NO_ENGINE
            continue
        raw = (folder / row["file"]).read_bytes()
        assert len(raw) == row["file_bytes"] == os.stat(folder / row["file"]).st_size
        if row["worked_out_bytes"] is not None:
            (length,) = struct.unpack("<Q", raw[:8])
            assert len(raw) - 8 - length == row["worked_out_bytes"]
    assert rows["int4-storage"]["file_bytes"] < rows["int8-storage"]["file_bytes"] < rows["f16"]["file_bytes"]
    # The same numbers at 16 bits; the headers differ by the dtype names' lengths only.
    assert rows["f16"]["worked_out_bytes"] == rows["bf16"]["worked_out_bytes"]
    assert max(rows["f16"]["file_bytes"], rows["bf16"]["file_bytes"]) < rows["f32"]["file_bytes"]
    first = saved["runs"][0]
    assert first["original_kind"] == "checkpoint"
    # A full checkpoint holds the weights and AdamW's two averages: about three times the weights.
    assert first["original_file_bytes"] > 2.5 * rows["f32"]["worked_out_bytes"]
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in store.root(trained_lab.data_dir).iterdir())


def test_the_32_bit_loss_is_the_runs_own_validation_loss_on_the_cpu(made, trained_run):
    saved, _ = made
    measured = saved["quality"][trained_run["id"]]
    check = measured["recorded_check"]
    assert check["evaluated_on"] == "cpu" and check["tolerance"] == quality.CPU_TOLERANCE == 1e-6
    assert check["within"], check
    assert abs(measured["variants"]["f32"]["held_back_loss"] - trained_run["last_val_loss"]) < 1e-6
    assert measured["windows"] == {"batches": 20, "batch_size": trained_run["config"]["batch_size"],
                                   "context": trained_run["config"]["block_size"],
                                   "seed": trained_run["config"]["seed"] + 1}


def test_the_32_bit_model_agrees_with_itself_and_the_others_are_compared(made, trained_run):
    saved, _ = made
    rows = saved["quality"][trained_run["id"]]["variants"]
    f32 = rows["f32"]
    assert f32["top_token_agreement"] == 1.0 and f32["max_score_difference"] == 0.0
    assert f32["first_difference"] is None and len(f32["greedy_ids"]) == bench.MAX_NEW_TOKENS
    assert f32["positions"] == 20 * trained_run["config"]["batch_size"] * trained_run["config"]["block_size"]
    for variant_id, row in rows.items():
        assert row["threads"] == 1 and row["seconds"] < row["work_limit_seconds"], variant_id
        assert 0.5 < row["top_token_agreement"] <= 1.0 and row["agreeing"] <= row["positions"], variant_id
        assert row["first_difference"] is None or 0 <= row["first_difference"] < bench.MAX_NEW_TOKENS
        assert abs(row["held_back_loss"] - f32["held_back_loss"]) < 0.5, variant_id
    # Storage-only 8 bits change the weights a little, 4 bits more.
    assert 0 < rows["int8-storage"]["max_score_difference"] < rows["int4-storage"]["max_score_difference"]


def test_the_greedy_reply_is_the_samplers_at_temperature_zero(made, trained_run, trained_lab):
    saved, _ = made
    runs = RunStore(trained_lab.data_dir)
    run = runs.get(trained_run["id"])
    adapter = load_verified_gpt(runs, run, run.steps_available[-1], expected_evidence=run.config["input_evidence"],
                                max_checkpoint_bytes=bench.MAX_CHECKPOINT_BYTES)
    expected = [step["token"]["id"] for step in generate(adapter.model, adapter.tokeniser, saved["settings"]["prompt_ids"],
                                                         max_new_tokens=bench.MAX_NEW_TOKENS, temperature=0.0)]
    assert saved["quality"][trained_run["id"]]["variants"]["f32"]["greedy_ids"] == expected
    assert saved["settings"]["prompt_source"] == "held-back text" and len(saved["settings"]["prompt_ids"]) == 32


def test_two_runs_are_compared_on_shared_windows_at_the_shorter_context(made, trained_run, second_run):
    saved, _ = made
    comparison = saved["size_comparison"]
    assert comparison["windows"]["context"] == 32 and comparison["windows"]["batch_size"] == quality.SHARED_BATCH_SIZE
    assert [row["run_id"] for row in comparison["runs"]] == [trained_run["id"], second_run["id"]]
    for row in comparison["runs"]:
        assert row["shared_windows_loss"] > 0 and row["own_windows_loss"] > 0 and row["file_bytes"] > 0
    assert comparison["runs"][0]["parameters"] > comparison["runs"][1]["parameters"]
    # The second run is benched at 32 bits only.
    assert [row["id"] for row in saved["runs"][1]["variants"]] == ["f32"]
    assert saved["quality"][second_run["id"]]["recorded_check"]["within"]


def test_the_bench_changes_nothing_it_read_and_lists_itself(made, trained_lab):
    saved, before = made
    assert {run_id: run_files(trained_lab.data_dir, run_id) for run_id in before} == before
    listed = store.list_benches(trained_lab.data_dir)
    assert saved["id"] in [entry["id"] for entry in listed]
    entry = next(entry for entry in listed if entry["id"] == saved["id"])
    assert entry["disk_bytes"] == store.folder_bytes(store.root(trained_lab.data_dir) / saved["id"])
    json.dumps(saved, allow_nan=False)
    assert saved["conditions"]["torch"] == torch.__version__ and saved["settings"]["threads"] == 1


@needs_quantised_engine
def test_the_8_bit_compute_variant_runs_where_an_engine_exists(made, trained_run):
    saved, _ = made
    row = next(row for row in saved["variants"] if row["id"] == "int8-dynamic")
    assert row["available"] and row["deprecated"] and row["engine"] == variants.engine()
    assert row["note"]  # PyTorch's own deprecation warning, word for word
    assert "held_back_loss" in saved["quality"][trained_run["id"]]["variants"]["int8-dynamic"]


def test_one_child_per_variant_and_stop_kills_it_and_keeps_nothing(trained_run, trained_lab, monkeypatch):
    starts, pids = [], []
    spawn = host.subprocess.Popen
    original = child_exchange.exchange
    job = new_job()

    def counted(*args, **kwargs):
        starts.append(args[0])
        return spawn(*args, **kwargs)

    def stop_once_ready(*args, on_start=None, on_ready=None, **kwargs):
        def started(pid):
            pids.append(pid)
            on_start(pid)

        def ready():
            on_ready()
            if len(pids) == 2:
                job.stop.set()  # Stop pressed while the second child works

        return original(*args, on_start=started, on_ready=ready, **kwargs)

    monkeypatch.setattr(host.subprocess, "Popen", counted)
    monkeypatch.setattr(host.child_exchange, "exchange", stop_once_ready)
    with pytest.raises(FitCancelled):
        bench.make_bench(trained_lab.data_dir, {"run_ids": [trained_run["id"]]}, job)
    assert len(starts) == 2 and all(program[-1] == "modellab.edge.worker" for program in starts)
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.killpg(pid, 0)
    root = store.root(trained_lab.data_dir)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())


def test_a_run_whose_dataset_is_gone_still_gets_its_files_and_says_why(trained_files, tmp_path, monkeypatch):
    from conftest import running_lab

    monkeypatch.setattr(variants, "supported_engines", lambda: ["none"])
    with running_lab(tmp_path / "data") as lab:
        run = copy_trained_run(trained_files, lab)
        shutil.rmtree(lab.data_dir / "datasets" / run["config"]["dataset_id"])
        saved = bench.make_bench(lab.data_dir, {"run_ids": [run["id"]]}, new_job())
    assert saved["quality"][run["id"]] == {"unavailable": quality.GONE}
    rows = {row["id"]: row for row in saved["variants"]}
    assert rows["int8-dynamic"] == {**rows["int8-dynamic"], "available": False, "reason": variants.NO_ENGINE}
    assert all(row["available"] for key, row in rows.items() if key != "int8-dynamic")
    # The prompt falls back to the run's own sample prompt.
    assert saved["settings"]["prompt_ids"]


def test_private_runs_and_bad_requests_are_refused_before_anything_is_made(trained_run, trained_lab, monkeypatch):
    monkeypatch.setattr(bench, "_private", lambda run: True)
    with pytest.raises(LabError) as refused:
        bench.make_bench(trained_lab.data_dir, {"run_ids": [trained_run["id"]]}, new_job())
    assert refused.value.code == "private_training_data" and refused.value.status == 403
    for body in ({"run_ids": []}, {"run_ids": ["a", "a"]}, {"run_ids": ["a", "b", "c", "d"]},
                 {"run_ids": ["a"], "threads": 2}, {"run_ids": ["a"], "step": -1}, {"run_ids": ["a"], "prompt": 3}):
        with pytest.raises(LabError) as bad:
            EdgeBenchService(trained_lab.data_dir).start(body)
        assert bad.value.code == "edge_bad_request", body
    with pytest.raises(LabError) as missing:
        bench.make_bench(trained_lab.data_dir, {"run_ids": ["0" * 32]}, new_job())
    assert missing.value.code == "edge_run_unavailable"


def test_the_child_refuses_a_bad_request_with_a_fixed_code():
    request = {"mode": "quality", "variant": "f32", "threads": 1}
    with pytest.raises(LabError) as refused:
        host.run_child(request, b"", b"x", b"", check_stop=lambda: None, timeout=60)
    assert refused.value.code == "edge_request"


def test_the_work_limit_ends_the_child_and_says_so(trained_run, trained_lab):
    runs = RunStore(trained_lab.data_dir)
    run = runs.get(trained_run["id"])
    adapter = load_verified_gpt(runs, run, run.steps_available[-1], expected_evidence=run.config["input_evidence"],
                                max_checkpoint_bytes=bench.MAX_CHECKPOINT_BYTES)
    held, _, _ = quality.open_held_back(trained_lab.data_dir, run)
    raw, _ = variants.make_file(adapter.model, "bf16", {})
    reference, _ = variants.make_file(adapter.model, "f32", {})
    request = {"mode": "quality", "variant": "bf16", "engine": None,
               "config": {field: getattr(adapter.model.config, field) for field in bench.CONFIG_FIELDS},
               "windows": held.shape(), "shared_windows": None, "prompt": held.default_prompt,
               "max_new_tokens": 8, "threads": 1}
    with pytest.raises(LabError) as ended:
        host.run_child(request, reference, raw, held.windows.tobytes(), check_stop=lambda: None, timeout=0.001)
    assert ended.value.code == "edge_timeout"


def test_the_start_up_limit_in_the_message_is_the_hosts():
    assert f"within {host.STARTUP_SECONDS} seconds" in protocol.ERRORS["edge_not_started"][0]


def test_a_stop_that_arrives_as_the_bench_is_saved_has_one_winner(trained_run, trained_lab, monkeypatch):
    # Stop pressed just after `bench.json` is in place: the job may not say "cancelled"
    # while the bench it saved stays listed.
    service = EdgeBenchService(trained_lab.data_dir)
    original = store.publish

    def publish_then_stop(making, saved):
        final = original(making, saved)
        service.job.stop.set()
        return final

    monkeypatch.setattr(variants, "supported_engines", lambda: ["none"])
    monkeypatch.setattr(bench.store, "publish", publish_then_stop)
    job_id = service.start({"run_ids": [trained_run["id"]]})
    service.wait(600)
    status = service.status(job_id)
    listed = [entry["id"] for entry in store.list_benches(trained_lab.data_dir)]
    assert status["state"] == "completed" and status["bench_id"] in listed, status


def test_a_child_that_never_becomes_ready_is_reported_as_not_started():
    request = {"mode": "quality", "variant": "f32", "threads": 1}
    with pytest.raises(LabError) as refused:
        host.run_child(request, b"", b"x", b"", check_stop=lambda: None, timeout=60, startup=0.001)
    assert refused.value.code == "edge_not_started"


# A parent that starts a long quality child, says the child's process ID once it is
# ready, then waits to be killed.
LONG_CHILD_PARENT = """
import sys, numpy as np, torch
from modellab import child_exchange
from modellab.edge import bench, host, variants
from modellab.model.gpt import GPT, GPTConfig
config = GPTConfig(vocab_size=58, n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0)
torch.manual_seed(0)
model = GPT(config).eval()
windows = np.random.default_rng(0).integers(0, 58, (20, 64, 129)).astype("<i4")
original = child_exchange.exchange
def exchange(*args, on_start, on_ready, **kwargs):
    pids = []
    def started(pid):
        pids.append(pid)
        on_start(pid)
    def ready():
        on_ready()
        print(pids[0], flush=True)
    return original(*args, on_start=started, on_ready=ready, **kwargs)
host.child_exchange.exchange = exchange
request = {"mode": "quality", "variant": "bf16", "engine": None,
           "config": {field: getattr(config, field) for field in bench.CONFIG_FIELDS},
           "windows": {"batches": 20, "batch_size": 64, "context": 128}, "shared_windows": None,
           "prompt": [1, 2, 3], "max_new_tokens": 8, "threads": 1}
host.run_child(request, variants.make_file(model, "f32", {})[0], variants.make_file(model, "bf16", {})[0],
               windows.tobytes(), check_stop=lambda: None, timeout=600)
"""


def _running(pid: int) -> bool:
    # A process that has ended but not yet been collected by whoever adopted it counts as ended.
    shown = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(shown) and not shown.startswith("Z")


def test_a_child_whose_parent_is_killed_ends_at_once():
    parent = subprocess.Popen([sys.executable, "-c", LONG_CHILD_PARENT], stdout=subprocess.PIPE, text=True,
                              env={**os.environ, **child_exchange.lab_environment()})
    try:
        line = parent.stdout.readline()
        assert line.strip().isdigit(), "the parent did not report its child"
        child = int(line)
        assert _running(child)
        parent.kill()
        parent.wait()
        # Its work (20 batches of 64 x 128 positions in brain floats at one thread) takes
        # far longer than this; the child notices it was orphaned within a quarter second.
        deadline = time.monotonic() + 10
        while _running(child) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _running(child)
    finally:
        parent.kill()
        parent.wait()
