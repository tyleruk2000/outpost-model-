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
from prerequisites import needs_mps, needs_quantised_engine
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
    observed = []
    service = EdgeBenchService(data_dir, observe=lambda: observed.append(1) or {"training": len(observed) == 3,
                                                                              "knowledge": False})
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


def test_the_32_bit_loss_is_the_runs_own_validation_loss_on_the_cpu(made, trained_run, trained_lab):
    saved, _ = made
    measured = saved["quality"][trained_run["id"]]
    check = measured["recorded_check"]
    assert check["evaluated_on"] == "cpu" and check["within"], check
    assert measured["variants"]["f32"]["chunked"] is False
    from modellab.training.environment import read_environment

    environment = read_environment(trained_lab.data_dir, trained_run["id"])
    import platform

    # A run made through the routes records its environment, so on the Mac where it was
    # measured the exact rule applies and is tested here, not skipped.
    assert environment is not None
    if (platform.system(), platform.machine()) == quality.THREADS_MEASURED_ON:
        assert quality.environment_matches(environment, 1)
    if quality.environment_matches(environment, 1):
        # The same build adds the same numbers in the same order: the match is exact.
        assert check["environment_matches"] is True
        assert check["tolerance"] == quality.CPU_TOLERANCE == 0.0
        assert check["difference"] == 0.0 and check["tolerance_basis"].startswith("exact"), check
        assert measured["variants"]["f32"]["held_back_loss"] == trained_run["last_val_loss"]
    else:
        # Another thread count on a platform where that was not measured (GitHub's Linux runner).
        assert check["environment_matches"] is False
        assert check["tolerance"] == quality.UNMEASURED_TOLERANCE and check["tolerance_basis"].startswith("not")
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
    folder = store.root(trained_lab.data_dir) / saved["id"]
    assert entry["disk_bytes"] == sum(path.stat().st_size for path in folder.iterdir())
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
    monkeypatch.setattr(bench, "is_private", lambda run: True)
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


# ---------------------------------------------------------------- phase 2: the cold-start ladder

RUNGS = ("bytes_received_ms", "model_built_ms", "first_token_ms", "rebuilt_ms", "first_token_again_ms")


def test_every_variant_has_its_ladder_with_every_repetition_in_order_and_the_load_recorded(made):
    # Timings are never compared with fixed bounds (machines differ): only their
    # structure, their order and that the conditions were recorded.
    saved, _ = made
    assert saved["settings"]["device"] == "cpu" and saved["settings"]["quality_device"] == "cpu"
    assert saved["settings"]["repetitions"] == bench.REPETITIONS == 3
    assert saved["settings"]["warm_replies"] == bench.WARM_REPLIES == 5
    for row in saved["variants"]:
        if not row["available"]:
            assert "timing" not in row
            continue
        timing = row["timing"]
        assert timing["device"] == "cpu" and timing["work_limit_seconds"] > bench.TIMING_BASE_SECONDS, row["id"]
        assert [rep["repetition"] for rep in timing["repetitions"]] == list(range(1, bench.REPETITIONS + 1))
        for rep in timing["repetitions"]:
            assert rep["file_read_ms"] >= 0 and rep["new_process_ms"] > 0
            assert all(rep[rung] >= 0 for rung in RUNGS + ("rebuild_and_first_token_ms",))
            marks = rep["marks"]
            ends = [marks["ready"], *(marks[rung] for rung in RUNGS), marks["warm_replies_ms"]]
            assert ends == sorted(ends) and len(set(ends)) == len(ends), (row["id"], marks)
            # The loaded process is a sum of two measurements, and says so.
            loaded = rep["loaded_process_ms"]
            assert loaded["value"] == rep["file_read_ms"] + rep["rebuild_and_first_token_ms"]
            assert loaded["sum_of"] == ["file_read_ms", "rebuild_and_first_token_ms"]
            assert loaded["label"] == bench.LOADED
            assert rep["rebuild_and_first_token_ms"] >= rep["rebuilt_ms"] + rep["first_token_again_ms"] - 1e-6
            assert set(rep["cpu_ms"]) == set(RUNGS) | {"rebuild_and_first_token_ms"}
            assert len(rep["warm"]) == bench.WARM_REPLIES
            for reply in rep["warm"]:
                assert reply["tokens"] == bench.MAX_NEW_TOKENS and reply["first_token_ms"] > 0
                assert reply["later_tokens_per_second"] == pytest.approx(
                    (reply["tokens"] - 1) / (reply["later_tokens_ms"] / 1000))
            for load in (rep["load_before"], rep["load_after"]):
                assert isinstance(load, list) and len(load) == 3 and all(value >= 0 for value in load)
            assert rep["threads"] == 1


def test_memory_is_read_in_the_right_unit_for_this_platform(made):
    saved, _ = made
    for row in saved["variants"]:
        for rep in row.get("timing", {}).get("repetitions", []):
            memory = rep["memory"]
            peak = memory["max_rss"]
            if sys.platform == "darwin":
                assert peak["unit"] == "bytes" and peak["bytes"] == peak["ru_maxrss"]
            else:
                assert peak["unit"] == "KiB" and peak["bytes"] == 1024 * peak["ru_maxrss"]
            # The peak is at least what was resident after the build (both in bytes).
            assert peak["bytes"] >= memory["rss_after_build_bytes"] > 0
            assert memory["mps"] is None


def test_the_bench_records_the_conditions_and_what_else_was_working(made):
    saved, _ = made
    conditions = saved["conditions"]
    assert conditions["overlap"] == {"training": True, "knowledge": False}  # seen at the third stage only
    assert conditions["cpu_count"] == os.cpu_count() and conditions["python"] and conditions["machine"]
    assert isinstance(conditions["load_before"], list) and isinstance(conditions["load_after"], list)


def test_every_file_is_within_the_plan_shown_before_start(made, trained_lab):
    saved, _ = made
    planned = 0
    for run in saved["runs"]:
        for row in run["variants"]:
            if "file_bytes" in row:
                assert row["file_bytes"] <= row["at_most_bytes"], (run["run_id"], row["id"])
                planned += row["at_most_bytes"]
    assert saved["planned_bytes"] == planned
    shown = bench.plan(trained_lab.data_dir, [run["run_id"] for run in saved["runs"]])
    assert shown["at_most_bytes"] == planned and shown["fits"] and shown["reason"] is None


def test_a_timing_child_is_one_new_process_and_refuses_what_it_cannot_run(monkeypatch):
    from modellab.model.gpt import GPT, GPTConfig

    config = GPTConfig(vocab_size=11, n_layer=1, n_head=1, n_embd=8, block_size=16, dropout=0.0)
    torch.manual_seed(0)
    model = GPT(config).eval()
    files = {"f32": variants.make_file(model, "f32", {})[0]}

    class Held:
        def read(self, name):
            return files[name]

    starts = []
    spawn = host.subprocess.Popen

    def counted(*args, **kwargs):
        starts.append(args[0])
        return spawn(*args, **kwargs)

    monkeypatch.setattr(host.subprocess, "Popen", counted)
    request = {"mode": "timing", "variant": "f32", "engine": None,
               "config": {field: getattr(config, field) for field in bench.CONFIG_FIELDS}, "prompt": [1, 2, 3],
               "max_new_tokens": 4, "threads": 1, "device": "cpu", "warm_replies": 2}
    measured = host.run_timing(request, Held(), "f32", check_stop=lambda: None, timeout=120)
    assert len(starts) == 1 and measured["child"]["mode"] == "timing" and len(measured["child"]["warm"]) == 2
    for refused, code in (({**request, "variant": "int8-dynamic", "device": "mps"}, "edge_no_device"),
                          ({**request, "device": "cuda"}, "edge_request"),
                          ({**request, "warm_replies": 0}, "edge_request"),
                          ({**request, "max_new_tokens": 1}, "edge_request")):
        with pytest.raises(LabError) as error:
            host.run_child(refused, b"", files["f32"], b"", check_stop=lambda: None, timeout=120)
        assert error.value.code == code, refused
    # A timing request carries no reference file and no windows.
    with pytest.raises(LabError) as error:
        host.run_child(request, files["f32"], files["f32"], b"", check_stop=lambda: None, timeout=120)
    assert error.value.code == "edge_request"


@needs_mps
def test_on_mps_the_ladder_records_pytorchs_memory_and_leaves_8_bit_compute_out(trained_run, trained_lab, monkeypatch):
    monkeypatch.setattr(bench, "REPETITIONS", 1)
    monkeypatch.setattr(bench, "WARM_REPLIES", 1)
    saved = bench.make_bench(trained_lab.data_dir, {"run_ids": [trained_run["id"]], "device": "mps"}, new_job())
    assert saved["settings"]["device"] == "mps"
    for row in saved["variants"]:
        if not row["available"]:
            continue
        if row["id"] == "int8-dynamic":
            assert row["timing"] == {"device": "mps", "unavailable": bench.NOT_ON_MPS}
            continue
        (rep,) = row["timing"]["repetitions"]
        mps = rep["memory"]["mps"]
        assert mps["current_allocated_bytes"] > 0 and mps["driver_allocated_bytes"] > 0, row["id"]


def test_without_mps_a_bench_on_mps_is_refused_before_anything_runs(monkeypatch):
    monkeypatch.setattr(bench, "devices", lambda: ["cpu"])
    with pytest.raises(LabError) as refused:
        bench.check_body({"run_ids": ["a"], "device": "mps"})
    assert refused.value.code == "edge_device_unavailable"
    with pytest.raises(LabError) as bad:
        bench.check_body({"run_ids": ["a"], "device": "cuda"})
    assert bad.value.code == "edge_bad_request"


def test_the_tolerance_is_exact_on_the_same_device_and_measured_elsewhere():
    exact, basis = quality.tolerance_for("cpu", False, 3.0)
    assert exact == 0.0 and basis.startswith("exact")
    chunked, basis = quality.tolerance_for("cpu", True, 3.0)
    assert chunked == pytest.approx(4 * 2.0**-23 * 3.0) and basis.startswith("measured")
    mps, basis = quality.tolerance_for("mps", False, 3.0)
    # About 1.4e-6 at a loss of 3: a fault of 1e-5 (one wrong window in 640) is found.
    assert 1e-6 < mps < 1e-5 and basis.startswith("measured")
    for unmeasured in ("cuda", None):
        assert quality.tolerance_for(unmeasured, False, 3.0) == (
            quality.UNMEASURED_TOLERANCE, "not measured: no difference was measured for this device")


def test_the_work_limits_grow_with_the_cost_of_attention_not_only_parameters():
    from modellab.model.gpt import GPTConfig

    def limit(heads, width, context, variant="bf16"):
        config = GPTConfig(vocab_size=58, n_layer=4, n_head=heads, n_embd=width, block_size=context, dropout=0.0)
        return bench.quality_limit(variant, config, 12 * 4 * width * width, 20 * 8 * context, context)

    # The same parameters and positions: more heads, and a longer context, cost more.
    assert limit(8, 32, 1024) > limit(4, 32, 1024) > limit(1, 32, 1024)
    base = bench.QUALITY_BASE_SECONDS
    assert (limit(4, 32, 1024) - base) / 1024 > (limit(4, 32, 64) - base) / 64
    assert set(bench.QUALITY_RATE) == {variant.id for variant in variants.VARIANTS}
    config = GPTConfig(vocab_size=58, n_layer=2, n_head=2, n_embd=64, block_size=64, dropout=0.0)
    assert bench.timing_limit("f32", config, 107_904, 32, "mps") > bench.timing_limit("f32", config, 107_904, 32, "cpu")


# ---------------------------------------------------------------- review of phase 2 (26 December 2026)

def _environment(**changes):
    import platform

    here = {"torch_version": torch.__version__, "operating_system": platform.system(),
            "machine": platform.machine(), "threads": 6}
    return {**here, **changes}


def test_exact_is_required_only_where_the_run_was_evaluated_with_this_build():
    import platform

    on_measured_mac = (platform.system(), platform.machine()) == ("Darwin", "arm64")
    assert quality.environment_matches(_environment(threads=1), 1)
    # Another PyTorch, operating system or processor type adds in another order: not measured.
    for changed in ({"torch_version": "0.0.0"}, {"operating_system": "Plan 9"}, {"machine": "sparc"}):
        assert not quality.environment_matches(_environment(**changed), 1), changed
    assert not quality.environment_matches(None, 1)
    # Another thread count was measured to give the same sums on the owner's Mac only.
    assert quality.environment_matches(_environment(threads=6), 1) is on_measured_mac
    tolerance, basis = quality.tolerance_for("cpu", False, 3.0, environment_matches=False)
    assert tolerance == quality.UNMEASURED_TOLERANCE and basis.startswith("not measured")
    tolerance, basis = quality.tolerance_for("mps", False, 3.0, environment_matches=False)
    assert tolerance == quality.UNMEASURED_TOLERANCE and basis.startswith("not measured")


def test_exact_is_required_only_at_a_thread_count_measured_to_add_in_the_same_order():
    """Phase 6's real bench: a Small run the lab trained at 6 threads (the lab's default on a
    12-core Mac), checked by the bench's child at 1, differed from its record by 1.2e-8 of a
    loss of 1.98, so exact holds only at the counts measured (1, 4 and 8) or the child's own."""
    import platform

    on_measured_mac = (platform.system(), platform.machine()) == quality.THREADS_MEASURED_ON
    assert quality.exact_threads(_environment(threads=1), 1)
    assert not quality.exact_threads(_environment(threads=6), 1)
    for measured in quality.THREADS_MEASURED:
        assert quality.exact_threads(_environment(threads=measured), 1) is (measured == 1 or on_measured_mac)
    tolerance, basis = quality.tolerance_for("cpu", False, 1.98, exact=False)
    # Every batch's loss one or two float32 steps off: about 20 times the 1.19e-8 measured,
    # and a quarter of the bound for chunks and MPS (review of phase 6).
    assert tolerance == pytest.approx(2.0**-23 * 1.98) and 1.19e-8 * 10 < tolerance < 3e-7
    assert tolerance == pytest.approx(quality.tolerance_for("cpu", True, 1.98)[0] / 4)
    assert basis.startswith("measured") and "another thread count" in basis and "1.2e-8" in basis
    assert quality.tolerance_for("cpu", False, 1.98, exact=True)[0] == 0.0


def test_planted_export_faults_are_found_at_another_thread_count(trained_run, trained_lab):
    """The bound at another thread count still finds a fault in the 32-bit model that moves its
    loss by more than summation order does (review of phase 6). Each fault is planted in the
    trained run's model and measured as the bench's child measures it, at one thread; the
    faults chosen move the loss by tens of times the bound or more on the owner's Mac, so they
    are found wherever the run was trained."""
    import copy

    from modellab.edge import worker

    runs = RunStore(trained_lab.data_dir)
    run, _, adapter, _ = bench._open(runs, trained_run["id"], None, False)
    held, _, _ = quality.open_held_back(trained_lab.data_dir, run)
    windows = torch.from_numpy(held.windows.astype("int64"))
    model = adapter.model.eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def loss(of):
            return worker._measure(of, of, windows, of.config.vocab_size)["held_back_loss"]

        recorded = loss(model)
        tolerance, _ = quality.tolerance_for("cpu", False, recorded, exact=False)

        def planted(change):
            faulty = copy.deepcopy(model)
            with torch.no_grad():
                change(faulty)
            return abs(loss(faulty) - recorded)

        def zero_largest(name):
            def change(faulty):
                weight = dict(faulty.named_parameters())[name]
                weight.view(-1)[weight.abs().argmax()] = 0.0
            return change

        def epsilon(value):
            def change(faulty):
                for module in faulty.modules():
                    if isinstance(module, torch.nn.LayerNorm):
                        module.eps = value
            return change

        faults = {"the largest weight of the first attention output set to 0": zero_largest("blocks.0.attn.proj.weight"),
                  "the largest weight of the first MLP output set to 0": zero_largest("blocks.0.mlp.proj.weight"),
                  "every layer norm's epsilon 1e-6 instead of 1e-5": epsilon(1e-6),
                  "every layer norm's epsilon 1e-4 instead of 1e-5": epsilon(1e-4)}
        for fault, change in faults.items():
            assert planted(change) > tolerance, fault
    finally:
        torch.set_num_threads(threads)


def test_every_repetition_records_what_else_was_working_around_it(made):
    saved, _ = made
    for row in saved["variants"]:
        for rep in row.get("timing", {}).get("repetitions", []):
            assert set(rep["overlap"]) == {"before", "after"}
            for seen in rep["overlap"].values():
                assert set(seen) == {"training", "knowledge"} and all(isinstance(v, bool) for v in seen.values())


def test_what_the_model_added_leaves_out_the_file_bytes_the_child_holds(made):
    saved, _ = made
    for row in saved["variants"]:
        for rep in row.get("timing", {}).get("repetitions", []):
            memory = rep["memory"]
            # Resident memory is what the system keeps in memory, not what the process asked for:
            # under memory pressure it can fall between two readings (review of phase 6, a
            # Python 3.13 run at a load average of 87: 220,610,560 bytes after the imports, then
            # 213,958,656 after receiving the file), so only that each reading was taken is checked.
            assert memory["rss_after_imports_bytes"] > 0 and memory["rss_after_receiving_bytes"] > 0
            assert memory["model_added_bytes"] == memory["rss_after_build_bytes"] - memory["rss_after_receiving_bytes"]


def test_a_failed_timing_child_is_recorded_and_a_stop_during_the_ladder_keeps_nothing(trained_run, trained_lab,
                                                                                     monkeypatch):
    original = host.run_child

    def failing(request, *args, **kwargs):
        if request["mode"] == "timing" and request["variant"] == "f16":
            raise protocol.failure("edge_failed")
        return original(request, *args, **kwargs)

    monkeypatch.setattr(bench, "REPETITIONS", 1)
    monkeypatch.setattr(bench, "WARM_REPLIES", 1)
    monkeypatch.setattr(host, "run_child", failing)
    saved = bench.make_bench(trained_lab.data_dir, {"run_ids": [trained_run["id"]]}, new_job())
    rows = {row["id"]: row for row in saved["variants"]}
    assert rows["f16"]["timing"]["code"] == "edge_failed" and rows["f16"]["timing"]["repetitions"] == []
    assert len(rows["f32"]["timing"]["repetitions"]) == 1
    shutil.rmtree(store.root(trained_lab.data_dir) / saved["id"])

    job = new_job()

    def stopping(request, *args, **kwargs):
        if request["mode"] == "timing":
            job.stop.set()
        return original(request, *args, **kwargs)

    monkeypatch.setattr(host, "run_child", stopping)
    with pytest.raises(FitCancelled):
        bench.make_bench(trained_lab.data_dir, {"run_ids": [trained_run["id"]]}, job)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in store.root(trained_lab.data_dir).iterdir())
