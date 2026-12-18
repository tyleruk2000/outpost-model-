"""Hardware metrics: what the machine is doing while a run trains, recorded and served.

Every probe is tested on the CPU with doubles standing in for Apple's GPU, NVIDIA's
GPU and `nvidia-smi`.
"""

import errno
import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest
import torch
from conftest import TEST_HOSTS
from fastapi.testclient import TestClient
from test_queue import GateKind
from test_runs_api import get_run, record_events, sample_config, start, wait_for, wait_for_status

from modellab import hardware
from modellab.app import create_app
from modellab.kinds import registry
from modellab.kinds.base import TrainContext
from modellab.training.runs import RunStore

SAMPLE_KEYS = {
    "t",
    "cpu_percent",
    "threads",
    "torch_threads",
    "logical_cores",
    "physical_cores",
    "rss_bytes",
    "system_free_bytes",
    "system_total_bytes",
    "gpu",
    "disk_free_bytes",
}
GPU_KEYS = {"kind", "allocated_bytes", "reserved_bytes", "utilisation", "temperature_c", "total_bytes"}


@pytest.fixture
def quick(monkeypatch):
    """Samples every 20 ms and the run folder measured every 50 ms, so a short run has many."""
    monkeypatch.setattr(hardware, "SAMPLE_SECONDS", 0.02)
    monkeypatch.setattr(hardware, "SIZE_SECONDS", 0.05)


def hardware_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name.startswith("hardware-")]


def no_sampler_left() -> bool:
    return wait_for(lambda: not hardware_threads(), timeout=5)


def read_rows(data_dir: Path, run_id: str, name: str) -> list[dict]:
    path = data_dir / "runs" / run_id / name
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# One sample


def test_a_cpu_sample_has_every_key_with_sensible_values_and_no_gpu(tmp_path):
    hardware.sample("cpu", tmp_path)
    time.sleep(0.15)
    sample = hardware.sample("cpu", tmp_path)
    assert set(sample) == SAMPLE_KEYS
    assert sample["gpu"] is None
    assert abs(sample["t"] - time.time()) < 5
    assert isinstance(sample["cpu_percent"], float) and 0 <= sample["cpu_percent"] <= 100
    assert isinstance(sample["threads"], int) and sample["threads"] >= 1
    assert sample["torch_threads"] == torch.get_num_threads()
    assert 1 <= sample["physical_cores"] <= sample["logical_cores"]
    assert isinstance(sample["rss_bytes"], int) and sample["rss_bytes"] > 0
    assert 0 < sample["system_free_bytes"] <= sample["system_total_bytes"]
    assert isinstance(sample["disk_free_bytes"], int) and sample["disk_free_bytes"] > 0
    # Plain JSON: it is written to a file and sent to the browser as it is.
    json.dumps(sample, allow_nan=False)


@pytest.mark.parametrize(
    "probe, fields",
    [
        ("_cpu_percent", ["cpu_percent"]),
        ("_threads", ["threads"]),
        ("_cores", ["logical_cores", "physical_cores"]),
        ("_rss", ["rss_bytes"]),
        ("_system_memory", ["system_free_bytes", "system_total_bytes"]),
        ("_disk_free", ["disk_free_bytes"]),
    ],
)
def test_a_probe_that_raises_gives_null_for_its_fields_only(tmp_path, monkeypatch, probe, fields):
    def broken(*args):
        raise OSError("not on this machine")

    monkeypatch.setattr(hardware, probe, broken)
    monkeypatch.setattr(hardware, "MIN_CPU_SECONDS", 0.0)
    sample = hardware.sample("cpu", tmp_path)
    assert set(sample) == SAMPLE_KEYS
    for name in SAMPLE_KEYS - {"gpu"}:
        if name in fields:
            assert sample[name] is None
        else:
            assert sample[name] is not None


def test_an_apple_gpu_reports_its_memory_and_says_where_to_see_how_busy_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 300_000_000)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 500_000_000)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 12_000_000_000)
    gpu = hardware.sample("mps", tmp_path)["gpu"]
    assert set(gpu) == GPU_KEYS | {"note"}
    assert gpu["kind"] == "mps"
    assert (gpu["allocated_bytes"], gpu["reserved_bytes"], gpu["total_bytes"]) == (300_000_000, 500_000_000, 12_000_000_000)
    assert gpu["utilisation"] is None and gpu["temperature_c"] is None
    assert "no way to ask how busy" in gpu["note"] and "Activity Monitor" in gpu["note"]


def test_an_apple_gpu_probe_that_raises_gives_null(tmp_path, monkeypatch):
    def broken():
        raise RuntimeError("MPS backend is not available")

    monkeypatch.setattr(torch.mps, "current_allocated_memory", broken)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", broken)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", broken)
    gpu = hardware.sample("mps", tmp_path)["gpu"]
    assert gpu["kind"] == "mps"
    assert gpu["allocated_bytes"] is None and gpu["reserved_bytes"] is None and gpu["total_bytes"] is None


class FakeCudaProperties:
    total_memory = 24_000_000_000
    uuid = "6a4b0f40-0000-1111-2222-333344445555"


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index=None: 1_000_000_000)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=None: 2_000_000_000)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index=None: FakeCudaProperties())


def fake_nvidia_smi(tmp_path: Path, body: str) -> Path:
    """A stand-in `nvidia-smi`: a shell script that records each call and runs `body`."""
    script = tmp_path / "bin" / "nvidia-smi"
    script.parent.mkdir(exist_ok=True)
    script.write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/calls"\n{body}\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def smi_calls(tmp_path: Path) -> list[str]:
    calls = tmp_path / "calls"
    return calls.read_text(encoding="utf-8").splitlines() if calls.is_file() else []


def test_an_nvidia_gpu_reports_memory_from_torch_and_use_and_heat_from_nvidia_smi(tmp_path, monkeypatch, fake_cuda):
    script = fake_nvidia_smi(tmp_path, 'echo "37, 64"')
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: str(script))
    gpu = hardware.Machine().sample("cuda", tmp_path)["gpu"]
    assert set(gpu) == GPU_KEYS
    assert gpu["kind"] == "cuda"
    assert (gpu["allocated_bytes"], gpu["reserved_bytes"], gpu["total_bytes"]) == (1_000_000_000, 2_000_000_000, 24_000_000_000)
    assert (gpu["utilisation"], gpu["temperature_c"]) == (37.0, 64.0)
    # The card is named by its UUID, which is the same in CUDA's numbering and nvidia-smi's.
    [call] = smi_calls(tmp_path)
    assert "--id=GPU-6a4b0f40-0000-1111-2222-333344445555" in call


def test_nvidia_smi_is_asked_at_most_every_two_seconds(tmp_path, monkeypatch, fake_cuda):
    script = fake_nvidia_smi(tmp_path, 'echo "37, 64"')
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: str(script))
    machine = hardware.Machine()
    first = machine.sample("cuda", tmp_path)["gpu"]
    second = machine.sample("cuda", tmp_path)["gpu"]
    assert len(smi_calls(tmp_path)) == 1
    # The answer is reused meanwhile, not dropped.
    assert second["utilisation"] == first["utilisation"] == 37.0


@pytest.mark.parametrize("body", ['echo "[N/A], [N/A]"', "exit 9", 'echo "not, numbers, at all"', ""])
def test_nvidia_smi_answers_it_cannot_read_give_null_without_failing(tmp_path, monkeypatch, fake_cuda, body):
    script = fake_nvidia_smi(tmp_path, body)
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: str(script))
    gpu = hardware.Machine().sample("cuda", tmp_path)["gpu"]
    assert gpu["utilisation"] is None and gpu["temperature_c"] is None
    assert gpu["allocated_bytes"] == 1_000_000_000


def test_without_nvidia_smi_the_memory_is_still_reported(tmp_path, monkeypatch, fake_cuda):
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: None)
    gpu = hardware.Machine().sample("cuda", tmp_path)["gpu"]
    assert gpu["allocated_bytes"] == 1_000_000_000
    assert gpu["utilisation"] is None and gpu["temperature_c"] is None


def test_a_hung_nvidia_smi_is_given_up_on_within_its_time_limit(tmp_path, monkeypatch, fake_cuda):
    script = fake_nvidia_smi(tmp_path, "sleep 5")
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: str(script))
    monkeypatch.setattr(hardware, "NVIDIA_SMI_TIMEOUT", 0.2)
    began = time.monotonic()
    gpu = hardware.Machine().sample("cuda", tmp_path)["gpu"]
    assert time.monotonic() - began < 2
    assert gpu["utilisation"] is None


def test_nvidia_smi_is_only_used_from_an_absolute_path(tmp_path, monkeypatch):
    fake_nvidia_smi(tmp_path, 'echo "1, 2"')
    hardware._find_nvidia_smi.cache_clear()
    try:
        # A relative entry on the search path (the current folder) is never used.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", "bin")
        assert hardware._find_nvidia_smi() is None
        hardware._find_nvidia_smi.cache_clear()
        monkeypatch.setenv("PATH", str(tmp_path / "bin"))
        assert hardware._find_nvidia_smi() == str(tmp_path / "bin" / "nvidia-smi")
    finally:
        hardware._find_nvidia_smi.cache_clear()


def test_a_gpu_that_cannot_be_read_at_all_gives_null_fields(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no CUDA here")

    for name in ("current_device", "memory_allocated", "memory_reserved", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, broken)
    monkeypatch.setattr(hardware, "_find_nvidia_smi", lambda: None)
    gpu = hardware.sample("cuda", tmp_path)["gpu"]
    assert gpu["kind"] == "cuda"
    assert all(gpu[name] is None for name in GPU_KEYS - {"kind"})


def test_a_processor_share_over_a_moment_is_not_reported_as_zero(tmp_path):
    machine = hardware.Machine()
    # Made just now: too short a time to measure a share over.
    assert machine.sample("cpu", tmp_path)["cpu_percent"] is None
    time.sleep(0.15)
    assert isinstance(machine.sample("cpu", tmp_path)["cpu_percent"], float)


# The sampler on its own


def test_the_sampler_writes_rows_with_the_current_step_and_measures_the_folder_less_often(tmp_path, quick):
    rows: list[dict] = []
    step = {"now": 0}
    (tmp_path / "file").write_bytes(b"x" * 1000)
    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: step["now"], rows.append)
    sampler.start()
    for now in range(1, 6):
        time.sleep(0.03)
        step["now"] = now
    time.sleep(0.1)
    sampler.stop()
    assert not hardware_threads()
    assert len(rows) >= 5
    assert all(row["type"] == "run.hardware" and row["run_id"] == "abc" for row in rows)
    # Seconds since the session started, on a clock that never steps back.
    elapsed = [row["elapsed_s"] for row in rows]
    assert elapsed[0] == 0 and elapsed == sorted(elapsed)
    # One session, named on every row.
    assert {row["session"] for row in rows} == {sampler.session}
    assert SAMPLE_KEYS <= set(rows[0])
    steps = [row["step"] for row in rows]
    assert steps == sorted(steps) and steps[0] == 0 and steps[-1] == 5
    sized = [row for row in rows if "run_bytes" in row]
    # The first row measures the folder; later ones only every `SIZE_SECONDS`.
    assert "run_bytes" in rows[0] and rows[0]["run_bytes"] >= 1000
    assert 1 <= len(sized) < len(rows)
    assert sampler.latest == rows[-1]


def test_the_folder_walk_tolerates_files_appearing_and_vanishing(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    (folder / "checkpoints").mkdir(parents=True)
    (folder / "checkpoints" / "step_1.pt").write_bytes(b"x" * 10)
    real_scandir = os.scandir

    def scandir_that_loses_a_file(path):
        entries = list(real_scandir(path))
        # Deleted between being listed and being measured, as a save's rename does.
        for entry in entries:
            if entry.name == "step_1.pt":
                os.remove(entry.path)
        return iter(entries)

    monkeypatch.setattr(os, "scandir", scandir_that_loses_a_file)
    assert hardware.folder_bytes(folder) == 0
    assert hardware.folder_bytes(tmp_path / "gone") == 0


def test_a_sampler_whose_writes_fail_carries_on_and_logs_each_kind_of_failure_once(tmp_path, quick, caplog):
    calls = []

    def record(row: dict) -> None:
        calls.append(row)
        raise (OSError("disk full") if len(calls) % 2 else ValueError("not JSON"))

    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: 0, record)
    with caplog.at_level("ERROR", logger="modellab.hardware"):
        sampler.start()
        wait_for(lambda: len(calls) >= 6, timeout=5)
        sampler.stop()
    assert not hardware_threads()
    logged = [record.exc_info[0].__name__ for record in caplog.records if record.exc_info]
    assert sorted(logged) == ["OSError", "ValueError"]


def test_stopping_takes_one_last_sample_with_the_folder_so_a_short_run_has_its_end(tmp_path):
    # A run shorter than the interval used to keep only its step-0 sample, so its
    # memory, disk and folder charts had one point. Stopping now records the end.
    rows: list[dict] = []
    step = {"now": 0}
    (tmp_path / "file").write_bytes(b"x" * 1000)
    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: step["now"], rows.append)
    sampler.start()
    wait_for(lambda: len(rows) == 1, timeout=5)
    step["now"] = 24
    (tmp_path / "checkpoint").write_bytes(b"x" * 5000)
    sampler.stop()
    sampler.stop()
    assert not hardware_threads()
    assert [row["step"] for row in rows] == [0, 24]
    assert rows[0]["run_bytes"] >= 1000 and rows[1]["run_bytes"] >= 6000
    assert rows[1]["session"] == sampler.session and sampler.latest == rows[1]


def test_a_sampler_stopped_before_it_started_records_nothing(tmp_path):
    rows: list[dict] = []
    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: 0, rows.append)
    sampler.stop()
    sampler.start()
    sampler.stop()
    assert rows == []


def test_stopping_a_sampler_twice_or_before_it_starts_is_harmless(tmp_path):
    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: 0, lambda row: None)
    sampler.stop()
    sampler.start()
    sampler.stop()
    sampler.stop()
    assert not hardware_threads()


@pytest.mark.serial
def test_sampling_costs_under_one_percent_of_its_interval(tmp_path):
    # Each sample's own time, measured by the sampler, against the real interval of
    # two seconds: under 1% of the time, so a run is never slowed by being watched.
    for index in range(50):
        (tmp_path / f"file{index}").write_bytes(b"x" * 100)
    sampler = hardware.HardwareSampler("abc", "cpu", tmp_path, lambda: 0, lambda row: None)
    for _ in range(20):
        sampler.take_sample()
    assert sampler.samples == 20
    assert sampler.seconds_per_sample < 0.01 * hardware.DEFAULT_SAMPLE_SECONDS


# The low-disk guard


def test_the_low_disk_guard_warns_once_below_three_checkpoints_and_stops_once_below_two():
    # The stop saves one more checkpoint, which must fit with one to spare.
    warned, stopped = [], []
    guard = hardware.LowDiskGuard(lambda: 100, lambda free, size: warned.append(free), lambda free, size: stopped.append(free))
    for free in (1000, 300, 299, 250, 299, 200):
        guard.check({"disk_free_bytes": free})
    assert warned == [299] and stopped == []
    for free in (199, 150, 10):
        guard.check({"disk_free_bytes": free})
    assert stopped == [199]


def test_the_low_disk_guard_does_nothing_without_a_size_or_a_reading():
    calls = []
    guard = hardware.LowDiskGuard(lambda: None, lambda *a: calls.append(a), lambda *a: calls.append(a))
    guard.check({"disk_free_bytes": 0})
    guard = hardware.LowDiskGuard(lambda: 100, lambda *a: calls.append(a), lambda *a: calls.append(a))
    guard.check({"disk_free_bytes": None})
    assert calls == []


def test_a_low_disk_guard_that_jumps_straight_below_two_checkpoints_warns_and_stops():
    warned, stopped = [], []
    guard = hardware.LowDiskGuard(lambda: 100, lambda *a: warned.append(a), lambda *a: stopped.append(a))
    guard.check({"disk_free_bytes": 5})
    assert len(warned) == 1 and len(stopped) == 1


# Thinning and the summary


def test_thinning_keeps_at_most_the_limit_and_both_ends():
    rows = [{"step": index, "t": float(index)} for index in range(5000)]
    for row in rows[::15]:
        row["run_bytes"] = row["step"]
    thinned = hardware.thin(rows, 2000)
    assert len(thinned) <= 2000
    assert thinned[0] is rows[0] and thinned[-1] is rows[-1]
    assert [row["step"] for row in thinned] == sorted(row["step"] for row in thinned)
    # The run folder's measurements are kept too, not thinned away by chance.
    assert sum("run_bytes" in row for row in thinned) >= 300
    short = rows[:10]
    assert hardware.thin(short, 2000) == short


def test_thinning_keeps_every_memory_peak_and_dip():
    rows = [{"step": index, "rss_bytes": 1000, "gpu": {"allocated_bytes": 50}} for index in range(9000)]
    for row in rows[::15]:
        row["run_bytes"] = 1
    rows[4321]["rss_bytes"] = 99_999  # one spike, in the middle of a run of neighbours
    rows[4322]["gpu"] = {"allocated_bytes": 7777}
    rows[4500]["rss_bytes"] = 1  # one dip
    rows[30]["rss_bytes"] = 123_456  # the peak in a row that measured the folder
    thinned = hardware.thin(rows, 2000)
    assert len(thinned) <= 2000
    kept = {row["step"] for row in thinned}
    assert {30, 4321, 4322, 4500} <= kept
    assert max(row["rss_bytes"] for row in thinned) == 123_456


@pytest.mark.parametrize("memory", [None, 1000], ids=["unread", "flat"])
def test_thinning_keeps_points_spread_evenly_when_memory_says_nothing(memory):
    rows = [{"step": index, "rss_bytes": memory, "gpu": None} for index in range(9000)]
    thinned = hardware.thin(rows, 2000)
    assert 1000 <= len(thinned) <= 2000
    steps = [row["step"] for row in thinned]
    gaps = [later - earlier for earlier, later in zip(steps, steps[1:], strict=False)]
    # No stretch of the run is left bare: the widest gap is a bucket's width or so.
    assert max(gaps) <= 2 * 9000 / len(thinned)


def test_the_summary_takes_peaks_and_the_mean_speed():
    rows = [
        {"rss_bytes": 100, "gpu": None},
        {"rss_bytes": 300, "gpu": {"allocated_bytes": 50}},
        {"rss_bytes": None, "gpu": {"allocated_bytes": None}},
        {"rss_bytes": 200, "gpu": {"allocated_bytes": 70}},
    ]
    steps = [{"type": "run.step", "tokens_per_s": 100.0}, {"type": "run.step", "tokens_per_s": 300.0}]
    summary = hardware.summarise(rows, steps, "cuda", 12.5)
    assert summary == {
        "peak_rss_bytes": 300,
        "peak_gpu_bytes": 70,
        # Total tokens over total step time: two equal batches at 100 and 300 tokens/s.
        "mean_tokens_per_s": 150.0,
        "duration_s": 12.5,
        "device": "cuda",
    }
    empty = hardware.summarise([], [], "cpu", 0.0)
    assert empty["peak_rss_bytes"] is None and empty["peak_gpu_bytes"] is None and empty["mean_tokens_per_s"] is None


# With the worker and the routes


@pytest.fixture
def gate():
    kind = GateKind()
    registry.register(kind)
    yield kind
    kind.open_all()
    registry.unregister(kind.id)


def post_gate(lab, label: str = "run", **config) -> dict:
    response = lab.client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "device": "cpu", "label": label, **config}})
    assert response.status_code == 200, response.json()
    return response.json()


def test_a_run_records_hardware_rows_apart_from_its_metrics_and_a_summary_at_the_end(lab, quick):
    events = record_events(lab.app.state.bus)
    run = start(lab, sample_config(lab, steps=40))
    finished = wait_for_status(lab.client, run["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    no_sampler_left()

    rows = read_rows(lab.data_dir, run["id"], "hardware.jsonl")
    assert rows and all(row["type"] == "run.hardware" for row in rows)
    steps = [row["step"] for row in rows]
    assert steps == sorted(steps)
    assert all(SAMPLE_KEYS <= set(row) for row in rows)
    assert "run_bytes" in rows[0]
    # Kept out of the metrics, which the charts and the losses read.
    assert all(row["type"] != "run.hardware" for row in read_rows(lab.data_dir, run["id"], "metrics.jsonl"))
    assert any(event["type"] == "run.hardware" and event["run_id"] == run["id"] for event in events)

    summary = finished["hardware_summary"]
    assert set(summary) == {"peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s", "duration_s", "device", "session"}
    # The session counted is the one whose rows the run has.
    assert summary["session"] == rows[-1]["session"]
    assert summary["device"] == "cpu" and summary["peak_gpu_bytes"] is None
    assert summary["peak_rss_bytes"] == max(row["rss_bytes"] for row in rows)
    assert summary["mean_tokens_per_s"] > 0 and summary["duration_s"] > 0

    served = lab.client.get(f"/api/runs/{run['id']}/hardware").json()
    assert served == rows


def test_the_sampler_stops_when_a_run_finishes_is_stopped_or_fails(lab, gate, quick):
    finished = post_gate(lab, "finishes")
    wait_for(lambda: len(hardware_threads()) == 1, timeout=5)
    gate.open(finished["id"])
    wait_for_status(lab.client, finished["id"], "finished")
    no_sampler_left()

    stopped = post_gate(lab, "stopped")
    wait_for(lambda: len(hardware_threads()) == 1, timeout=5)
    lab.client.post(f"/api/runs/{stopped['id']}/stop")
    wait_for_status(lab.client, stopped["id"], "stopped")
    no_sampler_left()

    failed = post_gate(lab, "fails", fail=True)
    wait_for(lambda: len(hardware_threads()) == 1, timeout=5)
    gate.open(failed["id"])
    wait_for_status(lab.client, failed["id"], "failed")
    no_sampler_left()
    for run in (finished, stopped, failed):
        assert get_run(lab.client, run["id"])["hardware_summary"]["device"] == "cpu"


def test_the_sampler_is_handed_over_with_the_queue_one_at_a_time(lab, gate, quick):
    first = post_gate(lab, "first")
    second = post_gate(lab, "second")
    assert get_run(lab.client, second["id"])["status"] == "queued"
    wait_for(lambda: [thread.name for thread in hardware_threads()] == [f"hardware-{first['id']}"], timeout=5)
    gate.open(first["id"])
    wait_for_status(lab.client, second["id"], "running")
    wait_for(lambda: [thread.name for thread in hardware_threads()] == [f"hardware-{second['id']}"], timeout=5)
    gate.open(second["id"])
    wait_for_status(lab.client, second["id"], "finished")
    no_sampler_left()


def test_the_sampler_stops_when_the_app_shuts_down(tmp_path, gate, quick):
    data_dir = tmp_path / "data"
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        lab = type("Lab", (), {"client": client, "data_dir": data_dir})()
        post_gate(lab)
        wait_for(lambda: len(hardware_threads()) == 1, timeout=5)
    assert not hardware_threads()


def test_the_sampler_stops_at_shutdown_even_if_the_run_will_not(tmp_path, quick):
    from test_runs_api import StubbornKind

    kind = StubbornKind()
    registry.register(kind)
    data_dir = tmp_path / "data"
    try:
        with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
            lab = type("Lab", (), {"client": client, "data_dir": data_dir})()
            start(lab, {"steps": 3}, kind="stubborn")
            wait_for(lambda: len(hardware_threads()) == 1, timeout=5)
        assert not hardware_threads()
    finally:
        kind.release.set()
        registry.unregister("stubborn")


def test_the_live_sample_names_the_active_run_and_its_device(lab, gate, quick):
    idle = lab.client.get("/api/hardware").json()
    assert SAMPLE_KEYS <= set(idle)
    assert idle["run_id"] is None and idle["device"] is None and idle["gpu"] is None
    run = post_gate(lab)
    wait_for(lambda: lab.client.get("/api/hardware").json()["run_id"] == run["id"], timeout=5)
    live = lab.client.get("/api/hardware").json()
    assert live["device"] == "cpu" and SAMPLE_KEYS <= set(live)
    gate.open(run["id"])
    wait_for_status(lab.client, run["id"], "finished")


def test_the_rows_are_served_thinned_to_two_thousand(lab):
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"steps": 10})
    for index in range(4500):
        store.append_hardware(run.id, {"type": "run.hardware", "run_id": run.id, "step": index, "t": float(index)})
    served = lab.client.get(f"/api/runs/{run.id}/hardware").json()
    assert len(served) <= 2000
    assert served[0]["step"] == 0 and served[-1]["step"] == 4499
    assert lab.client.get("/api/runs/000000000000/hardware").status_code == 404


def test_a_run_from_before_hardware_was_recorded_has_no_rows_and_no_summary(lab):
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"steps": 10})
    assert lab.client.get(f"/api/runs/{run.id}/hardware").json() == []
    assert get_run(lab.client, run.id)["hardware_summary"] is None


def test_carrying_on_drops_the_hardware_rows_after_the_checkpoint(lab):
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"steps": 10})
    for step in (0, 3, 5, 5, 8):
        store.append_hardware(run.id, {"type": "run.hardware", "run_id": run.id, "step": step})
    store.rewind(run.id, 5)
    assert [row["step"] for row in store.read_hardware(run.id)] == [0, 3, 5, 5]


# Running low on disk


class Disk:
    """A stand-in for the free-space probe: what it reports can be changed mid-run."""

    def __init__(self, free: int):
        self.free = free

    def __call__(self, path) -> int:
        return self.free


def test_low_disk_warns_once_then_stops_the_run_keeping_its_checkpoints_and_holds_the_queue(lab, monkeypatch, quick):
    disk = Disk(10**15)
    monkeypatch.setattr(hardware, "_disk_free", disk)
    events = record_events(lab.app.state.bus)
    config = sample_config(lab, steps=5000, checkpoint_interval=5, eval_interval=1000)
    run = start(lab, config)
    waiting = start(lab, {**config, "steps": 10})
    assert waiting["status"] == "queued"
    wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"], timeout=30)
    size = (lab.data_dir / "runs" / run["id"] / "checkpoints" / "step_5.pt").stat().st_size

    disk.free = int(size * 2.5)  # under three checkpoints: a warning, once
    wait_for(lambda: get_run(lab.client, run["id"])["warning"], timeout=10)
    time.sleep(0.1)  # several samples more, still under three checkpoints
    warnings = [event for event in events if event["type"] == "run.warning"]
    assert len(warnings) == 1
    assert warnings[0]["run_id"] == run["id"] and warnings[0]["code"] == "disk_low"
    assert get_run(lab.client, run["id"])["status"] == "running"

    # Under two checkpoints: the run is stopped, and its stop saves one more, which fits.
    checkpoints_before = get_run(lab.client, run["id"])["checkpoints"]
    disk.free = int(size * 1.5)
    stopped = wait_for_status(lab.client, run["id"], "stopped", "failed", "finished")
    assert stopped["status"] == "stopped"
    assert stopped["error"]["code"] == "disk_low"
    assert "free" in stopped["error"]["message"] and stopped["error"]["hint"]
    assert set(checkpoints_before) <= set(stopped["checkpoints"])
    assert stopped["checkpoints"][-1] == stopped["step"]
    assert f"from its checkpoint at step {stopped['step']}" in stopped["error"]["hint"]
    no_sampler_left()

    # The queue does not start the next run into the same full disk.
    time.sleep(0.2)
    assert get_run(lab.client, waiting["id"])["status"] == "queued"


class FullDiskKind(GateKind):
    """Saves a checkpoint at step 1, then, once told to stop, fails to save its last
    steps as a full disk would, leaving the temporary file a save cut short leaves."""

    id = "full-disk"
    name = "Fills the disk"

    def train(self, ctx: TrainContext) -> None:
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 1, "loss": 1.0})
        torch.save({"table": torch.zeros(1000)}, ctx.store.checkpoint_path(ctx.run.id, 1))
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 2, "loss": 1.0})
        while not ctx.should_stop():
            time.sleep(0.01)
        partial = ctx.store.checkpoint_path(ctx.run.id, 2)
        partial.with_name(f".{partial.name}.tmp").write_bytes(b"cut short")
        if ctx.run.config.get("unrelated"):
            raise RuntimeError("something else broke")
        raise OSError(errno.ENOSPC, "No space left on device")


def test_a_low_disk_stop_whose_last_save_does_not_fit_is_still_a_clean_stop(lab, monkeypatch, quick):
    kind = FullDiskKind()
    registry.register(kind)
    try:
        disk = Disk(10**15)
        monkeypatch.setattr(hardware, "_disk_free", disk)
        run = post_gate_kind(lab, "full-disk")
        wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"] == [1], timeout=10)
        disk.free = 10  # less than the step 1 checkpoint
        stopped = wait_for_status(lab.client, run["id"], "stopped", "failed")
        assert stopped["status"] == "stopped"
        assert stopped["error"]["code"] == "disk_low"
        assert stopped["checkpoints"] == [1]
        leftovers = list((lab.data_dir / "runs" / run["id"]).rglob("*.tmp"))
        assert leftovers == []
        no_sampler_left()
    finally:
        registry.unregister(kind.id)


def test_another_failure_after_the_guard_fired_is_recorded_as_what_it_was(lab, monkeypatch, quick):
    kind = FullDiskKind()
    registry.register(kind)
    try:
        disk = Disk(10**15)
        monkeypatch.setattr(hardware, "_disk_free", disk)
        run = post_gate_kind(lab, "full-disk", unrelated=True)
        wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"] == [1], timeout=10)
        size = (lab.data_dir / "runs" / run["id"] / "checkpoints" / "step_1.pt").stat().st_size
        # Under two checkpoints, so the guard stops the run; over one, so the disk had room.
        disk.free = int(size * 1.5)
        failed = wait_for_status(lab.client, run["id"], "stopped", "failed")
        assert failed["status"] == "failed"
        assert failed["error"]["code"] == "training_failed" and "something else broke" in failed["error"]["message"]
        # The save it cut short goes all the same.
        assert list((lab.data_dir / "runs" / run["id"]).rglob("*.tmp")) == []
        no_sampler_left()
    finally:
        registry.unregister(kind.id)


needs_dev_full = pytest.mark.skipif(not Path("/dev/full").exists(), reason="no /dev/full on this machine")


@needs_dev_full
def test_torch_save_on_a_full_disk_raises_a_plain_runtime_error():
    # What the worker must recognise: PyTorch's own save, on a device that is always
    # full, says nothing of the disk. Its errors carry no errno and no OSError.
    with pytest.raises(RuntimeError) as raised:
        torch.save({"table": torch.zeros(100_000)}, "/dev/full")
    from modellab.training.worker import is_disk_full

    assert not isinstance(raised.value, OSError)
    assert not is_disk_full(raised.value)


class RealSaveKind(GateKind):
    """Saves a checkpoint at step 1, waits for its gate, then saves its next step the
    way a full disk fails a real save: a temporary file left part-written, and
    PyTorch's own error from saving onto `/dev/full`."""

    id = "real-save"
    name = "Saves onto a full device"

    def train(self, ctx: TrainContext) -> None:
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 1, "loss": 1.0})
        torch.save({"table": torch.zeros(1000)}, ctx.store.checkpoint_path(ctx.run.id, 1))
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 2, "loss": 1.0})
        self.gate(ctx.run.id).wait(10)
        partial = ctx.store.checkpoint_path(ctx.run.id, 2)
        partial.with_name(f".{partial.name}.tmp").write_bytes(b"cut short")
        torch.save({"table": torch.zeros(100_000)}, "/dev/full")


@pytest.fixture
def real_save():
    kind = RealSaveKind()
    registry.register(kind)
    yield kind
    kind.open_all()
    registry.unregister(kind.id)


@needs_dev_full
def test_a_real_save_failing_with_the_disk_nearly_full_is_a_low_disk_stop(lab, gate, real_save, monkeypatch):
    # The sampler's default interval: its first sample sees plenty of room, and the
    # failure comes before the next, so the guard itself never fires.
    disk = Disk(10**15)
    monkeypatch.setattr(hardware, "_disk_free", disk)
    run = post_gate_kind(lab, "real-save")
    waiting = post_gate(lab, "waiting")
    wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"] == [1], timeout=10)
    size = (lab.data_dir / "runs" / run["id"] / "checkpoints" / "step_1.pt").stat().st_size
    disk.free = size // 2  # less than one checkpoint
    real_save.open(run["id"])
    stopped = wait_for_status(lab.client, run["id"], "stopped", "failed")
    assert stopped["status"] == "stopped"
    assert stopped["error"]["code"] == "disk_low"
    assert "less than one checkpoint" in stopped["error"]["message"]
    assert "unexpected pos" in stopped["error"]["detail"]  # the real error, kept
    assert "checkpoint at step 1" in stopped["error"]["hint"]
    assert stopped["checkpoints"] == [1]
    assert list((lab.data_dir / "runs" / run["id"]).rglob("*.tmp")) == []
    no_sampler_left()
    time.sleep(0.2)
    assert get_run(lab.client, waiting["id"])["status"] == "queued"


@needs_dev_full
def test_a_real_save_failing_with_room_on_the_disk_is_a_failure(lab, gate, real_save, monkeypatch):
    disk = Disk(10**15)
    monkeypatch.setattr(hardware, "_disk_free", disk)
    run = post_gate_kind(lab, "real-save")
    waiting = post_gate(lab, "waiting")
    wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"] == [1], timeout=10)
    real_save.open(run["id"])
    failed = wait_for_status(lab.client, run["id"], "stopped", "failed")
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "training_failed" and "unexpected pos" in failed["error"]["message"]
    assert list((lab.data_dir / "runs" / run["id"]).rglob("*.tmp")) == []
    # Not the disk: the queue moves on.
    wait_for_status(lab.client, waiting["id"], "running")
    gate.open(waiting["id"])
    wait_for_status(lab.client, waiting["id"], "finished")


def test_disk_full_errors_are_told_apart_from_others():
    from modellab.training.worker import is_disk_full

    assert is_disk_full(OSError(errno.ENOSPC, "No space left on device"))
    assert is_disk_full(OSError(errno.EDQUOT, "Disk quota exceeded"))
    try:
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as inner:
            raise RuntimeError("saving failed") from inner
    except RuntimeError as outer:
        assert is_disk_full(outer)
    assert not is_disk_full(OSError(errno.EACCES, "Permission denied"))
    assert not is_disk_full(RuntimeError("file write failed"))


class DeafKind(GateKind):
    """Saves a checkpoint at step 1 and finishes when its gate opens, never asking
    whether to stop (as a run on its last step does)."""

    id = "deaf"
    name = "Never asks"

    def train(self, ctx: TrainContext) -> None:
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 1, "loss": 1.0})
        torch.save({"table": torch.zeros(26, 4)}, ctx.store.checkpoint_path(ctx.run.id, 1))
        self.gate(ctx.run.id).wait(10)


def test_a_run_that_finishes_before_hearing_the_guard_hands_over_as_usual(lab, gate, monkeypatch, quick):
    deaf = DeafKind()
    registry.register(deaf)
    try:
        disk = Disk(10**15)
        monkeypatch.setattr(hardware, "_disk_free", disk)
        first = post_gate_kind(lab, "deaf")
        second = post_gate(lab, "second")
        wait_for(lambda: get_run(lab.client, first["id"])["checkpoints"] == [1], timeout=10)
        disk.free = 10  # the guard asks the run to stop; it never hears
        wait_for(lambda: lab.app.state.worker._low_disk is not None, timeout=10)
        disk.free = 10**15
        deaf.open(first["id"])
        finished = wait_for_status(lab.client, first["id"], "finished", "stopped", "failed")
        assert finished["status"] == "finished" and finished["error"] is None
        # It did not end stopped for the disk, so the queue moves on.
        wait_for_status(lab.client, second["id"], "running")
        gate.open(second["id"])
        wait_for_status(lab.client, second["id"], "finished")
    finally:
        deaf.open_all()
        registry.unregister(deaf.id)


def post_gate_kind(lab, kind: str, **config) -> dict:
    response = lab.client.post("/api/runs", json={"kind": kind, "config": {"steps": 3, **config}})
    assert response.status_code == 200, response.json()
    return response.json()


def test_a_run_started_again_clears_its_old_warning(lab, gate, monkeypatch, quick):
    disk = Disk(10**15)
    monkeypatch.setattr(hardware, "_disk_free", disk)
    run = post_gate(lab)
    wait_for(lambda: get_run(lab.client, run["id"])["checkpoints"] == [1], timeout=10)
    size = (lab.data_dir / "runs" / run["id"] / "checkpoints" / "step_1.pt").stat().st_size
    disk.free = int(size * 2.5)
    wait_for(lambda: get_run(lab.client, run["id"])["warning"], timeout=10)
    lab.client.post(f"/api/runs/{run['id']}/stop")
    wait_for_status(lab.client, run["id"], "stopped")
    disk.free = 10**15
    lab.client.post(f"/api/runs/{run['id']}/continue")
    assert get_run(lab.client, run["id"])["warning"] is None
    gate.open(run["id"])
    wait_for_status(lab.client, run["id"], "finished")

@pytest.mark.parametrize(("failure", "free", "words"), [
    (OSError(errno.EDQUOT, "Disk quota exceeded"), 10**15, "quota"),
    (RuntimeError("write failed"), 1, "less than one checkpoint"),
])
def test_worker_describes_observed_disk_failure(lab, monkeypatch, failure, free, words):
    import modellab.training.loop as loop

    monkeypatch.setattr(hardware, "_disk_free", lambda _: free)
    monkeypatch.setattr(hardware.HardwareSampler, "start", lambda _: None)
    def broken_save(*args, **kwargs):
        raise failure
    monkeypatch.setattr(loop, "save_checkpoint", broken_save)
    run = start(lab, sample_config(lab, steps=1, checkpoint_interval=1))
    stopped = wait_for_status(lab.client, run["id"], "stopped", "failed")
    assert stopped["status"] == "stopped"
    assert words in stopped["error"]["message"].lower()
    assert str(failure) in stopped["error"]["detail"]


def test_probe_and_sampler_failure_keep_the_training_error_and_elapsed_time(lab, monkeypatch, caplog):
    import modellab.training.loop as loop

    def no_sampler(_):
        raise RuntimeError("sampler failed")
    def no_probe(_):
        raise OSError("probe failed")
    def no_save(*args, **kwargs):
        raise RuntimeError("write failed")
    monkeypatch.setattr(hardware.HardwareSampler, "start", no_sampler)
    monkeypatch.setattr(hardware, "_disk_free", no_probe)
    monkeypatch.setattr(loop, "save_checkpoint", no_save)
    run = start(lab, sample_config(lab, steps=1))
    failed = wait_for_status(lab.client, run["id"], "failed")
    assert "write failed" in failed["error"]["message"]
    assert failed["hardware_summary"]["duration_s"] > 0
    assert "sampler failed" in caplog.text and "free space" in caplog.text


def test_interrupted_session_counts_only_observed_time_once(lab):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "cpu"})
    store.update_status(run.id, {"hardware_summary": {"device": "cpu", "duration_s": 11, "session": "old"}})
    store.update_status(run.id, {"hardware_session": "interrupted"})
    store.set_status(run.id, "running")
    for session, elapsed, t in [("old", 10, 100), ("interrupted", 0, 60000), ("interrupted", 3.5, 60003.5)]:
        store.append_hardware(run.id, {"type": "run.hardware", "session": session, "elapsed_s": elapsed, "t": t})
    mark_interrupted_runs(store)
    mark_interrupted_runs(store)
    summary = store.get(run.id).hardware_summary
    assert summary["duration_s"] == 14.5 and summary["duration_incomplete"]
    assert summary["session"] == "interrupted"
    # A later completed session must carry the uncertainty forward.
    lab.app.state.worker._record_summary(run.id, "cpu", 2.0, None)
    summary = store.get(run.id).hardware_summary
    assert summary["duration_s"] == 16.5 and summary["duration_incomplete"]
    assert summary["session"] == "interrupted"  # no new sampler rows to count

def test_crash_before_first_sample_after_rewind_cannot_count_an_old_session(lab):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "cpu"})
    for session, step in [("first", 1), ("second", 2)]:
        store.append_hardware(run.id, {"type": "run.hardware", "step": step, "elapsed_s": 10, "session": session})
    store.update_status(run.id, {"hardware_summary": {"device": "cpu", "duration_s": 20, "session": "second"}})
    store.rewind(run.id, 1)
    assert store.get(run.id).hardware_summary["session"] == "first"  # before a fresh sampler row
    store.update_status(run.id, {"hardware_session": "third"})
    store.set_status(run.id, "running")
    mark_interrupted_runs(store)
    summary = store.get(run.id).hardware_summary
    assert summary["duration_s"] == 20 and summary["duration_incomplete"]
    assert summary["session"] == "first"  # the latest surviving row is already included


def test_local_checkpoint_save_preserves_a_system_quota_error(lab, monkeypatch):
    import io

    class QuotaFile(io.BytesIO):
        def write(self, data):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")

    from modellab.training import loop

    save_tensors = loop._save_tensors

    def quota_at_checkpoint(checkpoint, target):
        if checkpoint["step"] == 1:
            with QuotaFile() as quota:
                save_tensors(checkpoint, quota)
        else:
            save_tensors(checkpoint, target)

    monkeypatch.setattr(loop, "_save_tensors", quota_at_checkpoint)
    run = start(lab, sample_config(lab, steps=1, checkpoint_interval=1))
    ended = wait_for_status(lab.client, run["id"], "stopped", "failed", "finished")
    assert ended["status"] == "stopped" and "quota" in ended["error"]["message"]
    assert ended["checkpoints"] == []


def test_previously_interrupted_legacy_run_labels_known_time_without_recounting(lab):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "cpu"})
    store.update_status(run.id, {"hardware_summary": {"device": "cpu", "duration_s": 20, "session": None}})
    store.append_hardware(run.id, {"type": "run.hardware", "session": "uncertain", "elapsed_s": 7, "t": 80000})
    store.set_status(run.id, "interrupted")
    mark_interrupted_runs(store)
    summary = store.get(run.id).hardware_summary
    assert summary["duration_s"] == 20 and summary["duration_incomplete"]
    assert summary["session"] == "uncertain"


def test_disk_label_failure_cannot_strand_worker(lab, monkeypatch):
    from modellab.training import loop

    worker = lab.app.state.worker
    def offline_label(_):
        raise OSError("label offline")
    def failed_save(*args, **kwargs):
        raise RuntimeError("original save failure")

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_weights_disk", offline_label)
        patch.setattr(hardware, "_disk_free", lambda _: 1)
        patch.setattr(hardware.HardwareSampler, "start", lambda _: None)
        patch.setattr(loop, "save_checkpoint", failed_save)
        run = start(lab, sample_config(lab, steps=1))
        worker._thread.join(5)
        assert worker.active_run_id is None
        ended = get_run(lab.client, run["id"])
        assert ended["status"] == "stopped"
        assert "less than one checkpoint" in ended["error"]["message"]
        assert "original save failure" in ended["error"]["detail"]
    next_run = start(lab, sample_config(lab, steps=1))
    assert wait_for_status(lab.client, next_run["id"], "finished", "failed")["status"] == "finished"


@pytest.mark.parametrize(("sessions", "known"), [
    ([("A", 8), ("B", 0), ("B", 4)], 14),
    ([("other", 7)], 10),  # cannot find what the legacy summary counted
])
def test_legacy_lower_bound_respects_retained_counted_marker(lab, sessions, known):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "cpu"})
    store.update_status(run.id, {"hardware_summary": {"device": "cpu", "duration_s": 10, "session": "A"}})
    for session, elapsed in sessions:
        store.append_hardware(run.id, {"type": "run.hardware", "session": session, "elapsed_s": elapsed})
    store.set_status(run.id, "running")
    mark_interrupted_runs(store)
    mark_interrupted_runs(store)
    summary = store.get(run.id).hardware_summary
    assert summary["duration_s"] == known and summary["duration_incomplete"]


@pytest.mark.parametrize(("status_fields", "rows", "expected"), [
    ({"hardware_session": "B", "hardware_device": "cpu"}, [("A", {"kind": "cuda"})], "cpu"),
    ({"hardware_session": "B"}, [("A", {"kind": "cuda"})], "unknown"),
    ({"hardware_session": "B"}, [("B", None)], "cpu"),
    ({"hardware_session": "B"}, [("B", {"kind": "mps"})], "mps"),
])
def test_interrupted_auto_device_comes_from_that_session(lab, status_fields, rows, expected):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "auto"})
    store.update_status(run.id, status_fields)
    for session, gpu in rows:
        store.append_hardware(run.id, {"type": "run.hardware", "session": session, "elapsed_s": 0, "gpu": gpu})
    store.set_status(run.id, "running")
    mark_interrupted_runs(store)
    assert store.get(run.id).hardware_summary["device"] == expected


def test_worker_persists_resolved_auto_device_at_launch(lab):
    run = start(lab, sample_config(lab, device="auto", steps=1))
    status = json.loads((lab.data_dir / "runs" / run["id"] / "status.json").read_text())
    assert status["hardware_session"] and status["hardware_device"] == "cpu"


def test_unreadable_interrupted_sample_log_keeps_the_current_device(lab):
    from modellab.training.worker import mark_interrupted_runs

    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"device": "auto"})
    store.update_status(run.id, {"hardware_session": "now", "hardware_device": "cpu",
                                "hardware_summary": {"device": "cuda", "duration_s": 5, "session": "before"}})
    (store.root / run.id / "hardware.jsonl").write_text('bad interior row\n{}\n')
    store.set_status(run.id, "running")
    mark_interrupted_runs(store)
    summary = store.get(run.id).hardware_summary
    assert (summary["device"], summary["duration_s"], summary["duration_incomplete"]) == ("cpu", 5, True)
