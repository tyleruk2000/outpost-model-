"""Dataset build observations belong to their orchestration thread and owned children."""

import math

from modellab.datasets.build_report import Collector, ProcessReading, SAMPLE_LIMIT, validated_report
from shared_deletion import delete_item


class Clock:
    def __init__(self):
        self.elapsed = self.cpu = 0

    def advance(self, wall_ms, cpu_ms=0):
        self.elapsed += wall_ms * 1_000_000
        self.cpu += cpu_ms * 1_000_000

    def collector(self, observer=lambda *_: None, processor="python"):
        return Collector(processor, monotonic=lambda: self.elapsed, thread_cpu=lambda: self.cpu, observe=observer)


def test_scope_counts_each_process_self_clock_once_and_sums_concurrent_rss():
    clock = Clock()
    processes = {11: ProcessReading(17.0, 0, 1_000, ((12, 18.0),)),
                 12: ProcessReading(18.0, 0, 2_000)}
    collector = clock.collector(lambda pid, _: processes.get(pid), processor="spark")
    child = collector.attach(11, may_spawn=True)
    clock.advance(500, 200)
    processes[11] = ProcessReading(17.0, 300_000_000, 2_000, ((12, 18.0),))
    processes[12] = ProcessReading(18.0, 200_000_000, 3_000)
    collector.sample()
    collector.complete(child, {"pid": 11, "created_at": 17.0, "cpu_ns": 310_000_000, "rss_bytes": 2_000})
    collector.detach(child)
    result = collector.report("ready")
    assert result["wall_ms"] == 500
    assert result["orchestration_cpu_ms"] == 200
    assert result["child_cpu_ms"] == 510
    assert result["cpu_ms"] == 710
    assert result["peak_sampled_rss_bytes"] == 5_000
    assert any(sample["cpu_percent"] == 140 for sample in result["samples"])
    assert result["coverage"]["descendants_observed"] == 1
    assert result["coverage"]["cpu"] == "partial" and result["coverage"]["memory"] == "partial"
    assert result["gpu"] == "unavailable"


def test_disappearance_pid_reuse_and_missing_sensors_give_partial_observed_values():
    clock = Clock()
    processes = {11: ProcessReading(17.0, 10_000_000, 1_000)}
    collector = clock.collector(lambda pid, _: processes.get(pid))
    child = collector.attach(11)
    clock.advance(500, 15)
    processes[11] = ProcessReading(19.0, 900_000_000, 9_000_000)
    collector.sample()
    collector.complete(child, {"pid": 11, "created_at": 19.0, "cpu_ns": 999_000_000, "rss_bytes": 9_000_000})
    collector.detach(child)
    missing = collector.attach(12)
    collector.detach(missing)
    result = collector.report("cancelled")
    assert result["cpu_ms"] == 25
    assert result["peak_sampled_rss_bytes"] == 1_000
    assert result["coverage"]["children_observed"] == 1
    assert result["coverage"]["children_completed"] == 0
    assert result["coverage"]["cpu"] == "partial"
    assert result["coverage"]["memory"] == "partial"


def test_short_owned_child_can_report_self_work_before_first_poll():
    clock = Clock()
    collector = clock.collector()
    child = collector.attach(11)
    clock.advance(12, 1)
    collector.complete(child, {"pid": 11, "created_at": 17.0, "cpu_ns": 9_000_000, "rss_bytes": 12_345})
    collector.detach(child)
    result = collector.report("ready")
    assert result["cpu_ms"] == 10
    assert result["coverage"]["children_completed"] == 1
    assert result["coverage"]["cpu"] == "complete"
    assert result["peak_sampled_rss_bytes"] is None


def test_child_creation_time_read_across_a_clock_step_still_identifies_the_launched_child():
    # psutil shifts a creation time by any clock step since it was imported into the
    # reading process, so a long-running server and its fresh child can give the same
    # process different creation times. The server confirms the child in its own reading.
    clock = Clock()
    processes = {11: ProcessReading(17.0, 0, 1_000)}
    collector = clock.collector(lambda pid, _: processes.get(pid))
    child = collector.attach(11)
    clock.advance(12, 1)
    collector.complete(child, {"pid": 11, "created_at": 16.0, "cpu_ns": 9_000_000, "rss_bytes": 12_345})
    collector.detach(child)
    result = collector.report("ready")
    assert result["coverage"]["children_completed"] == 1
    assert result["child_cpu_ms"] == 9


def test_graph_is_bounded_and_clock_or_sensor_errors_do_not_create_measurements():
    clock = Clock()
    collector = clock.collector(lambda *_: ProcessReading(17.0, math.inf, -1))
    for _ in range(SAMPLE_LIMIT + 7):
        clock.advance(500, 5)
        collector.sample()
    measured_at = clock.elapsed
    clock.elapsed -= 10_000_000_000
    collector.sample(force=True)
    result = collector.report("building")
    assert len(result["samples"]) == SAMPLE_LIMIT and result["samples_dropped"] >= 7
    assert result["peak_sampled_rss_bytes"] is None
    assert result["observed_ms"] == measured_at / 1_000_000
    assert validated_report(result) == result
    assert validated_report({**result, "samples": result["samples"] * 2}) is None
    clock.elapsed = measured_at
    child = collector.attach(9)
    assert collector.report("building")["child_cpu_ms"] is None
    collector.detach(child)


def test_no_sensor_reading_has_no_numeric_zero():
    from modellab.datasets.build_report import Collector

    def unavailable():
        raise OSError("clock unavailable")

    collector = Collector("python", thread_cpu=unavailable, observe=lambda *_: None)
    child = collector.attach(11)
    collector.detach(child)
    report = collector.report("failed")
    assert report["cpu_ms"] is None and report["child_cpu_ms"] is None
    assert report["peak_sampled_rss_bytes"] is None and report["samples"] == []
    assert report["coverage"]["cpu"] == report["coverage"]["memory"] == "unavailable"


def _post(lab, name="Build report notes"):
    reply = lab.client.post("/api/datasets", json={"name": name, "private": True, "sources": [
        {"type": "text", "title": "Secret source name", "text": "A made-up note with a private sentinel.\n" * 45},
    ]})
    assert reply.status_code == 200, reply.text
    return reply.json()


def _wait(lab, dataset_id, status):
    import time

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = lab.client.get(f"/api/datasets/{dataset_id}")
        assert response.status_code == 200, response.text
        saved = response.json()
        if saved["status"] == status:
            return saved
        if saved["status"] == "failed" and status != "failed":
            raise AssertionError(saved["error"])
        time.sleep(0.02)
    raise AssertionError(f"The dataset did not become {status}.")


def _assert_ready_report(lab, dataset):
    import json

    report = dataset["build_report"]
    assert report["version"] == 1 and report["outcome"] == "ready" and report["gpu"] == "not_used"
    assert report["started_at"] and report["ended_at"]
    assert 0 < report["observed_ms"] <= report["wall_ms"]
    assert report["cpu_ms"] > report["orchestration_cpu_ms"] > 0
    assert report["child_cpu_ms"] > 0
    assert report["peak_sampled_rss_bytes"] > 0
    assert report["coverage"]["children_started"] == report["coverage"]["children_completed"] == 1
    assert report["coverage"]["cpu"] == "complete"
    assert [phase["stage"] for phase in report["stages"]] == ["sources", "read", "publish"]
    assert report["stages"][0]["end_ms"] == report["stages"][1]["start_ms"]
    assert report["stages"][-1]["end_ms"] == report["observed_ms"]
    assert report["output"]["record_files"] == len(dataset["data_files"])
    folder = lab.data_dir / "datasets" / dataset["id"]
    assert report["output"]["record_bytes"] == sum((folder / file["path"]).stat().st_size for file in dataset["data_files"])
    assert "private sentinel" not in json.dumps(report) and "Secret source name" not in json.dumps(report)
    assert str(lab.data_dir) not in json.dumps(report)
    assert "pid" not in json.dumps(report)
    return report


def test_real_small_report_is_published_with_the_ready_dataset(lab, child_reads):
    dataset = _post(lab)
    assert dataset["status"] == "ready"
    report = _assert_ready_report(lab, dataset)
    assert _wait(lab, dataset["id"], "ready")["build_report"] == report


def test_concurrent_background_reports_identify_only_their_own_children(lab, child_reads, monkeypatch):
    from modellab.datasets import builds

    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    one, two = _post(lab, "First build"), _post(lab, "Second build")
    reports = [_assert_ready_report(lab, _wait(lab, dataset["id"], "ready")) for dataset in (one, two)]
    assert reports[0]["attempt_id"] != reports[1]["attempt_id"]


def test_real_report_counts_the_child_after_the_system_clock_was_stepped(lab, child_reads, monkeypatch):
    import psutil
    import pytest

    platform = psutil._psplatform
    if not getattr(platform, "INIT_BOOT_TIME", 0):
        pytest.skip("This psutil does not adjust creation times for clock steps on this system.")
    # As if the clock had been stepped by two seconds after the server imported psutil.
    monkeypatch.setattr(platform, "INIT_BOOT_TIME", platform.INIT_BOOT_TIME + 2)
    _assert_ready_report(lab, _post(lab))


def _failed_reader(*args, **kwargs):
    from modellab.errors import LabError

    raise LabError("fixture_reader_failed", "The disposable reader refused the input.")


def test_real_failed_child_keeps_only_observed_work_without_ready_output(lab, child_reads, monkeypatch):
    from modellab.datasets import builds

    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    monkeypatch.setattr(builds, "READ", _failed_reader)
    dataset = _post(lab)
    saved = _wait(lab, dataset["id"], "failed")
    assert saved["error"]["code"] == "fixture_reader_failed"
    report = saved["build_report"]
    assert report["outcome"] == "failed" and report["output"] is None
    assert report["coverage"]["children_completed"] == 1
    assert report["child_cpu_ms"] > 0
    assert [phase["stage"] for phase in report["stages"]] == ["sources", "read"]


def test_cancelled_attempt_report_cannot_replace_the_later_retry(lab, monkeypatch):
    import threading

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    original = builds.READ
    held, released = threading.Event(), threading.Event()

    def read(*args, **kwargs):
        if not held.is_set():
            held.set()
            assert released.wait(10)
            raise RuntimeError("the old attempt failed after retry")
        return original(*args, **kwargs)

    monkeypatch.setattr(builds, "READ", read)
    dataset = _post(lab)
    try:
        assert held.wait(5)
        with builds._builds_lock:
            thread = builds._builds[dataset["id"]].thread
        inactive = lab.client.post(f"/api/datasets/{dataset['id']}/cancel").json()
        stopped = inactive["build_report"]
        assert stopped["outcome"] == "cancelled" and stopped["output"] is None
        assert stopped["coverage"]["cpu"] == "partial" and stopped["wall_ms"] >= stopped["observed_ms"]
        retried = lab.client.post(f"/api/datasets/{dataset['id']}/retry")
        assert retried.status_code == 200, retried.text
        ready = _wait(lab, dataset["id"], "ready")["build_report"]
        assert ready["attempt_id"] != stopped["attempt_id"]
    finally:
        released.set()
    thread.join(5)
    assert not thread.is_alive()
    assert _wait(lab, dataset["id"], "ready")["build_report"] == ready


def test_startup_uses_only_recorded_observations_and_legacy_is_unknown(lab):
    from dataclasses import asdict, replace

    from modellab.datasets import builds, store

    data = _post(lab)
    identifier = data["id"]
    path = lab.data_dir / "datasets" / identifier / "info.json"
    saved = store.read_dataset(lab.data_dir, identifier)
    report = {**saved.build_report, "outcome": "building", "wall_ms": None, "ended_at": None, "output": None}
    store._write_json(path, asdict(replace(saved, build_report=report, status="building")))
    builds.fail_interrupted_builds(lab.data_dir)
    interrupted = store.read_dataset(lab.data_dir, identifier).build_report
    assert interrupted["outcome"] == "interrupted"
    assert interrupted["wall_ms"] is None and interrupted["ended_at"] is None
    assert interrupted["observed_ms"] == report["observed_ms"]
    assert interrupted["samples"] == report["samples"]

    legacy = asdict(saved)
    del legacy["build_report"]
    store._write_json(path, legacy)
    assert store.read_dataset(lab.data_dir, identifier).build_report is None
    store._write_json(path, {**legacy, "build_report": {"version": 999, "samples": []}})
    assert store.read_dataset(lab.data_dir, identifier).build_report is None


def test_cancel_then_delete_ignores_a_late_reader(lab, monkeypatch):
    import threading

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    held, release = threading.Event(), threading.Event()

    def read(*args, **kwargs):
        held.set()
        assert release.wait(10)
        raise RuntimeError("the removed attempt finished late")

    monkeypatch.setattr(builds, "READ", read)
    dataset = _post(lab)
    identifier = dataset["id"]
    try:
        assert held.wait(5)
        with builds._builds_lock:
            thread = builds._builds[identifier].thread
        assert lab.client.post(f"/api/datasets/{identifier}/cancel").json()["build_report"]["outcome"] == "cancelled"
        assert delete_item(lab.client, "dataset", identifier).status_code == 200
    finally:
        release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert lab.client.get(f"/api/datasets/{identifier}").status_code == 404
    assert not list((lab.data_dir / "datasets").glob(f".staging-{identifier}*"))


def test_renamed_dataset_folder_never_receives_the_old_attempts_report(lab, monkeypatch):
    import threading

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    original = builds.READ
    held, release = threading.Event(), threading.Event()

    def read(*args, **kwargs):
        held.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(builds, "READ", read)
    dataset = _post(lab)
    directory = lab.data_dir / "datasets" / dataset["id"]
    original_directory = directory.with_name("retained-original")
    try:
        assert held.wait(5)
        with builds._builds_lock:
            thread = builds._builds[dataset["id"]].thread
        directory.rename(original_directory)
        directory.mkdir()
        (directory / "info.json").write_text("unrelated occupied folder")
    finally:
        release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert (directory / "info.json").read_text() == "unrelated occupied folder"
    assert (original_directory / "info.json").is_file()
    assert not (directory / "data").exists()


def test_cpu_rate_waits_for_two_complete_endpoint_samples():
    clock = Clock()
    observations = {3: ProcessReading(13.0, 0, 128)}
    collector = clock.collector(lambda pid, _: observations.get(pid))
    child = collector.attach(3)
    clock.advance(500, 15)
    observations.clear()
    collector.sample()
    clock.advance(500, 15)
    observations[3] = ProcessReading(13.0, 250_000_000, 128)
    collector.sample()
    clock.advance(500, 15)
    observations[3] = ProcessReading(13.0, 350_000_000, 128)
    collector.sample()
    collector.detach(child)
    readings = {sample["elapsed_ms"]: sample["cpu_percent"] for sample in collector.report("ready")["samples"]}
    assert readings == {0: None, 500: None, 1000: None, 1500: 23}


def test_delayed_child_self_record_never_adds_earlier_rss_to_other_worker_samples():
    clock = Clock()
    processes = {3: ProcessReading(13.0, 0, 20, ((4, 14.0),)), 4: ProcessReading(14.0, 1, 30)}
    collector = clock.collector(lambda pid, _: processes.get(pid), processor="spark")
    child = collector.attach(3, may_spawn=True)
    clock.advance(500, 1)
    collector.complete(child, {"pid": 3, "created_at": 13.0, "cpu_ns": 20_000_000, "rss_bytes": 100_000})
    assert collector.report("ready")["peak_sampled_rss_bytes"] == 50
    clock.advance(500, 1)
    processes.pop(3)
    collector.complete(child, {"pid": 3, "created_at": 13.0, "cpu_ns": 20_000_000, "rss_bytes": 1_000_000})
    assert collector.report("ready")["samples"][-1]["rss_bytes"] == 30


def test_never_attaches_a_reused_pid_after_a_missed_start_and_reap():
    clock = Clock()
    processes = {}
    collector = clock.collector(lambda pid, _: processes.get(pid))
    child = collector.attach(3)
    clock.advance(500, 15)
    collector.sample(force=True)
    clock.advance(500, 15)
    processes[3] = ProcessReading(14.0, 900_000_000, 9_000_000)
    collector.sample(force=True)
    collector.detach(child)
    report = collector.report("failed")
    assert report["coverage"]["children_observed"] == 0
    assert report["child_cpu_ms"] is None
    assert report["peak_sampled_rss_bytes"] is None
