"""The tasks list: the lab's background work, read from what each kind already keeps and
publishes, with no new kinds of work and no folder walked per request."""

import threading
import time

import pytest
from test_runs_api import sample_config, start, wait_for

from modellab.datasets import builds
from modellab.events import EventBus
from modellab.tasks import _Seen
from modellab.training.runs import RunStore


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """No test here may reach the internet: the fetcher's name lookups fail (the local
    fixtures are addressed as 127.0.0.1, which needs none)."""
    import socket

    from modellab.datasets import fetch

    def refuse(host: str, port: int) -> list[str]:
        raise socket.gaierror(f"the tests do not look up {host}")

    monkeypatch.setattr(fetch, "_lookup", refuse)


def tasks(lab) -> list[dict]:
    response = lab.client.get("/api/tasks")
    assert response.status_code == 200
    return response.json()["tasks"]


def test_nothing_under_way_is_an_empty_list(lab):
    assert tasks(lab) == []


def test_system_counts_registered_work_without_reading_descriptive_metadata(lab, monkeypatch):
    monkeypatch.setitem(builds._builds, "a" * 12, builds._Build(lab.data_dir, set()))
    monkeypatch.setitem(builds._builds, "b" * 12, builds._Build(lab.data_dir.parent / "other", set()))

    def no_metadata(*_args):
        pytest.fail("The status endpoint loaded descriptive task metadata.")

    monkeypatch.setattr(lab.app.state.tasks, "_dataset_name", no_metadata)
    monkeypatch.setattr(lab.app.state.recorder, "task", no_metadata)
    response = lab.client.get("/api/system")
    assert response.status_code == 200
    assert response.json()["activity"]["tasks"] == 1
    assert response.json()["activity"]["busy"] is True


def test_progress_event_during_listing_keeps_counts_and_units_together(lab, monkeypatch):
    board = lab.app.state.tasks
    dataset_id = "a" * 12
    monkeypatch.setitem(builds._builds, dataset_id, builds._Build(lab.data_dir, set()))

    def name_after_first_event(identifier):
        board.listen({"type": "dataset.progress", "dataset_id": identifier, "stage": "read",
                      "done": 1, "total": 3, "label": "first.txt"})
        return "Notes"

    monkeypatch.setattr(board, "_dataset_name", name_after_first_event)
    [row] = tasks(lab)
    assert (row["stage"], row["done"], row["total"], row["unit"]) == ("read", 1, 3, "files")


def test_a_building_dataset_is_listed_with_its_progress(lab, monkeypatch):
    release = threading.Event()

    def held_read(manifest, out, progress, **options):
        progress(1, 3, "first.txt")
        release.wait(10)
        raise RuntimeError("released")

    monkeypatch.setattr(builds, "READ", held_read)
    # A source that is fetched builds in the background. Nothing is fetched here: the
    # fetch is stood in for (before the dataset is asked for), and so is the reading.
    monkeypatch.setattr(builds, "_download", lambda *args: _fetched())
    made = lab.client.post("/api/datasets", json={"name": "Notes", "sources": [{"type": "url", "url": "https://example.org/x"}]})
    dataset_id = made.json()["id"]
    try:
        found = wait_for(lambda: [task for task in tasks(lab) if task["kind"] == "dataset_build" and task["stage"] == "read"])
        (task,) = found
        assert task["id"] == f"dataset_build:{dataset_id}" and task["title"] == "Making the dataset Notes"
        assert task["state"] == "running" and task["subject"] == {"dataset_id": dataset_id}
        assert (task["done"], task["total"], task["unit"], task["label"]) == (1, 3, "files", "first.txt")
        assert task["started_at"] is not None
    finally:
        release.set()
    wait_for(lambda: tasks(lab) == [])


def _fetched():
    from modellab.datasets.fetch import Fetched

    return Fetched("https://example.org/x", "https://example.org/x", "2026-11-29T00:00:00+00:00", "text/plain", None, b"Some words.")


def test_a_running_run_and_a_queued_one_are_listed(lab):
    config = sample_config(lab, steps=100_000, eval_interval=100_000, checkpoint_interval=100_000)
    first = start(lab, config)
    second = start(lab, config)
    try:
        running = wait_for(lambda: [t for t in tasks(lab) if t["kind"] == "training" and t["state"] == "running" and t["done"]])
        (task,) = running
        assert task["subject"] == {"run_id": first["id"]} and task["total"] == 100_000 and task["unit"] == "steps"
        assert 0 < task["done"] < 100_000
        (queued,) = [t for t in tasks(lab) if t["state"] == "queued"]
        assert queued["subject"] == {"run_id": second["id"]} and queued["queue_position"] == 1
        # A rate, once it has run for a second, and so a time left.
        timed = wait_for(lambda: [t for t in tasks(lab) if t["state"] == "running" and t["rate_per_second"]], timeout=10)
        assert timed[0]["eta_seconds"] > 0
    finally:
        lab.client.post(f"/api/runs/{second['id']}/stop")
        lab.client.post(f"/api/runs/{first['id']}/stop")
    wait_for(lambda: not [t for t in tasks(lab) if t["kind"] == "training"])


def test_the_queue_of_runs_is_read_again_only_after_a_run_changes(lab, monkeypatch):
    reads = []
    real = RunStore.queue

    def counted(self):
        reads.append(1)
        return real(self)

    monkeypatch.setattr(RunStore, "queue", counted)
    for _ in range(3):
        tasks(lab)
    assert len(reads) == 1
    lab.app.state.bus.publish({"type": "run.status", "run_id": "x", "status": "queued", "error": None})
    tasks(lab)
    assert len(reads) == 2


def test_rate_and_time_left_come_from_the_last_minute(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    seen = _Seen(first_at=0.0)
    seen.note(0, 1000, "read")
    assert seen.rate() is None
    clock[0] += 2
    seen.note(200, None, "read")
    assert seen.rate() == 100.0 and seen.total == 1000
    clock[0] += 120  # an old reading is let go: the rate is the recent one
    seen.note(260, None, "read")
    clock[0] += 1
    seen.note(300, None, "read")
    assert seen.rate() == 40.0
    seen.note(0, 50, "download")  # a new stage counts something else
    assert seen.rate() is None


def test_a_failing_listener_does_not_stop_an_event():
    bus = EventBus()
    got = []
    bus.listen(lambda event: 1 / 0)
    bus.listen(got.append)
    bus.publish({"type": "x"})
    assert got == [{"type": "x"}]
