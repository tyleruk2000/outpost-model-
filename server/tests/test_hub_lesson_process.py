"""The Hub lesson's supervisor (`hub_lesson/process.py`, through `runs.HubRuns`) with a
stand-in child: the lease protocol, Stop, the lab stopping, the deadline, the memory
and write backstops, oversized replies and scores, and every exit code. No sandbox, no
model and no optional environment: these run on any computer."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import psutil
import pytest

from hub_lesson_support import FakeWorker, ended, gone, header, make_runs, png, wait_until
from modellab.hub_lesson import jobs, process
from modellab.hub_lesson.process import Limits
from modellab.hub_lesson.runs import parse_request
from modellab.tuning.chat_process import runtime_environment


def start(runs, phrases, picture=None):
    return runs.start(parse_request(header(phrases)), picture or png(), "image/png")


def job_of(data: Path, summary: dict) -> Path:
    return jobs.job_dir(data, summary["id"])


def grandchild(job: Path) -> int:
    path = job / "output" / "grandchild.pid"
    wait_until(lambda: path.is_file() and path.read_text())
    return int(path.read_text())


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def popens(monkeypatch):
    """Every process the supervisor starts, so a test can check none is left."""
    started = []
    real = subprocess.Popen

    def recording(*args, **kwargs):
        child = real(*args, **kwargs)
        started.append(child)
        return child

    monkeypatch.setattr(process.subprocess, "Popen", recording)
    return started


def test_run_returns_stages_and_maps(data, tmp_path):
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["a cat", "a remote"])
    assert summary["state"] == "running" and summary["error"] is None
    final = ended(runs)
    assert final["state"] == "finished", final
    assert [s["name"] for s in final["stages"]] == [
        "check_model_files", "start_process", "load_processor", "load_model", "prepare", "call", "post"]
    result = runs.latest()
    assert result["reply"]["stages"][2]["shapes"] == {"pixel_values": [2, 3, 352, 352]}
    assert len(__import__("base64").b64decode(result["maps"])) == 2 * 352 * 352 * 4
    assert result["device"] == "cpu" and result["model_revision"].startswith("999e0328")
    assert result["picture_width"] == 64 and result["phrases"] == ["a cat", "a remote"]
    receipt = json.loads((job_of(data, summary) / "supervisor.json").read_text())
    assert receipt["child_exit_confirmed"] is True and receipt["return_code"] == 0


def test_lease_is_registered_and_confirmed(data, tmp_path, monkeypatch, popens):
    worker = FakeWorker()
    real = process.subprocess.Popen

    def popen(*args, **kwargs):
        worker.events.append("popen")
        return real(*args, **kwargs)

    monkeypatch.setattr(process.subprocess, "Popen", popen)
    real_reap = process.reap_owned_group

    def reap(*args, **kwargs):
        worker.events.append("reap")
        return real_reap(*args, **kwargs)

    monkeypatch.setattr(process, "reap_owned_group", reap)
    runs = make_runs(data, worker, tmp=tmp_path)
    start(runs, ["a cat"])
    assert ended(runs)["state"] == "finished"
    assert worker.events == ["lease", "register_owner", "popen", "reap", "confirm_teardown", "release"]
    assert not jobs.flock_held_elsewhere(tmp_path / "native.lock")


def test_stop_during_load_leaves_no_process_and_frees_the_slot(data, tmp_path, popens):
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["load"])
    leftover = grandchild(job_of(data, summary))
    assert runs.busy()
    started = time.monotonic()
    stopped = runs.stop(summary["id"])
    assert time.monotonic() - started < 3
    assert stopped["state"] == "stopped" and stopped["error"] is None
    assert gone(popens[0].pid) and wait_until(lambda: gone(leftover), 5)
    assert worker.events[-2:] == ["confirm_teardown", "release"] and not runs.busy()
    assert not jobs.flock_held_elsewhere(tmp_path / "native.lock")
    assert runs.latest()["reply"] is None


def test_lab_shutdown_stops_the_run(data, tmp_path, popens):
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["load"])
    leftover = grandchild(job_of(data, summary))
    worker.lease.cancelled.set()  # what the worker's shutdown does
    final = ended(runs, 5)
    assert final["state"] == "stopped"
    receipt = json.loads((job_of(data, summary) / "supervisor.json").read_text())
    assert receipt["child_exit_confirmed"] is True and receipt["stop_reason"] == "lab_stopping"
    assert gone(popens[0].pid) and wait_until(lambda: gone(leftover), 5)
    assert worker.events[-1] == "release"


def test_close_stops_the_run_and_waits(data, tmp_path, popens):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    start(runs, ["load"])
    wait_until(lambda: popens)
    runs.close()
    assert runs.summary()["state"] == "stopped" and gone(popens[0].pid)


def test_teardown_unconfirmed_keeps_slot_and_flock(data, tmp_path, monkeypatch, popens):
    worker = FakeWorker()
    monkeypatch.setattr(process, "reap_owned_group", lambda *args, **kwargs: False)
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["load"])
    leftover = grandchild(job_of(data, summary))
    try:
        runs.stop(summary["id"])
        final = wait_until(lambda: (s := runs.summary())["state"] != "running" and s)
        assert final["state"] == "teardown_unconfirmed"
        assert final["error"]["code"] == "hub_run_teardown_unconfirmed"
        assert "restart the computer" in final["error"]["hint"]
        wait_until(lambda: "release refused" in worker.events)
        assert "confirm_teardown" not in worker.events
        assert runs.busy()
        assert jobs.flock_held_elsewhere(tmp_path / "native.lock")  # the kept descriptor
        receipt = json.loads((job_of(data, summary) / "supervisor.json").read_text())
        assert receipt["child_exit_confirmed"] is False
        assert not jobs.settled(job_of(data, summary))
        with pytest.raises(Exception) as refused:
            start(runs, ["a cat"])
        assert refused.value.code == "hub_run_teardown_unconfirmed"
    finally:
        for pid in (popens[0].pid, leftover):
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
        popens[0].wait(5)
        for fd in runs._kept_flocks:
            os.close(fd)


def test_reply_after_stop_is_discarded(data, tmp_path):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    summary = start(runs, ["reply then hang"])
    maps = job_of(data, summary) / "output" / "maps.f32"
    wait_until(maps.is_file)
    time.sleep(0.3)  # the reply is in the pipe; the process still runs
    assert runs.stop(summary["id"])["state"] == "stopped"
    result = runs.latest()
    assert result["reply"] is None and result["maps"] is None


def test_deadline_kills_the_group(data, tmp_path, popens):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path, limits=Limits(deadline_seconds=1.0))
    summary = start(runs, ["load"])
    leftover = grandchild(job_of(data, summary))
    final = ended(runs, 10)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_deadline"
    assert gone(popens[0].pid) and wait_until(lambda: gone(leftover), 5)


@pytest.mark.parametrize(("mode", "code"), [
    ("big maps", "hub_run_maps_invalid"),
    ("big reply", "hub_run_reply_too_large"),
    ("bad reply", "hub_run_bad_reply"),
    ("crash", "hub_run_crashed"),
    ("exit 2", "hub_run_token_refused"),
    ("exit 3", "hub_run_ended_itself"),
    ("refuse", "hub_picture_unreadable"),
])
def test_each_failure_is_a_plain_state(data, tmp_path, mode, code):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    start(runs, [mode])
    final = ended(runs)
    assert final["state"] == "failed" and final["error"]["code"] == code
    assert final["error"]["message"] and mode not in final["error"]["message"]
    assert runs.latest()["reply"] is None


def test_a_killed_child_is_a_crash(data, tmp_path, popens):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    summary = start(runs, ["load"])
    grandchild(job_of(data, summary))
    os.kill(popens[0].pid, 9)
    final = ended(runs, 10)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_crashed"


def test_rss_backstop_stops_the_child(data, tmp_path):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path,
                     limits=Limits(deadline_seconds=30, rss_backstop_bytes=150 * 1024 * 1024))
    start(runs, ["allocate"])
    final = ended(runs)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_memory"
    assert runs.latest()["peak_rss_bytes"] > 150 * 1024 * 1024


def test_what_the_child_writes_is_bounded(data, tmp_path):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path,
                     limits=Limits(deadline_seconds=30, job_write_bytes=10 * 1024 * 1024))
    start(runs, ["write"])
    final = ended(runs)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_wrote_too_much"


def test_a_burst_of_writes_between_checks_cannot_pass_the_limit(data, tmp_path):
    """The child writes 80 MB and exits before the next check: the kernel stops each file at
    the limit (RLIMIT_FSIZE), and the run still fails rather than finishing."""
    limit = 10 * 1024 * 1024
    runs = make_runs(data, FakeWorker(), tmp=tmp_path,
                     limits=Limits(deadline_seconds=30, job_write_bytes=limit, watch_seconds=5.0))
    summary = start(runs, ["burst"])
    final = ended(runs)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_wrote_too_much"
    assert (job_of(data, summary) / "output" / "filler").stat().st_size <= limit
    assert runs.latest()["reply"] is None


def test_the_write_limit_is_set_in_the_kernel_before_the_child_starts(data, tmp_path):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path, limits=Limits(deadline_seconds=30, job_write_bytes=12345678))
    summary = start(runs, ["env"])
    assert ended(runs)["state"] == "finished"
    seen = json.loads((job_of(data, summary) / "output" / "env.json").read_text())
    assert seen["RLIMIT_FSIZE"] == [12345678, 12345678]


def test_a_receipt_that_cannot_be_written_leaves_a_confirmed_folder_settled(data, tmp_path, monkeypatch):
    """`supervisor.json` cannot be written (a full disk, say) after the child's exit was
    confirmed: the folder must not read as one whose child may still run, or the prior-job
    guard would refuse every model job until a restart. The slot is given back."""
    from modellab.tuning import chat_ownership

    def full(self, outcome):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(process.ChildRun, "_receipt", full)
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["a cat"])
    final = ended(runs)
    assert final["state"] == "finished", final
    assert worker.events[-2:] == ["confirm_teardown", "release"]
    job = job_of(data, summary)
    assert jobs.settled(job)
    export_jobs = chat_ownership._export_jobs

    def with_the_line(folder, budget):
        export_jobs(folder, budget)
        jobs.inspect_jobs(folder, budget)

    monkeypatch.setattr(chat_ownership, "_export_jobs", with_the_line)
    chat_ownership.assert_jobs_settled(data)


def test_a_receipt_that_cannot_be_written_after_an_unconfirmed_end_keeps_the_folder_unsettled(
        data, tmp_path, monkeypatch, popens):
    monkeypatch.setattr(process, "reap_owned_group", lambda *args, **kwargs: False)

    def full(self, outcome):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(process.ChildRun, "_receipt", full)
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["load"])
    leftover = grandchild(job_of(data, summary))
    try:
        runs.stop(summary["id"])
        final = wait_until(lambda: (s := runs.summary())["state"] != "running" and s)
        assert final["state"] == "teardown_unconfirmed"
        assert not jobs.settled(job_of(data, summary))
        assert "confirm_teardown" not in worker.events
    finally:
        for pid in (popens[0].pid, leftover):
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
        popens[0].wait(5)
        for fd in runs._kept_flocks:
            os.close(fd)


def test_the_child_gets_a_scrubbed_environment(data, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_not_a_real_token")
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    summary = start(runs, ["env"])
    assert ended(runs)["state"] == "finished"
    job = job_of(data, summary)
    seen = json.loads((job / "output" / "env.json").read_text())
    allowed = set(runtime_environment(tmp_path)) | {"__CF_USER_TEXT_ENCODING", "LC_CTYPE"}
    assert set(seen["names"]) <= allowed
    assert "HF_TOKEN" not in seen["names"] and "HUGGING_FACE_HUB_TOKEN" not in seen["names"]
    assert seen["HF_HUB_OFFLINE"] == "1" and seen["TRANSFORMERS_OFFLINE"] == "1"
    assert Path(seen["HF_HOME"]).is_relative_to(job)


def test_the_flock_passes_to_the_child(data, tmp_path, popens):
    """The child holds the inherited flock: a child the lab could not reap keeps the slot."""
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    summary = start(runs, ["load"])
    grandchild(job_of(data, summary))
    held = {Path(f.path).resolve() for f in psutil.Process(popens[0].pid).open_files()}
    assert (tmp_path / "native.lock").resolve() in held
    runs.stop(summary["id"])


def test_the_job_folder_is_private(data, tmp_path):
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    summary = start(runs, ["a cat"])
    ended(runs)
    job = job_of(data, summary)
    assert (job.stat().st_mode & 0o777) == 0o700
    assert ((job / "input").stat().st_mode & 0o777) == 0o700
    assert ((job / "input" / "picture").stat().st_mode & 0o777) == 0o600
    assert ((job / "request.json").stat().st_mode & 0o777) == 0o600
    assert ((data / "hub-lesson" / "jobs").stat().st_mode & 0o777) == 0o700


def test_the_limits_are_in_one_place():
    """The deadline and the backstop are set from the measurement (checked against it in
    `test_hub_lesson_measurement.py`): one value each."""
    assert process.LIMITS.deadline_seconds == 60.0
    assert process.LIMITS.rss_backstop_bytes == process.LIMITS.minimum_available_bytes == 3584 * 1024**2
    assert process.LIMITS.maps_bytes == 1_982_464 and process.LIMITS.reply_bytes == 65_536
    assert process.LIMITS.watch_seconds == 0.125


def test_a_process_that_never_started_leaves_its_folder_settled(data, tmp_path, monkeypatch):
    """The `launched` mark goes before the start; if the start itself fails, no child exists,
    so the folder must read as settled (the locked prior-job guard would otherwise refuse
    every model job until a restart)."""
    from modellab.tuning import chat_ownership

    def refuse(*args, **kwargs):
        raise OSError("cannot start")

    monkeypatch.setattr(process.subprocess, "Popen", refuse)
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["a cat"])
    final = ended(runs)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_failed"
    assert worker.events[-2:] == ["confirm_teardown", "release"]
    job = job_of(data, summary)
    assert jobs.settled(job)
    export_jobs = chat_ownership._export_jobs

    def with_the_line(folder, budget):
        export_jobs(folder, budget)
        jobs.inspect_jobs(folder, budget)

    monkeypatch.setattr(chat_ownership, "_export_jobs", with_the_line)
    chat_ownership.assert_jobs_settled(data)


def test_stop_seen_as_the_child_replies_discards_the_reply(data, tmp_path, monkeypatch):
    """Stop pressed after the reply was read but before it is accepted: "stopped", never the result."""
    runs = make_runs(data, FakeWorker(), tmp=tmp_path)
    real_watch = process.ChildRun._watch

    def watch_then_stop(self, child, started):
        line = real_watch(self, child, started)
        runs._current.stop.set()
        return line

    monkeypatch.setattr(process.ChildRun, "_watch", watch_then_stop)
    start(runs, ["a cat"])
    final = ended(runs)
    assert final["state"] == "stopped" and final["error"] is None
    assert runs.latest()["reply"] is None and runs.latest()["maps"] is None


def test_scores_that_are_not_finite_or_outside_0_to_1_fail(data, tmp_path):
    for mode in ("nan maps", "negative maps"):
        runs = make_runs(data, FakeWorker(), tmp=tmp_path)
        start(runs, [mode])
        final = ended(runs)
        assert final["state"] == "failed" and final["error"]["code"] == "hub_run_maps_invalid", mode
        assert runs.latest()["maps"] is None


def _reply(**changes) -> bytes:
    stage = {"seconds": 0.0, "shapes": {}, "dtypes": {}}
    reply = {"protocol": 1, "ok": True, "image_width": 64, "image_height": 48, "grid": 352, "phrases": 1,
             "token_counts": [3], "logits_min": [-1.0], "logits_max": [1.0],
             "stages": [{"name": name, **stage} for name in process.CHILD_STAGES],
             "versions": {"python": "3.13"}, "classes": {"tokenizer": "T", "image_processor": "P"}}
    return (json.dumps({**reply, **changes}) + "\n").encode()


def test_the_reply_counts_are_whole_numbers():
    assert process.check_reply(_reply(), 1)["phrases"] == 1
    for changes in ({"phrases": True}, {"grid": 352.0}, {"phrases": 1.0}, {"image_width": True}):
        with pytest.raises(process._Ended) as refused:
            process.check_reply(_reply(**changes), 1)
        assert refused.value.error.code == "hub_run_bad_reply", changes


@pytest.mark.parametrize("where", ["stage", "watch"])
def test_a_failure_in_the_supervisor_itself_ends_the_child_and_gives_the_slot_back(
        data, tmp_path, monkeypatch, popens, where):
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    if where == "stage":
        real_stage = runs._stage

        def stage(run, name, seconds):
            if name == "start_process":
                raise OSError("the state could not be saved")
            real_stage(run, name, seconds)

        monkeypatch.setattr(runs, "_stage", stage)
    else:
        def broken(self, child):
            raise psutil.AccessDenied(child.pid)

        monkeypatch.setattr(process.ChildRun, "_group_rss", broken)
    start(runs, ["load"])
    final = ended(runs, 10)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_failed"
    assert gone(popens[0].pid)
    assert worker.events[-2:] == ["confirm_teardown", "release"]
    assert not jobs.flock_held_elsewhere(tmp_path / "native.lock")


def test_stop_pressed_twice_and_after_the_end(data, tmp_path, popens):
    worker = FakeWorker()
    runs = make_runs(data, worker, tmp=tmp_path)
    summary = start(runs, ["load"])
    grandchild(job_of(data, summary))
    assert runs.stop(summary["id"])["state"] == "stopped"
    assert runs.stop(summary["id"])["state"] == "stopped"
    assert worker.events.count("release") == 1
    summary = start(runs, ["a cat"])
    assert ended(runs)["state"] == "finished"
    assert runs.stop(summary["id"])["state"] == "finished"  # too late: the run had finished
    assert runs.latest()["reply"] is not None
