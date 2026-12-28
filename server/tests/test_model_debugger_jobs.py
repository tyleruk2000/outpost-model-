"""Job lifecycle with explicit fixture producers and a real frozen CPU record."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modellab.errors import LabError, install_error_handler
from modellab.inspect.model_debugger_jobs import CaptureJobs, CompletedCapture
from modellab.inspect.model_debugger_process import capture_in_child
from modellab.inspect.model_debugger_routes import router
from modellab.inspect.model_debugger_job_types import CaptureStart, CaptureTicket
from test_model_debugger_capture import fixture, native_runs  # noqa: F401


@pytest.fixture(scope="module")
def actual_capture(native_runs):
    _path, archive, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    capture = capture_in_child(packet, archive)
    source = {
        "run_id": packet.source.run_id, "step": packet.source.step,
        "expected_revision": packet.source.revision, "confirm_private": True,
    }
    return CaptureStart(source=source, probe=packet.probe), capture


def pause_until(predicate, timeout=5):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            pytest.fail("Timed out waiting for the fixture job.")
        sleep(.005)


@pytest.fixture
def make_jobs():
    instances = []

    def create(producer, **options):
        @contextmanager
        def admit():
            yield producer

        jobs = CaptureJobs(admit, **options)
        instances.append(jobs)
        return jobs

    yield create
    for jobs in instances:
        jobs.shutdown(timeout=1)


def ticket(start, receipt):
    return CaptureTicket(source=start.source, token=receipt.token)


def completed(actual_capture, verify=lambda: None):
    start, capture = actual_capture

    def producer(request, check_stop, phase):
        assert request == start
        check_stop()
        phase("running")
        phase("verifying")
        return CompletedCapture(capture, verify)

    return producer


def assert_public_debugger_activity(lab, occupied):
    activity = lab.client.get("/api/system").json()["activity"]
    assert activity == {
        "active_run": None, "queued": 0, "tasks": 0, "downloads": 0, "busy": occupied,
        "unsettled_chat_jobs": False,
        "inspections": {"debugger": int(occupied), "projections": 0, "token_frequencies": 0, "interventions": 0, "prompt": 0, "minilm": 0},
    }


def test_no_store_routes_consume_once_and_require_exact_source(actual_capture, make_jobs):
    start, capture = actual_capture
    checked = []
    jobs = make_jobs(completed(actual_capture, lambda: checked.append("claimed")))
    app = FastAPI()
    app.state.debugger_jobs = jobs
    app.include_router(router)
    install_error_handler(app)
    with TestClient(app) as client:
        begin = client.post("/api/model-debugger/start", json=start.model_dump(mode="json"))
        assert begin.status_code == 202 and begin.headers["cache-control"] == "no-store"
        request = {"source": start.source.model_dump(), "token": begin.json()["token"]}
        assert len(request["token"]) == 32

        other = {"source": {**request["source"], "confirm_private": False}, "token": request["token"]}
        unavailable = client.post("/api/model-debugger/status", json=other)
        assert unavailable.status_code == 404 and unavailable.headers["cache-control"] == "no-store"
        assert checked == []
        response = None

        def claimed():
            nonlocal response
            response = client.post("/api/model-debugger/status", json=request)
            return response.json().get("phase") == "ready"

        pause_until(claimed)
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["capture"] == capture.model_dump(mode="json")
        assert checked == ["claimed"]
        gone = client.post("/api/model-debugger/status", json=request)
        assert gone.status_code == 404
        invalid = client.post("/api/model-debugger/start", json={**start.model_dump(mode="json"), "path": "fixture"})
        assert invalid.status_code == 422 and invalid.headers["cache-control"] == "no-store"


def test_cancel_while_working_keeps_slot_until_worker_has_released_admission(actual_capture, lab, monkeypatch):
    start, capture = actual_capture
    entered, release, closed = Event(), Event(), Event()

    def producer(_request, _check_stop, phase):
        phase("running")
        entered.set()
        assert release.wait(5)
        # Cancellation must win even if the producer returns a complete valid record.
        return CompletedCapture(capture, lambda: None)

    @contextmanager
    def admit():
        try:
            yield producer
        finally:
            closed.set()

    jobs = CaptureJobs(admit)
    monkeypatch.setattr(lab.app.state, "debugger_jobs", jobs)
    try:
        assert_public_debugger_activity(lab, False)
        pending = ticket(start, jobs.start(start))
        assert entered.wait(5)
        assert_public_debugger_activity(lab, True)
        assert jobs.cancel(pending).phase == "cancelled"
        assert_public_debugger_activity(lab, True)
        with pytest.raises(LabError) as busy:
            jobs.start(start)
        assert busy.value.code == "debugger_busy"
        assert not closed.is_set()
    finally:
        release.set()
        jobs.shutdown(timeout=2)
    assert closed.is_set()
    assert_public_debugger_activity(lab, False)


def test_concurrent_claim_and_accepted_cancel_during_recheck_never_publish(actual_capture, make_jobs, lab, monkeypatch):
    start, _capture = actual_capture
    rechecking, release = Event(), Event()

    def verify():
        rechecking.set()
        assert release.wait(5)

    jobs = make_jobs(completed(actual_capture, verify))
    monkeypatch.setattr(lab.app.state, "debugger_jobs", jobs)
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase == "ready" and not jobs.occupied)
    assert_public_debugger_activity(lab, False)
    with ThreadPoolExecutor(1) as audio:
        request = audio.submit(jobs.status, claim)
        try:
            assert rechecking.wait(5)
            assert_public_debugger_activity(lab, True)
            assert jobs.status(claim).phase == "verifying"
            assert jobs.cancel(claim).phase == "cancelled"
            with pytest.raises(LabError) as busy:
                jobs.start(start)
            assert busy.value.code == "debugger_busy"
        finally:
            release.set()
        result = request.result(5)
    assert result.phase == "cancelled" and result.capture is None
    assert_public_debugger_activity(lab, False)


def test_stale_ready_claim_rejects_archived_values(actual_capture, make_jobs):
    start, _capture = actual_capture

    def stale():
        raise LabError("checkpoint_changed", "The checkpoint changed.", status=409)

    jobs = make_jobs(completed(actual_capture, stale))
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase == "ready")
    result = jobs.status(claim)
    assert result.phase == "failed" and result.error.code == "checkpoint_changed"
    assert result.capture is None
    assert jobs.status(claim).capture is None


def test_record_is_evicted_without_polling(actual_capture, make_jobs):
    start, _capture = actual_capture
    jobs = make_jobs(completed(actual_capture), ttl=.06)
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job is None)
    with pytest.raises(LabError) as gone:
        jobs.status(claim)
    assert gone.value.code == "debugger_job_unavailable"


def test_forget_and_reset_revoke_completed_capabilities(actual_capture, make_jobs):
    start, _capture = actual_capture
    jobs = make_jobs(completed(actual_capture))
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase == "ready")
    jobs.revoke_run("f" * 12)
    assert jobs._job.phase == "ready"
    jobs.revoke_run(start.source.run_id)
    with pytest.raises(LabError):
        jobs.status(claim)

    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase == "ready")
    assert jobs.revoke_all()
    with pytest.raises(LabError):
        jobs.status(claim)


def poll(check_stop, seconds):
    """Call the job's stop check as the child exchange does while it waits."""
    until = monotonic() + seconds
    while monotonic() < until:
        check_stop()
        sleep(.01)


def failed_with(jobs, start, code):
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase in {"ready", "failed"})
    result = jobs.status(claim)
    assert result.phase == "failed" and result.error.code == code, result


def test_a_slow_child_start_is_not_taken_from_the_capture_time(actual_capture, make_jobs):
    """The child's start (Python and PyTorch importing) moves the job's deadline on by its length (lab-016)."""
    start, capture = actual_capture

    def producer(_request, check_stop, phase):
        phase("running")
        with check_stop.child_start() as child_ready:
            poll(check_stop, .5)
            child_ready()
        poll(check_stop, .1)
        phase("verifying")
        return CompletedCapture(capture, lambda: None)

    jobs = make_jobs(producer, deadline=.3)
    claim = ticket(start, jobs.start(start))
    pause_until(lambda: jobs._job.phase in {"ready", "failed"})
    assert jobs.status(claim).phase == "ready"


def test_the_capture_time_still_runs_once_the_child_is_ready(actual_capture, make_jobs):
    start, capture = actual_capture

    def producer(_request, check_stop, phase):
        phase("running")
        with check_stop.child_start() as child_ready:
            poll(check_stop, .1)
            child_ready()
        poll(check_stop, 5)
        return CompletedCapture(capture, lambda: None)

    began = monotonic()
    failed_with(make_jobs(producer, deadline=.3), start, "debugger_timeout")
    assert monotonic() - began < 3


def test_a_child_that_never_becomes_ready_gets_no_more_time(actual_capture, make_jobs):
    """Leaving the start without the child ready (its own start-up limit ran out) ends the exemption."""
    start, capture = actual_capture

    def producer(_request, check_stop, phase):
        phase("running")
        with check_stop.child_start():
            poll(check_stop, .5)
        check_stop()
        return CompletedCapture(capture, lambda: None)

    failed_with(make_jobs(producer, deadline=.3), start, "debugger_timeout")


def test_a_cancel_is_honoured_while_the_child_starts(actual_capture, make_jobs):
    start, capture = actual_capture
    starting = Event()

    def producer(_request, check_stop, phase):
        phase("running")
        with check_stop.child_start():
            starting.set()
            poll(check_stop, 5)
        return CompletedCapture(capture, lambda: None)

    jobs = make_jobs(producer)
    claim = ticket(start, jobs.start(start))
    assert starting.wait(5)
    began = monotonic()
    jobs.cancel(claim)
    # The worker leaves its five-second wait at the next check, not when it ends.
    pause_until(lambda: not jobs.occupied)
    assert monotonic() - began < 2


def test_admission_refusal_is_immediate_and_a_later_job_can_start(actual_capture):
    start, _capture = actual_capture
    admissions = 0

    @contextmanager
    def admit():
        nonlocal admissions
        admissions += 1
        if admissions == 1:
            raise LabError("model_state_busy", "Another inspection is running.", status=409)
        yield completed(actual_capture)

    jobs = CaptureJobs(admit)
    try:
        with pytest.raises(LabError) as busy:
            jobs.start(start)
        assert busy.value.code == "model_state_busy"
        claim = ticket(start, jobs.start(start))
        pause_until(lambda: jobs._job.phase == "ready")
        assert jobs.status(claim).capture is not None
        assert admissions == 2
    finally:
        jobs.shutdown(timeout=2)
