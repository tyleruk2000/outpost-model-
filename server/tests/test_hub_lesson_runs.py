"""The Hub lesson's run routes (`hub_lesson/runs.py`) in the running app, with the real
training worker's lease and a stand-in child: the request and picture checks, refusals
that never queue, privacy, the picture route, job folders and their sweep, and the
lab's busy accounting. No sandbox, model or optional environment is needed."""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import time
from pathlib import Path

import pytest

from conftest import running_lab
from hub_lesson_support import FakeLease, FakeWorker, ended, gone, header, make_runs, png, wait_until
from modellab.errors import LabError
from modellab.hub_lesson import catalogue, jobs, process, runs
from modellab.hub_lesson.process import Limits

URL = "/api/hub-lesson/runs"


@pytest.fixture
def lab(tmp_path):
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs = make_runs(lab.data_dir, lab.app.state.worker, tmp=tmp_path, bus=lab.app.state.bus)
        yield lab
        try:
            lab.app.state.hub_runs.close()
        except RuntimeError:
            pass


def post(lab, phrases, body=None, *, content_type="image/png", picture="own", **headers):
    sent = {runs.HEADER: header(phrases, picture), **headers}
    if content_type is not None:
        sent["Content-Type"] = content_type
    return lab.client.post(URL, content=png() if body is None else body, headers=sent)


def error(response) -> tuple[int, str]:
    return response.status_code, response.json()["error"]["code"]


def finished(lab) -> dict:
    return ended(lab.app.state.hub_runs)


def test_run_returns_stages_and_maps(lab):
    response = post(lab, ["a cat", "a remote", "a blanket"])
    assert response.status_code == 200, response.text
    summary = response.json()
    assert set(summary) == {"id", "state", "stage", "stages", "error"} and summary["state"] == "running"
    assert finished(lab)["state"] == "finished"
    result = lab.client.get(f"{URL}/latest")
    assert result.headers["cache-control"] == "no-store"
    body = result.json()
    assert body["id"] == summary["id"] and body["state"] == "finished"
    assert len(base64.b64decode(body["maps"])) == 3 * 352 * 352 * 4
    assert body["reply"]["phrases"] == 3 and body["phrases"] == ["a cat", "a remote", "a blanket"]
    status = lab.client.get("/api/hub-lesson").json()
    assert status["latest_run"] == {key: body[key] for key in ("id", "state", "stage", "stages", "error")}


def test_the_real_lease_is_released_for_the_next_job(lab):
    assert post(lab, ["a cat"]).status_code == 200
    finished(lab)
    worker = lab.app.state.worker
    assert worker.work_status()[2] is False and worker._auxiliary is None
    with worker.auxiliary_operation("after-the-run", lambda: False) as lease:
        lease.confirm_teardown()


def test_picture_over_10_mib_refused_while_reading(lab):
    big = png() + b"\0" * (runs.MAX_PICTURE_BYTES)
    assert error(post(lab, ["a cat"], big)) == (413, "hub_picture_too_many_bytes")

    def stream():  # no Content-Length: refused while reading
        yield png()
        for _ in range(11):
            yield b"\0" * (1024 * 1024)

    response = lab.client.post(URL, content=stream(), headers={runs.HEADER: header(["a cat"]),
                                                               "Content-Type": "image/png"})
    assert error(response) == (413, "hub_picture_too_many_bytes")
    assert not jobs.jobs_dir(lab.data_dir).exists()


def test_not_png_or_jpeg_refused(lab):
    assert error(post(lab, ["a cat"], b"GIF89a" + b"\0" * 64)) == (422, "hub_picture_unreadable")
    assert error(post(lab, ["a cat"], b"RIFF\0\0\0\0WEBPVP8 " + b"\0" * 64)) == (422, "hub_picture_unreadable")
    assert error(post(lab, ["a cat"], content_type="text/plain")) == (422, "hub_picture_unreadable")
    assert error(post(lab, ["a cat"], content_type=None)) == (422, "hub_picture_unreadable")
    # a PNG sent as a JPEG
    assert error(post(lab, ["a cat"], content_type="image/jpeg")) == (422, "hub_picture_unreadable")
    assert lab.app.state.hub_runs.summary() is None


def test_header_dimensions_over_4096_refused_before_launch(lab, monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError("nothing may start")

    monkeypatch.setattr(process.subprocess, "Popen", no_process)
    for width, height in ((4097, 10), (10, 4097), (4096, 4097), (4096, 4096 + 1)):
        assert error(post(lab, ["a cat"], png(width, height))) == (422, "hub_picture_too_large")
    assert not jobs.jobs_dir(lab.data_dir).exists()


def test_phrase_rules(lab):
    for phrases in ([], ["a", "b", "c", "d", "e"], ["x" * 61], [" "], ["a\nb"], [3], "a cat"):
        assert error(post(lab, phrases)) == (422, "hub_phrases_invalid"), phrases
    # 60 characters, accents and an emoji (sent as \\u escapes, as the header must be ASCII)
    accepted = post(lab, ["x" * 60, "crème brûlée", "a 🐈"])
    assert accepted.status_code == 200, accepted.text
    finished(lab)
    assert lab.client.get(f"{URL}/latest").json()["phrases"] == ["x" * 60, "crème brûlée", "a 🐈"]


@pytest.mark.parametrize("value", [None, "not json", json.dumps({"phrases": ["a"]}),
                                   json.dumps({"phrases": ["a"], "picture": "own", "operation_id": "x"}),
                                   json.dumps({"phrases": ["a"], "picture": "theirs",
                                               "operation_id": "6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f"})])
def test_a_malformed_request_header_is_refused(lab, value):
    headers = {"Content-Type": "image/png"}
    if value is not None:
        headers[runs.HEADER] = value
    assert error(lab.client.post(URL, content=png(), headers=headers)) == (422, "hub_run_request_invalid")


def test_a_header_that_is_not_ascii_is_refused(lab):
    raw = json.dumps({"phrases": ["café"], "picture": "own",
                      "operation_id": "6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f"}, ensure_ascii=False).encode("utf-8")
    response = lab.client.post(URL, content=png(), headers={runs.HEADER: raw, "Content-Type": "image/png"})
    assert error(response) == (422, "hub_run_request_invalid")


@pytest.mark.parametrize(("status", "message"), [
    (("run-1", 0, True), "A training run is using the model slot."),
    ((None, 2, True), "Training runs are waiting for the model slot, and they go first."),
    ((None, 0, True), "Another model job is using the model slot."),
])
def test_slot_busy_is_refused_not_queued(tmp_path, status, message):
    data = tmp_path / "data"
    data.mkdir()
    hub = make_runs(data, FakeWorker(refuse=True, status=status), tmp=tmp_path)
    with pytest.raises(LabError) as refused:
        hub.start(runs.parse_request(header(["a cat"])), png(), "image/png")
    assert (refused.value.status, refused.value.code, refused.value.message) == (409, "training_busy", message)
    assert "queue" in refused.value.hint
    assert hub.summary() is None and not hub.busy()


def test_another_auxiliary_lease_refuses_the_run(lab):
    worker = lab.app.state.worker
    with worker.auxiliary_operation("someone-else", lambda: False) as lease:
        response = post(lab, ["a cat"])
        lease.confirm_teardown()
    assert error(response) == (409, "training_busy")
    assert response.json()["error"]["message"] == "Another model job is using the model slot."
    assert lab.app.state.hub_runs.summary() is None


def test_the_native_flock_held_elsewhere_refuses_the_run(lab, tmp_path):
    fd = jobs.take_flock(tmp_path / "native.lock")
    try:
        response = post(lab, ["a cat"])
    finally:
        os.close(fd)
    assert error(response) == (409, "model_slot_busy")
    assert lab.app.state.worker._auxiliary is None  # the lease was given back
    assert post(lab, ["a cat"]).status_code == 200
    finished(lab)


def test_a_second_run_is_refused_while_one_runs(lab):
    first = post(lab, ["load"]).json()
    assert error(post(lab, ["a cat"])) == (409, "hub_run_running")
    lab.client.post(f"{URL}/{first['id']}/stop")


def test_too_little_free_memory_refuses(lab):
    lab.app.state.hub_runs.available_memory = lambda: 1024**3
    response = post(lab, ["a cat"])
    assert error(response) == (409, "hub_memory_low")
    assert "1.0 GiB" in response.json()["error"]["message"]
    assert lab.app.state.worker._auxiliary is None and lab.app.state.hub_runs.summary() is None


def test_the_memory_refusal_states_the_lab_limit_and_never_rounds_available_up():
    from modellab.hub_lesson.runs import memory_low

    # 3.5 GiB is the measured limit; ".0f" made it "4 GiB", and 3.46 GiB available read "3.5"
    message = memory_low(int(3.46 * 1024**3), process.LIMITS.minimum_available_bytes).message
    assert message == ("This computer has 3.4 GiB of memory available; a run needs at least 3.5 GiB.")
    assert memory_low(2 * 1024**3, 2 * 1024**3).message.endswith("needs at least 2.0 GiB.")


@pytest.mark.parametrize(("state", "code"), [("absent", "hub_model_not_downloaded"),
                                             ("downloading", "hub_model_downloading"),
                                             ("changed", "hub_model_files_changed")])
def test_model_files_not_ready_refuse(lab, state, code):
    lab.app.state.hub_runs.model_state = lambda: state
    assert error(post(lab, ["a cat"])) == (409, code)


def test_model_files_changed_refuses(lab, monkeypatch):
    """The full re-hash under the slot finds a difference: the run fails before any process."""
    def changed(data, check_stop):
        raise LabError("hub_model_files_changed", "The model files changed.", None, status=409)

    def no_process(*args, **kwargs):
        raise AssertionError("nothing may start")

    monkeypatch.setattr(process.subprocess, "Popen", no_process)
    lab.app.state.hub_runs.verify_model = changed
    assert post(lab, ["a cat"]).status_code == 200
    final = finished(lab)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_model_files_changed"
    assert lab.app.state.worker._auxiliary is None


def test_a_failure_before_the_child_still_gives_the_slot_back(lab, monkeypatch):
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(jobs, "make_job", full_disk)
    assert post(lab, ["a cat"]).status_code == 200
    final = finished(lab)
    assert final["state"] == "failed" and final["error"]["code"] == "hub_run_failed"
    assert lab.app.state.worker._auxiliary is None and not lab.app.state.hub_runs.busy()
    assert not jobs.flock_held_elsewhere(lab.app.state.hub_runs.lock_path)


def test_stop_while_checking_the_model_files(lab):
    started = []

    def slow(data, check_stop):
        started.append(True)
        while True:
            check_stop()
            time.sleep(0.01)

    lab.app.state.hub_runs.verify_model = slow
    summary = post(lab, ["a cat"]).json()
    wait_until(lambda: started)
    stopped = lab.client.post(f"{URL}/{summary['id']}/stop").json()
    assert stopped["state"] == "stopped" and lab.app.state.worker._auxiliary is None


def test_no_picture_or_phrase_in_events_logs_or_errors(lab, caplog):
    caplog.set_level(logging.DEBUG)
    events = []
    lab.app.state.bus.listen(lambda event: events.append(json.dumps(event)))
    secret = "secretive purple giraffe"
    picture = png(text=b"Comment\0PICTUREMARK")
    post(lab, ["a cat", secret], picture)
    finished(lab)
    post(lab, ["crash", secret], picture)
    failed = finished(lab)
    refusals = [post(lab, [secret, "x" * 61], picture).text, post(lab, [secret], png(5000, 5000)).text,
                post(lab, [secret], b"GIF89a" + b"PICTUREMARK").text, json.dumps(failed)]
    seen = "\n".join(events + refusals + [record.getMessage() for record in caplog.records])
    assert "hub_lesson.stage" in seen and "hub_lesson.run" in seen
    assert secret not in seen and "giraffe" not in seen and "PICTUREMARK" not in seen
    assert str(lab.data_dir) not in "\n".join(events + refusals)


def test_picture_route_names_no_file(lab):
    assert error(lab.client.get(f"{URL}/latest/picture")) == (404, "hub_run_absent")
    assert error(lab.client.get(f"{URL}/latest")) == (404, "hub_run_absent")
    picture = png(text=b"Comment\0kept as sent")
    post(lab, ["a cat"], picture)
    finished(lab)
    response = lab.client.get(f"{URL}/latest/picture")
    assert response.status_code == 200 and response.content == picture
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "content-disposition" not in response.headers


def test_the_example_picture_runs_with_an_empty_body(lab, tmp_path):
    example = tmp_path / "coco.png"
    example.write_bytes(png(640, 480))
    lab.app.state.hub_runs.verify_example = lambda data: example
    response = lab.client.post(URL, headers={runs.HEADER: header(["a cat"], "example")})
    assert response.status_code == 200, response.text
    finished(lab)
    body = lab.client.get(f"{URL}/latest").json()
    assert body["picture"] == "example" and body["picture_width"] == 640
    assert error(post(lab, ["a cat"], picture="example")) == (422, "hub_run_request_invalid")


def test_next_run_deletes_the_previous_folder(lab):
    first = post(lab, ["a cat"]).json()
    finished(lab)
    assert jobs.job_dir(lab.data_dir, first["id"]).is_dir()
    second = post(lab, ["a cat"]).json()
    finished(lab)
    assert not jobs.job_dir(lab.data_dir, first["id"]).exists()
    assert [p.name for p in jobs.jobs_dir(lab.data_dir).iterdir()] == [second["id"]]


def test_stop_and_clear_routes(lab):
    summary = post(lab, ["load"]).json()
    assert error(lab.client.delete(f"{URL}/{summary['id']}")) == (409, "hub_run_not_clearable")
    assert error(lab.client.post(f"{URL}/{'0' * 32}/stop")) == (404, "hub_run_unknown")
    assert lab.client.post(f"{URL}/{summary['id']}/stop").json()["state"] == "stopped"
    assert lab.app.state.worker._auxiliary is None  # the real lease was confirmed and released
    assert lab.client.delete(f"{URL}/{summary['id']}").json() == {"id": summary["id"], "cleared": True}
    assert not jobs.job_dir(lab.data_dir, summary["id"]).exists()
    assert lab.client.get("/api/hub-lesson").json()["latest_run"] is None


def test_system_reports_busy_during_a_run(lab):
    from modellab import reset_data

    summary = post(lab, ["load"]).json()
    wait_until(lambda: (jobs.job_dir(lab.data_dir, summary["id"]) / "output" / "grandchild.pid").is_file())
    assert lab.client.get("/api/system").json()["activity"]["busy"] is True
    with pytest.raises(LabError) as refused:
        reset_data._assert_idle(lab.app.state)
    # Work this lab is doing is named as such ("still doing work"), before the prior-job
    # guard's "no verified record", which is for a child no running work owns.
    assert refused.value.code == "reset_busy"
    lab.client.post(f"{URL}/{summary['id']}/stop")
    assert lab.client.get("/api/system").json()["activity"]["busy"] is False


def test_delete_lab_data_names_an_unconfirmed_hub_folder_no_run_owns(lab):
    """An idle lab beside a started Hub child whose end is not confirmed: the prior-job
    guard still refuses, with its own answer."""
    from modellab import reset_data

    job = jobs.make_job(lab.data_dir, "b" * 32)
    (job / jobs.LAUNCHED).write_bytes(b"")
    assert lab.app.state.hub_runs.busy() is False
    assert lab.client.get("/api/system").json()["activity"]["unsettled_chat_jobs"] is True
    with pytest.raises(LabError) as refused:
        reset_data._assert_idle(lab.app.state)
    assert refused.value.code == "chat_ownership_unresolved"
    assert job.is_dir()


def test_storage_and_delete_lab_data_name_the_job_folders(lab):
    post(lab, ["a cat"])
    finished(lab)
    rest = {row["id"]: row["name"] for row in lab.client.get("/api/storage").json()["rest"]}
    assert rest["hub-lesson"] == "Use a model from the Hub: the latest run's picture, phrases and results"


def test_unsupported_platform_without_sandbox_exec(tmp_path, monkeypatch):
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", tmp_path / "no-sandbox-exec")
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs.model_state = lambda: "ready"
        assert error(post(lab, ["a cat"])) == (409, "unsupported_platform")


def test_unsupported_platform_says_what_works_here(tmp_path, monkeypatch):
    """On Linux the script of step 4 runs; in the lab's Docker container it cannot (no uv,
    no files), so the hint must not say it does."""
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", tmp_path / "no-sandbox-exec")
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs.model_state = lambda: "ready"
        monkeypatch.delenv("MODELLAB_CONTAINER", raising=False)
        assert "step 4's commands can run CLIPSeg without the lab" in post(lab, ["a cat"]).json()["error"]["hint"]
        monkeypatch.setenv("MODELLAB_CONTAINER", "1")
        hint = post(lab, ["a cat"]).json()["error"]["hint"]
        assert "outside the lab's Docker container" in hint and "runs CLIPSeg without the lab" not in hint


def test_environment_missing_is_said(tmp_path, monkeypatch):
    present = tmp_path / "sandbox-exec"
    present.write_text("")
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", present)
    monkeypatch.setenv(catalogue.ENVIRONMENT_VARIABLE, str(tmp_path / "missing" / "python"))
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs.model_state = lambda: "ready"
        response = post(lab, ["a cat"])
        assert error(response) == (409, "hub_environment_missing")
        assert "uv sync --locked --python 3.13" in response.json()["error"]["hint"]


def test_a_relative_environment_path_is_refused_before_launch(tmp_path, monkeypatch):
    """A relative `MODELLAB_HUB_MODELS_PYTHON` names a file only from where the lab was
    started; the model process starts elsewhere and crashed (`hub_run_crashed`). It is
    refused before anything starts, saying what to set, even when the file exists from here."""
    present = tmp_path / "sandbox-exec"
    present.write_text("")
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", present)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(catalogue.ENVIRONMENT_VARIABLE, "bin/python")
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs.model_state = lambda: "ready"
        response = post(lab, ["a cat"])
        assert error(response) == (409, "hub_environment_relative")
        said = response.json()["error"]
        assert "MODELLAB_HUB_MODELS_PYTHON" in said["message"] and "full path" in said["message"]
        assert "restart the lab" in said["hint"]
        assert not (lab.data_dir / "hub-lesson" / "jobs").exists() or not any((lab.data_dir / "hub-lesson" / "jobs").iterdir())


def _settled_job(data: Path, run_id: str, *, age: float = 0.0, state: str = "finished") -> Path:
    job = jobs.make_job(data, run_id)
    (job / "input" / "picture").write_bytes(png())
    record = {"id": run_id, "state": state, "stage": None, "stages": [], "error": None, "picture": "own",
              "phrases": ["a cat"], "picture_type": "png", "picture_width": 64, "picture_height": 48,
              "started_at": 0, "finished_at": 0, "reply": None, "peak_rss_bytes": 0, "rss_sample_count": 0,
              "seconds": 0}
    jobs.write_json(job / jobs.STATE, record)
    (job / jobs.LAUNCHED).touch()
    jobs.write_json(job / jobs.RECEIPT, {"child_exit_confirmed": True, "return_code": 0})
    then = time.time() - age
    os.utime(job, (then, then))
    return job


def test_sweep_removes_folders_older_than_24_hours(tmp_path):
    data = tmp_path / "data"
    old = _settled_job(data, "a" * 32, age=25 * 3600)
    older_but_newer = _settled_job(data, "b" * 32, age=3600)
    newest = _settled_job(data, "c" * 32, age=60, state="running")
    never_started = jobs.make_job(data, "d" * 32)
    os.utime(never_started, (time.time() - 30 * 3600,) * 2)
    hub = make_runs(data, FakeWorker(), tmp=tmp_path)
    assert not old.exists() and not older_but_newer.exists() and not never_started.exists()
    assert newest.exists()
    # the lab stopped during that run: it reads as stopped, and is saved so
    summary = hub.summary()
    assert summary["state"] == "stopped" and summary["error"]["code"] == "hub_run_interrupted"
    assert json.loads((newest / jobs.STATE).read_text())["state"] == "stopped"


def test_sweep_keeps_an_unconfirmed_folder_while_the_flock_is_held(tmp_path):
    data = tmp_path / "data"
    job = _settled_job(data, "e" * 32, state="running")
    (job / jobs.RECEIPT).unlink()  # started, exit never confirmed
    fd = jobs.take_flock(tmp_path / "native.lock")  # as an orphaned child would hold it
    try:
        hub = make_runs(data, FakeWorker(), tmp=tmp_path)
        assert job.exists()
        summary = hub.summary()
        assert summary["state"] == "teardown_unconfirmed" and summary["error"]["code"] == "hub_run_still_ending"
        with pytest.raises(LabError) as refused:
            hub.picture()
        assert refused.value.code == "hub_run_absent"
        with pytest.raises(LabError) as refused:
            hub.start(runs.parse_request(header(["a cat"])), png(), "image/png")
        assert refused.value.code == "model_slot_busy"
        assert job.exists()
    finally:
        os.close(fd)
    hub = make_runs(data, FakeWorker(), tmp=tmp_path)
    assert not job.exists() and hub.summary() is None


def test_a_run_requested_after_the_earlier_child_ended_clears_its_kept_folder(tmp_path):
    """lab-6vp: the lab died while a Hub child ran and restarted before the child ended, so
    the start-up sweep kept the folder, and the locked prior-job guard then refused every
    native job. Once the child has ended (it held the flock), requesting a Hub run sweeps
    again: the folder goes, the run goes ahead, and other native work is allowed again."""
    from modellab.tuning import chat_ownership

    with running_lab(tmp_path / "data") as lab:
        job = _settled_job(lab.data_dir, "e" * 32, state="running")
        (job / jobs.RECEIPT).unlink()  # started, exit never confirmed
        fd = jobs.take_flock(tmp_path / "native.lock")  # the orphaned child, still running
        try:
            hub = lab.app.state.hub_runs = make_runs(lab.data_dir, lab.app.state.worker, tmp=tmp_path,
                                                     bus=lab.app.state.bus)
            assert hub.summary()["error"]["code"] == "hub_run_still_ending"
            # While the child runs, its folder stays and the run is refused.
            assert error(post(lab, ["a cat"]))[1] in {"model_slot_busy", "chat_ownership_unresolved"}
            assert job.exists()
        finally:
            os.close(fd)  # the child ends
        try:
            response = post(lab, ["a cat"])
            assert response.status_code == 200, response.text
            assert finished(lab)["state"] == "finished"
            assert not job.exists()
            chat_ownership.assert_jobs_settled(lab.data_dir)
        finally:
            hub.close()


def test_a_held_slot_after_a_confirmed_exit_can_be_cleared_after_a_restart(tmp_path, monkeypatch):
    """lab-26g: the child's exit was confirmed but the lease refused to give the slot back,
    so the lab held it until it restarted. After the restart nothing is running: the run
    says so in its own words, is saved so, and can be cleared."""
    data = tmp_path / "data"
    data.mkdir()

    def refused(self):
        raise RuntimeError("Auxiliary custody is not settled")

    with monkeypatch.context() as patch:
        patch.setattr(FakeLease, "confirm_teardown", refused)
        hub = make_runs(data, FakeWorker(), tmp=tmp_path)
        summary = hub.start(runs.parse_request(header(["a cat"])), png(), "image/png")
        wait_until(lambda: not hub._current.thread.is_alive())
    # Before the restart (lab-4dn): the slot is still held, so the run is not cleared and
    # nothing new starts, but its words say the model process ended and nothing is running.
    before = hub.summary()
    assert before["state"] == "teardown_unconfirmed" and before["stage"] is None
    assert before["error"] == runs.slot_still_held() == {
        "code": "hub_run_slot_still_held",
        "message": "The model process ended, but the lab could not confirm that the model slot was free, "
                   "so it is holding the slot. Nothing is running.",
        "hint": "Restart the lab to free the slot."}
    job = jobs.job_dir(data, summary["id"])
    assert jobs.confirmed(job)  # the child's exit was confirmed; only the slot was held
    assert json.loads((job / jobs.STATE).read_text())["error"]["code"] == "hub_run_slot_still_held"
    assert hub.busy()
    with pytest.raises(LabError) as not_cleared:
        hub.clear(summary["id"])
    assert (not_cleared.value.code, not_cleared.value.message, not_cleared.value.hint) == (
        "hub_run_not_clearable", "This run cannot be cleared while the lab holds its model slot.",
        "Restart the lab to free the slot.")
    with pytest.raises(LabError) as not_started:
        hub.start(runs.parse_request(header(["a dog"])), png(), "image/png")
    assert (not_started.value.code, not_started.value.message, not_started.value.hint) == (
        "hub_run_slot_still_held", "The model process of the last run ended, but the lab could not confirm "
        "that the model slot was free, so it is holding the slot. Nothing is running.",
        "Restart the lab to free the slot.")
    assert job.is_dir() and hub.summary() == before
    for fd in hub._kept_flocks:  # the lab restarts: its process, and so its flock, ends
        os.close(fd)

    restarted = make_runs(data, FakeWorker(), tmp=tmp_path)
    after = restarted.summary()
    assert after["state"] == "failed" and after["stage"] is None
    assert after["error"] == {
        "code": "hub_run_slot_held",
        "message": "The model process ended, but the lab could not confirm that the model slot was free, "
                   "so it held the slot until it restarted. Nothing is running now.",
        "hint": "Clear this run, or run again."}
    assert json.loads((job / jobs.STATE).read_text())["error"]["code"] == "hub_run_slot_held"
    assert not restarted.busy()
    assert restarted.clear(summary["id"]) == {"id": summary["id"], "cleared": True}
    assert not job.exists() and restarted.summary() is None


def test_an_unconfirmed_exit_kept_by_the_sweep_still_says_it_may_be_ending(tmp_path):
    """lab-26g: a run whose child's exit was not confirmed keeps its earlier words and no Clear."""
    data = tmp_path / "data"
    job = _settled_job(data, "e" * 32, state="teardown_unconfirmed")
    jobs.write_json(job / jobs.RECEIPT, {"child_exit_confirmed": False, "return_code": None})
    fd = jobs.take_flock(tmp_path / "native.lock")  # as an orphaned child would hold it
    try:
        hub = make_runs(data, FakeWorker(), tmp=tmp_path)
        summary = hub.summary()
        assert summary["state"] == "teardown_unconfirmed" and summary["error"]["code"] == "hub_run_still_ending"
        with pytest.raises(LabError) as refused:
            hub.clear("e" * 32)
        assert refused.value.code == "hub_run_not_clearable"
    finally:
        os.close(fd)


def test_the_still_ending_hint_says_run_again_then_restart_the_computer():
    # Running again sweeps as a restart of the lab would, so restarting the lab adds nothing.
    # A child of an earlier lab that still holds the flock after its time limit is ended only
    # by restarting the computer (or by hand).
    hint = runs.still_ending()["hint"]
    assert "Run again" in hint and "restart the computer" in hint and "restart the lab" not in hint


def test_the_locked_guard_settles_hub_lesson_folders(tmp_path):
    """`chat_ownership.assert_jobs_settled` calls `jobs.inspect_jobs` (the owner-approved line)."""
    from modellab.tuning import chat_ownership

    data = tmp_path / "data"
    data.mkdir()
    chat_ownership.assert_jobs_settled(data)  # nothing there
    _settled_job(data, "a" * 32)
    jobs.make_job(data, "b" * 32)  # never started
    chat_ownership.assert_jobs_settled(data)
    unconfirmed = _settled_job(data, "c" * 32)
    for receipt in (None, {"child_exit_confirmed": False, "return_code": None}):
        (unconfirmed / jobs.RECEIPT).unlink(missing_ok=True)
        if receipt is not None:
            (unconfirmed / jobs.RECEIPT).write_text(json.dumps(receipt))
        with pytest.raises(LabError) as refused:
            chat_ownership.assert_jobs_settled(data)
        assert refused.value.code == "chat_ownership_unresolved"


def test_inspect_jobs_ignores_a_hidden_plain_file_only(tmp_path):
    """Finder writes `.DS_Store` (and `._name` copies on some drives) into a folder a person
    opens. Such a plain file can hold no child, so it must not block every model job; a
    hidden folder, a link or any other unexpected name still does."""
    from modellab.tuning import chat_ownership

    data = tmp_path / "data"
    data.mkdir()
    _settled_job(data, "a" * 32)
    root = jobs.jobs_dir(data)
    (root / ".DS_Store").write_bytes(b"\0" * 64)
    (root / ("._" + "a" * 32)).write_bytes(b"\0" * 16)
    (root / ("a" * 32) / ".DS_Store").write_bytes(b"\0" * 64)  # inside a job: the guard never lists it
    chat_ownership.assert_jobs_settled(data)
    for unexpected in (lambda: (root / ".hidden").mkdir(),
                       lambda: (root / ".link").symlink_to(root / ("a" * 32)),
                       lambda: (root / "notes.txt").write_text("x")):
        unexpected()
        with pytest.raises(LabError) as refused:
            chat_ownership.assert_jobs_settled(data)
        assert refused.value.code == "chat_ownership_unresolved"
        for name in (".hidden", ".link", "notes.txt"):
            path = root / name
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
    chat_ownership.assert_jobs_settled(data)


def test_the_native_lock_is_the_chat_lessons(monkeypatch):
    import tempfile

    assert jobs.NATIVE_LOCK == Path(tempfile.gettempdir()) / f"modellab-chat-native-{os.getuid()}.lock"


def test_lab_shutdown_ends_a_running_child(tmp_path):
    started = []
    real = subprocess.Popen

    def recording(*args, **kwargs):
        child = real(*args, **kwargs)
        started.append(child)
        return child

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(process.subprocess, "Popen", recording)
        with running_lab(tmp_path / "data") as lab:
            hub = make_runs(lab.data_dir, lab.app.state.worker, tmp=tmp_path, bus=lab.app.state.bus,
                            limits=Limits(deadline_seconds=60))
            lab.app.state.hub_runs = hub
            summary = post(lab, ["load"]).json()
            wait_until(lambda: started)
    assert gone(started[0].pid)
    receipt = json.loads((jobs.job_dir(tmp_path / "data", summary["id"]) / jobs.RECEIPT).read_text())
    assert receipt["child_exit_confirmed"] is True
    assert hub.summary()["state"] == "stopped"


def test_the_body_is_refused_while_it_is_read():
    """No Content-Length: the picture is refused at the block that passes 10 MiB, not after the
    whole body is buffered (the test client buffers a streamed body, so `_body` is driven here)."""
    import asyncio

    sent = []

    class Streamed:
        headers: dict = {}

        async def stream(self):
            for _ in range(64):
                sent.append(1)
                yield b"\0" * (1024 * 1024)

    with pytest.raises(LabError) as refused:
        asyncio.run(runs._body(Streamed(), runs.MAX_PICTURE_BYTES))
    assert refused.value.code == "hub_picture_too_many_bytes"
    assert len(sent) == 11
    for length in ("12000000", "1e9", "-1", "٣"):
        Streamed.headers = {"content-length": length}
        with pytest.raises(LabError):
            asyncio.run(runs._body(Streamed(), runs.MAX_PICTURE_BYTES))


def test_a_run_still_ending_refuses_a_new_one_as_running(tmp_path):
    """Between the run's end and the slot being given back its state already reads as ended;
    a new run is refused as this lesson's own, not as some other model job's."""
    import threading

    data = tmp_path / "data"
    data.mkdir()
    hub = make_runs(data, FakeWorker(refuse=True), tmp=tmp_path)
    release = threading.Event()
    thread = threading.Thread(target=release.wait, daemon=True)
    thread.start()
    try:
        hub._current = runs.Run(id="f" * 32, request=runs.parse_request(header(["a cat"])), picture_type="png",
                                width=64, height=48, state="finished", thread=thread)
        with pytest.raises(LabError) as refused:
            hub.start(runs.parse_request(header(["a cat"])), png(), "image/png")
        assert refused.value.code == "hub_run_running"
    finally:
        release.set()


def test_a_stopping_lab_says_so(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    hub = make_runs(data, FakeWorker(), tmp=tmp_path)
    hub.close()
    with pytest.raises(LabError) as refused:
        hub.start(runs.parse_request(header(["a cat"])), png(), "image/png")
    assert refused.value.code == "training_busy"
    assert refused.value.message == "The lab is stopping, so it starts no new model work."


@pytest.mark.parametrize("foreign", [{"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
                                     {"Origin": "http://evil.example"}])
def test_a_page_on_another_site_cannot_start_stop_or_clear_a_run(lab, foreign):
    assert error(post(lab, ["a cat"], **foreign))[0] == 403
    assert lab.app.state.hub_runs.summary() is None and not jobs.jobs_dir(lab.data_dir).exists()
    summary = post(lab, ["load"]).json()
    try:
        assert error(lab.client.post(f"{URL}/{summary['id']}/stop", headers=foreign))[0] == 403
        assert error(lab.client.delete(f"{URL}/{summary['id']}", headers=foreign))[0] == 403
        assert error(lab.client.get(f"{URL}/latest", headers=foreign))[0] == 403
        assert error(lab.client.get(f"{URL}/latest/picture", headers=foreign))[0] == 403
        assert lab.app.state.hub_runs.summary()["state"] == "running"
    finally:
        lab.client.post(f"{URL}/{summary['id']}/stop")
