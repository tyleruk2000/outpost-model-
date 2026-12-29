"""Plan step 9: a new save changes the evidence, so a pending proposal is refused; a running job's saves are never touched.

The owner decided (D1) that removal happens only from the button, after a fresh
preview and confirmation: no save ever starts a removal.
"""
from threading import Event

import pytest

from modellab.training.retention import confirmation as retention_confirmation
from test_initial_checkpoint import small_config
from test_retention_full import stopped_with_older_full
from test_retention_preview import LIMIT, managed_root, running_lab, tree  # noqa: F401
from test_runs_api import start, wait_for_status


def post(lab, run_id, action, body):
    return lab.client.post(f"/api/runs/{run_id}/retention/{action}", json=body)


def test_a_real_save_between_propose_and_apply_is_refused_and_removes_nothing(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        proposed = post(lab, run_id, "propose", {"policy": LIMIT})
        assert proposed.status_code == 200, proposed.text
        assert any(row["would_remove"] for row in proposed.json()["preview"]["entries"])
        # Continue trains steps 5 and 6 and saves them: the inventory the person saw is out of date.
        resumed = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 4})
        assert resumed.is_success, resumed.text
        wait_for_status(lab.client, run_id, "finished")
        assert (owner / "checkpoints" / "step_6.pt").is_file()
        before = tree(owner)
        applied = post(lab, run_id, "apply", {"token": proposed.json()["token"]})
        assert applied.status_code == 409 and applied.json()["error"]["code"] == "retention_confirmation_changed"
        assert tree(owner) == before
        assert not (local / "checkpoint-retention.json").exists()


def test_continue_asked_for_during_an_apply_waits_for_it_and_then_trains_on(managed_root, tmp_path, monkeypatch):
    """Review of the f01594c0 fixes: a run that is asked to start saving while an apply is part-way
    through. Continue waits until the apply has finished (the worker's run guard), so no save is
    written while confirmed files are being removed; then it trains on from the kept checkpoint."""
    from threading import Thread

    from modellab.training.retention import apply as retention_apply

    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        proposed = post(lab, run_id, "propose", {"policy": LIMIT})
        assert proposed.status_code == 200, proposed.text
        confirmed = [(row["format"], row["step"]) for row in proposed.json()["preview"]["entries"] if row["would_remove"]]
        assert confirmed and all(format == "snapshot" for format, _ in confirmed)
        inside, release = Event(), Event()
        real = retention_apply._remove_one

        def held(*args, **kwargs):
            inside.set()
            assert release.wait(60)
            return real(*args, **kwargs)

        monkeypatch.setattr(retention_apply, "_remove_one", held)
        replies = {}

        def ask(name, call):
            replies[name] = call()

        applying = Thread(target=ask, args=("apply", lambda: post(lab, run_id, "apply", {"token": proposed.json()["token"]})))
        applying.start()
        assert inside.wait(60)
        resuming = Thread(target=ask, args=("continue", lambda: lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 4})))
        resuming.start()
        # Liveness bound only: Continue must still be waiting while the apply is held.
        resuming.join(2)
        assert resuming.is_alive() and "continue" not in replies
        assert not (owner / "checkpoints" / "step_6.pt").exists()
        release.set()
        applying.join(60)
        resuming.join(60)
        assert replies["apply"].status_code == 200, replies["apply"].text
        assert sorted((item["format"], item["step"]) for item in replies["apply"].json()["removed"]) == sorted(confirmed)
        assert replies["continue"].is_success, replies["continue"].text
        wait_for_status(lab.client, run_id, "finished")
        assert sorted(path.name for path in (owner / "checkpoints").iterdir()) == ["step_0.pt", "step_2.pt", "step_4.pt", "step_6.pt"]


def test_the_saves_of_a_running_job_are_never_touched(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        worker = lab.app.state.worker
        written, release = Event(), Event()
        report = worker._report

        def barrier(run_id, row):
            report(run_id, row)
            if (row["type"], row["step"]) == ("run.checkpoint", 2):
                written.set()
                assert release.wait(20)

        with monkeypatch.context() as pause:
            pause.setattr(worker, "_report", barrier)
            run_id = start(lab, small_config(lab, device="cpu", steps=6, snapshot_interval=1))["id"]
            try:
                assert written.wait(20)
                owner = managed_root / "runs" / run_id
                before = tree(owner)
                with worker._host.active():
                    # A preview of a training run can be shown, but applying it is refused while it trains.
                    proposed = post(lab, run_id, "propose", {"policy": LIMIT})
                    assert proposed.status_code == 200, proposed.text
                    applied = post(lab, run_id, "apply", {"token": proposed.json()["token"]})
                    assert applied.status_code == 409 and applied.json()["error"]["code"] == "run_in_progress"
                    check = post(lab, run_id, "check", {})
                    assert check.status_code == 409 and check.json()["error"]["code"] in {"run_in_progress", "run_queued"}
                assert tree(owner) == before
                assert not (owner / "checkpoint-retention.json").exists()
            finally:
                release.set()
            wait_for_status(lab.client, run_id, "finished")
        assert (owner / "checkpoints" / "step_6.pt").is_file()
        # The run saved more after the preview, so the same confirmation is now refused too.
        after = tree(owner)
        with worker._host.active():
            late = post(lab, run_id, "apply", {"token": proposed.json()["token"]})
        assert late.status_code == 409 and late.json()["error"]["code"] == "retention_confirmation_changed"
        assert tree(owner) == after


def _changing(*args):
    from modellab.training.retention import preview as retention_preview

    raise retention_preview._changed()


def test_a_training_run_is_refused_in_words_about_training_not_storage_or_moving(managed_root, monkeypatch):
    """Try-out of 29 December 2026 (lab-g3c.11.9): while a run trained, Preview said "The saved-file
    inventory cannot be verified. Check the original storage" (its files changed under the scan),
    and the hint of Confirm and apply and of the check ended "then move it". Both now say the run
    is training and that the preview can be tried again once it stops."""
    from modellab.training.retention import preview as retention_preview

    with running_lab(managed_root) as lab:
        worker = lab.app.state.worker
        written, release = Event(), Event()
        report = worker._report

        def barrier(run_id, row):
            report(run_id, row)
            if (row["type"], row["step"]) == ("run.checkpoint", 2):
                written.set()
                assert release.wait(20)

        with monkeypatch.context() as pause:
            pause.setattr(worker, "_report", barrier)
            run_id = start(lab, small_config(lab, device="cpu", steps=6, snapshot_interval=1))["id"]
            try:
                assert written.wait(20)
                with worker._host.active():
                    proposed = post(lab, run_id, "propose", {"policy": LIMIT})
                    assert proposed.status_code == 200, proposed.text
                    for action, body in (("apply", {"token": proposed.json()["token"]}), ("check", {})):
                        refused = post(lab, run_id, action, body)
                        assert refused.status_code == 409, refused.text
                        error = refused.json()["error"]
                        assert error["code"] == "run_in_progress", (action, error)
                        assert "move" not in error["hint"] and "preview" in error["hint"].lower(), (action, error)
                    # A save written while the preview reads the folder, as a live run does to most scans.
                    with monkeypatch.context() as changing:
                        changing.setattr(retention_preview, "observe", _changing)
                        for action, body in (("preview", {}), ("propose", {"policy": LIMIT})):
                            refused = post(lab, run_id, action, body)
                            assert refused.status_code == 409, refused.text
                            error = refused.json()["error"]
                            assert error["code"] == "run_in_progress", (action, error)
                            assert "storage" not in error["hint"] and "training" in error["message"], (action, error)
            finally:
                release.set()
            wait_for_status(lab.client, run_id, "finished")
        # Once it has stopped training, the same failure keeps its own words about storage.
        with monkeypatch.context() as changing, worker._host.active():
            changing.setattr(retention_preview, "observe", _changing)
            settled = post(lab, run_id, "preview", {})
        assert settled.status_code == 409 and settled.json()["error"]["code"] == "retention_inventory_unavailable"
