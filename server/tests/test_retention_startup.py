"""An interrupted removal is settled at start-up for a snapshot only, and waits for the person for a full checkpoint."""
from shared_deletion import delete_item
import hashlib

import pytest

from modellab.training.retention import apply as retention_apply, confirmation as retention_confirmation, retire as retention_retire, staging as retention_staging
from test_retention_apply import POLICY, finished_run
from test_retention_full import stopped_with_older_full
from test_retention_preview import LIMIT, managed_root, running_lab  # noqa: F401


class Crash(BaseException):
    """Stands in for the process dying at a protocol boundary: no handler catches it."""


def crash_after(target, name):
    real = getattr(target, name)

    def crashing(*args, **kwargs):
        real(*args, **kwargs)
        raise Crash(name)

    return crashing


def crash_before(*args, **kwargs):
    raise Crash("before")


BOUNDARIES = {
    # boundary: (patch target, name, crash after the real call?, snapshot gone after restart, still pending)
    "before_intent": (retention_retire, "_write_intent", False, False, False),
    "after_intent": (retention_retire, "_write_intent", True, True, False),
    # No receipt yet: start-up puts the exact staged file back under its own name.
    "after_move": (retention_staging.Stage, "move", True, False, False),
    "after_receipt": (retention_staging.Stage, "record", True, True, False),
    "after_unlink": (retention_staging.Stage, "remove", True, True, False),
    "after_ownership": (retention_retire, "_settle_ownership", True, True, False),
}


def digests(folder):
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*") if path.is_file()}


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_a_crash_at_each_boundary_then_start_up_leaves_one_file_gone_or_none(managed_root, tmp_path, monkeypatch, boundary):
    target, name, after, gone, still_pending = BOUNDARIES[boundary]
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        snapshot = owner / "snapshots" / "step_2.pt"
        original = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        others = {key: value for key, value in digests(owner).items()
                  if key.startswith(("checkpoints/", "snapshots/")) and key != "snapshots/step_2.pt"}
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with monkeypatch.context() as patch:
            patch.setattr(target, name, crash_after(target, name) if after else crash_before)
            with pytest.raises(Crash):
                retention_apply.apply(worker, run_id, token)
    with running_lab(managed_root) as restarted:
        with restarted.app.state.worker._host.active():
            assert retention_retire.pending(managed_root, run_id) is still_pending
        assert snapshot.exists() is not gone
        if not gone:
            assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == original
        staged = [path for path in owner.glob(".retire-*/weights")]
        assert staged == []
        after_files = {key: value for key, value in digests(owner).items()
                       if key.startswith(("checkpoints/", "snapshots/")) and key != "snapshots/step_2.pt"}
        # Exactly the one confirmed file is affected; step 1, never reached, is untouched.
        assert after_files == others


def test_a_changed_policy_at_start_up_keeps_the_staged_bytes(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with monkeypatch.context() as patch:
            patch.setattr(retention_staging.Stage, "record",
                          crash_after(retention_staging.Stage, "record"))
            with pytest.raises(Crash):
                retention_apply.apply(worker, run_id, token)
    (local / "checkpoint-retention.json").write_bytes(b'{"version":1,"mode":"keep_all"}')
    with running_lab(managed_root) as restarted:
        with restarted.app.state.worker._host.active():
            assert retention_retire.pending(managed_root, run_id)
        staged, = owner.glob(".retire-*/weights")
        assert staged.is_file()
        shown = restarted.client.post(f"/api/runs/{run_id}/retention/preview", json={}).json()
        assert shown["interrupted_removal"] == "snapshot"


def test_an_interrupted_full_removal_waits_for_the_person_then_settles_with_a_check(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        key = lab.client.post(f"/api/runs/{run_id}/retention/check", json={}).json()["check"]
        token = lab.client.post(f"/api/runs/{run_id}/retention/propose",
                                json={"policy": LIMIT, "check": key}).json()["token"]
        real = retention_retire._write_intent

        def crash_on_full(catalogue, control, intent):
            raw = real(catalogue, control, intent)
            if intent.approval.source.format == "checkpoint":
                raise Crash("after_intent")
            return raw

        with monkeypatch.context() as patch:
            patch.setattr(retention_retire, "_write_intent", crash_on_full)
            with lab.app.state.worker._host.active(), pytest.raises(Crash):
                retention_apply.apply(lab.app.state.worker, run_id, token)
    full = owner / "checkpoints" / "step_2.pt"
    kept = hashlib.sha256(full.read_bytes()).hexdigest()
    with running_lab(managed_root) as restarted:
        # Start-up leaves it: the file is still there and the record still names it.
        assert hashlib.sha256(full.read_bytes()).hexdigest() == kept
        client = restarted.client
        shown = client.post(f"/api/runs/{run_id}/retention/preview", json={}).json()
        assert shown["interrupted_removal"] == "checkpoint"
        refused = client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert refused.status_code == 409 and full.is_file()
        # A new apply is blocked until it is settled.
        token = client.post(f"/api/runs/{run_id}/retention/propose", json={"policy": LIMIT}).json()["token"]
        blocked = client.post(f"/api/runs/{run_id}/retention/apply", json={"token": token})
        assert blocked.json()["error"]["code"] == "retention_retirement_pending"
        key = client.post(f"/api/runs/{run_id}/retention/check", json={}).json()["check"]
        events = []
        restarted.app.state.worker.bus.listen(events.append)
        settled = client.post(f"/api/runs/{run_id}/retention/settle", json={"check": key})
        assert settled.status_code == 200, settled.text
        assert settled.json() == {"settled": True, "restored": False}
        # Finishing it announces exactly that one file, as an apply does (plan step 8).
        assert [event for event in events if event["type"] == "run.checkpoint_removed"] == [
            {"type": "run.checkpoint_removed", "run_id": run_id, "removed": [{"format": "checkpoint", "step": 2}]}]
        assert not full.exists() and (owner / "checkpoints" / "step_4.pt").is_file()
        again = client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert again.json()["error"]["code"] == "retention_nothing_pending"


def interrupt(worker, run_id, token, monkeypatch, target, name):
    with monkeypatch.context() as patch:
        patch.setattr(target, name, crash_after(target, name))
        with pytest.raises(Crash):
            retention_apply.apply(worker, run_id, token)


@pytest.mark.parametrize("damage", [b"{not json", b'{"id": "x"}', b"[]"])
def test_a_damaged_record_of_an_interrupted_removal_never_stops_the_lab_starting(managed_root, tmp_path, monkeypatch,
                                                                                  damage):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_retire, "_write_intent")
        control = sorted((managed_root / ".checkpoint-retirement").iterdir())
    (local / "config.json").write_bytes(damage)
    snapshot = owner / "snapshots" / "step_2.pt"
    with running_lab(managed_root) as restarted:
        assert restarted.client.get("/api/runs").status_code == 200
        # Nothing was removed: the file and the record of the removal are both kept.
        assert snapshot.is_file()
        assert sorted((managed_root / ".checkpoint-retirement").iterdir()) == control


def test_settle_at_startup_never_raises_an_ordinary_exception(managed_root, tmp_path, monkeypatch, caplog):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_retire, "_write_intent")

        def broken(*args, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(retention_retire, "_complete", broken)
        assert retention_retire.settle_at_startup(worker._host) == "kept"
        assert "RuntimeError" in caplog.text
        assert (owner / "snapshots" / "step_2.pt").is_file()
        assert retention_retire.pending(managed_root, run_id)


@pytest.mark.parametrize("mode", ["local", "named"])
def test_a_crash_between_the_move_and_the_receipt_is_restored_at_start_up(managed_root, tmp_path, monkeypatch, mode):
    with finished_run(managed_root, tmp_path, mode) as (lab, worker, run_id, local, owner):
        snapshot = owner / "snapshots" / "step_2.pt"
        original = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        inode = snapshot.stat().st_ino
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_staging.Stage, "move")
        assert not snapshot.exists()
    with running_lab(managed_root) as restarted:
        worker = restarted.app.state.worker
        with worker._host.active():
            assert not retention_retire.pending(managed_root, run_id)
        # Restored, nothing removed: the same file is back under its own name, the stage is gone.
        assert snapshot.stat().st_ino == inode
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == original
        assert list(owner.glob(".retire-*")) == []
        # The lab can still open it.
        store = worker.store
        with store.open_step(store.get(run_id, measure=False), 2, format="snapshot", require_settled=True) as saved:
            assert saved is not None
        shown = restarted.client.post(f"/api/runs/{run_id}/retention/preview", json={"policy": LIMIT}).json()
        row, = (row for row in shown["entries"] if (row["format"], row["step"]) == ("snapshot", 2))
        # A named location's record keeps the new change time, as its own publication does. A local
        # run's ownership receipt still names the old one, so retention keeps that file from now on.
        assert row["protected"] == ([] if mode == "named" else ["unregistered"])
        # A later removal works again.
        with worker._host.active():
            _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
            outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.stopped is None, outcome
        assert not (owner / "snapshots" / "step_1.pt").exists()
        assert snapshot.exists() is (mode == "local")


@pytest.mark.parametrize("change", ["reappeared", "staged_changed"])
def test_a_restore_that_no_longer_matches_keeps_everything(managed_root, tmp_path, monkeypatch, change):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        snapshot = owner / "snapshots" / "step_2.pt"
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_staging.Stage, "move")
    staged, = owner.glob(".retire-*/weights")
    if change == "reappeared":
        snapshot.write_bytes(b"another file")
    else:
        with open(staged, "ab") as file:
            file.write(b"changed")
    before = digests(owner)
    with running_lab(managed_root) as restarted:
        with restarted.app.state.worker._host.active():
            assert retention_retire.pending(managed_root, run_id)
        assert digests(owner) == before and staged.is_file()
        refused = restarted.client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert refused.status_code == 409
        assert digests(owner) == before


def test_the_settle_route_restores_a_staged_file_with_no_receipt(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        snapshot = owner / "snapshots" / "step_2.pt"
        original = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_staging.Stage, "move")
    monkeypatch.setattr(retention_retire, "settle_at_startup", lambda host: "kept")
    with running_lab(managed_root) as restarted:
        assert not snapshot.exists()
        settled = restarted.client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert settled.status_code == 200, settled.text
        assert settled.json() == {"settled": False, "restored": True}
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == original
        assert list(owner.glob(".retire-*")) == []


def test_an_interrupted_full_removal_with_no_receipt_is_restored_at_start_up(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        full = owner / "checkpoints" / "step_2.pt"
        kept = hashlib.sha256(full.read_bytes()).hexdigest()
        key = lab.client.post(f"/api/runs/{run_id}/retention/check", json={}).json()["check"]
        token = lab.client.post(f"/api/runs/{run_id}/retention/propose",
                                json={"policy": LIMIT, "check": key}).json()["token"]
        real = retention_staging.Stage.move

        def crash_on_full(self, source, *args, **kwargs):
            moved = real(self, source, *args, **kwargs)
            if self.payload.path.name == "checkpoints":
                raise Crash("after_move")
            return moved

        with monkeypatch.context() as patch:
            patch.setattr(retention_staging.Stage, "move", crash_on_full)
            with lab.app.state.worker._host.active(), pytest.raises(Crash):
                retention_apply.apply(lab.app.state.worker, run_id, token)
        assert not full.exists()
    with running_lab(managed_root) as restarted:
        assert hashlib.sha256(full.read_bytes()).hexdigest() == kept
        with restarted.app.state.worker._host.active():
            assert not retention_retire.pending(managed_root, run_id)


def test_a_run_with_an_interrupted_removal_cannot_be_deleted(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        interrupt(worker, run_id, token, monkeypatch, retention_retire, "_write_intent")
        before = digests(managed_root)
        for kind in ("run", "run-snapshots"):
            refused = delete_item(lab.client, kind, run_id)
            assert refused.status_code == 409, refused.text
            assert refused.json()["error"]["code"] == "retention_retirement_pending"
            assert "interrupted" in refused.json()["error"]["message"]
        assert digests(managed_root) == before and local.is_dir()
        # Once the interrupted removal is finished, the run can be deleted.
        assert lab.client.post(f"/api/runs/{run_id}/retention/settle", json={}).json() == {"settled": True,
                                                                                         "restored": False}
        assert delete_item(lab.client, "run", run_id).status_code == 200
        assert not local.exists()
