"""An interrupted removal is settled at start-up for a snapshot only, and waits for the person for a full checkpoint."""
import hashlib

import pytest

from modellab.training import retention_apply, retention_confirmation, retention_retire, retention_staging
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
    "after_move": (retention_staging.Stage, "move", True, True, True),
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
        if still_pending:
            # The rename's new ctime cannot be proved without the receipt: the bytes are kept.
            assert len(staged) == 1 and hashlib.sha256(staged[0].read_bytes()).hexdigest() == original
        else:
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
        settled = client.post(f"/api/runs/{run_id}/retention/settle", json={"check": key})
        assert settled.status_code == 200, settled.text
        assert settled.json() == {"settled": True}
        assert not full.exists() and (owner / "checkpoints" / "step_4.pt").is_file()
        again = client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert again.json()["error"]["code"] == "retention_nothing_pending"
