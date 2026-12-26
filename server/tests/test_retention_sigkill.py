"""Plan step 12: the crash matrix with a real process killed by SIGKILL at each boundary of a removal.

`test_retention_startup.py` simulates a crash by raising at each boundary inside the
test process. Here a child process runs the real apply and kills itself with SIGKILL
right after (or before) the boundary's real call, so no `finally`, no lock release and
no exit handler runs. Then the lab starts on that data folder. Every case expects
exactly one confirmed file gone or none, every other saved file byte for byte as it
was, nothing left staged (but see before_intent), a later removal still working, and
the managed lock free again afterwards.

What this cannot prove: SIGKILL is not a power cut, so it does not show that data
written with fsync survives losing power; and it runs on this Mac's filesystem only.
"""
import hashlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission
from modellab.training.retention import apply as retention_apply, confirmation as retention_confirmation, retire as retention_retire
from test_retention_apply import POLICY
from test_retention_preview import managed_root, native  # noqa: F401

TESTS = Path(__file__).resolve().parent

CHILD = r'''
import os, signal, sys
from pathlib import Path
root, run_id, where, name, when = sys.argv[1:6]
from conftest import running_lab
from modellab.training.retention import apply as retention_apply, confirmation as retention_confirmation, policy as retention_policy, retire as retention_retire, staging as retention_staging
from test_retention_apply import POLICY
target = {"retire": retention_retire, "stage": retention_staging.Stage, "policy": retention_policy}[where]
real = getattr(target, name)

def dying(*args, **kwargs):
    if when == "after":
        real(*args, **kwargs)
    os.kill(os.getpid(), signal.SIGKILL)

with running_lab(Path(root)) as lab:
    worker = lab.app.state.worker
    with worker._host.active():
        _, token = retention_confirmation.propose(Path(root), run_id, POLICY)
        setattr(target, name, dying)
        retention_apply.apply(worker, run_id, token)
sys.exit(3)
'''

# boundary: (where, name, before or after the real call, snapshot 2 gone after restart)
BOUNDARIES = {
    "after_policy": ("policy", "write", "after", False),
    "before_intent": ("retire", "_write_intent", "before", False),
    "after_intent": ("retire", "_write_intent", "after", True),
    "after_move": ("stage", "move", "after", False),
    "after_receipt": ("stage", "record", "after", True),
    "after_unlink": ("stage", "remove", "after", True),
    "after_ownership": ("retire", "_settle_ownership", "after", True),
}


def digests(folder):
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.rglob("*.pt") if path.is_file()}


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_sigkill_at_each_boundary_then_start_up_leaves_one_file_gone_or_none(managed_root, boundary):
    where, name, when, gone = BOUNDARIES[boundary]
    with running_lab(managed_root) as lab:
        run_id = native(lab)
    owner = managed_root / "runs" / run_id
    snapshot = owner / "snapshots" / "step_2.pt"
    before = digests(owner)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])}
    child = subprocess.run([sys.executable, "-c", CHILD, str(managed_root), run_id, where, name, when],
                           cwd=TESTS, env=environment, capture_output=True, text=True, timeout=120)
    assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]
    with running_lab(managed_root) as restarted:
        with restarted.app.state.worker._host.active():
            assert not retention_retire.pending(managed_root, run_id)
        after = digests(owner)
        assert snapshot.exists() is not gone
        expected = {key: value for key, value in before.items() if not (gone and key == "snapshots/step_2.pt")}
        # Exactly the one confirmed file is affected, and every other save is byte for byte as it was.
        assert after == expected
        # The private staging directory is made before the intent is recorded, so a kill
        # in between (before_intent) leaves it behind, empty. Start-up now removes such a
        # folder (empty, the lab's own, and named by no record), so every case ends clean.
        assert list(owner.glob(".retire-*")) == []
        with restarted.app.state.worker._host.active():
            view, token = retention_confirmation.propose(managed_root, run_id, POLICY)
            outcome = retention_apply.apply(restarted.app.state.worker, run_id, token)
        assert outcome.stopped is None
        left = {path.name for path in owner.glob("snapshots/step_*.pt")}
        if boundary == "after_move":
            # Known and recorded in the plan: a file put back keeps its old ownership
            # receipt, so it counts as unregistered and is kept for good, never removed.
            row, = [row for row in view.entries if (row.format, row.step) == ("snapshot", 2)]
            assert "unregistered" in row.protected and left == {"step_2.pt"}
        else:
            assert left == set()
    # The killed process's hold on the data folder is gone: the folder can be owned again.
    with catalogue_admission.owner(managed_root):
        pass


FULL_CHILD = r'''
import os, signal, sys
from pathlib import Path
root, run_id = sys.argv[1:3]
from conftest import running_lab
from modellab.training.retention import apply as retention_apply, check as retention_check, confirmation as retention_confirmation, retire as retention_retire
from modellab.training.retention.plan import LimitingPolicy
from test_retention_preview import LIMIT
real = retention_retire._write_intent

def dying(catalogue, control, intent):
    raw = real(catalogue, control, intent)
    if intent.approval.source.format == "checkpoint":
        os.kill(os.getpid(), signal.SIGKILL)
    return raw

with running_lab(Path(root)) as lab:
    worker = lab.app.state.worker
    with worker._host.active():
        checked = retention_check.check(worker, run_id)
        proof = retention_check.held(Path(root), run_id, checked.id)
        _, token = retention_confirmation.propose(Path(root), run_id, LimitingPolicy.model_validate(LIMIT), proof)
        retention_retire._write_intent = dying
        retention_apply.apply(worker, run_id, token)
sys.exit(3)
'''


def test_sigkill_after_a_full_checkpoint_intent_keeps_the_file_until_the_person_finishes(managed_root, tmp_path, monkeypatch):
    from test_retention_full import stopped_with_older_full

    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
    full = owner / "checkpoints" / "step_2.pt"
    kept = hashlib.sha256(full.read_bytes()).hexdigest()
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])}
    child = subprocess.run([sys.executable, "-c", FULL_CHILD, str(managed_root), run_id],
                           cwd=TESTS, env=environment, capture_output=True, text=True, timeout=180)
    assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]
    with running_lab(managed_root) as restarted:
        # D4: start-up leaves a full checkpoint's interrupted removal waiting, file intact.
        assert hashlib.sha256(full.read_bytes()).hexdigest() == kept
        client = restarted.client
        assert client.post(f"/api/runs/{run_id}/retention/preview", json={}).json()["interrupted_removal"] == "checkpoint"
        key = client.post(f"/api/runs/{run_id}/retention/check", json={}).json()["check"]
        settled = client.post(f"/api/runs/{run_id}/retention/settle", json={"check": key})
        assert settled.status_code == 200 and settled.json() == {"settled": True, "restored": False}
        assert not full.exists() and (owner / "checkpoints" / "step_4.pt").is_file()
    with catalogue_admission.owner(managed_root):
        pass


FULL_STAGE_CHILD = r'''
import os, signal, sys
from pathlib import Path
root, run_id, name = sys.argv[1:4]
from conftest import running_lab
from modellab.training.retention import apply as retention_apply, check as retention_check, confirmation as retention_confirmation, staging as retention_staging
from modellab.training.retention.plan import LimitingPolicy
from test_retention_preview import LIMIT
real = getattr(retention_staging.Stage, name)

def dying(self, *args, **kwargs):
    result = real(self, *args, **kwargs)
    if self.payload.path.name == "checkpoints":
        os.kill(os.getpid(), signal.SIGKILL)
    return result

with running_lab(Path(root)) as lab:
    worker = lab.app.state.worker
    with worker._host.active():
        checked = retention_check.check(worker, run_id)
        proof = retention_check.held(Path(root), run_id, checked.id)
        _, token = retention_confirmation.propose(Path(root), run_id, LimitingPolicy.model_validate(LIMIT), proof)
        setattr(retention_staging.Stage, name, dying)
        retention_apply.apply(worker, run_id, token)
sys.exit(3)
'''


def no_proof_at_start_up(*args, **kwargs):
    pytest.fail("Start-up ran a continued-training proof (D4 forbids it).")


@pytest.mark.parametrize("boundary", ["move", "record", "remove"])
def test_sigkill_inside_a_full_checkpoint_removal_never_finishes_it_at_start_up(managed_root, tmp_path, monkeypatch,
                                                                               boundary):
    """D4 at the three later kill points of a full checkpoint's removal: start-up runs no proof and
    removes nothing; the file is back (move not yet recorded), set aside (recorded) or already gone
    (unlinked), every other saved file is byte for byte as it was, and the person finishes it."""
    from test_retention_full import stopped_with_older_full
    from modellab.training.retention import continuation as retention_continuation

    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
    full = owner / "checkpoints" / "step_2.pt"
    kept = hashlib.sha256(full.read_bytes()).hexdigest()
    before = digests(owner)
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS.parent), str(TESTS)])}
    child = subprocess.run([sys.executable, "-c", FULL_STAGE_CHILD, str(managed_root), run_id, boundary],
                           cwd=TESTS, env=environment, capture_output=True, text=True, timeout=300)
    assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]
    killed = digests(owner)
    with monkeypatch.context() as start_up:
        start_up.setattr(retention_continuation, "verify", no_proof_at_start_up)
        start_up.setattr(retention_continuation, "_exchange", no_proof_at_start_up)
        restarted = running_lab(managed_root)
        lab = restarted.__enter__()
    try:
        # Start-up changed no saved file at all, other than putting back a file whose move was not recorded.
        after = digests(owner)
        staged = [path for path in owner.glob(".retire-*/weights")]
        if boundary == "move":
            assert after == {**killed, "checkpoints/step_2.pt": kept} and staged == []
        else:
            assert after == killed
            assert "checkpoints/step_2.pt" not in after
        if boundary == "record":
            assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in staged] == [kept]
        elif boundary == "remove":
            assert staged == []
        # Every other save that is still there is byte for byte as it was before the apply.
        assert all(before[key] == value for key, value in after.items())
        client = lab.client
        shown = client.post(f"/api/runs/{run_id}/retention/preview", json={}).json()
        if boundary == "move":
            assert shown["interrupted_removal"] is None
            return
        assert shown["interrupted_removal"] == "checkpoint"
        # Finishing needs a fresh check, then removes exactly the one recorded file.
        refused = client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert refused.status_code == 409 and digests(owner) == after
        key = client.post(f"/api/runs/{run_id}/retention/check", json={}).json()["check"]
        settled = client.post(f"/api/runs/{run_id}/retention/settle", json={"check": key})
        assert settled.status_code == 200 and settled.json() == {"settled": True, "restored": False}
        assert digests(owner) == {key: value for key, value in after.items() if key != "checkpoints/step_2.pt"}
        assert list(owner.glob(".retire-*")) == [] and (owner / "checkpoints" / "step_4.pt").is_file()
    finally:
        restarted.__exit__(None, None, None)
    with catalogue_admission.owner(managed_root):
        pass
