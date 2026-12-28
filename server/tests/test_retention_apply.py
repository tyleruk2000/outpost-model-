"""Apply a confirmed preview once, one exact file at a time, under the real guards."""
import errno
import hashlib
import os
from contextlib import contextmanager

import pytest

from modellab.catalogue import admission as catalogue_admission
from modellab.errors import LabError
from modellab.training import placed_weights
from modellab.training.retention import apply as retention_apply, confirmation as retention_confirmation, retire as retention_retire, sources as retention_sources, staging as retention_staging
from modellab.training.retention.plan import KeepAllPolicy, LimitingPolicy, read_policy
from modellab.training.retention.publication import registered_local
from test_retention_preview import LIMIT, location, managed_root, native, running_lab, tree  # noqa: F401

POLICY = LimitingPolicy.model_validate(LIMIT)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def finished_run(root, tmp_path, mode="local"):
    """A finished run with checkpoints 0 and 3 and snapshots 1 and 2, with the managed Host active."""
    with running_lab(root) as lab:
        run_id = native(lab, location(lab, tmp_path / "weights") if mode == "named" else "local")
        local = root / "runs" / run_id
        record = placed_weights.load(local)
        owner = local
        if record is not None:
            with placed_weights.root(local, record) as folder:
                owner = folder.path
        worker = lab.app.state.worker
        with worker._host.active():
            yield lab, worker, run_id, local, owner


def _last_byte_changed(raw: bytes) -> bytes:
    """`raw` with its last byte made different, always. A saved file is a zip archive,
    which ends in a zero byte, so writing a zero there would leave its bytes as they were."""
    return raw[:-1] + bytes([raw[-1] ^ 1])


def saves(owner):
    return {path.relative_to(owner).as_posix(): digest(path) for path in owner.glob("*/step_*.pt")}


@pytest.mark.parametrize("mode", ["local", "named"])
def test_apply_removes_exactly_the_confirmed_snapshots_and_records_the_policy(managed_root, tmp_path, mode):
    with finished_run(managed_root, tmp_path, mode) as (lab, worker, run_id, local, owner):
        before = saves(owner)
        sizes = {step: (owner / "snapshots" / f"step_{step}.pt").stat().st_size for step in (1, 2)}
        view, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        assert {(row.format, row.step) for row in view.entries if row.would_remove} == {("snapshot", 1), ("snapshot", 2)}
        outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.stopped is None and outcome.not_removed == ()
        assert {(item.source.step, item.bytes) for item in outcome.removed} == set(sizes.items())
        assert saves(owner) == {name: value for name, value in before.items() if not name.startswith("snapshots/")}
        assert read_policy((local / "checkpoint-retention.json").read_bytes()) == POLICY
        assert not retention_retire.pending(managed_root, run_id)
        # The token is single use.
        with pytest.raises(LabError) as problem:
            retention_apply.apply(worker, run_id, token)
        assert problem.value.code == "retention_confirmation_changed"


def test_keep_all_after_a_limit_removes_nothing(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, KeepAllPolicy(version=1, mode="keep_all"))
        before = saves(owner)
        outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.removed == () and outcome.not_removed == () and outcome.stopped is None
        assert saves(owner) == before
        assert read_policy((local / "checkpoint-retention.json").read_bytes()).mode == "keep_all"


def refused_untouched(worker, root, run_id, token, code):
    before = tree(root)
    with pytest.raises(LabError) as problem:
        retention_apply.apply(worker, run_id, token)
    assert problem.value.code == code
    assert tree(root) == before


def test_expired_and_other_run_tokens_remove_nothing(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        other = native(lab)
        _, foreign = retention_confirmation.propose(managed_root, other, POLICY)
        refused_untouched(worker, managed_root, run_id, foreign, "retention_confirmation_changed")
        refused_untouched(worker, managed_root, run_id, "x" * 32, "retention_confirmation_changed")
        now = 100.0
        monkeypatch.setattr(retention_confirmation, "monotonic", lambda: now)
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        now += retention_confirmation.TTL_SECONDS
        refused_untouched(worker, managed_root, run_id, token, "retention_confirmation_changed")


@pytest.mark.parametrize("change", ["replaced", "policy", "protected", "browser", "new_save", "deleted"])
def test_a_change_after_the_preview_removes_nothing(managed_root, tmp_path, change):
    from modellab.training.retention import browser as retention_browser

    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        snapshot = owner / "snapshots" / "step_2.pt"
        if change == "replaced":
            snapshot.write_bytes(_last_byte_changed(snapshot.read_bytes()))
        elif change == "policy":
            (local / "checkpoint-retention.json").write_bytes(b'{"version":1,"mode":"keep_all"}')
        elif change == "protected":
            with retention_sources.protect(managed_root, [registered_local(local, "snapshot", 2)]):
                pass
        elif change == "browser":
            source = registered_local(local, "snapshot", 2)
            verified = retention_browser.VerifiedSource(source, "a" * 64, False, lambda: None)
            tab = "t" * 32
            receipt = retention_browser.issue(managed_root, tab, verified)["receipt"]
            retention_browser.acquire(managed_root, tab, [receipt], False)
        elif change == "new_save":
            (owner / "snapshots" / "step_4.pt").write_bytes(snapshot.read_bytes())
        else:
            worker.delete(run_id)
        before = tree(managed_root)
        with pytest.raises(LabError) as problem:
            retention_apply.apply(worker, run_id, token)
        assert problem.value.code in {"retention_confirmation_changed", "run_not_found"}
        assert tree(managed_root) == before


def test_training_or_continue_is_refused_and_the_token_can_be_used_after(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with monkeypatch.context() as busy:
            busy.setattr(worker, "_run_id", run_id)
            refused_untouched(worker, managed_root, run_id, token, "run_in_progress")
        outcome = retention_apply.apply(worker, run_id, token)
        assert len(outcome.removed) == 2


def test_a_foreign_reader_holds_removal_back(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with catalogue_admission.reader(managed_root):
            refused_untouched(worker, managed_root, run_id, token, "retention_busy")


@pytest.mark.parametrize("change", ["replaced", "protected"])
def test_a_change_between_files_stops_and_keeps_the_rest(managed_root, tmp_path, monkeypatch, change):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        first = owner / "snapshots" / "step_1.pt"
        real = retention_apply._remove_one
        calls = []
        held = []

        def between(host, data_dir, run, confirmed, source, sha):
            calls.append(source.step)
            if len(calls) == 2:
                if change == "replaced":
                    first.write_bytes(_last_byte_changed(first.read_bytes()))
                else:
                    use = retention_sources.protect(managed_root, [registered_local(local, "snapshot", 1)])
                    held.append(use)
                    use.__enter__()
            return real(host, data_dir, run, confirmed, source, sha)

        monkeypatch.setattr(retention_apply, "_remove_one", between)
        try:
            expected = digest(first) if change == "protected" else None
            outcome = retention_apply.apply(worker, run_id, token)
        finally:
            for use in held:
                use.__exit__(None, None, None)
        assert calls == [2, 1]
        assert [item.source.step for item in outcome.removed] == [2]
        assert [source.step for source in outcome.not_removed] == [1]
        assert outcome.stopped.code == "retention_changed"
        assert first.is_file() and not (owner / "snapshots" / "step_2.pt").exists()
        if expected is not None:
            assert digest(first) == expected
        assert not retention_retire.pending(managed_root, run_id)


def test_two_proposals_applied_at_once_remove_the_confirmed_files_once(managed_root, tmp_path):
    """Review of the f01594c0 fixes: two previews of the same run confirmed at the same moment.
    One apply removes the confirmed files; the other finds the evidence changed and removes nothing."""
    import threading

    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        before = saves(owner)
        tokens = [retention_confirmation.propose(managed_root, run_id, POLICY)[1] for _ in range(2)]
        start = threading.Barrier(2)
        replies = []

        def apply(token):
            start.wait(30)
            replies.append(lab.client.post(f"/api/runs/{run_id}/retention/apply", json={"token": token}))

        threads = [threading.Thread(target=apply, args=(token,)) for token in tokens]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
        codes = sorted(reply.status_code for reply in replies)
        assert codes == [200, 409], [reply.text for reply in replies]
        done, = (reply.json() for reply in replies if reply.status_code == 200)
        refused, = (reply.json() for reply in replies if reply.status_code == 409)
        assert sorted(item["step"] for item in done["removed"]) == [1, 2] and done["stopped"] is None
        assert refused["error"]["code"] == "retention_confirmation_changed"
        assert saves(owner) == {name: value for name, value in before.items() if not name.startswith("snapshots/")}
        assert not retention_retire.pending(managed_root, run_id)


def test_a_link_out_of_the_run_swapped_in_between_files_stops_with_a_reason_and_touches_nothing_there(
        managed_root, tmp_path, monkeypatch):
    """Review of the f01594c0 fixes: the snapshots folder is replaced by a link to a folder outside
    the lab after the first file went and after the second was observed again. The storage refuses
    to follow it (an OSError), which used to escape the apply as a server error that hid the file
    already removed. Now the apply stops with a reason, reports what it removed, and nothing outside
    the lab is touched."""
    import shutil

    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        outside = tmp_path / "outside-snapshots"
        real = retention_retire._retire
        calls = []

        def swapping(host, catalogue, approval, *, proof=None):
            calls.append(approval.source.step)
            if len(calls) == 2:
                shutil.move(owner / "snapshots", outside)
                (owner / "snapshots").symlink_to(outside, target_is_directory=True)
            return real(host, catalogue, approval, proof=proof)

        monkeypatch.setattr(retention_retire, "_retire", swapping)
        applied = lab.client.post(f"/api/runs/{run_id}/retention/apply", json={"token": token})
        assert applied.status_code == 200, applied.text
        body = applied.json()
        assert [(item["format"], item["step"]) for item in body["removed"]] == [("snapshot", 2)]
        assert body["not_removed"] == [{"format": "snapshot", "step": 1}]
        assert body["stopped"]["code"] == "retention_changed"
        assert sorted(path.name for path in outside.iterdir()) == ["step_1.pt"]
        assert not retention_retire.pending(managed_root, run_id)


def test_a_full_disk_stops_with_a_truthful_recoverable_state(managed_root, tmp_path, monkeypatch):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        checkpoints = {name: value for name, value in saves(owner).items() if name.startswith("checkpoints/")}
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)

        def full(self, *args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as disk:
            disk.setattr(retention_staging.Stage, "record", full)
            outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.removed == ()
        assert [source.step for source in outcome.not_removed] == [2, 1]
        assert outcome.stopped.code == "retention_write_failed"
        assert (owner / "snapshots" / "step_1.pt").is_file()
        assert {name: value for name, value in saves(owner).items() if name.startswith("checkpoints/")} == checkpoints
        # The interrupted file's operation is recorded, and blocks any further apply.
        assert retention_retire.pending(managed_root, run_id)
        _, again = retention_confirmation.propose(managed_root, run_id, POLICY)
        refused_untouched(worker, managed_root, run_id, again, "retention_retirement_pending")


def test_settling_through_a_link_swapped_in_keeps_the_record_and_says_why(managed_root, tmp_path, monkeypatch):
    """Second review of d16b1fa7: a recorded removal whose snapshots folder is then replaced by a
    link out of the lab. Settling it refuses with a stated reason (not a server error), keeps the
    record and touches nothing at the link's far end; with the folder back it settles."""
    import shutil

    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)

        def full(self, *args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as disk:
            disk.setattr(retention_staging.Stage, "record", full)
            assert retention_apply.apply(worker, run_id, token).stopped.code == "retention_write_failed"
        assert retention_retire.pending(managed_root, run_id)
        # Beside the lab's root, on its filesystem, and moved by rename: the folder that comes
        # back must be the very same folder, or recovery rightly refuses it. On GitHub's Linux
        # the root is on /dev/shm and `tmp_path` on another filesystem, where a move is a copy.
        outside = managed_root.parent / "outside-snapshots"
        os.rename(owner / "snapshots", outside)
        (owner / "snapshots").symlink_to(outside, target_is_directory=True)
        kept = {path.name: digest(path) for path in outside.iterdir()}
        settled = lab.client.post(f"/api/runs/{run_id}/retention/settle", json={})
        assert settled.status_code == 409, settled.text
        assert settled.json()["error"]["code"] == "retention_write_failed"
        assert retention_retire.pending(managed_root, run_id)
        assert {path.name: digest(path) for path in outside.iterdir()} == kept
        (owner / "snapshots").unlink()
        os.rename(outside, owner / "snapshots")
        assert retention_retire.recover(managed_root) in {"restored", "settled"}
        assert not retention_retire.pending(managed_root, run_id)


@pytest.mark.parametrize("failure", ["storage", "changed"])
def test_a_failure_tidying_the_stage_after_the_record_is_cleared_reports_the_file_as_removed(
        managed_root, tmp_path, monkeypatch, failure):
    """Second review of d16b1fa7: once the removal's record is cleared, the file is gone. A refusal
    while the empty staging folder is tidied away afterwards must not report it as not removed."""
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        before = saves(owner)
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)

        def untidy(self, receipt):
            if failure == "storage":
                raise OSError(errno.EIO, "Input/output error")
            raise retention_staging._changed()

        monkeypatch.setattr(retention_staging.Stage, "finish", untidy)
        outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.stopped is None and outcome.not_removed == ()
        assert sorted(item.source.step for item in outcome.removed) == [1, 2]
        assert saves(owner) == {name: value for name, value in before.items() if not name.startswith("snapshots/")}
        assert not retention_retire.pending(managed_root, run_id)


def test_a_token_sent_for_another_run_is_not_used_up(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with pytest.raises(LabError) as problem:
            with retention_confirmation.claim(managed_root, "another-run", token):
                pytest.fail("A token was claimed for another run.")
        assert problem.value.code == "retention_confirmation_changed"
        outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.stopped is None and len(outcome.removed) == 2
