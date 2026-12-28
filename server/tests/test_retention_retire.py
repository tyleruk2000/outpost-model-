"""Use the managed service and its real native publication receipts in retirement tests."""
import hashlib
import json
import subprocess
import sys
from contextlib import contextmanager

import pytest

from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner
from modellab.errors import LabError
from modellab.training import placed_weights
from modellab.training.retention import browser as retention_browser, publication as retention_publication, sources as retention_sources, retire as retention_retire, staging as retention_staging
from modellab.training.retention.plan import SaveIdentity
from modellab.training.loop import step_file_version
from test_retention_preview import LIMIT, location, managed_root, native, running_lab, tree  # noqa: F401


@contextmanager
def example(root, tmp_path, mode):
    with running_lab(root) as lab:
        destination = tmp_path / "weights"
        run = native(lab, location(lab, destination) if mode == "named" else "local")
        local = root / "runs" / run
        raw = json.dumps(LIMIT).encode()
        policy = local / "checkpoint-retention.json"
        policy.write_bytes(raw)
        worker = lab.app.state.worker
        with worker._host.active(), worker._changed:
            record = placed_weights.load(local)
            if record is None:
                owner = local
            else:
                with placed_weights.root(local, record) as folder:
                    owner = folder.path

            def selected(format, step):
                version = step_file_version((owner / (format + "s") / f"step_{step}.pt").stat())
                return SaveIdentity(run_id=run, format=format, step=step, version=version)

            yield {
                "root": root, "local": local, "owner": owner, "policy": policy,
                "checkpoint": owner / "checkpoints" / "step_3.pt",
                "snapshot": owner / "snapshots" / "step_2.pt",
                "source": selected("snapshot", 2), "published": selected("checkpoint", 3),
                "policy_sha256": hashlib.sha256(raw).hexdigest(),
                "operation_generation": retention_sources.protected(root, run)[0],
                "browser_generation": retention_browser.protected(root, run)[0],
            }


def authority(one):
    from modellab.training.retention.retire import Approval

    return Approval(source=one["source"], published=one["published"], policy_sha256=one["policy_sha256"],
                    operation_generation=one["operation_generation"], browser_generation=one["browser_generation"])


@pytest.mark.parametrize("mode", ["local", "named"])
def test_retire_registered_snapshot_and_only_its_ownership(managed_root, tmp_path, mode):
    from modellab.training.retention import retire as retention_retire

    with example(managed_root, tmp_path, mode) as one:
        newest = one["checkpoint"].read_bytes()
        before = one["snapshot"].stat().st_size
        assert retention_retire.retire_snapshot(managed_root, authority(one)) == before
        assert not one["snapshot"].exists()
        assert one["checkpoint"].read_bytes() == newest
        assert (one["owner"] / "snapshots" / "step_1.pt").is_file()
        if mode == "named":
            assert set(placed_weights.load(one["local"])["files"]["snapshots"]) == {"step_1.pt"}
        else:
            records = one["local"] / ".checkpoint-retention" / "receipts"
            assert not (records / "snapshot-2.json").exists()
            assert not (records / "snapshot-2.settled").exists()
            assert (records / "checkpoint-3.settled").is_file()
        assert not retention_retire.pending(managed_root, one["source"].run_id)


def test_refuses_changed_policy_or_external_reader_before_staging(managed_root, tmp_path):
    from modellab.training.retention import retire as retention_retire

    with example(managed_root, tmp_path, "local") as one:
        approval = authority(one)
        before = tree(managed_root)
        with catalogue_admission.reader(managed_root), pytest.raises(LabError, match="busy"):
            retention_retire.retire_snapshot(managed_root, approval)
        assert tree(managed_root) == before
        one["policy"].write_bytes(b'{"version":1,"mode":"keep_all"}')
        before = tree(managed_root)
        with pytest.raises(LabError):
            retention_retire.retire_snapshot(managed_root, approval)
        assert tree(managed_root) == before


@pytest.mark.parametrize("mode", ["local", "named"])
@pytest.mark.parametrize("after_unlink", [False, True])
def test_fresh_owner_reconciles_only_its_durable_exact_stage(managed_root, tmp_path, monkeypatch, mode, after_unlink):
    from modellab.training.retention import retire as retention_retire, staging as retention_staging

    with example(managed_root, tmp_path, mode) as one:
        approval = authority(one)
        remove = retention_staging.Stage.remove
        with monkeypatch.context() as failure:
            def interrupted(self, *args, **kwargs):
                if after_unlink:
                    remove(self, *args, **kwargs)
                raise OSError("injected retirement interruption")
            failure.setattr(retention_staging.Stage, "remove", interrupted)
            with pytest.raises(LabError) as problem:
                retention_retire.retire_snapshot(managed_root, approval)
            assert problem.value.code == "retention_write_failed"
        assert retention_retire.pending(managed_root, one["source"].run_id)
        assert not one["snapshot"].exists()
        stage, = one["owner"].glob(".retire-*")
        assert (stage / "staged.json").is_file()
        if after_unlink:
            assert not (stage / "weights").exists()
        else:
            assert (stage / "weights").stat().st_ino == one["source"].version[1]
        assert one["checkpoint"].is_file()
    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            assert retention_retire.recover(managed_root)
            assert not stage.exists()
            assert not retention_retire.pending(managed_root, one["source"].run_id)
            assert one["checkpoint"].is_file()
            assert not retention_retire.recover(managed_root)
    finally:
        host.close()


@pytest.mark.parametrize("mode", ["local", "named"])
def test_unsealed_staged_bytes_are_put_back_under_a_fresh_owner(managed_root, tmp_path, monkeypatch, mode):
    from modellab.training.retention import retire as retention_retire, staging as retention_staging

    with example(managed_root, tmp_path, mode) as one:
        with monkeypatch.context() as failure:
            def interrupted(self, *args, **kwargs):
                raise LabError("test_interrupted", "The staged version has no durable receipt.", status=409)
            failure.setattr(retention_staging.Stage, "record", interrupted)
            with pytest.raises(LabError, match="no durable receipt"):
                retention_retire.retire_snapshot(managed_root, authority(one))
        assert not one["snapshot"].exists()
        stage, = one["owner"].glob(".retire-*")
        assert (stage / "weights").stat().st_ino == one["source"].version[1]
        assert not (stage / "staged.json").exists()

    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            # Without a receipt the move cannot be proved for removal, so the exact file goes back.
            assert retention_retire.recover(managed_root) == "restored"
            assert one["snapshot"].stat().st_ino == one["source"].version[1]
            assert not stage.exists()
            assert one["checkpoint"].is_file()
            assert not retention_retire.pending(managed_root, one["source"].run_id)
    finally:
        host.close()


def test_late_named_detach_preserves_the_proven_stage(managed_root, tmp_path, monkeypatch):
    from modellab.training.retention import retire as retention_retire

    with example(managed_root, tmp_path, "named") as one:
        drive = tmp_path / "weights"
        disconnected = tmp_path / "disconnected"
        relative_owner = one["owner"].relative_to(drive)
        protected = retention_browser.protected

        def detach_after_authority_reopens(data_dir, run_id):
            if not disconnected.exists() and any(one["owner"].glob(".retire-*/staged.json")):
                drive.rename(disconnected)
            return protected(data_dir, run_id)

        with monkeypatch.context() as failure:
            failure.setattr(retention_browser, "protected", detach_after_authority_reopens)
            try:
                with pytest.raises(LabError):
                    retention_retire.retire_snapshot(managed_root, authority(one))
                assert disconnected.exists()
                stage, = (disconnected / relative_owner).glob(".retire-*")
                assert (stage / "weights").stat().st_ino == one["source"].version[1]
            finally:
                if disconnected.exists():
                    disconnected.rename(drive)
        assert one["checkpoint"].is_file()


@pytest.mark.parametrize("mode", ["local", "named"])
def test_old_claim_cannot_adopt_a_slot_replacement(managed_root, tmp_path, mode):
    from modellab.training.retention import retire as retention_retire

    with example(managed_root, tmp_path, mode) as one:
        approval = authority(one)
        authored = one["snapshot"].with_name("authored.pt")
        one["snapshot"].rename(authored)
        one["snapshot"].write_bytes(b"outside snapshot at the same step")
        original = tree(one["owner"])
        with pytest.raises(LabError):
            retention_retire.retire_snapshot(managed_root, approval)
        assert tree(one["owner"]) == original
        assert authored.stat().st_ino == one["source"].version[1]
        assert not retention_retire.pending(managed_root, one["source"].run_id)


def test_live_protection_and_durable_intent_failure_cannot_move_a_save(managed_root, tmp_path, monkeypatch):
    import errno

    from modellab.training.retention import retire as retention_retire

    with example(managed_root, tmp_path, "local") as one:
        approval = authority(one)
        before = tree(managed_root)
        with retention_sources.protect(managed_root, [one["source"]]):
            with pytest.raises(LabError):
                retention_retire.retire_snapshot(managed_root, approval)
        assert tree(managed_root) == before

        def no_space(*args):
            raise OSError(errno.ENOSPC, "injected catalogue quota")

        with monkeypatch.context() as failure:
            failure.setattr(retention_retire, "_write_intent", no_space)
            one["operation_generation"] = retention_sources.protected(managed_root, one["source"].run_id)[0]
            # A refusal by the storage before anything moved is a stated reason, not a server error.
            with pytest.raises(LabError) as problem:
                retention_retire.retire_snapshot(managed_root, authority(one))
            assert problem.value.code == "retention_storage_full"
            assert problem.value.__cause__.errno == errno.ENOSPC
            # The record is written in the lab's data folder, which a named location's run does not share.
            assert problem.value.message == "The lab's data folder is full, so the saved file was left in place."

        def broken(*args):
            raise OSError(errno.EIO, "injected input/output error")

        # Second review of d16b1fa7: any other refusal before the record is written says so.
        with monkeypatch.context() as failure:
            failure.setattr(retention_retire, "_write_intent", broken)
            with pytest.raises(LabError) as problem:
                retention_retire.retire_snapshot(managed_root, authority(one))
            assert problem.value.code == "retention_storage_refused"
            assert problem.value.__cause__.errno == errno.EIO
        assert not retention_retire.pending(managed_root, one["source"].run_id)

        real = retention_retire._write_intent

        def written_then_full(*args):
            real(*args)
            raise OSError(errno.ENOSPC, "injected after the record was published")

        # A record that did reach the storage is settled from it, so the reason names the record.
        with monkeypatch.context() as failure:
            failure.setattr(retention_retire, "_write_intent", written_then_full)
            with pytest.raises(LabError) as problem:
                retention_retire.retire_snapshot(managed_root, authority(one))
            assert problem.value.code == "retention_write_failed"
        assert step_file_version(one["snapshot"].stat()) == one["source"].version
        assert retention_retire.pending(managed_root, one["source"].run_id)
        # Nothing had moved; settling finishes the approved removal from its record.
        assert retention_retire.recover(managed_root) == "settled"
        assert not one["snapshot"].exists()
        assert step_file_version(one["checkpoint"].stat()) == one["published"].version
        assert not retention_retire.pending(managed_root, one["source"].run_id)


@pytest.mark.parametrize('mode', ['local', 'named'])
def test_changed_policy_at_move_barrier_preserves_canonical_leaf(managed_root, tmp_path, monkeypatch, mode):
    with example(managed_root, tmp_path, mode) as one:
        approval = authority(one)
        move = retention_staging.Stage.move
        def changed(stage, *args, **kwargs):
            one['policy'].write_bytes(b'{"version":1,"mode":"keep_all"}')
            return move(stage, *args, **kwargs)
        monkeypatch.setattr(retention_staging.Stage, 'move', changed)
        with pytest.raises(LabError) as refused:
            retention_retire.retire_snapshot(managed_root, approval)
        assert refused.value.code == 'retention_changed'
        assert one['checkpoint'].is_file()
        assert one['snapshot'].is_file(), 'a stale policy still moved the canonical snapshot into its stage'
        assert step_file_version(one['snapshot'].stat()) == one['source'].version


def test_browser_expiry_at_move_barrier_preserves_canonical_leaf(managed_root, tmp_path, monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(retention_browser, 'monotonic', lambda: now[0])
    with example(managed_root, tmp_path, 'local') as one:
        def check_checkpoint():
            assert step_file_version(one['checkpoint'].stat()) == one['published'].version
        source = retention_browser.VerifiedSource(one['published'], 'a' * 64, False, check_checkpoint)
        tab = 't' * 32
        receipt = retention_browser.issue(managed_root, tab, source)['receipt']
        retention_browser.acquire(managed_root, tab, [receipt], False)
        one['browser_generation'] = retention_browser.protected(managed_root, one['source'].run_id)[0]
        approval = authority(one)
        move = retention_staging.Stage.move
        def advance(stage, *args, **kwargs):
            now[0] += 91
            return move(stage, *args, **kwargs)
        monkeypatch.setattr(retention_staging.Stage, 'move', advance)
        with pytest.raises(LabError) as refused:
            retention_retire.retire_snapshot(managed_root, approval)
        assert refused.value.code == 'retention_changed'
        assert one['checkpoint'].is_file()
        assert one['snapshot'].is_file(), 'an expired browser lease invalidated approval after the canonical move'


def test_fresh_host_recovery_after_an_earlier_operation_finished(managed_root, tmp_path, monkeypatch):
    with example(managed_root, tmp_path, 'local') as one:
        with retention_sources.protect(managed_root, [one['published']]):
            assert one['checkpoint'].is_file()
        generation, active = retention_sources.protected(managed_root, one['source'].run_id)
        assert generation > 0 and not active
        one['operation_generation'] = generation
        with monkeypatch.context() as fail:
            def interrupted(*args, **kwargs):
                raise OSError('interruption after sealing the actual stage')
            fail.setattr(retention_staging.Stage, 'remove', interrupted)
            with pytest.raises(LabError) as problem:
                retention_retire.retire_snapshot(managed_root, authority(one))
            assert problem.value.code == 'retention_write_failed'
        stage, = one['owner'].glob('.retire-*')
        assert (stage / 'weights').is_file() and (stage / 'staged.json').is_file()
    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            assert retention_sources.protected(managed_root, one['source'].run_id) == (0, frozenset())
            assert retention_retire.recover(managed_root)
            assert not stage.exists()
            assert one['checkpoint'].is_file()
    finally:
        host.close()


def test_pending_higher_native_publication_refuses_retirement(managed_root, tmp_path):
    with example(managed_root, tmp_path, 'local') as one:
        original = tree(one['owner'])
        pending = one['local'] / '.checkpoint-retention' / 'receipts' / 'checkpoint-4.pending'
        pending.write_text(json.dumps({'version': 1, 'interrupted': True}))
        with pytest.raises(LabError):
            retention_retire.retire_snapshot(managed_root, authority(one))
        assert one['snapshot'].is_file()
        assert pending.is_file()
        assert {name: stamp for name, stamp in tree(one['owner']).items()
                if name != '.checkpoint-retention/receipts/checkpoint-4.pending'} == original


@pytest.mark.parametrize("at_removal", [False, True], ids=["before-move", "before-unlink"])
def test_expiration_during_publication_verification_refuses_before_mutation(managed_root, tmp_path, monkeypatch, at_removal):
    now = [1_000.0]
    monkeypatch.setattr(retention_browser, 'monotonic', lambda: now[0])
    with example(managed_root, tmp_path, 'local') as one:
        def check_checkpoint():
            assert step_file_version(one['checkpoint'].stat()) == one['published'].version
        source = retention_browser.VerifiedSource(one['published'], 'a' * 64, False, check_checkpoint)
        tab = 't' * 32
        receipt = retention_browser.issue(managed_root, tab, source)['receipt']
        retention_browser.acquire(managed_root, tab, [receipt], False)
        one['browser_generation'] = retention_browser.protected(managed_root, one['source'].run_id)[0]
        approval = authority(one)
        boundary = "remove" if at_removal else "move"
        mutate = getattr(retention_staging.Stage, boundary)
        check = retention_publication.registered_local
        at_boundary = False
        def mark_boundary(stage, *args, **kwargs):
            nonlocal at_boundary
            at_boundary = True
            return mutate(stage, *args, **kwargs)
        def slow_publication(*args, **kwargs):
            nonlocal at_boundary
            result = check(*args, **kwargs)
            if at_boundary:
                at_boundary = False
                now[0] += 91
            return result
        monkeypatch.setattr(retention_staging.Stage, boundary, mark_boundary)
        monkeypatch.setattr(retention_publication, 'registered_local', slow_publication)
        with pytest.raises(LabError) as refused:
            retention_retire.retire_snapshot(managed_root, approval)
        assert refused.value.code == 'retention_changed'
        assert one['checkpoint'].is_file()
        if at_removal:
            staged, = one["owner"].glob(".retire-*/weights")
            assert staged.stat().st_ino == one["source"].version[1]
            assert retention_retire.pending(managed_root, one["source"].run_id)
        else:
            assert step_file_version(one["snapshot"].stat()) == one["source"].version


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin ACL syntax")
@pytest.mark.parametrize("placement", ["local", "named"])
@pytest.mark.parametrize("at_move", [False, True], ids=["preflight", "before-move"])
@pytest.mark.parametrize("slot", ["snapshot", "checkpoint"], ids=["retired", "kept"])
def test_retirement_refuses_public_write_acl_on_payload_folder(
        managed_root, tmp_path, monkeypatch, placement, at_move, slot):
    with example(managed_root, tmp_path, placement) as one:
        directory = one[slot].parent

        def add_acl():
            subprocess.run(["/bin/chmod", "+a", "everyone allow search,add_file,delete_child", str(directory)], check=True)
            listing = subprocess.check_output(["/bin/ls", "-lde", str(directory)], text=True)
            assert "allow " in listing and "delete_child" in listing, listing

        if at_move:
            move = retention_staging.Stage.move

            def changed(stage, *args, **kwargs):
                add_acl()
                return move(stage, *args, **kwargs)

            monkeypatch.setattr(retention_staging.Stage, "move", changed)
        else:
            add_acl()
        with pytest.raises(LabError):
            retention_retire.retire_snapshot(managed_root, authority(one))
        assert step_file_version(one["snapshot"].stat()) == one["source"].version
        assert step_file_version(one["checkpoint"].stat()) == one["published"].version
