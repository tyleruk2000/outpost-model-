"""Ownership is issued by real publication and follows the published inode."""
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import pytest

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission
from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError
from modellab.training import placed_weights
from modellab.training.retention import publication
from modellab.training.loop import step_file_version
from test_initial_checkpoint import small_config
from test_locations import add
from test_runs_api import start, wait_for_status


@pytest.fixture
def supported_lab(tmp_path):
    parent = Path("/dev/shm") if sys.platform == "linux" else tmp_path
    with TemporaryDirectory(dir=parent if parent.is_dir() else tmp_path) as temporary:
        with running_lab(Path(temporary).resolve() / "data") as lab:
            with Folder.anchored(lab.data_dir) as root:
                try:
                    catalogue_admission.require_local(root)
                except catalogue_admission.AdmissionUnavailable:
                    pytest.skip("Native receipt proof needs a recognised local practice volume")
            yield lab


def test_ordinary_training_records_only_the_new_exact_local_versions(supported_lab):
    lab = supported_lab
    tmp_path = lab.data_dir.parent

    run_id = start(lab, small_config(lab))["id"]
    run = wait_for_status(lab.client, run_id, "finished")
    directory = lab.data_dir / "runs" / run_id
    assert run["checkpoints"] == [0, 2, 3]
    assert run["snapshots"] == [1]
    for kind, steps in [("checkpoint", [0, 2, 3]), ("snapshot", [1])]:
        for step in steps:
            path = directory / (kind + "s") / f"step_{step}.pt"
            identity = publication.registered_local(directory, kind, step)
            assert identity and identity.version == step_file_version(path.stat())
            assert identity.version[2] == len(path.read_bytes())

    old = directory / "snapshots" / "step_1.pt"
    copy = tmp_path / "copy.pt"
    shutil.copy2(old, copy)
    copy.replace(old)
    assert publication.registered_local(directory, "snapshot", 1) is None
    shutil.copy2(old, old.with_name("step_7.pt"))
    assert publication.registered_local(directory, "snapshot", 7) is None
    assert not (directory / ".checkpoint-retention" / "policy.json").exists()


def test_named_writer_keeps_other_settled_publications_from_a_stale_lookup(lab, tmp_path):
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": add(lab, tmp_path / "practice")})
    directory = lab.data_dir / "runs" / run.id
    stale = placed_weights.load(directory)
    store.save_step(run.id, "snapshots", 1, lambda stream: stream.write(b"first"))
    placed_weights.save(directory, stale, "checkpoints", 2, lambda stream: stream.write(b"second"))
    current = store.get(run.id)
    assert current.snapshots == [1] and current.checkpoints == [2]
    for step, expected in [(1, b"first"), (2, b"second")]:
        with store.open_step(current, step) as saved:
            assert saved.file.read() == expected


def write_bytes(content):
    def write(target):
        if isinstance(target, Path):
            target.write_bytes(content)
        else:
            target.write(content)
    return write


def ordinary(lab):
    store = lab.app.state.worker.store
    run = store.create("gpt", {})
    return store, run, store.checkpoint_path(run.id, 2)


def test_normal_save_never_replaces_an_unrelated_occupant_even_when_unenrolled(supported_lab):
    store, run, path = ordinary(supported_lab)
    path.write_bytes(b"unknown model")
    before = step_file_version(path.stat())
    with pytest.raises((OSError, LabError)):
        store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"new model"))
    assert path.read_bytes() == b"unknown model" and step_file_version(path.stat()) == before


@pytest.mark.parametrize("evidence", ["complete", "partial"])
def test_enrolled_root_cannot_fall_through_on_capability_loss(supported_lab, monkeypatch, evidence):
    store, run, path = ordinary(supported_lab)
    path.write_bytes(b"retain")
    root = supported_lab.data_dir
    if evidence == "complete":
        catalogue_admission.enrol(root)
    else:
        (root / ".retention-enrolment").touch()
    original = step_file_version(path.stat())
    monkeypatch.setattr(publication, "supported", lambda *args: False)
    with pytest.raises((OSError, LabError)):
        store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"changed"))
    assert step_file_version(path.stat()) == original and path.read_bytes() == b"retain"


def test_known_unsupported_volume_still_writes_on_legacy_keep_all(supported_lab, monkeypatch):
    store, run, path = ordinary(supported_lab)
    monkeypatch.setattr(publication, "supported", lambda *args: False)
    store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"legacy source"))
    assert path.read_bytes() == b"legacy source"
    assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None


@pytest.mark.parametrize("phase", ["payload", "owner", "pending", "receipt", "acknowledgement"])
def test_failed_durability_cannot_make_a_receipt_eligible_after_reopen(supported_lab, monkeypatch, phase):
    store, run, path = ordinary(supported_lab)
    real_sync = os.fsync
    failed = []

    def fail_directory(fd):
        if os.path.samestat(os.fstat(fd), path.parent.stat()) and path.exists() and phase == "payload":
            failed.append(True)
            raise OSError(errno.EIO, "injected directory sync failure")
        base = path.parent.parent / ".checkpoint-retention"
        suffix = {"pending": "pending", "acknowledgement": "settled"}.get(phase, "json")
        directory, record = (base, "owner.json") if phase == "owner" else (base / "receipts", f"checkpoint-2.{suffix}")
        if phase != "payload" and (directory / record).exists() and os.path.samestat(os.fstat(fd), directory.stat()):
            failed.append(True)
            raise OSError(errno.EINVAL, "injected unsupported directory sync")
        real_sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_directory)
        try:
            store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"native payload"))
        except OSError:
            assert phase == "payload"
        assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None
    assert failed and path.read_bytes() == b"native payload"
    before = sorted((p, p.stat().st_mtime_ns) for p in path.parent.parent.rglob("*"))
    assert publication.registered_local(Path(str(path.parent.parent)), "checkpoint", 2) is None
    assert before == sorted((p, p.stat().st_mtime_ns) for p in path.parent.parent.rglob("*"))
    if phase in ("receipt", "acknowledgement"):
        catalogue_admission.enrol(supported_lab.data_dir)
        identity = publication.reconcile_local(path.parent.parent, "checkpoint", 2)
        assert identity == publication.registered_local(path.parent.parent, "checkpoint", 2)
        assert identity.version == step_file_version(path.stat())


@pytest.mark.parametrize("changed", ["owner", "location_id", "missing_staging", "different_staging", "folder", "local_folder"])
@pytest.mark.parametrize("callback_fails", [False, True])
def test_named_publication_cannot_finish_another_operation(supported_lab, changed, callback_fails):
    lab = supported_lab
    lid = add(lab, lab.data_dir.parent / "disk")
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": lid})
    directory = lab.data_dir / "runs" / run.id
    other = {}
    def changed_during_save(handle):
        handle.write(b"genuine")
        state = placed_weights.load(directory)
        if changed in ("owner", "location_id"):
            state[changed] = "f" * 32
        elif changed == "missing_staging":
            del state["staging"]
        elif changed == "different_staging":
            state["staging"]["temporary"] = ".save-" + "0" * 32 + ".tmp"
        elif changed == "local_folder":
            original = directory.with_name("kept-local")
            directory.rename(original)
            shutil.copytree(original, directory)
        else:
            with placed_weights.root(directory, state) as root:
                real = root.path / "checkpoints"
                real.rename(real.with_name("kept"))
                real.mkdir()
                (real / "ours.txt").write_text("retain")
        placed_weights._write(directory, state)
        other["journal"] = (directory / "placed-weights.json").read_bytes()
        if callback_fails:
            raise OSError(errno.ENOSPC, "injected")
    with pytest.raises((OSError, LabError)) as caught:
        store.save_step(run.id, "checkpoints", 2, changed_during_save)
    if callback_fails:
        assert isinstance(caught.value, OSError) and caught.value.errno == errno.ENOSPC
    assert (directory / "placed-weights.json").read_bytes() == other["journal"]
    assert not list((lab.data_dir.parent / "disk").rglob("step_2.pt"))


@pytest.mark.parametrize("which", ["checkpoints", "receipts"])
def test_changed_device_under_root_never_grants_ownership(supported_lab, monkeypatch, which):
    from types import SimpleNamespace
    store, run, path = ordinary(supported_lab)
    published = store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"original"))
    assert published is not None
    stat = Folder.stat

    def observed(folder):
        node = stat(folder)
        if folder.path.name == which:
            return SimpleNamespace(st_dev=node.st_dev + 1, st_ino=node.st_ino)
        return node

    monkeypatch.setattr(Folder, "stat", observed)
    assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None
    assert path.read_bytes() == b"original"


def test_user_linked_catalogue_and_stale_current_placement_have_no_local_authority(supported_lab):
    from modellab.training.runs import RunStore
    store, run, path = ordinary(supported_lab)
    store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"original"))
    alias = supported_lab.data_dir.parent / "chosen-alias"
    alias.symlink_to(supported_lab.data_dir, target_is_directory=True)
    assert publication.registered_local(alias / "runs" / run.id, "checkpoint", 2) is None
    with pytest.raises((OSError, LabError)):
        RunStore(alias).publish_gpt_step(run, "checkpoint", 3, write_bytes(b"wrong"))
    config = path.parent.parent / "config.json"
    record = json.loads(config.read_bytes())
    record["config"]["checkpoint_location_id"] = "a" * 32
    config.write_text(json.dumps(record))
    assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None
    with pytest.raises((OSError, LabError)):
        store.publish_gpt_step(run, "checkpoint", 3, write_bytes(b"wrong"))
    assert not path.with_name("step_3.pt").exists()


def test_changed_authorised_rerun_source_survives_refusal(supported_lab):
    store, run, path = ordinary(supported_lab)
    store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"original"))
    store.set_status(run.id, "finished")
    finished = store.get(run.id)
    expected = {}
    def replace_earlier(target):
        target.write(b"rerun")
        other = path.with_suffix(".replacement")
        other.write_bytes(b"changed independently")
        other.replace(path)
        expected["version"] = step_file_version(path.stat())
    with pytest.raises((OSError, LabError)):
        store.publish_gpt_step(finished, "checkpoint", 2, replace_earlier, retrain_finished=True)
    assert path.read_bytes() == b"changed independently"
    assert step_file_version(path.stat()) == expected["version"]
    assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None


def test_stale_named_discard_must_not_remove_a_newer_version(supported_lab):
    lab = supported_lab
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": add(lab, lab.data_dir.parent / "disk")})
    directory = lab.data_dir / "runs" / run.id
    store.save_step(run.id, "snapshots", 1, write_bytes(b"old"))
    stale = placed_weights.load(directory)
    store.discard_snapshot(run.id, 1)
    store.save_step(run.id, "snapshots", 1, write_bytes(b"new"))
    with pytest.raises(LabError):
        placed_weights.discard(directory, stale, "snapshots", 1)
    with store.open_step(store.get(run.id), 1) as saved:
        assert saved.file.read() == b"new"


def test_stale_named_admission_allocates_no_temporary(supported_lab):
    lab = supported_lab
    disk = lab.data_dir.parent / "disk"
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": add(lab, disk)})
    directory = lab.data_dir / "runs" / run.id
    earlier = placed_weights.load(directory)
    current = dict(earlier, owner="a" * 32)
    placed_weights._write(directory, current)
    with pytest.raises(LabError):
        placed_weights.save(directory, earlier, "snapshots", 1, write_bytes(b"save"))
    assert not list(disk.rglob(".save-*.tmp"))



def test_ordinary_temporary_is_outside_recursive_archive_inventory(supported_lab):
    from modellab import storage

    store, run, path = ordinary(supported_lab)
    directory = path.parent.parent
    with Folder.anchored(directory) as local:
        before = storage._inventory(local)

    def write(stream):
        stream.write(b"still private")
        with Folder.anchored(directory) as local:
            assert storage._inventory(local) == before

    store.publish_gpt_step(run, "checkpoint", 2, write)
    assert path.read_bytes() == b"still private"
    assert sorted(p.name for p in directory.glob(".publish-*")) == []


def test_native_finished_programmatic_rerun_replaces_only_authored_save(supported_lab, ctx_factory):
    from modellab.kinds.gpt_kind import GPTKind
    from modellab.training.worker import prepare_inputs

    lab = supported_lab
    config = small_config(lab, steps=1, checkpoint_interval=1)
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    store = lab.app.state.worker.store
    directory = store.root / run_id
    before = publication.registered_local(directory, "checkpoint", 1)
    assert before
    inputs = prepare_inputs(lab.data_dir, config)
    try:
        ctx, rows = ctx_factory(run=store.get(run_id))
        ctx.store, ctx.data_dir, ctx.report = store, lab.data_dir, rows.append
        ctx.tokeniser, ctx.train_ids, ctx.val_ids = inputs.tokeniser, inputs.train_ids, inputs.val_ids
        GPTKind().train(ctx)
    finally:
        inputs.close()
    after = publication.registered_local(directory, "checkpoint", 1)
    assert after and after.version[:2] != before.version[:2]
    assert [row["step"] for row in rows if row["type"] == "run.checkpoint"] == [0, 1]
    assert not list(directory.glob(".publish-*"))


@pytest.mark.parametrize("replace_after_exchange", [False, True])
def test_unexpected_exchange_occupants_are_preserved(supported_lab, monkeypatch, replace_after_exchange):
    store, run, path = ordinary(supported_lab)
    directory = path.parent.parent
    store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"authored old"))
    store.set_status(run.id, "finished")
    finished = store.get(run.id)
    previous = path.with_suffix(".previous")
    externally_moved = path.with_suffix(".external")
    outsider = path.with_suffix(".outsider")
    outsider.write_bytes(b"unrelated prior")
    old_inode, outsider_inode = path.stat().st_ino, outsider.stat().st_ino
    unexpected_target_inode = None
    exchange = publication._exchange
    calls = []

    def move_at_exchange(staging, temporary, payload, name):
        nonlocal unexpected_target_inode
        if not calls:
            path.rename(previous)
            outsider.rename(path)
        calls.append(True)
        exchange(staging, temporary, payload, name)
        if replace_after_exchange and len(calls) == 1:
            path.rename(externally_moved)
            path.write_bytes(b"unrelated target")
            unexpected_target_inode = path.stat().st_ino

    monkeypatch.setattr(publication, "_exchange", move_at_exchange)
    with pytest.raises(UnsafeFile):
        store.publish_gpt_step(finished, "checkpoint", 2, write_bytes(b"authored new"), retrain_finished=True)
    assert previous.read_bytes() == b"authored old" and previous.stat().st_ino == old_inode
    if replace_after_exchange:
        assert len(calls) == 1
        assert path.read_bytes() == b"unrelated target" and path.stat().st_ino == unexpected_target_inode
        saved, = directory.glob(".publish-*/incoming")
        assert saved.read_bytes() == b"unrelated prior" and saved.stat().st_ino == outsider_inode
        assert externally_moved.read_bytes() == b"authored new"
    else:
        assert len(calls) == 2
        assert path.read_bytes() == b"unrelated prior" and path.stat().st_ino == outsider_inode
        assert not list(directory.glob(".publish-*"))
    assert publication.registered_local(directory, "checkpoint", 2) is None


def test_in_flight_save_does_not_travel_and_cannot_install_after_archive_restore(supported_lab):
    from test_storage_runs import transfer

    lab = supported_lab
    store, run, path = ordinary(lab)
    directory = path.parent.parent
    archive = lab.data_dir.parent / "archive"
    archive.mkdir()
    response = lab.client.put("/api/settings", json={"archive_dir": str(archive)})
    assert response.status_code == 200, response.text
    assert store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"a settled save"))
    store.set_status(run.id, "stopped")
    before = path.stat().st_ino

    def archive_during_save(stream):
        stream.write(b"an unfinished save")
        transfer(lab, run.id, "archive")
        remote = archive / "runs" / run.id
        assert list((remote / "checkpoints").iterdir()) == [remote / "checkpoints" / path.name]
        assert not list(remote.glob(".publish-*"))
        assert publication.registered_local(directory, "checkpoint", 2) is None
        transfer(lab, run.id, "restore")
        assert path.read_bytes() == b"a settled save" and path.stat().st_ino != before

    with pytest.raises(UnsafeFile):
        store.publish_gpt_step(store.get(run.id), "checkpoint", 3, archive_during_save)
    assert not list(directory.glob(".publish-*"))
    assert not path.with_name("step_3.pt").exists()
    assert publication.registered_local(directory, "checkpoint", 2) is None
    selected = store.get_for_inspection(run.id)
    with store.open_inspection_step(selected, 2) as opened, opened.for_kind() as saved_path:
        assert saved_path.read_bytes() == b"a settled save"


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("supported", [True, False])
def test_partial_save_keeps_disk_error_with_stream_and_legacy_path(supported_lab, monkeypatch, code, supported):
    store, run, path = ordinary(supported_lab)
    if not supported:
        monkeypatch.setattr(publication, "supported", lambda _: False)

    def partial(target):
        assert isinstance(target, Path) is not supported
        write_bytes(b"incomplete")(target)
        raise OSError(code, "injected disk error")

    with pytest.raises(OSError) as caught:
        store.publish_gpt_step(run, "checkpoint", 2, partial)
    assert caught.value.errno == code
    assert not path.exists() and not list(path.parent.parent.glob(".publish-*"))
    assert publication.registered_local(path.parent.parent, "checkpoint", 2) is None


@pytest.mark.parametrize("journal_was_written", [False, True])
def test_named_initial_journal_fault_keeps_only_recoverable_stage(lab, tmp_path, monkeypatch, journal_was_written):
    disk = tmp_path / "named"
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": add(lab, disk)})
    directory = store.root / run.id
    write_journal = placed_weights._write

    def fail_initial(run_dir, record, *, expected_local):
        assert record.get("staging")
        if journal_was_written:
            write_journal(run_dir, record, expected_local=expected_local)
        raise OSError(errno.EDQUOT, "injected quota")

    with monkeypatch.context() as patch:
        patch.setattr(placed_weights, "_write", fail_initial)
        with pytest.raises(OSError) as caught:
            store.save_step(run.id, "checkpoints", 1, lambda _: pytest.fail("writer must not start"))
        assert caught.value.errno == errno.EDQUOT
    record = placed_weights.load(directory)
    assert bool(record.get("staging")) is journal_was_written
    assert bool(list(disk.rglob(".save-*.tmp"))) is journal_was_written
    assert store.get(run.id).checkpoints == []
    assert not list(disk.rglob(".save-*.tmp"))


def test_named_directory_fault_preserves_published_bytes_and_pending_receipt(lab, tmp_path, monkeypatch):
    disk = tmp_path / "named"
    store = lab.app.state.worker.store
    run = store.create("gpt", {"checkpoint_location_id": add(lab, disk)})
    directory = store.root / run.id
    sync = Folder.fsync

    def fail_installed(folder, strict=False):
        if folder.path.name == "checkpoints" and folder.lstat("step_1.pt") is not None:
            raise OSError(errno.EIO, "injected directory sync fault")
        sync(folder, strict)

    with monkeypatch.context() as patch:
        patch.setattr(Folder, "fsync", fail_installed)
        with pytest.raises(OSError) as caught:
            store.save_step(run.id, "checkpoints", 1, write_bytes(b"native bytes"))
        assert caught.value.errno == errno.EIO
    published, = disk.rglob("step_1.pt")
    assert published.read_bytes() == b"native bytes"
    assert placed_weights.load(directory)["pending"]["op"] == "publish"
    with pytest.raises(LabError) as error:
        store.get_for_inspection(run.id)
    assert error.value.code == "placed_weights_pending"
    assert store.get(run.id).checkpoints == [1]
    assert placed_weights.load(directory)["pending"] is None


def test_tiny_native_operation_stays_outside_publication_ownership(supported_lab):
    import uuid

    from modellab.tiny import service
    from test_tiny_laboratory import wait

    worker = supported_lab.app.state.worker
    run_id = service.initialise(worker, uuid.uuid4().hex, 1, None, None, False)["id"]
    assert wait(worker, run_id).checkpoints == [0]
    revision = service.detail(worker, run_id)["revision"]
    service.advance(worker, run_id, uuid.uuid4().hex, revision, 1, True, False)
    run = wait(worker, run_id)
    assert run.checkpoints == [0, 1]
    directory = worker.store.root / run_id
    assert not (directory / ".checkpoint-retention").exists()
    assert all(publication.registered_local(directory, "checkpoint", step) is None for step in [0, 1])
    with pytest.raises(LabError):
        worker.store.publish_gpt_step(run, "checkpoint", 2, lambda _: pytest.fail("writer must not start"))
    assert not (directory / "checkpoints" / "step_2.pt").exists()



def test_pending_retirement_failure_scrutinises_exact_saved_record(supported_lab, monkeypatch):
    store, run, path = ordinary(supported_lab)
    directory = path.parent.parent
    unlink = Folder.unlink

    def fail_retirement(folder, name):
        if name == "checkpoint-2.pending":
            assert folder.lstat("checkpoint-2.settled") is not None
            raise OSError(errno.EIO, "injected interruption before pending retirement")
        unlink(folder, name)

    with monkeypatch.context() as patch:
        patch.setattr(Folder, "unlink", fail_retirement)
        assert store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"settled bytes")) is None
        assert publication.registered_local(directory, "checkpoint", 2) is None
    assert path.read_bytes() == b"settled bytes"
    assert publication.registered_local(Path(str(directory)), "checkpoint", 2) is None

    receipt = directory / ".checkpoint-retention" / "receipts" / "checkpoint-2.json"
    original = receipt.read_bytes()
    receipt.write_text("{}")
    catalogue_admission.enrol(supported_lab.data_dir)
    assert publication.reconcile_local(directory, "checkpoint", 2) is None
    assert receipt.with_suffix(".pending").exists() and path.read_bytes() == b"settled bytes"
    receipt.write_bytes(original)
    repaired = publication.reconcile_local(directory, "checkpoint", 2)
    assert repaired is not None and repaired == publication.registered_local(directory, "checkpoint", 2)
    assert repaired.version == step_file_version(path.stat())


@pytest.mark.parametrize("phase", ["payload_synced", "receipt_settled"])
def test_authored_prior_survives_a_replacement_after_exchange(supported_lab, monkeypatch, phase):
    store, run, path = ordinary(supported_lab)
    directory = path.parent.parent
    store.publish_gpt_step(run, "checkpoint", 2, write_bytes(b"authored old"))
    old_inode = path.stat().st_ino
    store.set_status(run.id, "finished")
    finished = store.get(run.id)
    moved = path.with_suffix(".moved")
    sync = publication._sync_directory
    register = publication._write_registration
    unexpected_inode = None

    def replace_published():
        nonlocal unexpected_inode
        path.rename(moved)
        path.write_bytes(b"unexpected replacement")
        unexpected_inode = path.stat().st_ino

    def replace_after_sync(folder):
        sync(folder)
        if unexpected_inode is None and folder.path == path.parent and path.read_bytes() == b"authored new":
            replace_published()

    def replace_after_receipt(*args):
        register(*args)
        replace_published()

    if phase == "payload_synced":
        monkeypatch.setattr(publication, "_sync_directory", replace_after_sync)
    else:
        monkeypatch.setattr(publication, "_write_registration", replace_after_receipt)
    with pytest.raises(UnsafeFile):
        store.publish_gpt_step(finished, "checkpoint", 2, write_bytes(b"authored new"), retrain_finished=True)
    assert unexpected_inode is not None
    assert path.read_bytes() == b"unexpected replacement" and path.stat().st_ino == unexpected_inode
    assert moved.read_bytes() == b"authored new"
    retained, = directory.glob(".publish-*/incoming")
    assert retained.read_bytes() == b"authored old" and retained.stat().st_ino == old_inode
    assert publication.registered_local(directory, "checkpoint", 2) is None
