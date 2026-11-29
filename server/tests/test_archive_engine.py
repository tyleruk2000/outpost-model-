"""Archive transactions through a real pair of folders, including sudden process exits."""

import errno
import json
import multiprocessing
import os
import threading
from pathlib import Path

import pytest

from modellab import storage
from modellab.errors import LabError
from modellab.events import EventBus
from modellab.settings import update_settings

RUN = "0123456789ab"
PAYLOAD = {"checkpoints/step_8.pt": bytes(range(256)) * 19, "snapshots/step_4.pt": b"four\0" * 87}


def configure(data, destination):
    with storage.transfer_lock:
        update_settings(data, storage.archive_setting(data, str(destination)))


@pytest.fixture()
def folders(tmp_path):
    data, remote = tmp_path / "data", tmp_path / "disk"
    remote.mkdir()
    run = data / "runs" / RUN
    for relative, content in PAYLOAD.items():
        path = run / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    (run / "config.json").write_text("{}")
    (run / "metrics.jsonl").write_text("local charts")
    configure(data, remote)
    return data, remote, run


def transfer(data, action):
    service = storage.StorageService(data, EventBus())
    end = threading.Event()
    service.bus.listen(lambda event: end.set() if event["status"] != "running" else None)
    service.start(RUN, action)
    assert end.wait(5)
    service.shutdown()
    return service.progress()[RUN]


def test_payload_and_metadata_round_trip(folders):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    record = storage.archive_record(run)
    assert record.checkpoints == [8] and record.snapshots == [4]
    assert record.bytes == sum(map(len, PAYLOAD.values()))
    for relative, content in PAYLOAD.items():
        assert (remote / "runs" / RUN / relative).read_bytes() == content
        assert not (run / relative).exists()
    assert (run / "metrics.jsonl").read_text() == "local charts"
    assert transfer(data, "restore")["status"] == "done"
    assert not (remote / "runs" / RUN).exists()
    assert storage.archive_record(run) is None
    for relative, content in PAYLOAD.items():
        assert (run / relative).read_bytes() == content


def read_step(run, folder, step):
    with storage.open_step(run, folder, step) as saved, saved.for_kind() as path:
        return path.read_bytes()


def _killed_operation(data, action, interruption):
    # Exit the whole child without unwinding the worker or running exception cleanup.
    original = storage._write_state
    def kill_at_switch(directory, state):
        switching = state and state["action"] == action and state["archived"] == (action == "archive")
        if switching and interruption == "before":
            os._exit(75)
        original(directory, state)
        if switching and interruption == "after":
            os._exit(75)
    storage._write_state = kill_at_switch
    transfer(data, action)


@pytest.mark.parametrize("action", ["archive", "restore"])
@pytest.mark.parametrize("interruption", ["before", "after"])
def test_process_exit_either_side_of_location_switch(folders, action, interruption):
    data, remote, run = folders
    if action == "restore":
        assert transfer(data, "archive")["status"] == "done"
    process = multiprocessing.get_context("spawn").Process(
        target=_killed_operation, args=(data, action, interruption)
    )
    process.start()
    process.join(timeout=8)
    assert process.exitcode == 75
    # Even before restart cleanup the recorded location has both complete trees.
    for folder, step in [("checkpoints", 8), ("snapshots", 4)]:
        assert read_step(run, folder, step) == PAYLOAD[f"{folder}/step_{step}.pt"]
    service = storage.StorageService(data, EventBus())
    service.recover()
    service.shutdown()
    storage.require_idle(run)
    archived = storage.archive_record(run) is not None
    for relative, content in PAYLOAD.items():
        local, external = run / relative, remote / "runs" / RUN / relative
        assert (external if archived else local).read_bytes() == content
        assert not (local if archived else external).exists()


def test_changed_marker_refuses_reads_deletion_and_same_path_rebinding(folders):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    marker = remote / ".modellab-archive.json"
    marker.rename(remote / "original-marker")
    marker.write_text(json.dumps({"id": "a" * 32}))
    assert not storage.archive_status(data)["connected"]
    for call in [lambda: read_step(run, "checkpoints", 8), lambda: storage.delete_archive(run)]:
        with pytest.raises(LabError, match=".") as error:
            call()
        assert error.value.code == "archive_not_connected"
    with pytest.raises(LabError):
        configure(data, remote)
    assert (remote / "runs" / RUN / "checkpoints/step_8.pt").read_bytes() == PAYLOAD["checkpoints/step_8.pt"]
    marker.unlink()
    with pytest.raises(LabError):
        configure(data, remote)
    assert not marker.exists()
    (remote / "original-marker").rename(marker)
    new_mount = remote.with_name("other-mount")
    remote.rename(new_mount)
    configure(data, new_mount)
    assert read_step(run, "checkpoints", 8) == PAYLOAD["checkpoints/step_8.pt"]


def test_no_overwrite_or_follow_links(folders, tmp_path):
    data, remote, run = folders
    occupied = remote / "runs" / RUN
    occupied.mkdir(parents=True)
    precious = occupied / "untouched"
    precious.write_bytes(b"other files")
    result = transfer(data, "archive")
    assert result["status"] == "failed"
    assert precious.read_bytes() == b"other files"
    occupied.rename(remote / "elsewhere")
    external = tmp_path / "other"
    external.write_bytes(b"stay here")
    (run / "checkpoints" / "unexpected").symlink_to(external)
    assert transfer(data, "archive")["status"] == "failed"
    assert external.read_bytes() == b"stay here"
    assert storage.archive_record(run) is None
    assert (run / "checkpoints" / "step_8.pt").is_file()


def _kill_during_restore(data):
    original = storage.Folder.rename_exclusive

    def interrupt(folder, name, destination, target):
        result = original(folder, name, destination, target)
        if name == "checkpoints" and folder.path.name.startswith(".transfer-"):
            os._exit(76)
        return result

    storage.Folder.rename_exclusive = interrupt
    transfer(data, "restore")


def test_kill_between_restoring_the_two_directories(folders):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    child = multiprocessing.get_context("spawn").Process(target=_kill_during_restore, args=(data,))
    child.start()
    child.join(8)
    assert child.exitcode == 76
    assert (run / "checkpoints").exists() and not (run / "snapshots").exists()
    assert storage.archive_record(run) is not None
    service = storage.StorageService(data, EventBus())
    service.recover()
    assert storage.archive_record(run) is None
    assert not (remote / "runs" / RUN).exists()
    for relative, content in PAYLOAD.items():
        assert (run / relative).read_bytes() == content


def _kill_after_delete_rename(run):
    original = storage.Folder.rename_into_private

    def interrupt(folder, name, destination, target):
        result = original(folder, name, destination, target)
        if folder.path / name == run:
            os._exit(77)
        return result

    storage.Folder.rename_into_private = interrupt
    storage.delete_archive(run)


def test_startup_clears_a_delete_cut_off_after_local_rename(folders):
    from modellab.training.runs import RunStore
    from modellab.training.worker import mark_interrupted_runs

    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    child = multiprocessing.get_context("spawn").Process(target=_kill_after_delete_rename, args=(run,))
    child.start()
    child.join(8)
    assert child.exitcode == 77
    assert not run.exists() and not (remote / "runs" / RUN).exists()
    assert list(run.parent.glob(".deleting-*"))
    storage.StorageService(data, EventBus()).recover()
    mark_interrupted_runs(RunStore(data))
    assert not list(run.parent.glob(".deleting-*"))


@pytest.mark.parametrize("action", ["archive", "restore"])
def test_exchanging_disk_during_copy_never_touches_replacement_payload(folders, action, monkeypatch):
    data, remote, run = folders
    if action == "restore":
        assert transfer(data, "archive")["status"] == "done"
    copy_files = storage._copy
    moved = remote.with_name("original-disk")
    replacement = remote.with_name("replacement")
    replacement.mkdir()
    (replacement / ".modellab-archive.json").write_text(json.dumps({"id": "d" * 32}))
    opened_replacement = []
    open_plain = storage.Folder.open

    def observe_open(folder, name, mode):
        file = open_plain(folder, name, mode)
        # Even a convincing lookalike at the recorded path must never be read.
        if moved.exists() and name.endswith(".pt"):
            new_disk_file = folder.path / name
            if new_disk_file.exists() and new_disk_file.is_relative_to(remote):
                if os.path.samestat(os.fstat(file.fileno()), new_disk_file.stat()):
                    opened_replacement.append(name)
        return file

    def exchange_after_first_block(source, stage, files, report):
        counterpart = replacement / (stage if action == "archive" else source).path.relative_to(remote)
        # Put unrelated files with the same paths on the replacement.
        for relative, content in PAYLOAD.items():
            path = counterpart / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * len(content))

        def exchange(done, total):
            report(done, total)
            if done and not moved.exists():
                remote.rename(moved)
                replacement.rename(remote)

        return copy_files(source, stage, files, exchange)

    monkeypatch.setattr(storage.Folder, "open", observe_open)
    monkeypatch.setattr(storage, "_copy", exchange_after_first_block)
    assert transfer(data, action)["status"] == "failed"
    assert not opened_replacement
    for path in remote.rglob("*.pt"):
        assert path.read_bytes() == b"x" * path.stat().st_size
    remote.rename(replacement)
    moved.rename(remote)
    storage.StorageService(data, EventBus()).recover()
    storage.require_idle(run)
    for folder, step in [("checkpoints", 8), ("snapshots", 4)]:
        assert read_step(run, folder, step) == PAYLOAD[f"{folder}/step_{step}.pt"]


def test_size_verification_precedes_source_removal(folders, monkeypatch):
    data, remote, run = folders
    copy_files = storage._copy

    def torn_copy(source, stage, files, progress):
        copy_files(source, stage, files, progress)
        (stage.path / "checkpoints/step_8.pt").write_bytes(b"cut short")

    monkeypatch.setattr(storage, "_copy", torn_copy)
    assert transfer(data, "archive")["status"] == "failed"
    assert storage.archive_record(run) is None
    assert not (remote / "runs" / RUN).exists()
    storage.require_idle(run)
    for relative, content in PAYLOAD.items():
        assert (run / relative).read_bytes() == content


def test_destination_directory_io_error_keeps_the_source(folders, monkeypatch):
    data, remote, run = folders
    fsync = storage.Folder.fsync

    def fail_flush(folder, strict=False):
        if strict and folder.path.name == "checkpoints" and folder.path.is_relative_to(remote):
            raise OSError("The disk could not flush the directory.")
        return fsync(folder, strict=strict)

    monkeypatch.setattr(storage.Folder, "fsync", fail_flush)
    result = transfer(data, "archive")
    assert result["status"] == "failed" and "flush" in result["error"]["message"]
    storage.require_idle(run)
    for relative, content in PAYLOAD.items():
        assert (run / relative).read_bytes() == content
    assert not list((remote / "runs").iterdir())


def _kill_creating_stage_marker(data):
    def interrupt(path, name, value):
        assert name == storage._OWNER
        with path.open(name, "xb"):
            os._exit(78)

    storage._create_marker = interrupt
    transfer(data, "archive")


def test_kill_during_creation_of_temporary_ownership_marker(folders):
    data, remote, run = folders
    child = multiprocessing.get_context("spawn").Process(target=_kill_creating_stage_marker, args=(data,))
    child.start()
    child.join(8)
    assert child.exitcode == 78
    storage.StorageService(data, EventBus()).recover()
    storage.require_idle(run)
    assert not list((remote / "runs").iterdir())
    assert (run / "checkpoints/step_8.pt").read_bytes() == PAYLOAD["checkpoints/step_8.pt"]


@pytest.mark.parametrize("action", ["delete", "restore"])
def test_recovery_preserves_journal_until_missing_remote_is_accounted_for(folders, action):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    state = storage._state(run)
    external = remote / "runs" / RUN
    # The location switch for restore is durable, but retiring the old copy has not started.
    if action == "restore":
        for relative, content in PAYLOAD.items():
            path = run / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
    storage._write_state(run, {**state, "action": action, "archived": action == "delete"})
    missing = remote / "not-mounted"
    external.rename(missing)
    service = storage.StorageService(data, EventBus())
    service.recover()
    assert (run / "archive.json").exists()
    assert storage._state(run)["action"] == action
    missing.rename(external)
    service.recover()
    assert not (run / "archive.json").exists()
    assert run.exists() == (action == "restore")
    assert not external.exists()


def test_failure_after_a_durable_switch_reports_successful_recovery(folders, monkeypatch):
    data, remote, run = folders
    save = storage._write_state
    once = True

    def fail_after_switch(directory, state):
        nonlocal once
        save(directory, state)
        if once and state and state["action"] == "archive" and state["archived"]:
            once = False
            raise OSError("flush interrupted")

    monkeypatch.setattr(storage, "_write_state", fail_after_switch)
    result = transfer(data, "archive")
    assert result["status"] == "done" and result["error"] is None
    assert result["done"] == result["total"] == sum(map(len, PAYLOAD.values()))
    storage.require_idle(run)


def test_initial_marker_can_be_retried_after_enospc(tmp_path, monkeypatch):
    data, disk = tmp_path / "data", tmp_path / "disk"
    data.mkdir()
    disk.mkdir()

    def full(fd):
        raise OSError(errno.ENOSPC, "folder is full")
    with monkeypatch.context() as failure:
        failure.setattr(os, "fsync", full)
        with pytest.raises(LabError):
            configure(data, disk)
    marker = disk / ".modellab-archive.json"
    assert not marker.exists()
    configure(data, disk)
    assert storage.archive_status(data)["connected"]


def test_run_cleanup_keeps_unproven_staging_directories(folders):
    from modellab.training.runs import RunStore

    data, remote, run = folders
    occupied = run.parent / f".deleting-{run.name}-{'e' * 32}"
    occupied.mkdir()
    (occupied / "my-file").write_text("keep")
    RunStore(data).clear_temporary_files()
    assert (occupied / "my-file").read_text() == "keep"


@pytest.mark.parametrize("full_at", ["payload", "journal"])
def test_disk_full_leaves_a_readable_source_and_can_retry(folders, monkeypatch, full_at):
    data, remote, run = folders
    with monkeypatch.context() as failure:
        original_open = storage.Folder.open
        def full(folder, name, mode):
            on_disk = name.endswith(".pt") and folder.path.is_relative_to(remote) and mode != "rb"
            on_switch = (folder.path == run and name.startswith(".archive-") and name.endswith(".tmp") and
                         (remote / "runs" / RUN).exists())
            if (on_disk if full_at == "payload" else on_switch):
                raise OSError(errno.ENOSPC, "No space left on device")
            return original_open(folder, name, mode)
        failure.setattr(storage.Folder, "open", full)
        assert transfer(data, "archive")["status"] == "failed"
    storage.StorageService(data, EventBus()).recover()
    storage.require_idle(run)
    assert read_step(run, "checkpoints", 8) == PAYLOAD["checkpoints/step_8.pt"]
    assert transfer(data, "archive")["status"] == "done"


@pytest.mark.parametrize("when", ["after_remote_rename", "during_payload_removal", "after_empty_receipt"])
def test_process_exit_while_retiring_archived_delete(folders, when):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    child = multiprocessing.get_context("spawn").Process(target=_kill_retiring, args=(run, when))
    child.start()
    child.join(8)
    assert child.exitcode == 79
    assert storage._state(run)["action"] == "delete"
    storage.StorageService(data, EventBus()).recover()
    assert not run.exists()
    assert not list((remote / "runs").iterdir())


def _kill_retiring(run, when):
    rename = storage.Folder.rename_exclusive
    unlink = storage.Folder.unlink
    save = storage._write_state
    def stop_at_rename(folder, name, destination, target):
        rename(folder, name, destination, target)
        if when == "after_remote_rename" and target.startswith(".deleting-"):
            os._exit(79)
    def stop_at_unlink(folder, name):
        unlink(folder, name)
        if when == "during_payload_removal" and name.endswith(".pt"):
            os._exit(79)
    def stop_at_save(folder, state):
        save(folder, state)
        if when == "after_empty_receipt" and state and state.get("remote_empty"):
            os._exit(79)
    storage.Folder.rename_exclusive = stop_at_rename
    storage.Folder.unlink = stop_at_unlink
    storage._write_state = stop_at_save
    storage.delete_archive(run)


def test_archive_exchange_during_remote_retirement_keeps_local_receipt(folders, monkeypatch):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    moved = remote.with_name("detached")
    original = storage.Folder.rename_exclusive
    def exchange(folder, name, destination, target):
        original(folder, name, destination, target)
        if name == run.name and folder.path.is_relative_to(remote):
            remote.rename(moved)
            (remote / "runs" / target).mkdir(parents=True)
            (remote / "runs" / target / "unrelated").write_bytes(b"keep")
    with monkeypatch.context() as failure:
        failure.setattr(storage.Folder, "rename_exclusive", exchange)
        with pytest.raises(LabError):
            storage.delete_archive(run)
    assert storage._state(run)["action"] == "delete"
    assert next(remote.rglob("unrelated")).read_bytes() == b"keep"
    remote.rename(remote.with_name("other"))
    moved.rename(remote)
    storage.StorageService(data, EventBus()).recover()
    assert not run.exists()


@pytest.mark.parametrize("bad_kind", ["directory-link", "hard-link", "occupied-file", "occupied-directory"])
def test_foreign_archive_destinations_survive_an_archive_request(folders, bad_kind):
    data, remote, run = folders
    (remote / "runs").mkdir()
    foreign = data.parent / "personal"
    foreign.mkdir()
    precious = foreign / "mine"
    precious.write_bytes(b"keep")
    occupied = remote / "runs" / run.name
    if bad_kind == "directory-link":
        occupied.symlink_to(foreign, target_is_directory=True)
    elif bad_kind == "hard-link":
        os.link(precious, occupied)
    elif bad_kind == "occupied-file":
        occupied.write_bytes(b"keep")
    else:
        occupied.mkdir()
    assert transfer(data, "archive")["status"] == "failed"
    assert occupied.exists() and precious.read_bytes() == b"keep"
    assert read_step(run, "snapshots", 4) == PAYLOAD["snapshots/step_4.pt"]


def _kill_before_marker_publication(data, disk):
    original = storage.Folder.rename_exclusive
    def interrupt(folder, name, destination, target):
        if target == storage._MARKER:
            os._exit(80)
        original(folder, name, destination, target)
    storage.Folder.rename_exclusive = interrupt
    configure(data, disk)


def test_first_archive_choice_survives_a_kill_before_marker_publication(tmp_path):
    data, disk = tmp_path / "data", tmp_path / "disk"
    data.mkdir()
    disk.mkdir()
    child = multiprocessing.get_context("spawn").Process(target=_kill_before_marker_publication, args=(data, disk))
    child.start()
    child.join(8)
    assert child.exitcode == 80
    assert not (disk / storage._MARKER).exists()
    configure(data, disk)
    assert storage.archive_status(data)["connected"]


def test_an_unreadable_or_linked_existing_root_marker_is_preserved(tmp_path):
    data, disk = tmp_path / "data", tmp_path / "disk"
    data.mkdir()
    disk.mkdir()
    marker = disk / storage._MARKER
    marker.write_bytes(b"existing contents")
    with pytest.raises(LabError):
        configure(data, disk)
    assert marker.read_bytes() == b"existing contents"
    original = disk / "personal"
    marker.rename(original)
    marker.symlink_to(original)
    with pytest.raises(LabError):
        configure(data, disk)
    assert marker.is_symlink() and original.read_bytes() == b"existing contents"


def test_final_archive_delete_cannot_authorise_a_replacement_local_run(folders, monkeypatch):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    original = storage.stage_delete
    moved = run.with_name("offline")
    def exchange(path, **options):
        run.rename(moved)
        run.mkdir()
        (run / "personal").write_text("keep")
        return original(path, **options)
    monkeypatch.setattr(storage, "stage_delete", exchange)
    with pytest.raises(LabError):
        storage.delete_archive(run)
    assert (run / "personal").read_text() == "keep"
    assert storage._state(moved)["action"] == "delete"


@pytest.mark.parametrize("action", ["archive", "restore"])
def test_recovery_keeps_staged_copy_when_original_payload_is_missing(folders, action):
    from shutil import copytree
    data, remote, run = folders
    if action == "restore":
        assert transfer(data, "archive")["status"] == "done"
        state = {**storage._state(run), "action": action, "token": "c" * 32}
        source, destination = remote / "runs" / RUN, run
        owner = state["token"]
    else:
        destination = remote / "runs"
        destination.mkdir()
        source = run
        with storage.Folder.anchored(run) as local:
            files = storage._inventory(local)
        state = {"archive_id": storage._settings(data)["archive_id"], "owner": "c" * 32,
                 "token": "c" * 32, "action": action, "archived": False, "files": files}
        owner = state["owner"]
    stage = destination / storage._stage_name(run, state)
    stage.mkdir()
    for group in ("checkpoints", "snapshots"):
        copytree(source / group, stage / group)
    (stage / storage._OWNER).write_text(json.dumps({"id": owner}))
    ident = stage.stat()
    state["stage_identity"] = [ident.st_dev, ident.st_ino]
    storage._write_state(run, state)
    original = source / "snapshots/step_4.pt"
    original.rename(original.with_suffix(".off"))
    storage.StorageService(data, EventBus()).recover()
    assert storage._state(run)["action"] == action
    assert (stage / "snapshots/step_4.pt").read_bytes() == PAYLOAD["snapshots/step_4.pt"]
    original.with_suffix(".off").rename(original)
    storage.StorageService(data, EventBus()).recover()
    storage.require_idle(run)


def test_retry_reports_already_committed_transfer_after_recovery(folders):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    state = storage._state(run)
    storage._write_state(run, {**state, "action": "archive"})
    service = storage.StorageService(data, EventBus())
    result = service.start(RUN, "archive")
    assert result["status"] == "done" and result["done"] == result["total"] == sum(map(len, PAYLOAD.values()))
    assert service.progress()[RUN] == result
    storage.require_idle(run)


def test_rechoosing_initial_marker_retries_a_failed_directory_flush(tmp_path, monkeypatch):
    data, disk = tmp_path / "data", tmp_path / "disk"
    data.mkdir()
    disk.mkdir()
    fsync = storage.Folder.fsync

    def refuse_archive_flush(folder, strict=False):
        if folder.path == disk and strict:
            raise OSError(errno.EIO, "directory flush failed")
        return fsync(folder, strict)

    with monkeypatch.context() as failure:
        failure.setattr(storage.Folder, "fsync", refuse_archive_flush)
        with pytest.raises(LabError):
            configure(data, disk)
        assert (disk / storage._MARKER).is_file()
        with pytest.raises(LabError):
            configure(data, disk)
    configure(data, disk)
    assert storage.archive_status(data)["connected"]


def _without_exclusive_directory_rename(monkeypatch, beneath):
    import ctypes
    import stat
    from types import SimpleNamespace

    from modellab.downloads import safefs

    # Exercise the actual libc call adapter. Only a directory rename under the
    # simulated mount returns the unsupported-filesystem error; every other call
    # reaches the OS, including exclusive marker publication on a regular file.
    libc = ctypes.CDLL(None, use_errno=True)
    symbol = "renameat2" if safefs.sys.platform.startswith("linux") else "renameatx_np"
    real = getattr(libc, symbol)

    def unsupported(fd, source, dest_fd, target, flags):
        parent = os.fstat(fd)
        if stat.S_ISDIR(os.stat(source, dir_fd=fd, follow_symlinks=False).st_mode):
            for folder in (beneath, beneath / "runs"):
                if folder.is_dir() and os.path.samestat(folder.stat(), parent):
                    ctypes.set_errno(errno.EOPNOTSUPP)
                    return -1
        return real(fd, source, dest_fd, target, flags)

    mount = SimpleNamespace(**{symbol: unsupported})
    monkeypatch.setattr(safefs, "ctypes", SimpleNamespace(CDLL=lambda *a, **kw: mount, get_errno=ctypes.get_errno))


def test_setting_refuses_filesystem_without_exclusive_directory_rename_before_publication(tmp_path, monkeypatch):
    data, disk = tmp_path / "data", tmp_path / "disk"
    data.mkdir()
    disk.mkdir()
    existing = disk / "saved"
    existing.write_text("keep")
    _without_exclusive_directory_rename(monkeypatch, disk)
    with pytest.raises(LabError) as exc:
        configure(data, disk)
    assert exc.value.code == "bad_archive_dir"
    assert "rename" in exc.value.message and "without replacing" in exc.value.message
    assert "different" in exc.value.hint.lower()
    assert list(disk.iterdir()) == [existing] and existing.read_text() == "keep"


def test_unsupported_archive_mount_is_refused_before_switch_or_delete(folders, monkeypatch):
    data, remote, run = folders
    assert transfer(data, "archive")["status"] == "done"
    _without_exclusive_directory_rename(monkeypatch, remote)
    result = transfer(data, "restore")
    assert result["status"] == "failed" and "without replacing" in result["error"]["message"]
    assert not (run / "checkpoints").exists()
    assert storage.archive_record(run) is not None
    with pytest.raises(LabError) as exc:
        storage.delete_archive(run)
    assert "without replacing" in exc.value.message
    storage.require_idle(run)
    assert read_step(run, "checkpoints", 8) == PAYLOAD["checkpoints/step_8.pt"]
