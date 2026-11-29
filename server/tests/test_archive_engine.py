"""Archive transactions through a real pair of folders, including sudden process exits."""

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
        assert storage.step_path(run, folder, step).read_bytes() == PAYLOAD[f"{folder}/step_{step}.pt"]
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
    for call in [lambda: storage.step_path(run, "checkpoints", 8), lambda: storage.delete_archive(run)]:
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
    assert storage.step_path(run, "checkpoints", 8).is_relative_to(new_mount)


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
    original = Path.rename

    def interrupt(path, target):
        result = original(path, target)
        if path.name == "checkpoints" and path.parent.name.startswith(".transfer-"):
            os._exit(76)
        return result

    Path.rename = interrupt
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
    original = Path.rename

    def interrupt(path, target):
        result = original(path, target)
        if path == run:
            os._exit(77)
        return result

    Path.rename = interrupt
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
        counterpart = replacement / (stage if action == "archive" else source).relative_to(remote)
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
        assert storage.step_path(run, folder, step).read_bytes() == PAYLOAD[f"{folder}/step_{step}.pt"]


def test_size_verification_precedes_source_removal(folders, monkeypatch):
    data, remote, run = folders
    copy_files = storage._copy

    def torn_copy(source, stage, files, progress):
        copy_files(source, stage, files, progress)
        (stage / "checkpoints/step_8.pt").write_bytes(b"cut short")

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
        with (path / name).open("x"):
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
