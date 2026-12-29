"""Copy a run's saved weights between its data folder and a marker-identified archive.

The local archive.json records which copy readers use. During a transfer it is also
the journal: the source stays whole until the verified destination is published and
that one file is durably replaced. Restart can then discard an unpublished copy or
finish removing the old one, without inferring ownership from a folder's name.
"""

from contextlib import ExitStack, contextmanager
import errno
from typing import BinaryIO
import json
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from modellab.catalogue import owner as catalogue_owner
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.events import EventBus
from modellab.staged_delete import finish_delete, recover_deletes, stage_delete

_MARKER = ".modellab-archive.json"
_OWNER = ".modellab-run.json"
_STATE = "archive.json"
_PAYLOAD = ("checkpoints", "snapshots")
_RUN = re.compile(r"[0-9a-f]{12}")
_TOKEN = re.compile(r"[0-9a-f]{32}")

# Reservations, location changes and recovery share this lock with settings and run
# mutations. Copying payload bytes takes place outside it.
transfer_lock = threading.RLock()
_live: set[Path] = set()


def _problem(message: str) -> LabError:
    return LabError("archive_files", message,
                    "Check the files and permissions in the run and archive folders, then try again.", 409)


def _disconnected() -> LabError:
    return LabError("archive_not_connected", "The archive holding these files is not connected.",
                    "Connect the original archive and choose its folder again if its path has changed.", 409)


def _busy() -> LabError:
    return LabError("storage_busy", "A storage operation for this run is still pending.",
                    "Wait for it to finish, or reconnect its archive and retry the operation.", 409)


def _mode(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _directory(path: Path) -> None:
    found = _mode(path)
    if found is None or not stat.S_ISDIR(found.st_mode):
        raise _problem(f"{path} must be a folder of its own.")


def _read_object(folder: Folder, name: str, short: bool = False, *, limit: int | None = None) -> dict | None:
    try:
        if limit is not None or short:
            from modellab.catalogue.runtime import read_bytes

            raw = read_bytes(folder, name, 4096 if short else limit)
        else:
            with folder.open(name, "rb") as file:
                raw = file.read()
    except FileNotFoundError:
        return None
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object.")
    return record


def read_marker(folder: Folder, name: str) -> str | None:
    """The id in the marker file `name` in `folder`, or None if there is none, or it cannot
    be read, or it is not an id."""
    try:
        record = _read_object(folder, name, short=True)
        value = record.get("id") if record else None
        return value if isinstance(value, str) and _TOKEN.fullmatch(value) else None
    except (OSError, ValueError, RecursionError):
        return None


def create_marker(folder: Folder, name: str, value: str) -> None:
    """Write the marker `name` holding `value` in `folder`, flushed, without replacing one there."""
    # Flush every byte before the marker becomes visible. An interrupted first
    # choice of an archive cannot leave a partial final marker or overwrite another.
    temporary = f".marker-{value}.tmp"
    with folder.open(temporary, "xb") as file:
        try:
            file.write(json.dumps({"id": value}).encode())
            file.flush()
            os.fsync(file.fileno())
            folder.rename_exclusive(temporary, folder, name)
            folder.fsync(strict=True)
        finally:
            folder.unlink(temporary)


def _settings(data_dir: Path) -> dict:
    from modellab.settings import read_settings

    return read_settings(data_dir)


def _separate(path: Path, data_dir: Path) -> bool:
    data = data_dir.resolve()
    return not (path.is_relative_to(data) or data.is_relative_to(path))


def _archive_root(data_dir: Path, archive_id: str, *, registry=None) -> Folder:
    settings = _settings(data_dir) if registry is None else registry
    configured = settings.get("archive_dir")
    if (not configured or not isinstance(archive_id, str) or not _TOKEN.fullmatch(archive_id)
            or settings.get("archive_id") != archive_id):
        raise _disconnected()
    from modellab.path_policy import check_allowed
    path = Path(configured)
    check_allowed(data_dir, path)
    try:
        if not _separate(path, data_dir):
            raise _disconnected()
        root = Folder.anchored(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _disconnected() from exc
    if read_marker(root, _MARKER) != archive_id:
        root.close()
        raise _disconnected()
    return root


def archive_connected(data_dir: Path, archive_id: str) -> bool:
    """Whether the configured folder still has this run's archive marker."""
    try:
        with _archive_root(data_dir, archive_id):
            return True
    except LabError:
        return False


def archive_status(data_dir: Path) -> dict | None:
    """The configured path and, on a marker match, its current free space."""
    settings = _settings(data_dir)
    if not settings.get("archive_dir"):
        return None
    try:
        with _archive_root(data_dir, settings.get("archive_id")) as root:
            return {"path": str(root.path), "connected": True, "free_bytes": root.free_bytes()}
    except (OSError, LabError):
        return {"path": settings["archive_dir"], "connected": False, "free_bytes": None}


def _check_directory_rename(folder: Folder, code: str = "archive_files") -> None:
    """Exercise the directory transaction on this mounted filesystem before publishing a change."""
    token = uuid.uuid4().hex
    source, target = f".rename-probe-{token}", f".rename-result-{token}"
    folder.mkdir(source)
    with folder.folder(source) as probe:
        location = source
        try:
            folder.rename_exclusive(source, folder, target)
            location = target
        except OSError as error:
            if error.errno not in {errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS, errno.EINVAL}:
                raise
            raise LabError(code, f"The filesystem at {folder.path} cannot rename a directory without replacing "
                                 "an occupied destination.",
                           "Choose a different filesystem that supports exclusive directory rename. For an existing "
                           "archive, reconnect its original filesystem with that support enabled.", 409) from error
        finally:
            _bound(folder, location, probe)
            folder.rmdir(location)


def archive_setting(data_dir: Path, path: str | None) -> dict:
    """Validate a choice and return the path and id to persist together under transfer_lock."""
    if any(run.parent.parent == data_dir.resolve() for run in _live):
        raise _busy()
    if path is None:
        return {"archive_dir": None, "archive_id": None}
    try:
        if not path.strip() or (not Path(path).is_absolute() and not path.startswith("~")):
            raise ValueError("Choose an absolute folder path.")
        from modellab.path_policy import confined_path
        location = confined_path(data_dir, Path(path))
        if not _separate(location, data_dir):
            raise ValueError("Choose a separate folder outside the data folder, which does not contain it.")
        with Folder.anchored(location) as root:
            marker = read_marker(root, _MARKER)
            previous = _settings(data_dir)
            if str(location) == previous.get("archive_dir") and (not marker or marker != previous.get("archive_id")):
                raise _disconnected()
            _check_directory_rename(root, "bad_archive_dir")
            if root.lstat("runs") is not None:
                with root.folder("runs") as runs:
                    if runs.stat().st_dev != root.stat().st_dev:
                        _check_directory_rename(runs, "bad_archive_dir")
            if marker is None:
                if root.lstat(_MARKER) is not None:
                    raise ValueError("The archive marker could not be read.")
                marker = uuid.uuid4().hex
                create_marker(root, _MARKER, marker)
            else:
                # A previous attempt may have reached the rename but failed to flush
                # its directory. Make that publication durable before saving its ID.
                root.fsync(strict=True)
            with Folder.anchored(location) as current:
                if not os.path.samestat(root.stat(), current.stat()) or read_marker(current, _MARKER) != marker:
                    raise _disconnected()
        return {"archive_dir": str(location), "archive_id": marker}
    except (OSError, RuntimeError, ValueError) as exc:
        raise LabError("bad_archive_dir", f"The archive folder could not be set. {exc}",
                       "Choose an existing, writable folder separate from the lab's data folder.") from exc


def _check_run(run: Path) -> None:
    if not _RUN.fullmatch(run.name):
        raise LabError("run_not_found", "There is no run with this id.", "Choose a run from the list.", 404)
    _directory(run.parent)
    _directory(run)


def _state(run: Path | Folder, *, limit: int | None = None) -> dict | None:
    # Most runs have no record, including all runs made before archiving existed.
    path = run.path if isinstance(run, Folder) else run
    try:
        if isinstance(run, Folder):
            record = _read_object(run, _STATE, limit=limit)
        elif path.parent.is_symlink() or path.is_symlink() or _mode(path / _STATE) is None:
            return None
        else:
            with Folder.anchored(path) as folder:
                record = _read_object(folder, _STATE, limit=limit)
        if record is None:
            return None
        if (not isinstance(record, dict) or not _TOKEN.fullmatch(record["archive_id"])
                or not _TOKEN.fullmatch(record["owner"]) or not _TOKEN.fullmatch(record["token"])
                or type(record["archived"]) is not bool
                or record["action"] not in (None, "archive", "restore", "delete")
                or not isinstance(record["files"], dict)):
            raise ValueError
        for field in ("installing", "remote_empty", "stage_empty"):
            if field in record and type(record[field]) is not bool:
                raise ValueError
        for field in ("stage_identity", "retired_identity"):
            identity = record.get(field)
            if identity is not None and (not isinstance(identity, list) or len(identity) != 2
                                         or any(type(number) is not int or number < 0 for number in identity)):
                raise ValueError
        if record.get("remote_empty") and not record.get("retired_identity"):
            raise ValueError
        for name, size in record["files"].items():
            parts = name.split("/")
            if (parts[0] not in _PAYLOAD or any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts)
                    or type(size) is not int or size < -1):
                raise ValueError
        return record
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        raise _problem(f"The archive record in {path} cannot be read.") from exc


def _write_state(run: Path | Folder, state: dict | None) -> None:
    with ExitStack() as stack:
        folder = run if isinstance(run, Folder) else stack.enter_context(Folder.anchored(run))
        if state is None:
            folder.unlink(_STATE)
            folder.fsync(strict=True)
        else:
            temporary = f".archive-{uuid.uuid4().hex}.tmp"
            with folder.open(temporary, "xb") as journal:
                try:
                    journal.write(json.dumps(state).encode())
                    journal.flush()
                    os.fsync(journal.fileno())
                    folder.rename(temporary, _STATE)
                    folder.fsync(strict=True)
                finally:
                    folder.unlink(temporary)


@dataclass
class ArchiveRecord:
    """Locally retained information for displaying an archived run even when offline."""

    archive_id: str
    checkpoints: list[int]
    snapshots: list[int]
    bytes: int


def archive_record(local_run: Path | Folder) -> ArchiveRecord | None:
    """The committed location and saved steps, read solely from the local run."""
    state = _state(local_run)
    if not state or not state["archived"]:
        return None
    steps = {name: [] for name in _PAYLOAD}
    for name, size in state["files"].items():
        match = re.fullmatch(r"(checkpoints|snapshots)/step_(\d+)\.pt", name)
        if match and size >= 0:
            steps[match[1]].append(int(match[2]))
    return ArchiveRecord(state["archive_id"], sorted(steps["checkpoints"]), sorted(steps["snapshots"]),
                         sum(size for size in state["files"].values() if size >= 0))


def require_idle(local_run: Path | Folder) -> None:
    """Refuse a mutation during a transfer, including an interrupted transfer awaiting recovery."""
    state = _state(local_run)
    path = local_run.path if isinstance(local_run, Folder) else local_run
    if path in _live or state and state["action"]:
        raise _busy()


def require_local(local_run: Path | Folder) -> None:
    """Refuse training and local weight changes until the run is fully restored."""
    require_idle(local_run)
    if archive_record(local_run):
        raise LabError("restore_required", "This run's saved steps are in the archive.",
                       "Restore the run on the Storage page first.", 409)


@dataclass
class _Archive:
    data_dir: Path
    archive_id: str
    root: Folder
    runs: Folder

    def check(self) -> None:
        """The configured path and its runs entry still refer to the directories we hold."""
        with _archive_root(self.data_dir, self.archive_id) as current:
            entry = current.lstat("runs")
            if (not os.path.samestat(current.stat(), self.root.stat()) or entry is None
                    or not os.path.samestat(entry, self.runs.stat())):
                raise _disconnected()


@contextmanager
def _archive(run: Path, state: dict, create: bool = False):
    data = run.parent.parent
    with _archive_root(data, state["archive_id"]) as root:
        with root.folder("runs", create=create) as runs:
            if create:
                root.fsync(strict=True)
            disk = _Archive(data, state["archive_id"], root, runs)
            disk.check()
            yield disk


def _owned(folder: Folder, owner: str) -> None:
    if read_marker(folder, _OWNER) != owner:
        raise _problem(f"The archive transfer does not own the folder {folder.path}.")


@dataclass
class SavedStep:
    """The local path or an open, verified archive file and its display path."""
    path: Path
    file: BinaryIO | None = None

    def stat(self):
        return os.fstat(self.file.fileno()) if self.file is not None else self.path.stat()

    @contextmanager
    def for_kind(self):
        """Supply the usual .pt filename backed by the pinned file for the entire kind load."""
        if self.file is None:
            yield self.path
            return
        with tempfile.TemporaryDirectory(prefix="modellab-step-") as temporary:
            name = Path(temporary) / self.path.name
            # Both supported platforms provide /dev/fd. A private alias retains the
            # filename expected by path-based kinds without copying weights to local disk.
            name.symlink_to(f"/dev/fd/{self.file.fileno()}")
            yield name


def checkpoint_memory_error(path: Path) -> LabError:
    return LabError("out_of_memory", f"There was too little memory to load {path.name}.",
                    "Free some memory or open a smaller checkpoint.", status=503)


def checkpoint_io_error(path: Path, error: OSError) -> LabError:
    if isinstance(error, PermissionError):
        return LabError("checkpoint_access_denied", f"The lab lacks permission to read {path.name}.",
                        "Check the file's read permissions and try again.", status=403)
    if error.errno == errno.ENOMEM:
        return checkpoint_memory_error(path)
    return LabError("checkpoint_read_failed", f"The system could not read {path.name}.",
                    "Check that its storage location is connected and readable, then try again.", status=503)


def local_step_mode(path: Path) -> int | None:
    """The type of a local step's target, including through a link to a regular file."""
    try:
        return path.stat().st_mode
    except FileNotFoundError:
        return None
    except OSError as error:
        raise checkpoint_io_error(path, error) from error
    except MemoryError as error:
        raise checkpoint_memory_error(path) from error


def open_nonblocking(name, flags):
    """An opener for local run files which might be replaced before their descriptor is checked."""
    return os.open(name, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))


def require_regular_step(path: Path, mode: int) -> None:
    if not stat.S_ISREG(mode):
        raise LabError("checkpoint_unreadable", f"The saved step {path.name} is not a regular file.",
                       "Open another checkpoint.")


@contextmanager
def open_step(local_run: Path, folder: str, step: int, *, local_folder: Folder | None = None):
    """Pin the archived file while its consumer reads it, including a delayed kind.load."""
    if folder not in _PAYLOAD:
        raise ValueError("Unknown saved-step folder.")
    name = f"step_{int(step)}.pt"
    with ExitStack() as stack:
        with transfer_lock:
            if local_folder is None:
                _check_run(local_run)
            state = _state(local_run if local_folder is None else local_folder)
            if (not state or not state["archived"]) and local_folder is not None:
                try:
                    directory = stack.enter_context(local_folder.folder(folder))
                    stream = stack.enter_context(directory.open(name, "rb"))
                except FileNotFoundError as error:
                    raise LabError("checkpoint_not_found", f"The saved file for step {step} is missing.",
                                   "Choose one of the run's saved checkpoints.", status=404) from error
                saved = SavedStep(directory.path / name, stream)
            elif not state or not state["archived"]:
                path = local_run / folder / name
                mode = local_step_mode(path)
                if mode is None:
                    raise LabError("checkpoint_not_found", f"The saved file for step {step} is missing.",
                                   "Choose one of the run's saved checkpoints.", status=404)
                require_regular_step(path, mode)
                saved = SavedStep(path)
            else:
                try:
                    archive = stack.enter_context(_archive(local_run, state))
                    run = stack.enter_context(archive.runs.folder(local_run.name))
                    _owned(run, state["owner"])
                    directory = stack.enter_context(run.folder(folder))
                    file = stack.enter_context(directory.open(name, "rb"))
                    saved = SavedStep(directory.path / name, file)
                    if saved.stat().st_size != state["files"].get(f"{folder}/{name}"):
                        raise FileNotFoundError(name)
                    archive.check()
                except FileNotFoundError as exc:
                    raise LabError("checkpoint_not_found", f"The archived file for step {step} is missing or has changed size.",
                                   "Check the run's files on the archive disk.", 404) from exc
                except OSError as exc:
                    raise _problem(f"The archived step {step} could not be opened safely.") from exc
        yield saved


def _inventory(root: Folder) -> dict[str, int]:
    """Relative names and sizes; -1 records a directory, including an empty one."""
    files = {}

    def visit(parent: Folder, leaf: str, name: str):
        info = parent.lstat(leaf)
        if info is None:
            raise FileNotFoundError(name)
        if stat.S_ISDIR(info.st_mode):
            files[name] = -1
            with parent.folder(leaf) as child:
                for entry in child.names():
                    visit(child, entry, f"{name}/{entry}")
        elif "/" in name and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            files[name] = info.st_size
        else:
            raise _problem(f"The saved-step entry {name} is a link or not a plain file or folder.")

    for name in _PAYLOAD:
        if root.lstat(name) is not None:
            visit(root, name, name)
    return files


def _verify(root: Folder, files: dict) -> None:
    if _inventory(root) != files:
        raise _problem(f"The files in {root.path} differ from the recorded names or sizes.")


def _copy(source: Folder, stage: Folder, files: dict, progress) -> None:
    copied, total = 0, sum(size for size in files.values() if size >= 0)
    children = {}
    for name in files:
        parent, _, leaf = name.rpartition("/")
        children.setdefault(parent, []).append(leaf)

    def copy_children(source_dir: Folder, target_dir: Folder, parent: str) -> None:
        nonlocal copied
        for leaf in children.get(parent, []):
            name = f"{parent}/{leaf}" if parent else leaf
            if files[name] == -1:
                target_dir.mkdir(leaf)
                with source_dir.folder(leaf) as src, target_dir.folder(leaf) as dst:
                    copy_children(src, dst, name)
                continue
            with source_dir.open(leaf, "rb") as reader, target_dir.open(leaf, "xb") as writer:
                while block := reader.read(1024 * 1024):
                    writer.write(block)
                    copied += len(block)
                    progress(copied, total)
                writer.flush()
                os.fsync(writer.fileno())
        target_dir.fsync(strict=True)

    progress(copied, total)
    copy_children(source, stage, "")


def _remove_payload(folder: Folder, expected: dict, *, partial=False, check=None) -> None:
    """Only retire recorded entries. An interrupted cleanup can leave a subset."""
    files = _inventory(folder)
    def matches(name, size):
        wanted = expected.get(name)
        return wanted == size or partial and wanted is not None and 0 <= size <= wanted
    if any(not matches(name, size) for name, size in files.items()):
        raise _problem(f"Some files in {folder.path} differ from the recorded copy; they have been kept.")

    def remove(parent: Folder, name: str, relative: str) -> None:
        if check is not None:
            check()
        if files.get(relative) == -1:
            with parent.folder(name) as child:
                for entry in child.names():
                    remove(child, entry, f"{relative}/{entry}")
                _bound(parent, name, child)
                parent.rmdir(name)
        elif relative in files and parent.size(name) == files[relative]:
            parent.unlink(name)
        else:
            raise _problem(f"The saved-step entry {relative} changed during cleanup.")

    for name in _PAYLOAD:
        if name in files:
            remove(folder, name, name)
    folder.fsync(strict=True)


def _bound(parent: Folder, name: str, child: Folder) -> None:
    info = parent.lstat(name)
    if info is None or not os.path.samestat(info, child.stat()):
        raise _problem(f"The folder {parent.path / name} changed during the operation.")


def _only_payload(folder: Folder) -> None:
    if set(folder.names()) - {*_PAYLOAD, _OWNER}:
        raise _problem(f"There are other files in {folder.path}; they have been kept.")


def _stage_name(run: Path, state: dict) -> str:
    return f".transfer-{run.name}-{state['token']}"


def _discard_stage(parent: Folder, name: str, owner: str, state: dict, files: dict, *, journal: Folder) -> bool:
    if parent.lstat(name) is None:
        return False
    with parent.folder(name) as stage:
        ident = stage.stat()
        if read_marker(stage, _OWNER) != owner:
            # A crash while creating a marker can leave only its temporary file.
            # Only a directory claimed by this journal may be cleaned that way.
            if state.get("stage_identity") != [ident.st_dev, ident.st_ino]:
                if state.get("stage_identity") is None:
                    return False  # No payload was copied before the claim.
                raise _problem(f"The staging folder {stage.path} cannot be identified.")
            entries = set(stage.names())
            if entries - {f".marker-{owner}.tmp", _OWNER}:
                raise _problem(f"The staging folder {stage.path} contains other files.")
            for entry in entries:
                stage.size(entry)
            markers = entries
        else:
            _only_payload(stage)
            _remove_payload(stage, files, partial=True)
            markers = {_OWNER}
        _bound(parent, name, stage)
        if not state.get("stage_empty"):
            state["stage_empty"] = True
            _write_state(journal, state)
        for marker in markers:
            stage.unlink(marker)
        _bound(parent, name, stage)
        parent.rmdir(name)
    parent.fsync(strict=True)
    return True


def _install_local(run: Folder, stage: Folder, files: dict) -> None:
    for name in _PAYLOAD:
        if name in files and stage.lstat(name) is not None:
            stage.rename_exclusive(name, run, name)
            run.fsync(strict=True)
            stage.fsync(strict=True)
    _verify(run, files)


def _retire_remote(run: Folder, disk: _Archive, state: dict) -> None:
    """Retire the owned run. Persist proof its payload is gone before removing the last name."""
    parent, name = disk.runs, run.path.name
    staged = f".deleting-{name}-{state['token']}"
    disk.check()
    if parent.lstat(name) is not None:
        if state.get("remote_empty"):
            raise _problem(f"Another folder appeared at {parent.path / name} after cleanup.")
        with parent.folder(name) as source:
            _owned(source, state["owner"])
            _only_payload(source)
            _bound(parent, name, source)
            parent.rename_exclusive(name, parent, staged)
            parent.fsync(strict=True)
    disk.check()
    if parent.lstat(staged) is None:
        if state.get("remote_empty") is not True:
            raise _problem(f"The archive copy of run {name} disappeared before cleanup could be verified.")
    else:
        with parent.folder(staged) as retired:
            ident = retired.stat()
            if state.get("remote_empty") and state.get("retired_identity") != [ident.st_dev, ident.st_ino]:
                raise _problem(f"The retired folder {retired.path} changed before cleanup finished.")
            if not state.get("remote_empty") or retired.names():
                _owned(retired, state["owner"])
                _only_payload(retired)
                _remove_payload(retired, state["files"])
            disk.check()
            _bound(parent, staged, retired)
            if not state.get("remote_empty"):
                state["remote_empty"] = True
                state["retired_identity"] = [ident.st_dev, ident.st_ino]
                _write_state(run, state)
            retired.unlink(_OWNER)
            parent.rmdir(staged)
    parent.fsync(strict=True)
    disk.check()


def _forget_loaded(run_id: str) -> None:
    """Drop any model kept in memory from the run's local files, which are now removed:
    a GPT read straight from its step file would otherwise keep the file's disk space in
    use until the adapter is replaced (lab-xtv)."""
    from modellab.kinds import registry

    registry.forget_adapters(run_id)


def _finish(run: Path, state: dict) -> None:
    """Recover using durable receipts and verified directories on the original archive."""
    action, files = state["action"], state["files"]
    create_parent = action == "archive" and not state["archived"] and state.get("stage_identity") is None
    with Folder.anchored(run) as local, _archive(run, state, create=create_parent) as disk:
        local.fsync(strict=True)
        if _read_object(local, _STATE) != state:
            raise _problem(f"The local archive record in {run} changed before cleanup.")
        stage_name = _stage_name(run, state)
        if action == "delete":
            _retire_remote(local, disk, state)
            finish_delete(stage_delete(run, expected=local.stat()))
            return
        if action == "archive":
            if state["archived"]:
                with disk.runs.folder(run.name) as remote:
                    _owned(remote, state["owner"])
                    _verify(remote, files)
                    disk.check()
                    _bound(disk.runs, run.name, remote)
                    _remove_payload(local, files, check=disk.check)
                _forget_loaded(run.name)
            else:
                # A published but uncommitted copy may need rolling back after a kill.
                has_stage = disk.runs.lstat(stage_name) is not None
                if files or state.get("stage_identity"):
                    _verify(local, files)
                elif has_stage:
                    # An older journal recorded its manifest only at the switch.
                    files = _inventory(local)
                entry = disk.runs.lstat(run.name)
                removed = False
                if entry is not None and stat.S_ISDIR(entry.st_mode):
                    with disk.runs.folder(run.name) as remote:
                        ours = read_marker(remote, _OWNER) == state["owner"]
                    if ours:
                        removed = _discard_stage(disk.runs, run.name, state["owner"], state,
                                                 files or _inventory(local), journal=local)
                if has_stage:
                    removed = _discard_stage(disk.runs, stage_name, state["owner"], state, files, journal=local)
                if not removed and state.get("stage_identity") and not state.get("stage_empty"):
                    raise _problem(f"The staged archive copy of run {run.name} disappeared before cleanup.")
        else:
            if state["archived"] and not state.get("installing"):
                with disk.runs.folder(run.name) as source:
                    _owned(source, state["owner"])
                    _verify(source, files)
            if state.get("installing") and state["archived"]:
                with local.folder(stage_name) as stage:
                    _owned(stage, state["token"])
                    _install_local(local, stage, files)
                state = {**state, "archived": False}
                _write_state(local, state)
            if not state["archived"]:
                _verify(local, files)
                _retire_remote(local, disk, state)
            _discard_stage(local, stage_name, state["token"], state, files, journal=local)
        disk.check()
        _write_state(local, {**state, "action": None, "installing": False} if state["archived"] else None)


def delete_archive(local_run: Path) -> bool:
    """Delete an archived run on both disks. Return False for a local run."""
    with transfer_lock:
        state = _state(local_run)
        try:
            if state and state["action"] == "delete":
                _finish(local_run, state)
                return True
            require_idle(local_run)
            if not state or not state["archived"]:
                return False
            _check_run(local_run)
            with _archive(local_run, state) as disk, disk.runs.folder(local_run.name) as remote:
                _owned(remote, state["owner"])
                _only_payload(remote)
                _verify(remote, state["files"])
                disk.check()
                _check_directory_rename(disk.runs)
                state = {**state, "action": "delete", "remote_empty": False, "token": uuid.uuid4().hex}
                _write_state(local_run, state)
            _finish(local_run, state)
        except OSError as exc:
            raise _problem(f"Could not finish deleting the archived run. {exc}") from exc
        return True


class StorageService:
    """Background archive transfers for one running lab; the disk journal survives it."""

    def __init__(self, data_dir: Path, bus: EventBus):
        self.data_dir = Path(data_dir).resolve()
        self._host = catalogue_owner.current()
        self.bus = bus
        self._events: dict[str, dict] = {}
        self._threads: set[threading.Thread] = set()
        self._closing = threading.Event()

    def _event(self, run: Path, action: str, status: str, done: int = 0, total: int = 0,
               error: LabError | None = None) -> dict:
        detail = {"code": error.code, "message": error.message, "hint": error.hint} if error else None
        event = {"type": "storage.progress", "run_id": run.name, "action": action,
                 "status": status, "done": done, "total": total, "error": detail}
        with transfer_lock:
            self._events[run.name] = event
        self.bus.publish(event)
        return event

    def progress(self) -> dict[str, dict]:
        """Latest progress for each transfer, so reconnecting clients can catch up."""
        with transfer_lock:
            return self._events.copy()

    def recover(self) -> None:
        """Discard unfinished copies or complete committed moves against the matching disk."""
        archive_status(self.data_dir)  # also check the marker on starts with no pending move
        parent = self.data_dir / "runs"
        if parent.is_symlink() or not parent.is_dir():
            return
        recover_deletes(parent)
        for run in parent.iterdir():
            if not _RUN.fullmatch(run.name) or run.is_symlink() or not run.is_dir():
                continue
            action = None
            with transfer_lock:
                if run in _live:
                    continue
                try:
                    state = _state(run)
                    if state and (action := state["action"]):
                        _finish(run, state)
                except (OSError, LabError) as exc:
                    if action in ("archive", "restore"):
                        error = exc if isinstance(exc, LabError) else _problem(f"Could not finish the transfer. {exc}")
                        self._event(run, action, "failed", error=error)
                else:
                    # A recovered partial transfer can have been rolled back. The
                    # storage view reads the committed location after recovery.
                    if action in ("archive", "restore"):
                        archived = archive_record(run) is not None
                        if archived == (action == "archive"):
                            size = sum(n for n in state["files"].values() if n >= 0)
                            self._event(run, action, "done", size, size)
                        else:
                            self._event(run, action, "failed", error=_problem(
                                "The interrupted transfer was cleared. The original files are available."))

    def start(self, run_id: str, operation: str) -> dict:
        """Reserve a stopped run and return immediately; caller holds the training worker's guard."""
        from modellab.training.retention import browser as retention_browser, sources as retention_sources

        run = self.data_dir / "runs" / run_id
        if operation not in ("archive", "restore") or not _RUN.fullmatch(run_id):
            raise _problem("The storage operation or run id is invalid.")
        _check_run(run)
        with transfer_lock, ExitStack() as permission:
            retention_sources.require_clear(self.data_dir, run_id)
            permission.enter_context(retention_sources.exclusive(self.data_dir))
            if self._closing.is_set() or run in _live:
                raise _busy()
            state = _state(run)
            if state and state["action"]:
                if state["action"] == "delete":
                    raise _busy()
                pending = state
                try:
                    _finish(run, pending)
                except OSError as exc:
                    raise _problem(f"Could not finish the previous transfer. {exc}") from exc
                state = _state(run)
                if pending["action"] == operation and bool(state and state["archived"]) == (operation == "archive"):
                    size = sum(n for n in pending["files"].values() if n >= 0)
                    return self._event(run, operation, "done", size, size)
            if bool(state and state["archived"]) == (operation == "archive"):
                raise _problem("This run is already in the requested location.")
            archive_id = state["archive_id"] if state else _settings(self.data_dir).get("archive_id")
            with _archive_root(self.data_dir, archive_id):
                pass
            token = uuid.uuid4().hex
            state = {**(state or {"archive_id": archive_id, "archived": False, "owner": token, "files": {}}),
                     "token": token, "action": operation, "installing": False,
                     "remote_empty": False, "stage_empty": False, "stage_identity": None}
            try:
                _write_state(run, state)
                retention_browser.invalidate(self.data_dir, run_id)
                _live.add(run)
                initial = self._event(run, operation, "running")
                def work():
                    with lifetime:
                        self._worker(run, state)

                thread = threading.Thread(target=work, name=f"storage-{run.name}", daemon=True)
                self._threads.add(thread)
                lifetime = permission.pop_all()
                try:
                    catalogue_owner.start_thread(thread, host=self._host or catalogue_owner.current())
                except BaseException:
                    if thread.ident is None:
                        lifetime.close()
                    raise
            except (OSError, RuntimeError, LabError) as exc:
                if "thread" not in locals() or thread.ident is None:
                    _live.discard(run)
                    if "thread" in locals():
                        self._threads.discard(thread)
                raise _problem(f"Could not start the transfer. {exc}") from exc
            return initial

    def _worker(self, run: Path, state: dict) -> None:
        action, done, total, last_report = state["action"], 0, 0, 0.0

        def progress(count, expected):
            nonlocal done, total, last_report
            done, total = count, expected
            if self._closing.is_set():
                raise _problem("The lab closed before the transfer finished.")
            now = time.monotonic()
            if now - last_report >= 0.1 or done == total:
                # A share might have been replaced while a large file was copying.
                with _archive_root(self.data_dir, state["archive_id"]):
                    pass
                self._event(run, action, "running", done, total)
                last_report = now

        error = None
        try:
            self._transfer(run, state, progress)
        except Exception as exc:
            error = exc if isinstance(exc, LabError) else _problem(f"Could not finish the transfer. {exc}")
            # A disconnection leaves the journal pending. A restart or reconnection
            # will check the marker again before touching any files.
            with transfer_lock:
                try:
                    outstanding = _state(run)
                    if outstanding and outstanding["action"]:
                        _finish(run, outstanding)
                    final = _state(run)
                    if (not final or not final["action"]) and bool(final and final["archived"]) == (action == "archive"):
                        error = None
                        if outstanding:
                            total = sum(size for size in outstanding["files"].values() if size >= 0)
                        done = total
                except (OSError, LabError):
                    pass
        finally:
            with transfer_lock:
                _live.discard(run)
                self._event(run, action, "failed" if error else "done", done, total, error)
                self._threads.discard(threading.current_thread())

    def _transfer(self, run: Path, state: dict, progress) -> None:
        archive = state["action"] == "archive"
        with ExitStack() as stack:
            local = stack.enter_context(Folder.anchored(run))
            if _read_object(local, _STATE) != state:
                raise _problem(f"The local archive record in {run} changed before copying.")
            disk = stack.enter_context(_archive(run, state, create=archive))
            stage_parent = disk.runs if archive else local
            _check_directory_rename(disk.runs)
            if not archive:
                _check_directory_rename(local)
            stage_name = _stage_name(run, state)
            if archive:
                if disk.runs.lstat(run.name) is not None:
                    raise _problem(f"The archive already contains run {run.name}.")
                source, files = local, _inventory(local)
            else:
                source = stack.enter_context(disk.runs.folder(run.name))
                _owned(source, state["owner"])
                if any(local.lstat(name) is not None for name in _PAYLOAD):
                    raise _problem(f"The run already has a local saved-step folder in {run}.")
                files = state["files"]
                _verify(source, files)
            stage_parent.mkdir(stage_name)
            stage = stack.enter_context(stage_parent.folder(stage_name))
            stage_parent.fsync(strict=True)
            identity = stage.stat()
            state = {**state, "files": files, "stage_identity": [identity.st_dev, identity.st_ino]}
            _write_state(local, state)
            create_marker(stage, _OWNER, state["owner"] if archive else state["token"])

            # [excerpt: archive_run]
            # Write into a temporary folder on the destination disk. The old location
            # remains readable until every copied name and size has been checked.
            _copy(source, stage, files, progress)
            _verify(stage, files)
            _verify(source, files)
            with transfer_lock:
                disk.check()
                _bound(stage_parent, stage_name, stage)
                if archive:
                    stage_parent.rename_exclusive(stage_name, disk.runs, run.name)
                    disk.runs.fsync(strict=True)
                else:
                    _bound(disk.runs, run.name, source)
                    state = {**state, "installing": True}
                    _write_state(local, state)
                    _install_local(local, stage, files)
                # This durable update switches readers to the complete copy. Only now
                # may cleanup remove the old files, here or when the lab starts again.
                state = {**state, "archived": archive}
                _write_state(local, state)
        _finish(run, state)
        # [/excerpt]

    def shutdown(self) -> None:
        """Stop at a copy boundary and join every transfer before the event bus closes."""
        with transfer_lock:
            self._closing.set()
            threads = list(self._threads)
        for thread in threads:
            thread.join()
