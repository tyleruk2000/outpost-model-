"""Copy a run's saved weights between its data folder and a marker-identified archive.

The local archive.json records which copy readers use. During a transfer it is also
the journal: the source stays whole until the verified destination is published and
that one file is durably replaced. Restart can then discard an unpublished copy or
finish removing the old one, without inferring ownership from a folder's name.
"""

import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.events import EventBus

_MARKER = ".modellab-archive.json"
_OWNER = ".modellab-run.json"
_STATE = "archive.json"
_PAYLOAD = ("checkpoints", "snapshots")
_RUN = re.compile(r"[0-9a-f]{12}")
_TOKEN = re.compile(r"[0-9a-f]{32}")

# A reservation and a location switch share this short lock with settings and run
# mutations. The copy itself takes no lock, so the old copy remains available.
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


def _sync_dir(path: Path) -> None:
    with Folder.at(path) as folder:
        folder.fsync(strict=True)


def _read_object(path: Path, short: bool = False) -> dict | None:
    # Folder.open refuses linked files, pipes and devices, including on start-up.
    with Folder.at(path.parent) as folder:
        try:
            with folder.open(path.name, "rb") as file:
                raw = file.read(4097) if short else file.read()
        except FileNotFoundError:
            return None
    if short and len(raw) > 4096:
        raise ValueError("The marker is too large.")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object.")
    return record


def _marker(path: Path, filename: str) -> str | None:
    try:
        record = _read_object(path / filename, short=True)
        value = record.get("id") if record else None
        return value if isinstance(value, str) and _TOKEN.fullmatch(value) else None
    except (OSError, ValueError):
        return None


def _create_marker(path: Path, name: str, value: str) -> None:
    # Never replace a marker: a different disk might now be mounted here.
    with (path / name).open("x", encoding="utf-8") as file:
        json.dump({"id": value}, file)
        file.flush()
        os.fsync(file.fileno())
    _sync_dir(path)


def _settings(data_dir: Path) -> dict:
    from modellab.settings import read_settings

    return read_settings(data_dir)


def _separate(path: Path, data_dir: Path) -> bool:
    data = data_dir.resolve()
    return not (path.is_relative_to(data) or data.is_relative_to(path))


def _archive_root(data_dir: Path, archive_id: str) -> Path:
    settings = _settings(data_dir)
    configured = settings.get("archive_dir")
    if (not configured or not isinstance(archive_id, str) or not _TOKEN.fullmatch(archive_id)
            or settings.get("archive_id") != archive_id):
        raise _disconnected()
    root = Path(configured)
    try:
        if (not root.is_absolute() or root.resolve(strict=True) != root or not _separate(root, data_dir)
                or _marker(root, _MARKER) != archive_id):
            raise _disconnected()
    except (OSError, RuntimeError, ValueError) as exc:
        raise _disconnected() from exc
    return root


def archive_connected(data_dir: Path, archive_id: str) -> bool:
    """Whether the configured folder still has this run's archive marker."""
    try:
        _archive_root(data_dir, archive_id)
        return True
    except LabError:
        return False


def archive_status(data_dir: Path) -> dict | None:
    """The configured path and, on a marker match, its current free space."""
    settings = _settings(data_dir)
    if not settings.get("archive_dir"):
        return None
    try:
        root = _archive_root(data_dir, settings.get("archive_id"))
        return {"path": str(root), "connected": True, "free_bytes": shutil.disk_usage(root).free}
    except (OSError, LabError):
        return {"path": settings["archive_dir"], "connected": False, "free_bytes": None}


def archive_setting(data_dir: Path, path: str | None) -> dict:
    """Validate a choice and return the path and id to persist together under transfer_lock."""
    if any(run.parent.parent == data_dir.resolve() for run in _live):
        raise _busy()
    if path is None:
        return {"archive_dir": None, "archive_id": None}
    try:
        if not path.strip() or not Path(path).expanduser().is_absolute():
            raise ValueError("Choose an absolute folder path.")
        root = Path(path).expanduser().resolve(strict=True)
        if not root.is_dir() or not _separate(root, data_dir):
            raise ValueError("Choose a separate folder outside the data folder, which does not contain it.")
        marker = _marker(root, _MARKER)
        previous = _settings(data_dir)
        if str(root) == previous.get("archive_dir") and (not marker or marker != previous.get("archive_id")):
            raise _disconnected()
        # Check actual write access even when the existing marker needs only a read.
        with tempfile.TemporaryFile(dir=root):
            pass
        if marker is None:
            if _mode(root / _MARKER) is not None:
                raise ValueError("The archive marker could not be read.")
            marker = uuid.uuid4().hex
            _create_marker(root, _MARKER, marker)
        return {"archive_dir": str(root), "archive_id": marker}
    except (OSError, RuntimeError, ValueError) as exc:
        raise LabError("bad_archive_dir", f"The archive folder could not be set. {exc}",
                       "Choose an existing, writable folder separate from the lab's data folder.") from exc


def _check_run(run: Path) -> None:
    if not _RUN.fullmatch(run.name):
        raise LabError("run_not_found", "There is no run with this id.", "Choose a run from the list.", 404)
    _directory(run.parent)
    _directory(run)


def _state(run: Path) -> dict | None:
    # Most runs have no record, including all runs made before archiving existed.
    if run.parent.is_symlink() or run.is_symlink() or _mode(run / _STATE) is None:
        return None
    try:
        record = _read_object(run / _STATE)
        if (not isinstance(record, dict) or not _TOKEN.fullmatch(record["archive_id"])
                or not _TOKEN.fullmatch(record["owner"]) or not _TOKEN.fullmatch(record["token"])
                or type(record["archived"]) is not bool
                or record["action"] not in (None, "archive", "restore", "delete")
                or not isinstance(record["files"], dict)):
            raise ValueError
        for name, size in record["files"].items():
            parts = name.split("/")
            if (parts[0] not in _PAYLOAD or any(p in ("", ".", "..") or "\\" in p or "\0" in p for p in parts)
                    or type(size) is not int or size < -1):
                raise ValueError
        return record
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise _problem(f"The archive record in {run} cannot be read.") from exc


def _write_state(run: Path, state: dict | None) -> None:
    with Folder.at(run) as folder:
        if state is None:
            folder.unlink(_STATE)
            folder.fsync(strict=True)
        else:
            folder.write(_STATE, json.dumps(state).encode(), durable=True, strict=True)


@dataclass
class ArchiveRecord:
    """Locally retained information for displaying an archived run even when offline."""

    archive_id: str
    checkpoints: list[int]
    snapshots: list[int]
    bytes: int


def archive_record(local_run: Path) -> ArchiveRecord | None:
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


def require_idle(local_run: Path) -> None:
    """Refuse a mutation during a transfer, including an interrupted transfer awaiting recovery."""
    state = _state(local_run)
    if local_run in _live or state and state["action"]:
        raise _busy()


def require_local(local_run: Path) -> None:
    """Refuse training and local weight changes until the run is fully restored."""
    require_idle(local_run)
    if archive_record(local_run):
        raise LabError("restore_required", "This run's saved steps are in the archive.",
                       "Restore the run on the Storage page first.", 409)


def _remote(run: Path, state: dict, create_parent: bool = False) -> Path:
    base = _archive_root(run.parent.parent, state["archive_id"])
    parent = base / "runs"
    if create_parent:
        parent.mkdir(exist_ok=True)
        _sync_dir(base)
    _directory(parent)
    return parent / run.name


def _owned(path: Path, owner: str) -> None:
    _directory(path)
    if _marker(path, _OWNER) != owner:
        raise _problem(f"The archive transfer does not own the folder {path}.")


def step_path(local_run: Path, folder: str, step: int) -> Path:
    """Resolve a saved step, checking its archive, ownership and leaf before any cached read."""
    if folder not in _PAYLOAD:
        raise ValueError("Unknown saved-step folder.")
    name = f"step_{int(step)}.pt"
    state = _state(local_run)
    if not state or not state["archived"]:
        return local_run / folder / name
    _check_run(local_run)
    remote = _remote(local_run, state)
    _owned(remote, state["owner"])
    _directory(remote / folder)
    try:
        with Folder.at(remote / folder) as directory:
            size = directory.size(name)
    except OSError as exc:
        raise _problem(f"The archived step {step} is not a plain file.") from exc
    if size is None or size != state["files"].get(f"{folder}/{name}"):
        raise LabError("checkpoint_not_found", f"The archived file for step {step} is missing or has changed size.",
                       "Check the run's files on the archive disk.", 404)
    return remote / folder / name


def _inventory(root: Path) -> dict[str, int]:
    """Relative names and sizes; -1 records a directory, including an empty one."""
    _directory(root)
    files = {}
    pending = [root / name for name in _PAYLOAD if _mode(root / name) is not None]
    while pending:
        path = pending.pop()
        info = path.lstat()
        name = path.relative_to(root).as_posix()
        if stat.S_ISDIR(info.st_mode):
            files[name] = -1
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path.parent != root:
            files[name] = info.st_size
        else:
            raise _problem(f"The saved-step entry {path} is a link or not a plain file or folder.")
    return files


def _verify(root: Path, files: dict) -> None:
    if _inventory(root) != files:
        raise _problem(f"The files in {root} differ from the recorded names or sizes.")


def _copy(source: Path, stage: Path, files: dict, progress) -> None:
    copied, total = 0, sum(size for size in files.values() if size >= 0)
    children = {}
    for name in files:
        parent, _, leaf = name.rpartition("/")
        children.setdefault(parent, []).append(leaf)

    def copy_children(source_dir: Folder, target_dir: Folder, parent: str) -> None:
        nonlocal copied
        for leaf in children.get(parent, []):
            name = f"{parent}/{leaf}" if parent else leaf
            if target_dir.lstat(leaf) is not None:
                raise _problem(f"The transfer destination already contains {name}.")
            if files[name] == -1:
                with source_dir.folder(leaf) as src, target_dir.folder(leaf, create=True) as dst:
                    copy_children(src, dst, name)
                continue
            with source_dir.open(leaf, "rb") as reader, target_dir.open(leaf, "wb") as writer:
                while block := reader.read(1024 * 1024):
                    writer.write(block)
                    copied += len(block)
                    progress(copied, total)
                writer.flush()
                os.fsync(writer.fileno())
        target_dir.fsync(strict=True)

    # Hold directory descriptors throughout the copy: unplugging a share, or
    # mounting another disk at its path, cannot redirect a subsequent child open.
    # Recheck the marker after opening both descriptors and before the first byte.
    with Folder.at(source) as source_dir, Folder.at(stage) as target_dir:
        progress(copied, total)
        copy_children(source_dir, target_dir, "")


def _stage(run: Path, remote: Path, state: dict) -> Path:
    parent = remote.parent if state["action"] == "archive" else run
    return parent / f".transfer-{run.name}-{state['token']}"


def _remove_owned(path: Path, owner: str, *, staging: bool = False) -> None:
    """Only remove our marked temporary/run folder, leaving neighbouring files alone."""
    found = _mode(path)
    if found is None:
        return
    _directory(path)
    entries = {child.name for child in path.iterdir()}
    if staging and entries == {_OWNER}:
        # Creating the private staging folder and writing its marker are two
        # operations. A kill can leave just the first bytes of its own marker.
        expected = json.dumps({"id": owner}).encode()
        with Folder.at(path) as folder, folder.open(_OWNER, "rb") as marker:
            partial = marker.read(len(expected) + 1)
        if partial != expected and expected.startswith(partial):
            (path / _OWNER).unlink()
            entries.clear()
    if not entries:
        path.rmdir()  # cut off between mkdir and marker, or between marker removal and rmdir
        _sync_dir(path.parent)
        return
    _owned(path, owner)
    if entries - {*_PAYLOAD, _OWNER}:
        raise _problem(f"There are other files in {path}; its contents have been left in place.")
    for name in _PAYLOAD:
        child = path / name
        if _mode(child) is not None:
            _directory(child)
            shutil.rmtree(child)
    (path / _OWNER).unlink()
    path.rmdir()
    _sync_dir(path.parent)


def _remove_old_payload(run: Path, files: dict) -> None:
    # Some old files may already have been removed by an interrupted cleanup.
    if any(files.get(name) != size for name, size in _inventory(run).items()):
        raise _problem(f"Some files in {run} differ from the verified copy; they have been kept.")
    for name in _PAYLOAD:
        if name in files and _mode(run / name) is not None:
            shutil.rmtree(run / name)
    _sync_dir(run)


def _install_local(run: Path, stage: Path, files: dict) -> None:
    # A restore publishes two directories. If interrupted between renames, finish
    # from whichever of the two names still exists, then verify the complete pair.
    for name in _PAYLOAD:
        if name not in files or _mode(stage / name) is None:
            continue
        if _mode(run / name) is not None:
            raise _problem(f"The destination {run / name} already exists.")
        (stage / name).rename(run / name)
        _sync_dir(run)
    _verify(run, files)


def _delete_both(run: Path, remote: Path, state: dict) -> None:
    # Keep the local journal until remote deletion has finished. Delete uses a
    # hidden name on each disk so a restart can finish either removal.
    staged = remote.with_name(f".deleting-{run.name}-{state['token']}")
    if _mode(remote) is not None:
        _owned(remote, state["owner"])
        if _mode(staged) is not None:
            raise _problem(f"The temporary deletion folder {staged} is already present.")
        remote.rename(staged)
        _sync_dir(staged.parent)
    _remove_owned(staged, state["owner"])
    hidden = run.with_name(f".deleting-{run.name}-{state['token']}")
    if _mode(hidden) is not None:
        raise _problem(f"The temporary deletion folder {hidden} is already present.")
    run.rename(hidden)
    _sync_dir(run.parent)
    shutil.rmtree(hidden)


def _finish(run: Path, state: dict) -> None:
    """Recover or finish a transaction using the durable location, not the last event."""
    # A previous fsync may itself have raised after the journal rename. Establish
    # that the visible location is durable before acting on its cleanup decision.
    _sync_dir(run)
    remote = _remote(run, state, create_parent=state["action"] == "archive")
    stage = _stage(run, remote, state)
    action, files = state["action"], state["files"]
    if action == "delete":
        _delete_both(run, remote, state)
        return
    if action == "archive":
        if state["archived"]:
            _owned(remote, state["owner"])
            _verify(remote, files)
            _remove_old_payload(run, files)
        else:
            # The rename might have reached disk just before the location switch.
            # Never adopt or remove somebody else's directory at the same run id.
            if (_mode(remote) is not None and not remote.is_symlink() and remote.is_dir()
                    and _marker(remote, _OWNER) == state["owner"]):
                _remove_owned(remote, state["owner"])
            _remove_owned(stage, state["owner"], staging=True)
    else:
        if state.get("installing") and state["archived"]:
            _owned(stage, state["token"])
            _install_local(run, stage, files)
            state = {**state, "archived": False}
            _write_state(run, state)
        if not state["archived"]:
            _verify(run, files)
            # The external source is still intact, or a previous cleanup removed
            # some of it. Keep unexpected new source entries for the person.
            if _mode(remote) is not None:
                _directory(remote)
                if any(files.get(name) != size for name, size in _inventory(remote).items()):
                    raise _problem(f"The files in {remote} have changed; they have been kept.")
            _remove_owned(remote, state["owner"])
        _remove_owned(stage, state["token"], staging=True)
    _write_state(run, {**state, "action": None, "installing": False} if state["archived"] else None)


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
            remote = _remote(local_run, state)
            _owned(remote, state["owner"])
            if (set(p.name for p in remote.iterdir()) - {*_PAYLOAD, _OWNER}
                    or _inventory(remote).keys() - state["files"].keys()):
                raise _problem(f"There are other files in {remote}; they have been left in place.")
            state = {**state, "action": "delete", "token": uuid.uuid4().hex}
            _write_state(local_run, state)
            _finish(local_run, state)
        except OSError as exc:
            raise _problem(f"Could not finish deleting the archived run. {exc}") from exc
        return True


class StorageService:
    """Background archive transfers for one running lab; the disk journal survives it."""

    def __init__(self, data_dir: Path, bus: EventBus):
        self.data_dir = Path(data_dir).resolve()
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
        run = self.data_dir / "runs" / run_id
        if operation not in ("archive", "restore") or not _RUN.fullmatch(run_id):
            raise _problem("The storage operation or run id is invalid.")
        _check_run(run)
        with transfer_lock:
            if self._closing.is_set() or run in _live:
                raise _busy()
            state = _state(run)
            if state and state["action"]:
                if state["action"] == "delete":
                    raise _busy()
                _finish(run, state)
                state = _state(run)
            if bool(state and state["archived"]) == (operation == "archive"):
                raise _problem("This run is already in the requested location.")
            archive_id = state["archive_id"] if state else _settings(self.data_dir).get("archive_id")
            _archive_root(self.data_dir, archive_id)
            token = uuid.uuid4().hex
            state = {**(state or {"archive_id": archive_id, "archived": False, "owner": token, "files": {}}),
                     "token": token, "action": operation, "installing": False}
            try:
                _write_state(run, state)
                _live.add(run)
                initial = self._event(run, operation, "running")
                thread = threading.Thread(target=self._worker, args=(run, state),
                                          name=f"storage-{run.name}", daemon=True)
                self._threads.add(thread)
                thread.start()
            except (OSError, RuntimeError) as exc:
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
                _archive_root(self.data_dir, state["archive_id"])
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
                except (OSError, LabError):
                    pass
        finally:
            with transfer_lock:
                _live.discard(run)
                self._event(run, action, "failed" if error else "done", done, total, error)
                self._threads.discard(threading.current_thread())

    def _transfer(self, run: Path, state: dict, progress) -> None:
        archive = state["action"] == "archive"
        remote = _remote(run, state, create_parent=archive)
        stage = _stage(run, remote, state)
        if archive:
            if _mode(remote) is not None:
                raise _problem(f"The archive already contains {remote}.")
            source, files = run, _inventory(run)
        else:
            _owned(remote, state["owner"])
            if any(_mode(run / name) is not None for name in _PAYLOAD):
                raise _problem(f"The run already has a local saved-step folder in {run}.")
            source, files = remote, state["files"]
            _verify(source, files)
        stage.mkdir()
        _sync_dir(stage.parent)
        _create_marker(stage, _OWNER, state["owner"] if archive else state["token"])

        # [excerpt: archive_run]
        # Write into a temporary folder on the destination disk. The old location
        # remains readable until every copied name and size has been checked.
        _copy(source, stage, files, progress)
        with transfer_lock:
            _archive_root(self.data_dir, state["archive_id"])
            _verify(stage, files)
            _verify(source, files)
            if archive:
                if _mode(remote) is not None:
                    raise _problem(f"The archive already contains {remote}.")
                stage.rename(remote)
                _sync_dir(remote.parent)
            else:
                state = {**state, "installing": True}
                _write_state(run, state)
                _install_local(run, stage, files)
            # This durable update switches readers to the complete copy. Only now
            # may cleanup remove the old files, here or when the lab starts again.
            state = {**state, "archived": archive, "files": files}
            _write_state(run, state)
            _finish(run, state)
        # [/excerpt]

    def shutdown(self) -> None:
        """Stop at a copy boundary and join every transfer before the event bus closes."""
        with transfer_lock:
            self._closing.set()
            threads = list(self._threads)
        for thread in threads:
            thread.join()
