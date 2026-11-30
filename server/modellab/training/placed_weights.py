"""Descriptor-backed checkpoints on a named location, with a local inventory for offline use."""
import json
import os
import re
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from contextlib import contextmanager

from modellab import locations, storage
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

_INDEX = "placed-weights.json"
_OWNER = ".modellab-weights.json"
_KINDS = ("checkpoints", "snapshots")
_writing = set()  # live temporary files; a concurrent inventory must leave them alone


def _problem():
    return LabError("placed_weights_changed", "The folder for these saved weights is missing or has changed.",
                    "Reconnect the original location and check its saved files.", 409)


def _write(run, record):
    with Folder.anchored(run.parent.parent.resolve() / "runs" / run.name) as local:
        local.write(_INDEX, json.dumps(record).encode(), durable=True, strict=True)


_Token = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
_Kind = Literal["checkpoints", "snapshots"]
_Step = Annotated[str, Field(pattern=r"^step_(0|[1-9][0-9]{0,17})\.pt$")]
_Temp = Annotated[str, Field(pattern=r"^\.save-[a-f0-9]{32}\.tmp$")]
_Number = Annotated[int, Field(ge=0)]
_Version = Annotated[list[_Number], Field(min_length=5, max_length=5)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Staging(_Record):
    temporary: _Temp
    kind: _Kind
    identity: Annotated[list[_Number], Field(min_length=2, max_length=2)]


class _Delete(_Record):
    op: Literal["delete"]
    kind: _Kind
    name: _Step
    version: _Version


class _Publish(_Record):
    op: Literal["publish"]
    kind: _Kind
    name: _Step
    temporary: _Temp
    version: _Version


class _Inventory(_Record):
    id: Annotated[str, Field(pattern="^[a-f0-9]{12}$")]
    owner: _Token
    location_id: _Token
    files: dict[_Kind, dict[_Step, _Version]]
    pending: _Delete | _Publish | None
    staging: _Staging | None = None


def load(run):
    """The local catalogue, including its location and ownership markers."""
    try:
        with Folder.anchored(run.parent.parent.resolve() / "runs" / run.name) as local:
            raw = local.read(_INDEX)
        if raw is None:
            return None
        record = json.loads(raw)
        parsed = _Inventory.model_validate(record)
        if parsed.id != run.name or set(parsed.files) != set(_KINDS) or (parsed.staging and parsed.pending):
            raise _problem()
        action = parsed.pending
        if action:
            existing = parsed.files[action.kind].get(action.name)
            if (action.op == "delete" and action.version != existing) or (action.op == "publish" and existing is not None):
                raise _problem()
    except (ValidationError, ValueError, TypeError, OSError) as exc:
        raise _problem() from exc
    return record


def initialise(run, location_id):
    """Create an exclusively owned folder on the chosen location at run creation."""
    data = run.parent.parent
    owner = uuid.uuid4().hex
    with storage.transfer_lock, locations.owned_folder(data, location_id, "runs", create=True) as runs:
        runs.mkdir(run.name)
        with runs.folder(run.name) as placed:
            storage._create_marker(placed, _OWNER, owner)
            for kind in _KINDS:
                placed.mkdir(kind)
            placed.fsync(strict=True)
        runs.fsync(strict=True)
        _write(run, {"id": run.name, "location_id": location_id, "owner": owner,
                     "files": {kind: {} for kind in _KINDS}, "pending": None})


@contextmanager
def root(run, record):
    """Pin both the location's identity and this run's own marker for each operation."""
    try:
        with locations.owned_folder(run.parent.parent, record["location_id"], "runs", run.name) as folder:
            if storage._marker(folder, _OWNER) != record["owner"]:
                raise _problem()
            yield folder
    except (OSError, ValueError) as exc:
        raise _problem() from exc


def _version(node):
    return [node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns] if node else None


def _finish(run, record, folder):
    """Finish one interrupted publication or deletion. A different file is never replaced."""
    staged = record.get("staging")
    if staged and run not in _writing:
        kind, temporary = staged["kind"], staged["temporary"]
        if kind not in _KINDS or not re.fullmatch(r"\.save-[0-9a-f]{32}\.tmp", temporary):
            raise _problem()
        with folder.folder(kind) as directory:
            found = directory.lstat(temporary)
            if found is not None:
                if [found.st_dev, found.st_ino] != staged["identity"]:
                    raise _problem()
                directory.unlink(temporary)
                directory.fsync(strict=True)
        record.pop("staging")
        _write(run, record)
    action = record.get("pending")
    if not action:
        return
    kind, name, version = action["kind"], action["name"], action["version"]
    if kind not in _KINDS or not re.fullmatch(r"step_[0-9]+\.pt", name):
        raise _problem()
    with folder.folder(kind) as directory:
        found = _version(directory.lstat(name))
        if action["op"] == "publish":
            temporary = action["temporary"]
            if not re.fullmatch(r"\.save-[0-9a-f]{32}\.tmp", temporary):
                raise _problem()
            if found is None and _version(directory.lstat(temporary)) == version:
                directory.rename_exclusive(temporary, directory, name)
            # POSIX rename can change ctime. Check the stable identity, size and
            # mtime across that single transition, then retain the published
            # file's precise ctime for every subsequent read or deletion.
            elif found is None or found[:4] != version[:4] or directory.lstat(temporary) is not None:
                raise _problem()
            published = _version(directory.lstat(name))
            if published is None or published[:4] != version[:4]:
                raise _problem()
            record["files"][kind][name] = published
        elif action["op"] == "delete":
            if found == version:
                directory.unlink(name)
            elif found is not None:
                raise _problem()
            record["files"][kind].pop(name, None)
        else:
            raise _problem()
        directory.fsync(strict=True)
    record["pending"] = None
    _write(run, record)


def require_settled(record):
    """A read-only comparison cannot settle a pending weight operation."""
    if record.get("pending") or record.get("staging"):
        raise LabError("placed_weights_pending", "A saved-weight operation is still pending for this run.",
                       "Wait for any active save to finish, then open Runs with the original location connected "
                       "to recover an interrupted operation before comparing.", 409)


def available(run, record, *, recover=True):
    """Check the saved folder. Ordinary run browsing can finish interrupted work."""
    if not recover:
        require_settled(record)
    try:
        with root(run, record) as folder:
            if recover:
                _finish(run, record, folder)
        return True
    except LabError:
        return False


def _step_name(step):
    if not isinstance(step, int) or step < 0:
        raise ValueError("A saved step must be a non-negative integer.")
    return f"step_{step}.pt"


def steps(record, kind):
    """The steps recorded locally, also readable when the weights are offline."""
    return sorted(int(name[5:-3]) for name in record["files"][kind])


@contextmanager
def open_step(run, record, kind, step):
    """Hold the exact recorded file open for the duration of the model load."""
    name = _step_name(step)
    with root(run, record) as folder, folder.folder(kind) as directory:
        with directory.open(name, "rb") as handle:
            if _version(os.fstat(handle.fileno())) != record["files"][kind].get(name):
                raise _problem()
            yield storage.SavedStep(directory.path / name, handle)


def save(run, record, kind, step, writer):
    """Write directly to the destination then publish a complete file and its local inventory."""
    name = _step_name(step)
    with root(run, record) as folder, folder.folder(kind) as directory:
        temporary = ".save-" + uuid.uuid4().hex + ".tmp"
        with directory.open(temporary, "xb") as handle:
            identity = os.fstat(handle.fileno())
            journalled = False
            with storage.transfer_lock:
                if run in _writing:
                    raise _problem()
                _finish(run, record, folder)
                record["staging"] = {"kind": kind, "temporary": temporary,
                                     "identity": [identity.st_dev, identity.st_ino]}
                _write(run, record)
                _writing.add(run)
            try:
                writer(handle)
                handle.flush()
                os.fsync(handle.fileno())
                with storage.transfer_lock, root(run, record):
                    record = load(run)
                    _finish(run, record, folder)
                    version = _version(os.fstat(handle.fileno()))
                    if directory.lstat(name) is not None or _version(directory.lstat(temporary)) != version:
                        raise _problem()
                    directory.fsync(strict=True)
                    record.pop("staging", None)
                    record["pending"] = {"kind": kind, "name": name, "op": "publish", "version": version,
                                         "temporary": temporary}
                    _write(run, record)
                    journalled = True
                    _finish(run, record, folder)
            finally:
                with storage.transfer_lock:
                    _writing.discard(run)
                    if not journalled:
                        # Recheck the journal and inode even when the write failed midway.
                        _finish(run, load(run), folder)


def discard(run, record, kind, step):
    """Remove precisely one recorded file, retaining a retryable intention across disk failure."""
    with storage.transfer_lock, root(run, record) as folder:
        _finish(run, record, folder)
        name = _step_name(step)
        version = record["files"][kind].get(name)
        if version is not None:
            record["pending"] = {"op": "delete", "kind": kind, "name": name, "version": version}
            _write(run, record)
            _finish(run, record, folder)


def delete_files(run, record, kinds):
    """Remove saved weights only. Extra files owned by the person stay on the location."""
    with root(run, record) as folder:
        _finish(run, record, folder)
        for kind in kinds:
            for step in steps(record, kind):
                discard(run, record, kind, step)
