"""Descriptor-backed checkpoints on a named location, with a local inventory for offline use."""
import json
import os
import re
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from contextlib import ExitStack, contextmanager, suppress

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


def _write(run, record, *, expected_local=None):
    with Folder.anchored(_local_path(run)) as local:
        if expected_local is not None and not os.path.samestat(local.stat(), expected_local.stat()):
            raise _problem()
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


def _local_path(run):
    return run.parent.parent.resolve() / "runs" / run.name


def _load_here(local, run_id, limit=None):
    if limit is None:
        raw = local.read(_INDEX)
    else:
        from modellab.retention_runtime import read_bytes

        try:
            raw = read_bytes(local, _INDEX, limit)
        except FileNotFoundError:
            raw = None
    if raw is None:
        return None
    record = json.loads(raw)
    parsed = _Inventory.model_validate(record)
    if parsed.id != run_id or set(parsed.files) != set(_KINDS) or (parsed.staging and parsed.pending):
        raise _problem()
    action = parsed.pending
    if action:
        existing = parsed.files[action.kind].get(action.name)
        if (action.op == "delete" and action.version != existing) or (action.op == "publish" and existing is not None):
            raise _problem()
    return record


def load(run, *, opened=None, limit=None):
    """The local catalogue, including its location and ownership markers."""
    try:
        if opened is not None:
            return _load_here(opened, run.name, limit)
        with Folder.anchored(_local_path(run)) as local:
            return _load_here(local, run.name, limit)
    except (ValidationError, ValueError, TypeError, OSError, RecursionError) as exc:
        raise _problem() from exc


def initialise(run, location_id):
    """Create an exclusively owned folder on the chosen location at run creation."""
    data = run.parent.parent
    owner = uuid.uuid4().hex
    with storage.transfer_lock, locations.owned_folder(data, location_id, "runs", create=True) as runs:
        runs.mkdir(run.name)
        with runs.folder(run.name) as placed:
            storage.create_marker(placed, _OWNER, owner)
            for kind in _KINDS:
                placed.mkdir(kind)
            placed.fsync(strict=True)
        runs.fsync(strict=True)
        _write(run, {"id": run.name, "location_id": location_id, "owner": owner,
                     "files": {kind: {} for kind in _KINDS}, "pending": None})


@contextmanager
def root(run, record, *, registry=None):
    """Pin both the location's identity and this run's own marker for each operation."""
    try:
        with locations.owned_folder(run.parent.parent, record["location_id"], "runs", run.name, registry=registry) as folder:
            if storage.read_marker(folder, _OWNER) != record["owner"]:
                raise _problem()
            yield folder
    except (OSError, ValueError) as exc:
        raise _problem() from exc


def _version(node):
    return [node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns] if node else None


def _finish(run, record, folder, *, expected_local=None):
    """Finish one interrupted publication or deletion. A different file is never replaced."""
    staged = record.get("staging")
    if staged and _local_path(run) not in _writing:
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
        _write(run, record, expected_local=expected_local)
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
    _write(run, record, expected_local=expected_local)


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


def _current_record(run, expected, origin=None):
    """Match the canonical record and its configured storage to the selected run."""
    from modellab.training.retention_publication import _read_unchanged

    try:
        with Folder.anchored(_local_path(run)) as local:
            if origin is not None and not os.path.samestat(local.stat(), origin.stat()):
                raise _problem()
            current = _load_here(local, run.name)
            if current is None or any(current[key] != expected[key] for key in ("id", "owner", "location_id")):
                raise _problem()
            config, _ = _read_unchanged(local, "config.json", 4 * 1024**2)
            if config.get("id") != run.name or config.get("config", {}).get("checkpoint_location_id") != current["location_id"]:
                raise _problem()
            return current
    except (OSError, ValueError, TypeError, AttributeError, RecursionError) as error:
        raise _problem() from error


def _staged_here(run, original, local, folder, directory, stage):
    current = _current_record(run, original, local)
    if current.get("staging") != stage or current.get("pending") is not None:
        raise _problem()
    with root(run, current) as live, live.folder(stage["kind"]) as payload:
        if not os.path.samestat(live.stat(), folder.stat()) or not os.path.samestat(payload.stat(), directory.stat()):
            raise _problem()
    return current


def save(run, record, kind, step, writer):
    """Reopen the chosen placement and match our own intent before settling a publication."""
    name = _step_name(step)
    with ExitStack() as stack:
        with storage.transfer_lock:
            key = _local_path(run)
            if key in _writing:
                raise _problem()
            local = stack.enter_context(Folder.anchored(key))
            record = _current_record(run, record, local)
            folder = stack.enter_context(root(run, record))
            directory = stack.enter_context(folder.folder(kind))
            _finish(run, record, folder, expected_local=local)
            if directory.lstat(name) is not None:
                raise _problem()
            temporary = ".save-" + uuid.uuid4().hex + ".tmp"
            handle = stack.enter_context(directory.open(temporary, "xb"))
            node = os.fstat(handle.fileno())
            stage = {"kind": kind, "temporary": temporary, "identity": [node.st_dev, node.st_ino]}
            record["staging"] = stage
            try:
                _write(run, record, expected_local=local)
            except BaseException:
                # A failed sync can leave the actual journal present. Only
                # reclaim a pre-journal file when the unchanged placement proves
                # it has no live operation. Otherwise keep the evidence.
                with suppress(LabError, OSError):
                    current = _current_record(run, record, local)
                    if not current.get("staging") and not current.get("pending"):
                        with root(run, current) as live, live.folder(kind) as payload:
                            if (os.path.samestat(live.stat(), folder.stat())
                                    and os.path.samestat(payload.stat(), directory.stat())):
                                found = directory.lstat(temporary)
                                if found is not None and os.path.samestat(found, node) and found.st_nlink == 1:
                                    directory.unlink(temporary)
                with suppress(LabError, OSError):
                    stack.close()
                raise
            _writing.add(key)
        published_intent = False
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
            with storage.transfer_lock:
                current = _staged_here(run, record, local, folder, directory, stage)
                version = _version(os.fstat(handle.fileno()))
                if directory.lstat(name) is not None or _version(directory.lstat(temporary)) != version:
                    raise _problem()
                directory.fsync(strict=True)
                current.pop("staging")
                current["pending"] = {"kind": kind, "name": name, "op": "publish", "version": version,
                                      "temporary": temporary}
                # From this transition, failure can leave either version of
                # the journal. Let ordinary anchored recovery decide which.
                published_intent = True
                _write(run, current, expected_local=local)
                _finish(run, current, folder, expected_local=local)
        except BaseException:
            with storage.transfer_lock:
                _writing.discard(key)
                if not published_intent:
                    with suppress(LabError, OSError):
                        current = _staged_here(run, record, local, folder, directory, stage)
                        _finish(run, current, folder, expected_local=local)
            # The named reader context translates I/O errors after its yield.
            # Close it before propagating the original save error.
            with suppress(LabError, OSError):
                stack.close()
            raise
        else:
            with storage.transfer_lock:
                _writing.discard(key)


def discard(run, record, kind, step):
    """Remove precisely one recorded file, retaining a retryable intention across disk failure."""
    name = _step_name(step)
    expected = record["files"][kind].get(name)
    with storage.transfer_lock, root(run, record) as folder:
        record = _current_record(run, record)
        if record["files"][kind].get(name) != expected or _local_path(run) in _writing:
            raise _problem()
        _finish(run, record, folder)
        if record["files"][kind].get(name) != expected:
            raise _problem()
        if expected is not None:
            record["pending"] = {"op": "delete", "kind": kind, "name": name, "version": expected}
            _write(run, record)
            _finish(run, record, folder)


def delete_files(run, record, kinds):
    """Remove saved weights only. Extra files owned by the person stay on the location."""
    with root(run, record) as folder:
        _finish(run, record, folder)
        for kind in kinds:
            for step in steps(record, kind):
                discard(run, record, kind, step)
