"""Named server-side folders, privately owned placement folders and opt-in measurements."""
import json
import os
import random
import re
import threading
import time
import uuid
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.catalogue import owner as catalogue_owner
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.path_policy import check_allowed, configure_policy, confined_path
from modellab.settings import read_settings, sync_registry_directory, update_settings
from modellab.storage import create_marker, read_marker, transfer_lock

router = APIRouter()
BENCHMARK_BYTES = 256_000_000
_CHUNK = 1024 * 1024
_MARKER = ".modellab-location.json"
_ID = re.compile(r"[a-f0-9]{32}")
_active = {}
_reservations = Counter()
_failures = {}


def _records(data_dir):
    return read_settings(data_dir).get("storage_locations", {})


def _valid_entry(key, entry):
    if not isinstance(key, str) or not _ID.fullmatch(key) or not isinstance(entry, dict):
        return False
    identity = entry.get("identity")
    path, name = entry.get("path"), entry.get("name")
    if (entry.get("id") != key or not isinstance(name, str) or not name.strip()
            or not isinstance(path, str) or not Path(path).is_absolute() or ".." in Path(path).parts
            or not isinstance(identity, list) or len(identity) != 2
            or any(type(value) is not int or value < 0 for value in identity)
            or type(entry.get("provisioned", False)) is not bool):
        return False
    if ("owner" in entry) != ("stage" in entry):
        return False
    return all(isinstance(entry.get(field, key), str) and _ID.fullmatch(entry.get(field, key))
               for field in ("owner", "stage"))


@contextmanager
def reserve_locations(data_dir, *location_ids):
    """Hold named destinations through the gap before a durable catalogue reference exists."""
    keys = {(Path(data_dir).resolve(), lid) for lid in location_ids if lid and lid != "local"}
    with transfer_lock:
        for _, lid in keys:
            _record(data_dir, lid)
        _reservations.update(keys)
    try:
        yield
    finally:
        with transfer_lock:
            for key in keys:
                _reservations[key] -= 1
                if not _reservations[key]:
                    del _reservations[key]


def _record(data_dir, location_id, *, registry=None):
    if location_id == "local":
        return {"id": "local", "path": str(Path(data_dir).resolve()), "name": "Lab data folder"}
    if not isinstance(location_id, str) or not _ID.fullmatch(location_id):
        raise _unknown()
    records = _records(data_dir) if registry is None else registry.get("storage_locations", {})
    entry = records.get(location_id)
    if entry is None:
        raise _unknown()
    if not _valid_entry(location_id, entry):
        raise LabError("location_record_damaged", "The stored location details are damaged.",
                       "Check the local settings file before using this location.", 409)
    return entry


def _unknown():
    return LabError("location_not_found", "This storage location is no longer listed.",
                    "Choose an available location on Storage.", 404)


def _offline(entry):
    return LabError("location_offline", f"The storage location {entry['name']!r} is disconnected or has changed.",
                    "Reconnect the original folder at its registered path and try again.", 409)


def location_name(data_dir, location_id):
    """The recorded label, available even while the drive is disconnected."""
    return _record(data_dir, location_id)["name"]


def location_root(data_dir, location_id, *, registry=None):
    """Open the original registered directory, component by component, with its identity checked."""
    entry = _record(data_dir, location_id, registry=registry)
    try:
        canonical = Path(entry["path"])
        if location_id != "local":
            local = Path(data_dir).resolve()
            if canonical.is_relative_to(local) or local.is_relative_to(canonical):
                raise _offline(entry)
            check_allowed(data_dir, canonical)
        root = Folder.anchored(canonical)
        node = root.stat()
        if location_id != "local" and [node.st_dev, node.st_ino] != entry.get("identity"):
            root.close()
            raise _offline(entry)
        return root
    except (OSError, ValueError) as exc:
        raise _offline(entry) from exc


def _provision(data_dir, parent, entry):
    """Durably record ownership before publishing the private directory on the chosen drive."""
    lid = entry["id"]
    final = ".modellab-" + lid

    def remember(**fields):
        entry.update(fields)
        records = _records(data_dir)
        records[lid] = entry
        update_settings(data_dir, {"storage_locations": records})

    if "owner" not in entry:
        remember(owner=uuid.uuid4().hex, stage=uuid.uuid4().hex)
    else:
        # A failed parent-directory sync can leave the renamed settings visible.
        # Reconfirm that intent before recovery touches the external drive.
        sync_registry_directory(data_dir)
    owner = entry["owner"]
    if parent.lstat(final) is None:
        stage = ".modellab-setup-" + entry["stage"]
        if parent.lstat(stage) is not None:
            with parent.folder(stage) as existing:
                marked = read_marker(existing, _MARKER) == owner
            if not marked:
                # A crash before the marker leaves no proof the directory is ours.
                # Leave its contents alone and record a fresh stage.
                remember(stage=uuid.uuid4().hex)
                stage = ".modellab-setup-" + entry["stage"]
        if parent.lstat(stage) is None:
            parent.mkdir(stage)
            with parent.folder(stage) as fresh:
                create_marker(fresh, _MARKER, owner)
        with parent.folder(stage) as ready:
            if read_marker(ready, _MARKER) != owner:
                raise _offline(entry)
            parent.rename_exclusive(stage, parent, final)
    with parent.folder(final) as published:
        if read_marker(published, _MARKER) != owner:
            raise _offline(entry)
    parent.fsync(strict=True)
    remember(provisioned=True)


@contextmanager
def owned_folder(data_dir, location_id, collection, *parts, create=False, registry=None):
    """Open only Model lab's own namespace and its named descendants, refusing prepared links."""
    if ((create and registry is not None) or location_id == "local"
            or collection not in {"tokens", "runs", "downloads"}):
        raise ValueError("Use an external location and a known collection.")
    with ExitStack() as stack:
        parent = stack.enter_context(location_root(data_dir, location_id, registry=registry))
        with transfer_lock:
            entry = _record(data_dir, location_id, registry=registry)
            name = ".modellab-" + location_id
            if not entry.get("provisioned"):
                if not create:
                    raise FileNotFoundError(name)
                try:
                    _provision(data_dir, parent, entry)
                except OSError as exc:
                    raise LabError("location_write_failed", f"Could not create output on {entry['name']!r}.",
                                   "Choose a writable folder with free space and exclusive rename support.", 409) from exc
            elif create:
                # A retry may see the final provisioned bit after its directory sync
                # failed. Confirm it before creating the first payload directory.
                try:
                    sync_registry_directory(data_dir)
                except OSError as exc:
                    raise LabError("location_write_failed", "The lab could not confirm its local ownership record.",
                                   "Check the lab data disk and try writing to the location again.", 409) from exc
            try:
                directory = stack.enter_context(parent.folder(name))
            except OSError as exc:
                raise _offline(entry) from exc
            if read_marker(directory, _MARKER) != entry.get("owner", location_id):
                raise _offline(entry)
            try:
                for part in (collection, *parts):
                    directory = stack.enter_context(directory.folder(part, create=create))
            except OSError as exc:
                if create:
                    raise LabError("location_write_failed", f"Could not open the output folder on {entry['name']!r}.",
                                   "Check that the drive is connected and allows writing.", 409) from exc
                raise
        yield directory


def location_status(data_dir, location_id):
    """Record plus current reachability and filesystem capacity, without creating any files."""
    entry = _record(data_dir, location_id)
    key = (Path(data_dir), location_id)
    with transfer_lock:
        result = {k: entry[k] for k in ("id", "name", "path")}
        result.update(benchmark=read_settings(data_dir).get("location_benchmarks", {}).get(location_id),
                      measuring=key in _active, error=_failures.get(key))
    try:
        with location_root(data_dir, location_id) as root:
            available, total = root.capacity()
        return {**result, "connected": True, "free_bytes": available, "total_bytes": total}
    except (LabError, OSError):
        return {**result, "connected": False, "free_bytes": None, "total_bytes": None}


def list_locations(data_dir):
    """The local data folder and every registered location, including disconnected ones."""
    rows = [location_status(data_dir, "local")]
    for lid, entry in _records(data_dir).items():
        if _valid_entry(lid, entry):
            rows.append(location_status(data_dir, lid))
        elif _ID.fullmatch(lid):
            rows.append({"id": lid, "name": "Damaged location", "path": "Unavailable",
                         "connected": False, "free_bytes": None, "total_bytes": None, "benchmark": None,
                         "measuring": False, "error": "The saved details are damaged. Check the local settings file."})
    return rows


def measure(root, size, stop):
    """Measure whole sequential writes (including fsync), sequential reads and random 4 kB reads."""
    name = ".modellab-speed-" + uuid.uuid4().hex
    # Fresh bytes avoid benchmarking filesystem compression of repeated zeroes. Generate
    # outside timed writes and sum only the time spent writing and flushing each block.
    written = write_seconds = 0
    with root.open(name, "xb") as target:
        identity = os.fstat(target.fileno())
        try:
            while written < size:
                if stop.is_set():
                    raise InterruptedError("Speed test stopped.")
                block = os.urandom(min(_CHUNK, size - written))
                started = time.perf_counter()
                written += target.write(block)
                write_seconds += time.perf_counter() - started
            started = time.perf_counter()
            target.flush()
            os.fsync(target.fileno())
            write_seconds += time.perf_counter() - started
            # [excerpt: storage_speed]
            with root.open(name, "rb") as reader:
                if not os.path.samestat(identity, os.fstat(reader.fileno())):
                    raise OSError("The temporary file changed.")
                started = time.perf_counter()
                count = 0
                while block := reader.read(_CHUNK):
                    if stop.is_set():
                        raise InterruptedError("Speed test stopped.")
                    count += len(block)
                sequential_seconds = time.perf_counter() - started
                if count != size:
                    raise OSError("The speed test file changed size.")
                # pread bypasses Python's buffered reader. The system can still satisfy
                # these reads from its cache, especially immediately after the write.
                rng = random.Random(0)
                length = min(4096, size)
                offsets = [rng.randrange(size - length + 1) for _ in range(128)]
                started = time.perf_counter()
                for offset in offsets:
                    if len(os.pread(reader.fileno(), length, offset)) != length:
                        raise OSError("The speed test file could not be fully read.")
                random_seconds = time.perf_counter() - started
                # [/excerpt: storage_speed]
        finally:
            found = root.lstat(name)
            if found is not None and os.path.samestat(found, identity):
                root.unlink(name)
    return {"bytes": size, "write_mb_s": size / 1e6 / write_seconds, "read_mb_s": size / 1e6 / sequential_seconds,
            "random_read_ms": 1000 * random_seconds / len(offsets), "random_bytes": length, "random_reads": len(offsets),
            "measured_at": datetime.now(UTC).isoformat()}


class NewLocation(BaseModel):
    """The name and existing server-side path a person wants to register."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)
    path: str = Field(min_length=1, max_length=4096)


@router.get("/api/storage/locations")
def get_locations(request: Request):
    """List the local folder and registered locations with their last measurements."""
    return {"locations": list_locations(request.app.state.data_dir)}


@router.post("/api/storage/locations", status_code=201)
def add_location(request: Request, body: NewLocation):
    """Record a directory identity locally without writing in its source tree."""
    state = request.app.state
    data = state.data_dir
    try:
        path = Path(body.path)
        if not path.is_absolute() and not body.path.startswith("~"):
            raise ValueError("Use the folder's absolute path on the server.")
        path = confined_path(data, path)
        local = data.resolve()
        if path.is_relative_to(local) or local.is_relative_to(path):
            raise ValueError("Choose a folder separate from the lab data folder.")
        with transfer_lock, Folder.anchored(path) as root:
            node = root.stat()
            records = _records(data)
            if body.name.casefold() == "lab data folder":
                raise ValueError("The name Lab data folder belongs to the built-in location.")
            if any(x["path"] == str(path) or x["name"].casefold() == body.name.casefold()
                   for key, x in records.items() if _valid_entry(key, x)):
                raise ValueError("This path or location name is already registered.")
            lid = uuid.uuid4().hex
            records[lid] = {"id": lid, "name": body.name, "path": str(path), "identity": [node.st_dev, node.st_ino]}
            update_settings(data, {"storage_locations": records})
    except (OSError, ValueError) as exc:
        raise LabError("bad_location", f"Could not add the storage folder. {exc}", "Choose an existing server-side folder.") from exc
    return location_status(data, lid)


def _in_use(data, lid):
    """Inspect only lab-owned records, using the same no-link checks as their file payloads."""
    if _reservations.get((data.resolve(), lid)) or any(data.glob(f"datasets/*/token-locations/{lid}")):
        return True
    paths = [*data.glob("runs/*/config.json"), *data.glob("datasets/*/info.json"),
             *data.glob("datasets/*/request.json"), *data.glob("downloads/*.json")]
    for path in paths:
        try:
            with Folder.anchored(path.parent) as directory:
                raw = directory.read(path.name)
                if path.name == "request.json":
                    info = json.loads(directory.read("info.json") or b"{}")
                    if info.get("status") == "ready":
                        continue
            if raw is None:
                continue
            record = json.loads(raw)
            if not isinstance(record, dict):
                continue
            if (record.get("location_id") == lid or record.get("download_location_id") == lid
                    or any(record.get("config", {}).get(key) == lid for key in ("token_location_id", "checkpoint_location_id"))
                    or any((source.get("location_id") == lid and (source.get("storage_mode") == "in_place" or path.name == "request.json"))
                           or (path.name == "request.json" and source.get("download_location_id") == lid)
                           for source in record.get("sources", []))):
                return True
        except (OSError, TypeError, AttributeError, ValueError) as exc:
            raise LabError("location_references_unknown", "A local catalogue record could not be checked.",
                           "Check the lab's data folder before forgetting this location.", 409) from exc
    return False


@router.delete("/api/storage/locations/{location_id}")
def forget_location(request: Request, location_id: str):
    """Forget an unused location without deleting any of its contents."""
    data = request.app.state.data_dir
    with transfer_lock:
        entry = _record(data, location_id)
        if location_id == "local" or (data, location_id) in _active:
            raise LabError("location_busy", "This location is in use.", "Wait for its speed test to finish.", 409)
        records = _records(data)
        # Existing local records may still need this location, even while offline.
        if _in_use(data, location_id):
            raise LabError("location_in_use", f"{entry['name']} is used by a saved item.",
                           "Keep this location registered while the item uses it.", 409)
        records.pop(location_id)
        results = read_settings(data).get("location_benchmarks", {})
        results.pop(location_id, None)
        update_settings(data, {"storage_locations": records, "location_benchmarks": results})
        _failures.pop((data, location_id), None)
    return {"deleted": True}


@router.post("/api/storage/locations/{location_id}/benchmark", status_code=202)
def start_benchmark(request: Request, location_id: str):
    """Reserve the location for an explicit background speed test."""
    data = request.app.state.data_dir
    key = (data, location_id)
    with transfer_lock:
        if key in _active:
            raise LabError("location_busy", "A speed test is already running here.", "Wait for its result.", 409)
        opened = location_root(data, location_id)
        try:
            if opened.free_bytes() < BENCHMARK_BYTES:
                raise LabError("disk_low", "There is too little free space for the temporary speed-test file.",
                               "Free some space or choose another folder.", 507)
        except BaseException:
            opened.close()
            raise
        stop = threading.Event()

        def run():
            try:
                with opened:
                    result = measure(opened, BENCHMARK_BYTES, stop)
                    with transfer_lock, location_root(data, location_id):
                        results = read_settings(data).get("location_benchmarks", {})
                        results[location_id] = result
                        update_settings(data, {"location_benchmarks": results})
            except (OSError, LabError, ValueError) as exc:
                with transfer_lock:
                    _failures[key] = str(exc)
            finally:
                with transfer_lock:
                    _active.pop(key, None)
        thread = threading.Thread(target=run, name="storage-speed-test", daemon=True)
        _failures.pop(key, None)
        _active[key] = (stop, thread)
        try:
            catalogue_owner.start_thread(thread, host=catalogue_owner.current(data))
        except BaseException:
            _active.pop(key)
            opened.close()
            raise
    return {"id": location_id, "measuring": True}


def stop_benchmarks(data_dir):
    """Request cancellation and wait for owned temporary files to be cleaned up."""
    with transfer_lock:
        work = [job for (root, _), job in _active.items() if root == data_dir]
        for stop, _ in work:
            stop.set()
    for _, thread in work:
        thread.join(5)


# ---------------------------------------------------------------- removing the lab's own folder


def _tally(folder):
    """Files and bytes under an opened folder, following no link (a link counts as one
    entry of its own size, never its target)."""
    files = size = 0
    for item in folder.scan():
        found = item.stat(follow_symlinks=False)
        if item.is_dir(follow_symlinks=False):
            with folder.folder(item.name) as inner:
                more, extra = _tally(inner)
            files, size = files + more, size + extra
        else:
            files, size = files + 1, size + found.st_size
    return files, size


def _users(data, lid):
    """Saved items that name this location, in words, read from the lab's own records."""
    users = [f"Token files of dataset {path.parent.parent.name}" for path in sorted(data.glob(f"datasets/*/token-locations/{lid}"))]
    for path in sorted(data.glob("runs/*/config.json")):
        try:
            config = json.loads(path.read_text(encoding="utf-8")).get("config", {})
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(config, dict) and lid in (config.get("token_location_id"), config.get("checkpoint_location_id")):
            users.append(f"Run {path.parent.name}")
    return users


def _owned_preview(data, lid):
    """What `.modellab-<id>` on the location holds, read without changing anything."""
    if lid == "local":
        raise LabError("bad_location", "The lab data folder has no separate lab folder to remove.",
                       "Choose a registered location.")
    entry = _record(data, lid)
    name = ".modellab-" + lid
    result = {"id": lid, "name": entry["name"], "folder": str(Path(entry["path"]) / name), "exists": False,
              "files": 0, "bytes": 0, "collections": [], "users": _users(data, lid)}
    with location_root(data, lid) as parent:
        if parent.lstat(name) is None:
            return result
        try:
            owned_folder = parent.folder(name)
        except OSError:
            # A link or a file in the folder's place is never followed or counted.
            raise LabError("location_not_ours", f"{name} on {entry['name']} is not a folder the lab made (it is a link or a file).",
                           "The lab removes only a folder it made and marked. Check the folder yourself.", 409) from None
        with owned_folder as owned:
            if not entry.get("owner") or read_marker(owned, _MARKER) != entry["owner"]:
                raise LabError("location_not_ours", f"The folder {name} on {entry['name']} does not carry this lab's mark.",
                               "The lab removes only a folder it made and marked. Check the folder yourself.", 409)
            for item in sorted(owned.names()):
                if item == _MARKER:
                    continue
                if owned.lstat(item) is not None and os.path.isdir(owned.path / item) and not os.path.islink(owned.path / item):
                    with owned.folder(item) as inner:
                        files, size = _tally(inner)
                else:
                    files, size = 1, owned.size(item) or 0
                result["collections"].append({"name": item, "files": files, "bytes": size})
    result.update(exists=True, files=sum(c["files"] for c in result["collections"]),
                  bytes=sum(c["bytes"] for c in result["collections"]))
    return result


class RemoveOwned(BaseModel):
    """The totals the person saw in the preview; removal goes ahead only if they still hold."""
    model_config = ConfigDict(extra="forbid")
    files: int = Field(ge=0)
    bytes: int = Field(ge=0)


@router.get("/api/storage/locations/{location_id}/owned")
def owned_preview(request: Request, location_id: str):
    """Preview the lab's own folder on a location: its files, bytes and what still uses it."""
    with transfer_lock:
        try:
            return _owned_preview(request.app.state.data_dir, location_id)
        except (OSError, RecursionError) as exc:
            raise LabError("location_unreadable", f"The lab folder could not be read: {exc.__class__.__name__}.",
                           "Check that the drive is connected, then preview again.", 409) from None


@router.post("/api/storage/locations/{location_id}/owned/remove")
def remove_owned(request: Request, location_id: str, body: RemoveOwned):
    """Remove `.modellab-<id>` and everything in it, nothing else, after the preview."""
    data = request.app.state.data_dir
    with transfer_lock:
        try:
            preview = _owned_preview(data, location_id)
        except (OSError, RecursionError) as exc:
            raise LabError("location_unreadable", f"The lab folder could not be read: {exc.__class__.__name__}.",
                           "Check that the drive is connected, then preview again.", 409) from None
        if (data, location_id) in _active:
            raise LabError("location_busy", "A speed test is running here.", "Wait for its result.", 409)
        if preview["users"] or _in_use(data, location_id):
            used = ", ".join(preview["users"]) or "a saved item"
            raise LabError("location_in_use", f"{preview['name']} is still used by {used}.",
                           "Delete those items first, or keep the folder.", 409)
        if not preview["exists"] or (preview["files"], preview["bytes"]) != (body.files, body.bytes):
            raise LabError("location_changed", "The folder is not what the preview showed.",
                           "Preview it again, then confirm.", 409)
        name = ".modellab-" + location_id
        with location_root(data, location_id) as parent:
            doomed = ".modellab-removing-" + uuid.uuid4().hex
            # Renamed first, so a half-finished removal never looks like a usable folder.
            try:
                parent.rename_exclusive(name, parent, doomed)
            except OSError as exc:
                raise LabError("location_unreadable", f"The lab folder could not be renamed for removal: {exc.strerror or exc}.",
                               "Nothing was deleted. Check the drive, then preview again.", 409) from None
            try:
                parent.remove_folder(doomed)
            except OSError as exc:
                raise LabError("location_partly_removed", f"Part of the lab folder was removed, then the drive refused: {exc.strerror or exc}. "
                               f"What is left is in {doomed} on {preview['name']}.",
                               "Check the drive, then delete that folder yourself; the lab no longer uses it.", 409) from None
            parent.fsync()
        records = _records(data)
        entry = records[location_id]
        for field in ("owner", "stage", "provisioned"):
            entry.pop(field, None)
        update_settings(data, {"storage_locations": records})
    return {"removed": True, "files": preview["files"], "bytes": preview["bytes"]}
