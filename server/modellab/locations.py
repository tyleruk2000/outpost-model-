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
from weakref import WeakKeyDictionary

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.settings import read_settings, sync_registry_directory, update_settings
from modellab.storage import _create_marker, _marker, transfer_lock

router = APIRouter()
BENCHMARK_BYTES = 256_000_000
_CHUNK = 1024 * 1024
_MARKER = ".modellab-location.json"
_ID = re.compile(r"[a-f0-9]{32}")
_active = {}
_reservations = Counter()
_failures = {}
# The worker and token readers can run outside a request. An operator policy must
# follow the data directory all the way into those threads.
_policies = WeakKeyDictionary()


def configure_policy(app, data_dir, allowed_folders):
    """Bind a server-supplied confinement policy to its readers, including background work."""
    if allowed_folders is not None:
        folders = tuple(Path(path).resolve() for path in allowed_folders)
        with transfer_lock:
            _policies[app] = (Path(data_dir).resolve(), folders)


def _check_allowed(data_dir, path):
    with transfer_lock:
        for registered, folders in list(_policies.values()):
            if registered == Path(data_dir).resolve():
                allowed_path(path, folders)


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


def _record(data_dir, location_id):
    if location_id == "local":
        return {"id": "local", "path": str(Path(data_dir).resolve()), "name": "Lab data folder"}
    if not isinstance(location_id, str) or not _ID.fullmatch(location_id):
        raise _unknown()
    entry = _records(data_dir).get(location_id)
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


def allowed_path(path, allowed_folders):
    """Check the canonical server path against the operator's optional folder policy."""
    if allowed_folders is not None and not any(path.is_relative_to(Path(base)) for base in allowed_folders):
        raise LabError("location_forbidden", "This path is outside the allowed storage folders.",
                       "Choose a folder allowed by the server operator.", 403)


def location_name(data_dir, location_id):
    """The recorded label, available even while the drive is disconnected."""
    return _record(data_dir, location_id)["name"]


def location_root(data_dir, location_id):
    """Open the original registered directory, component by component, with its identity checked."""
    entry = _record(data_dir, location_id)
    try:
        canonical = Path(entry["path"])
        if location_id != "local":
            local = Path(data_dir).resolve()
            if canonical.is_relative_to(local) or local.is_relative_to(canonical):
                raise _offline(entry)
            _check_allowed(data_dir, canonical)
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
                marked = _marker(existing, _MARKER) == owner
            if not marked:
                # A crash before the marker leaves no proof the directory is ours.
                # Leave its contents alone and record a fresh stage.
                remember(stage=uuid.uuid4().hex)
                stage = ".modellab-setup-" + entry["stage"]
        if parent.lstat(stage) is None:
            parent.mkdir(stage)
            with parent.folder(stage) as fresh:
                _create_marker(fresh, _MARKER, owner)
        with parent.folder(stage) as ready:
            if _marker(ready, _MARKER) != owner:
                raise _offline(entry)
            parent.rename_exclusive(stage, parent, final)
    with parent.folder(final) as published:
        if _marker(published, _MARKER) != owner:
            raise _offline(entry)
    parent.fsync(strict=True)
    remember(provisioned=True)


@contextmanager
def owned_folder(data_dir, location_id, collection, *parts, create=False):
    """Open only Model lab's own namespace and its named descendants, refusing prepared links."""
    if location_id == "local" or collection not in {"tokens", "runs", "downloads"}:
        raise ValueError("Use an external location and a known collection.")
    with ExitStack() as stack:
        parent = stack.enter_context(location_root(data_dir, location_id))
        with transfer_lock:
            entry = _record(data_dir, location_id)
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
            if _marker(directory, _MARKER) != entry.get("owner", location_id):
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
    data = state.data_dir.resolve()
    try:
        path = Path(body.path).expanduser()
        if not path.is_absolute():
            raise ValueError("Use the folder's absolute path on the server.")
        path = path.resolve(strict=True)
        _check_allowed(data, path)
        if path.is_relative_to(data) or data.is_relative_to(path):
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
            thread.start()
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
