"""Record native local GPT publications and recognise only their exact current files."""
import ctypes
import errno
import hashlib
import json
import os
import re
import sys
import uuid
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path

from modellab import storage
from modellab.catalogue import admission as catalogue_admission
from modellab.downloads.safefs import BY_DESCRIPTOR, Folder, UnsafeFile
from modellab.errors import LabError
from modellab.training.retention.plan import SaveIdentity
from modellab.training.lesson import is_training_lesson

_METADATA = ".checkpoint-retention"
_FORMATS = {"checkpoint": "checkpoints", "snapshot": "snapshots"}


def _node(stat):
    return [stat.st_dev, stat.st_ino]


def _version(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _validate(run, format, step):
    if (not re.fullmatch(r"[0-9a-f]{12}", run.name) or run.parent.name != "runs"
            or format not in _FORMATS or type(step) is not int or not 0 <= step < 10**18):
        raise ValueError("Invalid saved step identity")


def _catalogue(run):
    path = run.parent.parent.absolute()
    # Only Darwin's canonical operating-system aliases are accepted as roots.
    if sys.platform == "darwin" and len(path.parts) > 1 and path.parts[1] in ("tmp", "var"):
        alias = Path("/") / path.parts[1]
        canonical = Path("/private") / path.parts[1]
        if alias.is_symlink() and alias.resolve() == canonical:
            path = canonical.joinpath(*path.parts[2:])
    return path


def managed(run):
    """Find complete or partial retention enrolment evidence on the named catalogue."""
    for name in (".retention-enrolment", ".retention-admission"):
        try:
            (_catalogue(run) / name).lstat()
        except FileNotFoundError:
            continue
        return True
    return False


def supported(run: Path) -> bool:
    """Check whether the anchored catalogue supports local ownership records."""
    if not BY_DESCRIPTOR:
        return False
    with Folder.anchored(_catalogue(run)) as root:
        try:
            catalogue_admission.require_local(root)
        except catalogue_admission.AdmissionUnavailable:
            return False
    return True


def _same_device(folders):
    device = folders[0].stat().st_dev
    if any(folder.stat().st_dev != device for folder in folders[1:]):
        raise UnsafeFile("Checkpoint storage crosses a filesystem boundary")


def read_unchanged(folder, name, limit):
    """The JSON in `name` in `folder` (at most `limit` bytes, no repeated field) and its file
    version, refused if the file changed, was replaced or has a second link while it was read."""
    with folder.open(name, "rb") as stream:
        node = os.fstat(stream.fileno())
        if node.st_size > limit:
            raise ValueError(f"{name} exceeds the size limit")
        raw = stream.read(node.st_size + 1)
        if len(raw) != node.st_size:
            raise UnsafeFile(f"{name} changed during publication")

        def unique(pairs):
            result = dict(pairs)
            if len(result) != len(pairs):
                raise ValueError(f"Repeated field in {name}")
            return result

        value = json.loads(raw, object_pairs_hook=unique)
        version = _version(node)
        _require_entry(folder, name, stream, version)
        return value, version


def _require_entry(folder, name, stream, version):
    entry = folder.lstat(name)
    current = os.fstat(stream.fileno())
    if (entry is None or entry.st_nlink != 1 or current.st_nlink != 1
            or _version(entry) != version or _version(current) != version):
        raise UnsafeFile(f"{name} changed during publication")


def _require_config(local):
    record, version = read_unchanged(local, "config.json", 4 * 1024**2)
    config = record["config"]
    if (record["id"] != local.path.name or record["kind"] != "gpt" or is_training_lesson(config) or "tiny_laboratory" in config
            or config.get("checkpoint_location_id", "local") != "local"):
        raise UnsafeFile("This run does not have an ordinary local GPT destination")
    return version


@contextmanager
def _folders(run, format, *, create=False, require_capability=True):
    with (Folder.anchored(_catalogue(run)) as root, root.folder("runs") as runs, runs.folder(run.name) as local):
        if require_capability:
            catalogue_admission.require_local(root)
        _same_device((root, runs, local))
        config = _require_config(local)
        with local.folder(_FORMATS[format], create=create) as payload:
            _same_device((root, payload))
            yield (root, runs, local, payload), config


def _sync_directory(folder):
    # Folder.fsync(strict=True) tolerates unsupported directory sync for older
    # storage callers. A managed ownership record requires positive durability.
    os.fsync(folder._fd)


def _read(folder, name):
    return read_unchanged(folder, name, 2048)[0]


def _same(left, right):
    # A JSON boolean or float must not compare equal to an integer anchor.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


@contextmanager
def _receipts(folders, *, create):
    root, runs, local, _ = folders
    fresh = False
    if create:
        try:
            local.mkdir(_METADATA)
        except FileExistsError:
            pass
        else:
            fresh = True
    with local.folder(_METADATA) as metadata:
        _same_device((root, metadata))
        if fresh:
            metadata.mkdir("receipts")
        with metadata.folder("receipts") as receipts:
            _same_device((root, receipts))
            anchors = [_node(d.stat()) for d in (root, runs, local, metadata, receipts)]
            if fresh:
                owner = uuid.uuid4().hex
                seal = {"version": 1, "run_id": local.path.name, "owner": owner, "anchors": anchors}
                metadata.write("owner.json", json.dumps(seal).encode(), durable=True, strict=True)
            if create:
                for directory in (metadata, local, runs, root):
                    _sync_directory(directory)
            seal = _read(metadata, "owner.json")
            owner = seal.get("owner") if isinstance(seal, dict) else None
            if not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{32}", owner) or not _same(
                seal, {"version": 1, "run_id": local.path.name, "owner": owner, "anchors": anchors}
            ):
                raise ValueError("The local checkpoint ownership record has changed")
            yield receipts, owner


def _receipt(identity, payload, owner):
    return {"version": 1, "owner": owner, "folder": _node(payload.stat()), **identity.model_dump(mode="json")}


def publication_pending(local, count_entry):
    """Observe unfinished publication records without settling or removing them."""
    if local.lstat(_METADATA) is None:
        return False
    with local.folder(_METADATA) as metadata, metadata.folder("receipts") as receipts:
        before = _version(receipts.stat())
        pending = False
        with receipts.scan() as scan:
            for entry in scan:
                count_entry()
                pending |= entry.name.endswith(".pending")
        entry = metadata.lstat("receipts")
        current = local.lstat(_METADATA)
        if (entry is None or _version(entry) != before or _version(receipts.stat()) != before
                or current is None or not os.path.samestat(current, metadata.stat())):
            raise UnsafeFile("The local checkpoint publication records changed")
        return pending


def _settled_receipt(receipts, payload, owner, identity):
    name = f"{identity.format}-{identity.step}"
    if receipts.lstat(f"{name}.pending") is not None:
        return False
    record = _read(receipts, f"{name}.json")
    proof = _read(receipts, f"{name}.settled")
    return (_same(record, _receipt(identity, payload, owner)) and proof == _digest(record)
            and receipts.lstat(f"{name}.pending") is None)


def observe_local_batch(local, payload, format, versions):
    """Compare a bounded, already measured batch against one held ownership registry."""
    try:
        with (_folders(local.path, format) as (folders, config),
              _receipts(folders, create=False) as (receipts, owner)):
            if not (os.path.samestat(folders[2].stat(), local.stat())
                    and os.path.samestat(folders[3].stat(), payload.stat())):
                return set()
            found = set()
            for identity in versions:
                try:
                    if _settled_receipt(receipts, payload, owner, identity):
                        found.add(identity)
                except (OSError, KeyError, TypeError, ValueError, RecursionError):
                    continue
            with (_folders(local.path, format) as (current, current_config),
                  _receipts(current, create=False) as (latest, token)):
                if (token == owner and os.path.samestat(latest.stat(), receipts.stat())
                        and all(os.path.samestat(a.stat(), b.stat()) for a, b in zip(folders, current, strict=True))
                        and current_config == config):
                    return found
    except (catalogue_admission.AdmissionUnavailable, LabError, OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return set()


def registered_local(run: Path, format: str, step: int) -> SaveIdentity | None:
    """Observe ownership read-only. Missing, restored or uncertain files have no identity here."""
    _validate(run, format, step)
    try:
        with (storage.transfer_lock, _folders(run, format) as (folders, config),
              _receipts(folders, create=False) as pair):
            storage.require_local(run)
            receipts, owner = pair
            payload = folders[-1]
            with payload.open(f"step_{step}.pt", "rb") as file:
                identity = SaveIdentity(run_id=run.name, format=format, step=step, version=_version(os.fstat(file.fileno())))
                if not _settled_receipt(receipts, payload, owner, identity):
                    return None
                _require_entry(payload, f"step_{step}.pt", file, identity.version)
                with (_folders(run, format) as (current, current_config),
                      _receipts(current, create=False) as (latest, token)):
                    if (token == owner and os.path.samestat(latest.stat(), receipts.stat())
                            and all(os.path.samestat(a.stat(), b.stat()) for a, b in zip(folders, current, strict=True))
                            and current_config == config
                            and latest.lstat(f"{format}-{step}.pending") is None):
                        _require_entry(payload, f"step_{step}.pt", file, identity.version)
                        return identity
    except (catalogue_admission.AdmissionUnavailable, LabError, OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def _digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def _write_registration(receipts, leaf, record):
    digest = _digest(record)
    for suffix, value in ((".pending", digest), (".json", record), (".settled", digest)):
        receipts.write(leaf + suffix, json.dumps(value).encode(), durable=True, strict=True)
        _sync_directory(receipts)
    # Only successful flushes of all three records can reach this retirement.
    # An interrupted unlink can bring back the pending marker after a restart,
    # which is conservative. Its absence proves every required flush finished.
    receipts.unlink(leaf + ".pending")


def pending_registrations(run: Path) -> tuple[tuple[str, int], ...]:
    """The saves of this run whose ownership record was left unfinished: `(format, step)`
    for each `<format>-<step>.pending` marker. Read-only: it settles and removes nothing.

    A marker is left when the lab stopped between writing a save's record and retiring
    the marker. The save itself is complete; until the record is finished the retention
    preview treats the run as moving, so nothing of it can be removed.
    """
    found = []
    try:
        with storage.transfer_lock, _folders(run, "checkpoint") as (folders, _):
            local = folders[2]
            if local.lstat(_METADATA) is None:
                return ()
            with local.folder(_METADATA) as metadata, metadata.folder("receipts") as receipts, receipts.scan() as scan:
                for entry in scan:
                    match = re.fullmatch(r"(checkpoint|snapshot)-(0|[1-9][0-9]{0,11})\.pending", entry.name)
                    if match:
                        found.append((match[1], int(match[2])))
    except (catalogue_admission.AdmissionUnavailable, LabError, OSError, ValueError):
        return ()
    return tuple(sorted(found))


def reconcile_local(run: Path, format: str, step: int) -> SaveIdentity | None:
    """Offline explicit settlement of one authored receipt. Never infer authorship from the file.

    It takes its own exclusive admission, which a running lab already holds, so it
    works only with the lab stopped. The running lab uses `reconcile_held`."""
    _validate(run, format, step)
    with catalogue_admission.owner(_catalogue(run)) as owner, owner.exclusive():
        return _reconcile(run, format, step)


def reconcile_held(host, run: Path, format: str, step: int) -> SaveIdentity | None:
    """`reconcile_local` for a running lab: the same settlement under the lab's own
    managed Host (`catalogue.owner`) exclusive admission instead of a new owner, which a
    running lab already holds. Used by "Finish the save records" (lab-hhq.17)."""
    _validate(run, format, step)
    with host.exclusive():
        return _reconcile(run, format, step)


def _reconcile(run: Path, format: str, step: int) -> SaveIdentity | None:
    leaf = f"{format}-{step}"
    with storage.transfer_lock:
        storage.require_local(run)
        with _folders(run, format) as (folders, _), _receipts(folders, create=False) as (receipts, nonce):
            payload = folders[-1]
            name = f"step_{step}.pt"
            with _publication_lock(payload), payload.open(name, "rb") as stream:
                identity = SaveIdentity(run_id=run.name, format=format, step=step, version=_version(os.fstat(stream.fileno())))
                record = _receipt(identity, payload, nonce)
                if receipts.lstat(leaf + ".pending") is None:
                    return registered_local(run, format, step)
                if _read(receipts, leaf + ".pending") != _digest(record) or not _same(_read(receipts, leaf + ".json"), record):
                    return None
                os.fsync(stream.fileno())
                _sync_directory(payload)
                with _receipts(folders, create=True) as (current, token):
                    if token != nonce or not os.path.samestat(current.stat(), receipts.stat()):
                        return None
                    _require_entry(payload, name, stream, identity.version)
                    _write_registration(current, leaf, record)
                return identity if registered_local(run, format, step) == identity else None


def _exchange(staging, incoming, payload, name):
    """Atomically install new bytes and preserve whatever occupied the previous name."""
    libc = ctypes.CDLL(None, use_errno=True)
    api = "renameatx_np" if sys.platform == "darwin" else "renameat2"
    swap = getattr(libc, api, None)
    if swap is None:
        raise OSError(errno.ENOTSUP, "An atomic exchange is unavailable")
    if swap(staging._fd, os.fsencode(incoming), payload._fd, os.fsencode(name), 2):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _install(staging, temporary, payload, name, stream, expected, written):
    if expected is None:
        staging.rename_exclusive(temporary, payload, name)
        return
    # An exchange preserves the displaced occupant in the private folder even
    # if it changed between the open of the prior save and the rename.
    with payload.open(name, "rb") as prior:
        _require_entry(payload, name, prior, expected.version)
        _exchange(staging, temporary, payload, name)
        displaced = staging.lstat(temporary)
        target = payload.lstat(name)
        own_target = target is not None and _version(target)[:4] == written[:4] and target.st_nlink == 1
        own_prior = (displaced is not None and _version(displaced)[:4] == expected.version[:4]
                     and os.path.samestat(displaced, os.fstat(prior.fileno())) and displaced.st_nlink == 1)
        if not own_target or not own_prior:
            # Only swap back when the canonical entry still holds our publication.
            # Any other occupant stays at its current name for inspection.
            if displaced is not None and own_target:
                with suppress(UnsafeFile):
                    _require_entry(payload, name, stream, _version(target))
                    _exchange(staging, temporary, payload, name)
            _sync_directory(payload)
            _sync_directory(staging)
            raise UnsafeFile("Unexpected saved files were preserved during publication")
        _sync_directory(payload)
        _sync_directory(staging)
        displaced_version = _version(displaced)
        _require_entry(staging, temporary, prior, displaced_version)
        return displaced_version


@contextmanager
def _publication_lock(folder):
    # Even before process enrolment, every receipt-issuing local publisher
    # serialises its short installation under this real payload directory.
    import fcntl
    fcntl.flock(folder._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        yield
    finally:
        fcntl.flock(folder._fd, fcntl.LOCK_UN)


def _discard_private(local, private, staging, temporary, created):
    entry = local.lstat(private)
    if entry is None or not os.path.samestat(entry, staging.stat()):
        return
    entry = staging.lstat(temporary)
    if entry is not None and _node(entry) == created and entry.st_nlink == 1:
        staging.unlink(temporary)
    local.remove_folder_if_empty(private)


def _require_current_location(run, folders, config, current, current_config, private, staging):
    storage.require_local(run)
    stage = current[-2].lstat(private)
    if (not all(os.path.samestat(a.stat(), b.stat()) for a, b in zip(folders, current, strict=True))
            or current_config != config or stage is None or not os.path.samestat(stage, staging.stat())):
        raise UnsafeFile("The saved-step location changed during publication")


def publish_local(run: Path, format: str, step: int, writer, *, expected: SaveIdentity | None = None,
                  register=True) -> SaveIdentity | None:
    """Write outside the mutation lock, install this inode and settle its ownership."""
    _validate(run, format, step)
    name = f"step_{step}.pt"
    private = ".publish-" + uuid.uuid4().hex
    temporary = "incoming"
    with ExitStack() as stack:
        with storage.transfer_lock:
            storage.require_local(run)
            folders, config = stack.enter_context(_folders(run, format, create=True, require_capability=register))
            root, _, local, payload = folders
            if expected is not None:
                if managed(run) or registered_local(run, format, step) != expected:
                    raise UnsafeFile("The requested rerun cannot replace this saved step")
            elif payload.lstat(name) is not None:
                raise FileExistsError(name)
            if not register and managed(run):
                raise UnsafeFile("This managed destination requires supported storage")
            # Archive recursively copies the two payload trees. An in-flight or
            # disputed staging entry is private to the local run alongside them.
            local.mkdir(private)
            staging = stack.enter_context(local.folder(private))
            _same_device((root, staging))
            try:
                stream = stack.enter_context(staging.open(temporary, "xb"))
            except OSError:
                entry = local.lstat(private)
                if entry is not None and os.path.samestat(entry, staging.stat()):
                    local.remove_folder_if_empty(private)
                raise
            created = _node(os.fstat(stream.fileno()))
        try:
            writer(stream if register else staging.path / temporary)
            stream.flush()
            os.fsync(stream.fileno())
            guard = _publication_lock(payload) if register else nullcontext()
            with (storage.transfer_lock, guard,
                  _folders(run, format, require_capability=register) as (current, current_config)):
                _require_current_location(run, folders, config, current, current_config, private, staging)
                written = _version(os.fstat(stream.fileno()))
                _require_entry(staging, temporary, stream, written)
                if expected is not None:
                    status, _ = read_unchanged(local, "status.json", 256 * 1024)
                    if (status.get("status") != "finished" or managed(run)
                            or registered_local(run, format, step) != expected):
                        raise UnsafeFile("The requested rerun no longer identifies the previous save")
                    # The directory holding any displaced prior save must survive the swap.
                    _sync_directory(local)
                    _sync_directory(staging)
                if not register and managed(run):
                    raise UnsafeFile("This managed destination requires supported storage")
                displaced = _install(staging, temporary, payload, name, stream, expected, written)
                if not register:
                    return None
                _sync_directory(payload)
                version = _version(os.fstat(stream.fileno()))
                _require_entry(payload, name, stream, version)
                if version[:4] != written[:4]:
                    raise UnsafeFile("The published file differs from the file written")
                identity = SaveIdentity(run_id=run.name, format=format, step=step, version=version)
                registered = None
                try:
                    with _receipts(folders, create=True) as (receipts, owner):
                        record = _receipt(identity, payload, owner)
                        leaf = f"{format}-{step}"
                        _write_registration(receipts, leaf, record)
                    if registered_local(run, format, step) == identity:
                        registered = identity
                except (OSError, ValueError, RecursionError):
                    pass
                if displaced is not None:
                    # Keep the old authored inode through all directory syncs. Only
                    # retire it once the intended replacement still occupies its name.
                    with _folders(run, format) as (latest, latest_config):
                        _require_current_location(run, folders, config, latest, latest_config, private, staging)
                        entry = staging.lstat(temporary)
                        _require_entry(payload, name, stream, version)
                        if entry is not None and entry.st_nlink == 1 and _version(entry) == displaced:
                            with suppress(OSError):
                                staging.unlink(temporary)
                return registered
        finally:
            # A cleanup failure must not hide the writer's ENOSPC or EDQUOT.
            with storage.transfer_lock, suppress(OSError):
                _discard_private(local, private, staging, temporary, created)
