"""A download's record on disk, and what the API shows of it.

Part of the download manager (`service.py`, ported from Outpost's): this module keeps
the records, `<data>/downloads/<id>.json` (written through a temporary file renamed into
place) and `<id>.samples.jsonl` (the bytes on disk about once a second, for the
speed-over-time chart), the settings (`settings.json`), and the views made from them:
a download as the API gives it (`to_dto`), the lists, the history, one download's page
(`detail`) and the queue's plan (`plan`). Starting downloads, the queue, the transfers
and the state transitions are in `service.py`, whose `DownloadService` builds on
`DownloadRecords`.
"""

import contextlib
import itertools
import json
import logging
import os
import re
import stat
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from modellab import hardware
from modellab.datasets.sources import safe_file_name
from modellab.downloads.plan import QueueItem, forecast_queue
from modellab.downloads.safefs import CompletedFile, Folder, UnsafeFile
from modellab.path_policy import check_allowed, policies_for
from modellab.errors import LabError

logger = logging.getLogger(__name__)

FOLDER = "downloads"  # under the data folder
FILES = "files"
SETTINGS_FILE = "settings.json"
PART_SUFFIX = ".part"

STATES = ("queued", "running", "verifying", "paused", "needs_attention", "completed", "cancelled")
UNFINISHED = ("queued", "running", "verifying", "paused", "needs_attention")
IN_PROGRESS = ("queued", "running", "verifying", "paused")
FINISHED = ("completed", "cancelled")  # what the Downloads page calls history

DEFAULT_SETTINGS = {"concurrency": 2, "rate_limit_bytes_per_second": None}
MAX_CONCURRENCY = 8
ATTEMPTS = 8  # failed attempts in a row before a download stops trying by itself
BACKOFF_FIRST_SECONDS = 2.0  # the wait after the first failure, doubled after each
BACKOFF_LONGEST_SECONDS = 300.0
DISK_RESERVE_BYTES = 1_000_000_000  # the free disk a download always leaves
EVENT_LIMIT = 100  # lines of history kept on a record
SAVE_SECONDS = 1.0  # a running download's record is written at most this often
PUBLISH_SECONDS = 0.5  # and published at most this often
SAMPLE_SECONDS = 1.0  # a sample of the bytes on disk, for the chart, about this often
SPEED_WINDOW_SECONDS = 5.0  # speed is averaged over this long
MAX_SAMPLES = 4000  # beyond this the samples file keeps every other one
CHART_POINTS = 600  # the most points the speed chart is given
HASH_BLOCK = 4 * 1024**2  # read this much at a time to check a checksum
HISTORY_PAGE = 20
MIN_RATE_LIMIT = 16_000  # the lowest speed limit, in bytes a second: one slice of a transfer a second
QUARANTINED = ".quarantined"  # what a record set aside is renamed to end with
_INT, _OPTIONAL_INT, _OPTIONAL_TEXT = (int,), (int, type(None)), (str, type(None))
# Every field of a record the lab reads, with the kinds of value it writes there (unknown
# fields are ignored). A record whose field is of another kind is set aside at load, so
# nothing later (the queue's ordering, a sum of sizes) meets a value it cannot use.
_FIELD_TYPES = {
    "id": (str,), "state": (str,), "file_name": (str,), "file_path": (str,), "url": (str,), "title": (str,),
    "created_at": (str,), "updated_at": _OPTIONAL_TEXT, "started_at": _OPTIONAL_TEXT, "finished_at": _OPTIONAL_TEXT,
    "order": _INT, "received_bytes": _INT, "total_bytes": _OPTIONAL_INT, "expected_bytes": _OPTIONAL_INT,
    "limit_bytes": _OPTIONAL_INT, "checked_bytes": _INT, "attempts": _INT, "attempts_made": _INT, "best_bytes": _INT,
    "refetched": (bool,), "resumed_at": _OPTIONAL_INT, "served_bytes": _OPTIONAL_INT,
    "sha256_expected": _OPTIONAL_TEXT, "sha256_actual": _OPTIONAL_TEXT, "etag": _OPTIONAL_TEXT, "last_modified": _OPTIONAL_TEXT,
    "served_by": _OPTIONAL_TEXT, "final_url": _OPTIONAL_TEXT, "content_type": _OPTIONAL_TEXT, "next_attempt_at": _OPTIONAL_TEXT,
    "events": (list,), "purpose": (dict, type(None)), "error": (dict, type(None)), "placed": _OPTIONAL_TEXT, "placed_at": _OPTIONAL_TEXT,
}  # fmt: skip
# Fields added since the first records were written, and what a record without one means.
_FIELD_DEFAULTS = {
    "order": 0, "checked_bytes": 0, "attempts": 0, "attempts_made": 0, "best_bytes": 0, "limit_bytes": None, "refetched": False,
    "resumed_at": None, "final_url": None, "content_type": None, "served_bytes": None, "updated_at": None, "started_at": None,
    "finished_at": None, "error": None, "placed": None, "placed_at": None, "purpose": None, "events": [],
    "etag": None, "last_modified": None, "served_by": None, "sha256_actual": None, "next_attempt_at": None,
}  # fmt: skip
HISTORY_KEEP = 200  # finished downloads kept in the history; older ones whose files are gone are let go
_ID = re.compile(r"[0-9a-f]{12}")  # a download's id, as `service.start` makes them


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def _epoch(iso: str | None) -> float | None:
    return None if iso is None else datetime.fromisoformat(iso).timestamp()


def _json(value: dict) -> bytes:
    return json.dumps(value, indent=2).encode("utf-8")


def _queue_order(record: dict) -> tuple:
    """Downloads run in the order they were started (`order`, nanoseconds; `created_at` is to the second)."""
    return (record.get("order", 0), record["created_at"], record["id"])


class _Quiet:
    def publish(self, event: dict) -> None:
        pass



def speed_history(samples: list[dict]) -> list[dict]:
    """Speeds between consecutive samples: [{"t", "bytes_per_second"}]. A drop in bytes
    (a file started again) reads as 0, not as a negative speed."""
    points = []
    for before, after in itertools.pairwise(samples):
        seconds = after["t"] - before["t"]
        if seconds > 0:
            points.append({"t": after["t"], "bytes_per_second": max(0, round((after["bytes"] - before["bytes"]) / seconds))})
    return points


def thin(points: list[dict], limit: int) -> list[dict]:
    """At most `limit` points, evenly spaced, the first and last always among them."""
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(index * step)] for index in range(limit)]


class DownloadRecords:
    """The records of one data folder's downloads, kept on disk and in memory, and the
    views of them. `reserve_bytes` and `free_bytes(path)` are the room always left and the
    free disk probe; `attempts` is how many failed attempts in a row a download is
    allowed (shown with each). `_workers` holds the transfers running now, which the
    service starts; the views read it to say what is waiting.
    """

    def __init__(self, data_dir: Path, bus, attempts: int, reserve_bytes: int, free_bytes) -> None:
        self.data_dir = Path(data_dir)
        # Resolved once, here: a downloads folder (or its `files`) moved elsewhere with a link
        # is the person's own choice; every check after this is of the entries inside them.
        self._lock = threading.RLock()
        self._local_payload_identity = None
        self._payload_receipt_damaged = False
        record_dir = self.data_dir / FOLDER
        if policies_for(data_dir):
            canonical = record_dir.resolve()
            if not canonical.is_relative_to(self.data_dir.resolve()):
                check_allowed(self.data_dir, canonical)
                # A linked external directory must already exist. Never create its target.
                root_handle = Folder.anchored(canonical)
            else:
                with Folder.anchored(self.data_dir.resolve()) as local:
                    root_handle = local.folder(FOLDER, create=True)
        else:
            root_handle = Folder.at(record_dir, create=True)
        with root_handle as root:
            self.root = root.path
            entry = root.lstat(FILES)
            if entry is not None and stat.S_ISLNK(entry.st_mode):
                self.files_root = Folder.configured_path(self.root / FILES)
                try:
                    raw = root.read(".local-payload")
                    if raw is not None:
                        saved = json.loads(raw)
                        if saved["path"] == str(self.files_root):
                            pair = saved["identity"]
                            if not isinstance(pair, list) or len(pair) != 2 or not all(type(n) is int for n in pair):
                                raise ValueError("invalid payload identity")
                            self._local_payload_identity = tuple(pair)
                except (OSError, ValueError, TypeError, KeyError):
                    self._payload_receipt_damaged = True
                try:
                    with self._payload_root("local"):
                        pass  # capture a first identity when online
                except LabError:
                    pass  # the external queue still opens
            else:
                with root.folder(FILES, create=True) as files:
                    self.files_root = files.path
                    node = files.stat()
                    self._local_payload_identity = (node.st_dev, node.st_ino)
        self.bus = bus or _Quiet()
        self.attempts = attempts
        self.reserve_bytes = reserve_bytes
        self.free_bytes = free_bytes
        self._wake = threading.Condition(self._lock)
        self._records: dict[str, dict] = {}
        self._workers: dict = {}
        self._speed: dict[str, deque] = {}
        self._last_save: dict[str, float] = {}
        self._last_publish: dict[str, float] = {}
        self._last_sample: dict[str, float] = {}
        self._sample_counts: dict[str, int] = {}
        self.settings = self._read_settings()
        self._load()

    # ------------------------------------------------------------ records on disk

    def _record_name(self, download_id: str) -> str:
        return f"{download_id}.json"

    def _samples_name(self, download_id: str) -> str:
        return f"{download_id}.samples.jsonl"

    # Every file of a download is named from its id and its file name, never taken from
    # its record: a record is a file on disk, and one edited (or made) by hand must not
    # lead the lab to read, replace or delete a file anywhere else. `_load` sets aside a
    # record whose stored path is not exactly this form. Every read, write, rename and
    # deletion under the downloads folder goes through `safefs.Folder`, which never
    # follows a link (`test_downloads.py` checks that nothing here goes round it).

    def _root(self) -> Folder:
        """The downloads folder (records, samples, settings), opened without following a link."""
        return Folder.registered(self.root)

    @contextlib.contextmanager
    def _payload_root(self, location_id):
        """The verified filesystem that will hold a new download at this location."""
        if location_id == "local":
            offline = LabError("location_offline", "The local download drive is unavailable.",
                               "Reconnect its original folder or choose another destination for new downloads.", 409)
            if self._payload_receipt_damaged:
                raise offline
            if not self.files_root.is_relative_to(self.data_dir.resolve()):
                check_allowed(self.data_dir, self.files_root)
            try:
                opened = Folder.registered(self.files_root)
            except OSError as error:
                raise offline from error
            with opened as folder:
                node = folder.stat()
                pair = (node.st_dev, node.st_ino)
                with self._lock:
                    if self._local_payload_identity is None:
                        with self._root() as root:
                            root.write(".local-payload", _json({"path": str(self.files_root), "identity": pair}), durable=True, strict=True)
                        self._local_payload_identity = pair
                    elif pair != self._local_payload_identity:
                        raise offline
                yield folder
            return
        from modellab.locations import location_root, owned_folder
        with contextlib.ExitStack() as stack:
            try:
                folder = stack.enter_context(owned_folder(self.data_dir, location_id, "downloads"))
            except FileNotFoundError:
                # A first transfer will create the private downloads folder on this drive.
                folder = stack.enter_context(location_root(self.data_dir, location_id))
            yield folder

    def _destination_free(self, location_id):
        with self._payload_root(location_id) as folder:
            if location_id == "local":
                return hardware._probe(self.free_bytes, folder.path)
            return folder.free_bytes()

    def _reported_free(self, location_id):
        """An unavailable destination has no free-space reading in saved views."""
        try:
            return self._destination_free(location_id)
        except LabError as error:
            if error.code not in {"location_offline", "path_not_allowed"}:
                raise
            return None

    def _destination_device(self, location_id):
        with self._payload_root(location_id) as folder:
            return folder.stat().st_dev

    @property
    def local_payload_device(self):
        return self._local_payload_identity[0] if self._local_payload_identity else None

    def _record_device(self, record, local_device):
        # External folder identities were measured on open descriptors and saved at creation.
        return record["folder_identity"][0] if record.get("location_id", "local") != "local" else local_device

    @staticmethod
    def _file_key(location_id, download_id, name):
        base = f"{FOLDER}/{FILES}" if location_id == "local" else f".modellab-{location_id}/downloads"
        return f"{base}/{download_id}/{name}"

    @contextlib.contextmanager
    def _own(self, record: dict, create: bool = False):
        """The download's own folder, `downloads/files/<id>/`, each step opened without
        following a link; made if `create`."""
        lid = record.get("location_id", "local")
        if lid != "local":
            from modellab import locations
            initial = create and "folder_identity" not in record
            try:
                if initial:
                    with locations.owned_folder(self.data_dir, lid, "downloads", create=True) as parent:
                        parent.mkdir(record["id"])
                        parent.fsync(strict=True)
                with locations.owned_folder(self.data_dir, lid, "downloads", record["id"]) as own:
                    node = own.stat()
                    identity = [node.st_dev, node.st_ino]
                    if initial and not own.names():
                        record["folder_identity"] = identity
                    if record.get("folder_identity") != identity:
                        raise LabError("location_offline", "The original download folder is unavailable.",
                                       "Reconnect the original drive and try again.", 409)
                    yield own
            except FileNotFoundError as error:
                raise LabError("location_offline", "The original download folder is missing.",
                               "Restore its original folder and retry.", 409) from error
            return
        with self._payload_root("local") as files, files.folder(record["id"], create=create) as own:
            yield own

    def folder_of(self, record: dict) -> Path:
        """The download's own folder, `downloads/files/<id>/` (for messages and for the
        reader of a finished file; every operation on it goes through `_own`)."""
        if record.get("location_id", "local") != "local":
            return Path(record["location_path"]) / Path(record["file_path"]).parent
        return self.files_root / record["id"]

    def file_path(self, record: dict) -> Path:
        return self.folder_of(record) / record["file_name"]

    def part_path(self, record: dict) -> Path:
        return self.folder_of(record) / (record["file_name"] + PART_SUFFIX)

    def _name_of(self, record: dict, path: Path) -> str:
        """The name, in the download's own folder, of one of its files (refused if `path` is not one)."""
        path = Path(path)
        if path.parent != self.folder_of(record) or path.name not in (record["file_name"], record["file_name"] + PART_SUFFIX):
            raise UnsafeFile(f"{path} is not one of download {record['id']}'s own files")
        return path.name

    def own_size(self, record: dict, path: Path) -> int | None:
        """The size of one of the download's own files (None if absent): `UnsafeFile` for a
        link, a hard-linked file or anything but a plain file, or a folder that is a link."""
        name = self._name_of(record, path)
        try:
            with self._own(record) as own:
                return own.size(name)
        except FileNotFoundError:
            return None  # its folder is not there yet

    def open_own(self, record: dict, path: Path, mode: str):
        """Open one of the download's own files ("rb", "ab" or "wb"), never following a link
        and only if it is a plain single-link file (`safefs.Folder.open`)."""
        name = self._name_of(record, path)
        with self._own(record, create=mode != "rb") as own:
            return own.open(name, mode)

    def _remove(self, record: dict, path: Path) -> None:
        """Delete one of the download's own files (a link there is removed as a link)."""
        name = self._name_of(record, path)
        try:
            with self._own(record) as own:
                own.unlink(name)
        except FileNotFoundError:
            pass  # no folder, so no file
        except UnsafeFile:
            logger.error("Not deleting anything of download %s: its folder is a link or not a folder", record["id"])

    def _rename_into_place(self, record: dict, checked: CompletedFile) -> CompletedFile:
        """Give the whole, checked partial file its final name, by the folder's descriptor;
        the result is looked at again (anything but a plain single-link file is removed and
        refused) and the folder written through to the disk, so the rename survives a power cut."""
        with self._own(record) as own:
            if own.lstat(record["file_name"]) is not None:
                raise UnsafeFile(f"{record['file_name']} is already there")
            checked.check(own.lstat(checked.name))
            own.rename(record["file_name"] + PART_SUFFIX, record["file_name"])
            final = CompletedFile.capture(own, record["file_name"], renamed_from=checked)
            own.fsync()
            return final

    def _remove_folder_if_empty(self, record: dict) -> None:
        if record.get("location_id", "local") != "local":
            # Retain its tiny directory while the local record can still be displayed.
            return
        try:
            with self._payload_root("local") as files:
                files.remove_folder_if_empty(record["id"])
        except (FileNotFoundError, UnsafeFile):
            pass

    def _durable(self, record: dict, path: Path) -> None:
        """Have one of the download's own files reach the disk itself (fsync), so that a
        power cut just after does not leave a completed record naming data never written."""
        with self.open_own(record, path, "rb") as file:
            os.fsync(file.fileno())

    def _unsafe(self, record: dict, path: Path) -> str | None:
        """Why one of the download's own files may not be read or written, or None."""
        try:
            self.own_size(record, path)
        except UnsafeFile as error:
            return str(error)
        return None

    def _problem(self, record: object, stem: str) -> str | None:
        """Why a stored record cannot be used, or None: its id, state and file name must
        be of the lab's own forms, and its file path exactly `downloads/files/<id>/<name>`."""
        if not isinstance(record, dict):
            return "it is not a record"
        stored = record.get("file_path")
        if "file_name" not in record and isinstance(stored, str) and stored.count("/") == 3:
            record["file_name"] = stored.rsplit("/", 1)[-1]  # written before records named their file; checked below
        download_id, name = record.get("id"), record.get("file_name")
        if not isinstance(download_id, str) or not _ID.fullmatch(download_id) or download_id != stem:
            return "its id is not the one its file is named after"
        if record.get("state") not in STATES:
            return f"its state {record.get('state')!r} is not one the lab knows"
        if not isinstance(name, str) or name != safe_file_name(name, "download") or name in (".", ".."):
            return "its file name is not one the lab would make"
        lid = record.get("location_id", "local")
        if not isinstance(lid, str) or (lid != "local" and not re.fullmatch(r"[a-f0-9]{32}", lid)):
            return "its storage location ID is invalid"
        if lid != "local" and (not isinstance(record.get("location_path"), str) or
                not isinstance(record.get("folder_identity"), list) or len(record["folder_identity"]) != 2 or
                not all(type(n) is int for n in record["folder_identity"])):
            return "its storage folder identity is missing"
        if record.get("file_path") != self._file_key(lid, download_id, name):
            return "its file path is not in its own folder"
        for field, default in _FIELD_DEFAULTS.items():
            record.setdefault(field, list(default) if isinstance(default, list) else default)
        # Every field the lab does sums or comparisons with must be of its own type, so a
        # record edited by hand is set aside here, never an error part way through later.
        for field, kinds in _FIELD_TYPES.items():
            value = record.get(field)
            if not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds):
                return f"its {field} is not of the kind the lab writes"
        if record["received_bytes"] < 0 or (record.get("total_bytes") or 0) < 0:
            return "its sizes are negative"
        if record.get("sha256_expected") is not None and not re.fullmatch(r"[0-9a-f]{64}", record["sha256_expected"]):
            return "its checksum is not a SHA-256"
        error = record["error"]
        if error is not None and not (isinstance(error.get("code"), str) and isinstance(error.get("message"), str)):
            return "its error is not of the kind the lab writes"
        # Of the right kind, but also of the form the lab writes: an address it could fetch, times that read back.
        try:
            address = urlsplit(record["url"])
            usable = address.scheme in ("http", "https") and bool(address.hostname)
        except ValueError:
            usable = False
        if not usable:
            return "its address is not an http or https address with a host"
        for field in ("created_at", "updated_at", "started_at", "finished_at", "next_attempt_at"):
            if record[field] is not None:
                try:
                    datetime.fromisoformat(record[field])
                except ValueError:
                    return f"its {field} is not a time"
        return None

    def _quarantine(self, root: Folder, name: str, reason: str) -> None:
        """Set aside a record that cannot be used, never acting on it: a plain file is
        renamed `<id>.quarantined` (a link, or a hard-linked file, is removed as itself,
        never followed), and its reason is written beside it (`<id>.quarantined.reason`, a
        fresh file: a link of that name is replaced, not written through) and logged."""
        stem = name.removesuffix(".json")
        logger.warning("Setting aside the download record %s, which %s", root.path / name, reason)
        try:
            try:
                root.rename(name, stem + QUARANTINED)
            except UnsafeFile:
                root.unlink(name)
            root.write(stem + QUARANTINED + ".reason", reason.encode("utf-8"))
        except OSError:
            logger.exception("Could not set aside %s", root.path / name)

    def set_aside(self) -> list[dict]:
        """The records set aside, each `{"id", "reason"}`: listed so the person can see why
        and remove one (`service.remove_set_aside`). A reason file that is a link or a hard
        link is not read. Records set aside by an earlier version (`<id>.json.quarantined`)
        are listed by their id too."""
        found: dict[str, str] = {}
        with self._root() as root:
            for name in root.names():
                if name.endswith((QUARANTINED, QUARANTINED + ".reason")):
                    stem = name.removesuffix(".reason").removesuffix(QUARANTINED).removesuffix(".json")
                    if stem in found:
                        continue
                    try:
                        kept = root.read(stem + QUARANTINED + ".reason")
                        reason = kept.decode("utf-8", "replace")[:300] if kept is not None else "the reason was not kept"
                    except UnsafeFile:
                        reason = "its reason file is a link or not a plain file, so it was not read"
                    found[stem] = reason
        return [{"id": stem, "reason": reason} for stem, reason in sorted(found.items())]

    def _read_settings(self) -> dict:
        try:
            with self._root() as root:
                stored = json.loads(root.read(SETTINGS_FILE) or b"{}")
        except (OSError, ValueError):
            stored = {}
        settings = dict(DEFAULT_SETTINGS)
        if isinstance(stored, dict):
            lid = stored.get("download_location_id")
            if isinstance(lid, str) and (lid == "local" or re.fullmatch(r"[a-f0-9]{32}", lid)):
                settings["download_location_id"] = lid
            concurrency = stored.get("concurrency")
            if isinstance(concurrency, int) and not isinstance(concurrency, bool) and 1 <= concurrency <= MAX_CONCURRENCY:
                settings["concurrency"] = concurrency
            limit = stored.get("rate_limit_bytes_per_second")
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
                settings["rate_limit_bytes_per_second"] = max(limit, MIN_RATE_LIMIT)
        return settings

    def _write_settings(self) -> None:
        with self._root() as root:
            root.write(SETTINGS_FILE, _json(self.settings))

    def _load(self) -> None:
        """Read every record once (the only walk of the folder), lining up the ones the
        last session left mid-transfer with what happens now."""
        try:
            with self._payload_root("local"):
                local_online = True
        except LabError:
            local_online = False
        with self._root() as root:
            for name in root.names():
                if name.startswith(".") and name.endswith(".tmp"):
                    found = root.lstat(name)
                    if found is not None and not stat.S_ISDIR(found.st_mode):
                        root.unlink(name)  # left by a write cut short (a link is removed as a link)
                    else:
                        logger.warning("Leaving %s, a folder named like a temporary file", root.path / name)
                    continue
                if not name.endswith(".json") or name == SETTINGS_FILE:
                    continue
                try:
                    record = json.loads(root.read(name) or b"")
                except UnsafeFile as error:
                    self._quarantine(root, name, f"is not a plain file ({error})")
                    continue
                except (OSError, ValueError):
                    self._quarantine(root, name, "cannot be read")
                    continue
                problem = self._problem(record, name.removesuffix(".json"))
                if problem is None and (record.get("location_id", "local") != "local" or not local_online):
                    try:
                        with self._own(record):
                            pass
                    except (OSError, LabError) as error:
                        self._records[record["id"]] = record
                        if record["state"] in ("running", "verifying", "queued"):
                            record["state"] = "needs_attention"
                            record["error"] = {"code": "location_offline", "message": str(error),
                                               "hint": "Reconnect the original location, then choose Retry."}
                            self._save(record)
                        continue
                if problem is None:
                    for kind, file in (("partial file", self.part_path(record)), ("file", self.file_path(record))):
                        if problem is None and (reason := self._unsafe(record, file)) is not None:
                            problem = f"has a {kind} that is not safe to use: {reason}"  # never followed, read or written
                if problem is not None:
                    self._quarantine(root, name, problem)
                    continue
                self._records[record["id"]] = record
                if record["state"] == "cancelled" and not record.get("placed"):
                    # The lab stopped before the cancelled transfer had removed its files.
                    self._remove(record, self.part_path(record))
                    self._remove(record, self.file_path(record))
                if record["state"] in UNFINISHED:
                    held = self.own_size(record, self.part_path(record)) or 0
                    if (record.get("location_id", "local") != "local" and held == 0 and record["received_bytes"] and
                            self.own_size(record, self.file_path(record)) is None):
                        record["state"] = "needs_attention"
                        record["error"] = {"code": "download_missing", "message": "The saved partial file is missing.",
                                           "hint": "Restore the original partial file, then choose Retry."}
                        self._save(record)
                        continue
                    if held != record["received_bytes"]:
                        # Trusted by its size: the checksum at the end checks every byte anyway.
                        self._event(record, record["state"], f"The partial file holds {held:,} bytes where {record['received_bytes']:,} were recorded; it carries on from what it holds.")
                        record["received_bytes"] = held
                if record["state"] in ("running", "verifying"):
                    record["state"] = "queued"
                    self._event(record, "queued", "Resuming after the lab restarted.")
                self._save(record)

    def _save(self, record: dict, durable: bool = False) -> None:
        record["updated_at"] = _now()
        with self._root() as root:
            root.write(self._record_name(record["id"]), _json(record), durable, strict=durable)
        self._last_save[record["id"]] = time.monotonic()

    def _event(self, record: dict, state: str, detail: str | None = None) -> None:
        line = {"at": _now(), "state": state}
        if detail:
            line["detail"] = detail
        record["events"] = [*record.get("events", []), line][-EVENT_LIMIT:]

    def _set_state(self, record: dict, state: str, detail: str | None = None, durable: bool = False) -> None:
        """Move `record` to `state` (with a line of history), save and announce it; call with the lock held."""
        if record["state"] != state or detail:
            self._event(record, state, detail)
        record["state"] = state
        if state in FINISHED:
            record["finished_at"] = _now()
        self._save(record, durable)
        self._announce(record)
        self._wake.notify_all()

    def _trim_history(self) -> None:
        """Keep the most recent `HISTORY_KEEP` finished downloads; older ones go if nothing
        of theirs is left to delete (cancelled, or their file taken by a dataset)."""
        finished = sorted((r for r in self._records.values() if r["state"] in FINISHED),
                          key=lambda r: (r.get("finished_at") or r["updated_at"], r["id"]), reverse=True)  # fmt: skip
        for record in finished[HISTORY_KEEP:]:
            if record["state"] == "cancelled" or record.get("placed"):
                with self._root() as root:
                    root.unlink(self._record_name(record["id"]))
                    root.unlink(self._samples_name(record["id"]))
                self._remove_folder_if_empty(record)
                del self._records[record["id"]]

    def _announce(self, record: dict) -> None:
        self._last_publish[record["id"]] = time.monotonic()
        self.bus.publish({"type": "download.updated", "download_id": record["id"], "download": self.to_dto(record)})

    def _sample(self, record: dict, force: bool = False) -> None:
        now = time.time()
        download_id = record["id"]
        if not force and now - self._last_sample.get(download_id, 0.0) < SAMPLE_SECONDS:
            return
        self._last_sample[download_id] = now
        name = self._samples_name(download_id)
        line = json.dumps({"t": round(now, 3), "bytes": record["received_bytes"]}) + "\n"
        try:
            with self._root() as root:
                root.append(name, line.encode("utf-8"))
                count = self._sample_counts.get(download_id)
                if count is None:
                    count = (root.read(name) or b"").count(b"\n")
                else:
                    count += 1
                if count > MAX_SAMPLES:
                    # Every other reading kept: the chart covers the whole download at half the detail.
                    lines = (root.read(name) or b"").splitlines(keepends=True)
                    kept = lines[::2] if lines[-1] in lines[::2] else [*lines[::2], lines[-1]]
                    root.write(name, b"".join(kept))
                    count = len(kept)
        except UnsafeFile:
            logger.warning("The samples file of download %s is not a plain file; no samples are kept", download_id)
            return
        self._sample_counts[download_id] = count

    def _samples(self, download_id: str) -> list[dict]:
        try:
            with self._root() as root:
                lines = (root.read(self._samples_name(download_id)) or b"").decode("utf-8", "replace").splitlines()
        except UnsafeFile:
            return []
        samples = []
        for line in lines:
            try:
                sample = json.loads(line)
                samples.append({"t": float(sample["t"]), "bytes": int(sample["bytes"])})
            except (ValueError, KeyError, TypeError):
                continue  # a line cut short by a crash
        return samples

    # ------------------------------------------------------------ what the API shows

    def _bytes_per_second(self, download_id: str) -> int | None:
        readings = self._speed.get(download_id)
        if not readings or len(readings) < 2:
            return None
        (first_at, first), (last_at, last) = readings[0], readings[-1]
        if last_at - first_at < 0.5:
            return None
        rate = (last - first) / (last_at - first_at)
        return round(rate) if rate > 0 else None

    def _message(self, record: dict) -> str | None:
        state = record["state"]
        if state == "verifying":
            checked = record.get("checked_bytes") or 0
            total = record.get("total_bytes") or 0
            return f"Checking the file ({checked * 100 // total}%)" if total else "Checking the file"
        if state == "queued":
            due = _epoch(record.get("next_attempt_at"))
            error = record.get("error")
            if due is not None and due > time.time():
                reason = f": {error['message']}" if error else ""
                return f"Waiting to try again in {max(1, round(due - time.time()))} s (attempt {record['attempts'] + 1} of {self.attempts}){reason}"
            return "Waiting for a free slot" if self._workers.keys() else "Starting"
        return None

    def to_dto(self, record: dict) -> dict:
        """A download as the API gives it (`_dto`). One whose record cannot be shown (a value
        of the right kind but a form the lab did not write, missed at load) is shown as
        damaged, `damaged: true`, with what can be read of it: never an error for the
        whole list."""
        try:
            return self._dto(record)
        except Exception:
            logger.exception("Download %s cannot be shown as it is", record.get("id"))
            return self._damaged(record)

    def _damaged(self, record: dict) -> dict:
        def text(field: str) -> str | None:
            return record.get(field) if isinstance(record.get(field), str) else None

        def number(field: str) -> int | None:
            value = record.get(field)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        state = record.get("state") if record.get("state") in STATES else "needs_attention"
        return {
            "id": text("id"), "title": text("title") or "", "url": text("url") or "", "host": None, "state": state,
            "received_bytes": number("received_bytes") or 0, "total_bytes": number("total_bytes"), "bytes_per_second": None,
            "eta_seconds": None, "message": None, "attempts": 0, "attempts_allowed": self.attempts, "next_attempt_at": None,
            "error": {"code": "record_damaged", "message": "This download's record cannot be shown as it is.",
                      "hint": "Cancel it, or remove it from the history."},
            "purpose": None, "content_type": None, "file_path": text("file_path") or "", "placed_at": None, "placed": None,
            "created_at": text("created_at") or "", "started_at": None, "finished_at": None, "updated_at": None, "damaged": True,
        }  # fmt: skip

    def _dto(self, record: dict) -> dict:
        """A download as the API gives it: its record's fields, with live speed, time left and a message."""
        speed = self._bytes_per_second(record["id"]) if record["state"] == "running" else None
        total, received = record.get("total_bytes"), record["received_bytes"]
        location = {}
        if record.get("location_id", "local") != "local":
            try:
                with self._own(record) as folder:
                    connected = True
                    if record["state"] == "completed" and not record.get("placed"):
                        connected = folder.size(record["file_name"]) == record["received_bytes"]
                    elif record["state"] == "paused" and record["received_bytes"]:
                        connected = folder.size(record["file_name"] + PART_SUFFIX) is not None
            except (LabError, OSError):
                connected = False
            location = {"location_id": record["location_id"], "location_name": record.get("location_name"),
                        "location_connected": connected}
        else:
            try:
                with self._payload_root("local"):
                    pass
            except LabError:
                location = {"location_id": "local", "location_name": "Local download drive", "location_connected": False}
        return {
            **location,
            "id": record["id"],
            "title": record["title"],
            "url": record["url"],
            "host": urlsplit(record["url"]).hostname,
            "state": record["state"],
            "received_bytes": received,
            "total_bytes": total,
            "bytes_per_second": speed,
            "eta_seconds": -(-(total - received) // speed) if speed and total is not None and total >= received else None,
            "message": self._message(record),
            "error": record.get("error"),
            "attempts": record.get("attempts", 0),
            "attempts_allowed": self.attempts,
            "next_attempt_at": record.get("next_attempt_at"),
            "purpose": record.get("purpose"),
            "content_type": record.get("content_type"),
            "file_path": record["file_path"],
            "placed_at": record.get("placed_at"),
            "placed": record.get("placed"),
            "created_at": record["created_at"],
            "started_at": record.get("started_at"),
            "finished_at": record.get("finished_at"),
            "updated_at": record.get("updated_at"),
            "damaged": False,
        }

    def _get(self, download_id: str) -> dict:
        record = self._records.get(download_id)
        if record is None:
            raise LabError("download_not_found", f"There is no download with the id {download_id!r}.", "It may have been removed from the history.", status=404)
        return record

    def get(self, download_id: str) -> dict:
        with self._lock:
            return self.to_dto(self._get(download_id))

    def lists(self, history_limit: int = HISTORY_PAGE) -> dict:
        """The Downloads page's lists: in progress (in queue order), needing attention
        (newest first) and the first page of history (most recently finished first)."""
        with self._lock:
            records = sorted(self._records.values(), key=_queue_order)
            in_progress = [self.to_dto(r) for r in records if r["state"] in IN_PROGRESS]
            attention = [self.to_dto(r) for r in reversed(records) if r["state"] == "needs_attention"]
            history = self.history(0, history_limit)
        return {"in_progress": in_progress, "needs_attention": attention, "history": history["downloads"], "history_total": history["total"],
                "set_aside": self.set_aside()}  # fmt: skip

    def history(self, offset: int, limit: int) -> dict:
        with self._lock:
            finished = [r for r in self._records.values() if r["state"] in FINISHED]
            finished.sort(key=lambda r: (r.get("finished_at") or r["updated_at"], r["id"]), reverse=True)
            return {"downloads": [self.to_dto(r) for r in finished[offset : offset + limit]], "total": len(finished), "offset": offset}

    def detail(self, download_id: str) -> dict:
        """Everything known about one download: where it comes from, its checks, where it
        was put, its speed over time and every change of state."""
        with self._lock:
            record = self._get(download_id)
            dto = self.to_dto(record)
            record = json.loads(json.dumps(record))
        if dto["damaged"]:
            return {"download": dto, "source": None, "integrity": None, "destination": None, "timing": None, "speed_history": [],
                    "events": [], "attempts": None, "rate_limit_bytes_per_second": self.settings["rate_limit_bytes_per_second"]}  # fmt: skip
        speeds = speed_history(self._samples(download_id))
        moving = [point["bytes_per_second"] for point in speeds if point["bytes_per_second"] > 0]
        expected, actual = record.get("sha256_expected"), record.get("sha256_actual")
        size_ok = None
        if record["state"] == "completed" and record.get("expected_bytes") is not None:
            size_ok = record.get("total_bytes") == record["expected_bytes"]
        return {
            "download": dto,
            "source": {
                "url": record["url"],
                "host": dto["host"],
                "served_by": record.get("served_by"),
                "final_url": record.get("final_url"),
                "content_type": record.get("content_type"),
                "etag": record.get("etag"),
                "last_modified": record.get("last_modified"),
                "resumed_at": record.get("resumed_at"),
            },
            "integrity": {
                "expected_bytes": record.get("expected_bytes"),
                "size_ok": size_ok,
                "sha256_expected": expected,
                "sha256_actual": actual,
                "verified": None if not expected or not actual else expected == actual,
            },
            "destination": {
                "file_path": record["file_path"],
                "part_path": record["file_path"] + PART_SUFFIX,
                "placed_at": record.get("placed_at"),
                "placed": record.get("placed"),
                "data_dir": record.get("location_path", str(self.data_dir)),
                "free_bytes": (self._reported_free(record.get("location_id", "local")) if dto.get("location_connected", True) else None),
                "reserve_bytes": self.reserve_bytes,
            },
            "timing": {
                "created_at": record["created_at"],
                "started_at": record.get("started_at"),
                "finished_at": record.get("finished_at"),
                "average_bytes_per_second": round(sum(moving) / len(moving)) if moving else None,
                "peak_bytes_per_second": max(moving) if moving else None,
            },
            "speed_history": thin(speeds, CHART_POINTS),
            "events": record.get("events", []),
            "attempts": {"made": record.get("attempts", 0), "allowed": self.attempts, "next_attempt_at": record.get("next_attempt_at")},
            "rate_limit_bytes_per_second": self.settings["rate_limit_bytes_per_second"],
        }

    def plan(self) -> dict:
        """A forecast of the queue (`plan.forecast_queue`): how much is left, the speed and
        when each download should start and finish, and the disk it will leave."""
        with self._lock:
            records = sorted((r for r in self._records.values() if r["state"] in UNFINISHED), key=_queue_order)
            dtos = [self.to_dto(r) for r in records]
        phases = {"running": "active", "verifying": "active", "queued": "waiting", "paused": "paused", "needs_attention": "attention"}
        measured = sum(dto["bytes_per_second"] or 0 for dto in dtos)
        limit = self.settings["rate_limit_bytes_per_second"]
        assumed = measured if measured > 0 else limit

        def remaining(dto: dict) -> int | None:
            if dto["state"] == "verifying":
                return 0  # no longer uses the network
            return None if dto["total_bytes"] is None else max(0, dto["total_bytes"] - dto["received_bytes"])

        forecast = {
            item.id: item
            for item in forecast_queue(
                [QueueItem(dto["id"], phases[dto["state"]], remaining(dto)) for dto in dtos if phases[dto["state"]] in ("active", "waiting")],
                self.settings["concurrency"],
                assumed,
            )
        }
        queue = []
        for dto in dtos:
            ahead = forecast.get(dto["id"])
            queue.append({
                "id": dto["id"], "title": dto["title"], "state": dto["state"], "phase": phases[dto["state"]],
                "received_bytes": dto["received_bytes"], "total_bytes": dto["total_bytes"], "remaining_bytes": remaining(dto),
                "bytes_per_second": dto["bytes_per_second"],
                "starts_in_seconds": ahead.starts_in_seconds if ahead else None,
                "finishes_in_seconds": ahead.finishes_in_seconds if ahead else None,
            })  # fmt: skip
        counted = [item for item in queue if item["phase"] in ("active", "waiting")]
        finishes = [item["finishes_in_seconds"] for item in counted]
        local_device = self.local_payload_device
        local_ids = {record["id"] for record in records if self._record_device(record, local_device) == local_device}
        pending = sum(item["remaining_bytes"] or 0 for item in queue if item["phase"] != "attention" and item["id"] in local_ids)
        free = self._reported_free("local")
        return {
            "concurrency": self.settings["concurrency"],
            "rate_limit_bytes_per_second": limit,
            "bytes_per_second": measured or None,
            "assumed_bytes_per_second": assumed or None,
            "basis": "measured" if measured > 0 else ("limit" if limit else None),
            "remaining_bytes": sum(item["remaining_bytes"] or 0 for item in counted),
            "unknown_sizes": sum(1 for item in counted if item["remaining_bytes"] is None),
            "finishes_in_seconds": max(finishes) if finishes and all(value is not None for value in finishes) else None,
            "counts": {phase: sum(1 for item in queue if item["phase"] == phase) for phase in ("active", "waiting", "paused", "attention")},
            "queue": queue,
            "disk": {
                "free_bytes": free,
                "reserve_bytes": self.reserve_bytes,
                "pending_bytes": pending,
                "free_after_bytes": None if free is None else free - pending,
                "enough": free is None or free - pending >= self.reserve_bytes,
            },
        }
