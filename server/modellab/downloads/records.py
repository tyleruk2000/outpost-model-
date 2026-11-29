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

import itertools
import json
import logging
import os
import re
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from modellab import hardware
from modellab.datasets.sources import safe_file_name
from modellab.downloads.plan import QueueItem, forecast_queue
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
HISTORY_KEEP = 200  # finished downloads kept in the history; older ones whose files are gone are let go
_ID = re.compile(r"[0-9a-f]{12}")  # a download's id, as `service.start` makes them


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def _epoch(iso: str | None) -> float | None:
    return None if iso is None else datetime.fromisoformat(iso).timestamp()


def _write_json(path: Path, value: dict, durable: bool = False) -> None:
    """Through a temporary file renamed into place: a crash leaves the old file or the new.
    `durable` also has it reach the disk itself before the rename (for a change that must
    survive a power cut, such as a download completing)."""
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        file.write(json.dumps(value, indent=2))
        if durable:
            file.flush()
            os.fsync(file.fileno())
    os.replace(temporary, path)


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return None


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
        self.root = self.data_dir / FOLDER
        (self.root / FILES).mkdir(parents=True, exist_ok=True)
        self.bus = bus or _Quiet()
        self.attempts = attempts
        self.reserve_bytes = reserve_bytes
        self.free_bytes = free_bytes
        self._lock = threading.RLock()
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

    def _record_path(self, download_id: str) -> Path:
        return self.root / f"{download_id}.json"

    def _samples_path(self, download_id: str) -> Path:
        return self.root / f"{download_id}.samples.jsonl"

    # Every path of a download is made from its id and its file name, never read from its
    # record: a record is a file on disk, and one edited (or made) by hand must not lead
    # the lab to read, replace or delete a file anywhere else. `_load` refuses a record
    # whose stored path is not exactly this form.

    def folder_of(self, record: dict) -> Path:
        """The download's own folder, `downloads/files/<id>/`."""
        return self.root / FILES / record["id"]

    def file_path(self, record: dict) -> Path:
        return self.folder_of(record) / record["file_name"]

    def part_path(self, record: dict) -> Path:
        return self.folder_of(record) / (record["file_name"] + PART_SUFFIX)

    def _inside(self, record: dict, path: Path) -> bool:
        """Whether `path`, links followed, is in the download's own folder (which itself
        must be where it should be, not a link elsewhere)."""
        files = (self.root / FILES).resolve()
        folder = self.folder_of(record)
        try:
            return folder.resolve() == files / record["id"] and Path(path).resolve().parent == files / record["id"]
        except OSError:
            return False

    def _rename_into_place(self, record: dict) -> None:
        """Give the whole, checked partial file its final name, both checked to be in the
        download's own folder first."""
        part, final = self.part_path(record), self.file_path(record)
        if not (self._inside(record, part) and self._inside(record, final)):
            raise OSError(f"{part} is not in download {record['id']}'s own folder")
        os.replace(part, final)

    def _remove_folder_if_empty(self, record: dict) -> None:
        folder = self.folder_of(record)
        if folder.resolve() == (self.root / FILES).resolve() / record["id"]:
            try:
                folder.rmdir()
            except OSError:
                pass  # not empty, or already gone

    @staticmethod
    def _durable(path: Path) -> None:
        """Have a file's bytes reach the disk itself (fsync), so a power cut just after
        cannot leave a completed record naming data that was never written."""
        with open(path, "rb") as file:
            os.fsync(file.fileno())

    def _remove(self, record: dict, path: Path) -> None:
        """Delete one of the download's own files: the one place a download's file is
        deleted, checking first that it is in the download's own folder."""
        if not self._inside(record, path):
            logger.error("Refusing to delete %s: it is not in download %s's own folder", path, record["id"])
            return
        Path(path).unlink(missing_ok=True)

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
        if record.get("file_path") != f"{FOLDER}/{FILES}/{download_id}/{name}":
            return "its file path is not in its own folder"
        if not isinstance(record.get("received_bytes"), int):
            return "its progress is not a number"
        return None

    def _quarantine(self, path: Path, reason: str) -> None:
        """Set aside a record that cannot be used: renamed (in the downloads folder) so it
        is not read again, never acted on, and the reason logged."""
        logger.warning("Setting aside the download record %s, which %s", path, reason)
        try:
            os.replace(path, path.with_name(path.name + ".quarantined"))
        except OSError:
            logger.exception("Could not set aside %s", path)

    def _read_settings(self) -> dict:
        try:
            stored = json.loads((self.root / SETTINGS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
        settings = dict(DEFAULT_SETTINGS)
        if isinstance(stored, dict):
            concurrency = stored.get("concurrency")
            if isinstance(concurrency, int) and not isinstance(concurrency, bool) and 1 <= concurrency <= MAX_CONCURRENCY:
                settings["concurrency"] = concurrency
            limit = stored.get("rate_limit_bytes_per_second")
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
                settings["rate_limit_bytes_per_second"] = limit
        return settings

    def _load(self) -> None:
        """Read every record once (the only walk of the folder), lining up the ones the
        last session left mid-transfer with what happens now."""
        for path in sorted(self.root.glob("*.json")):
            if path.name == SETTINGS_FILE:
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._quarantine(path, "cannot be read")
                continue
            problem = self._problem(record, path.stem)
            if problem is None and not self._inside(record, self.file_path(record)):
                problem = "has a folder that leads outside the downloads folder"
            if problem is not None:
                self._quarantine(path, problem)
                continue
            self._records[record["id"]] = record
            if record["state"] in UNFINISHED:
                held = _size(self.part_path(record)) or 0
                if held != record["received_bytes"]:
                    # Trusted by its size: the checksum at the end checks every byte anyway.
                    self._event(record, record["state"], f"The partial file holds {held:,} bytes where {record['received_bytes']:,} were recorded; it carries on from what it holds.")
                    record["received_bytes"] = held
            if record["state"] in ("running", "verifying"):
                record["state"] = "queued"
                self._event(record, "queued", "Resuming after the lab restarted.")
            self._save(record)
        for stray in self.root.glob(".*.tmp"):
            stray.unlink(missing_ok=True)

    def _save(self, record: dict, durable: bool = False) -> None:
        record["updated_at"] = _now()
        _write_json(self._record_path(record["id"]), record, durable)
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
                self._record_path(record["id"]).unlink(missing_ok=True)
                self._samples_path(record["id"]).unlink(missing_ok=True)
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
        path = self._samples_path(download_id)
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps({"t": round(now, 3), "bytes": record["received_bytes"]}) + "\n")
        count = self._sample_counts.get(download_id)
        if count is None:
            with open(path, encoding="utf-8") as lines:
                count = sum(1 for _ in lines)
        count += 1
        if count > MAX_SAMPLES:
            # Every other reading kept: the chart covers the whole download at half the detail.
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            kept = lines[::2] if lines[-1] in lines[::2] else [*lines[::2], lines[-1]]
            temporary = path.with_name(f".{path.name}.tmp")
            temporary.write_text("".join(kept), encoding="utf-8")
            os.replace(temporary, path)
            count = len(kept)
        self._sample_counts[download_id] = count

    def _samples(self, download_id: str) -> list[dict]:
        try:
            lines = self._samples_path(download_id).read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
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
        """A download as the API gives it: its record's fields, with live speed, time left and a message."""
        speed = self._bytes_per_second(record["id"]) if record["state"] == "running" else None
        total, received = record.get("total_bytes"), record["received_bytes"]
        return {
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
        return {"in_progress": in_progress, "needs_attention": attention, "history": history["downloads"], "history_total": history["total"]}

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
                "data_dir": str(self.data_dir),
                "free_bytes": hardware._probe(self.free_bytes, self.root),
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
        pending = sum(item["remaining_bytes"] or 0 for item in queue if item["phase"] != "attention")
        free = hardware._probe(self.free_bytes, self.root)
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
