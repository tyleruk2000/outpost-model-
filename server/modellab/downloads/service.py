"""The download manager: large files brought onto this machine, resumably, in the background.

Ported from Outpost's download manager (`apps/server/src/modules/downloads/service.ts`,
MIT, the same owner) to Python and the lab's files-on-disk state. A download is a record
in `<data>/downloads/<id>.json` plus a samples file (`<id>.samples.jsonl`, the bytes on
disk about once a second, for the speed-over-time chart), and its file in
`<data>/downloads/files/<id>/`:

    fetch to "<name>.part"  →  check its size and checksum  →  rename it to "<name>"

The file only has its final name once it is whole and checked. Everything before that can
be interrupted (pause, a dropped connection, a full disk, the lab stopping or crashing)
and carries on later from the partial file, which is trusted by its size: a partial file
that holds more or less than was last recorded is continued from what it holds, since
the checksum is checked over the whole file at the end in any case.

Downloads exist to bring in a dataset's sources above the 50 MB a fetch holds in memory
(a large web address or public text, a Hugging Face Hub Parquet file); nothing else
starts one. Every byte comes through the lab's defensive fetcher (`fetcher.py`,
`datasets/fetch.py`).

**States** (`STATES`), and what moves a download between them:

    queued ──(a slot is free, its retry time has come)──▶ running ──(whole)──▶ verifying ──▶ completed
    running/verifying ──(connection dropped, stall, server busy)──▶ queued (to retry after a wait)
    queued/running/verifying ──(pause)──▶ paused ──(resume)──▶ queued
    running/verifying/queued ──(attempts used up, refused, gone, wrong size or
                                 checksum twice, disk nearly full)──▶ needs_attention
    needs_attention ──(retry)──▶ queued
    any unfinished state ──(cancel)──▶ cancelled (the partial file is removed)
    completed, cancelled: history (removing one deletes its record)

When the lab starts, a download left `running` or `verifying` is `queued` again (with a
line in its history saying so) and carries on: it is the one thing the lab does on the
network without being asked at that moment, because the person started it and has not
paused or cancelled it. Paused downloads stay paused.

**Controls:** a speed limit shared by every transfer (`RateLimiter`), how many run at
once (1 to 8), pause and resume for one or all, cancel, and retry for those that need
attention. They are kept in `<data>/downloads/settings.json`.

**Disk:** before a download starts (and before each attempt, and on retry) there must be
room for what is left of it with `reserve_bytes` (1 GB) to spare; a download that would
not fit is refused, naming the numbers. While it writes, the free disk is looked at
every 8 MB: below the reserve, or on "no space left", it stops as needing attention with
its partial file kept, so a download never fills the disk.
"""

import hashlib
import itertools
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from modellab import hardware
from modellab.datasets import fetch as fe
from modellab.datasets.sources import max_dataset_bytes, safe_file_name
from modellab.downloads import fetcher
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


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


def _epoch(iso: str | None) -> float | None:
    return None if iso is None else datetime.fromisoformat(iso).timestamp()


def _write_json(path: Path, value: dict) -> None:
    """Through a temporary file renamed into place: a crash leaves the old file or the new."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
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


class RateLimiter:
    """One speed limit shared by every transfer: each asks before passing bytes, and is
    told how long to wait first. At most a quarter of a second's worth may go at once."""

    BURST_SECONDS = 0.25

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self._free_at = time.monotonic()

    def set_limit(self, limit: int | None) -> None:
        with self._lock:
            self.limit = limit
            self._free_at = time.monotonic()

    def reserve(self, count: int) -> float:
        """Seconds to wait before passing `count` bytes (0 with no limit)."""
        with self._lock:
            if not self.limit:
                return 0.0
            now = time.monotonic()
            self._free_at = max(self._free_at, now - self.BURST_SECONDS) + count / self.limit
            return max(0.0, self._free_at - now - self.BURST_SECONDS)


@dataclass
class _Worker:
    stop: threading.Event = field(default_factory=threading.Event)
    wish: str | None = None  # "pause", "cancel" or "shutdown": why it was stopped
    thread: threading.Thread | None = None


def _conflict(message: str, hint: str | None = None) -> LabError:
    return LabError("download_conflict", message, hint, status=409)


class DownloadService:
    """Every download of one data folder: their records, their transfers and the queue.

    `rules` are the transfers' time rules, `backoff_first`/`backoff_longest` the waits
    between attempts, `free_bytes(path)` the free disk probe and `reserve_bytes` the room
    always left: tests make them short or fake. `max_bytes` is the most a download of no
    stated size may take (the per-dataset cap).
    """

    def __init__(
        self,
        data_dir: Path,
        bus=None,
        *,
        rules: fe.TimeRules | None = None,
        attempts: int | None = None,
        backoff_first: float | None = None,
        backoff_longest: float | None = None,
        reserve_bytes: int | None = None,
        free_bytes=None,
        max_bytes: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.root = self.data_dir / FOLDER
        (self.root / FILES).mkdir(parents=True, exist_ok=True)
        self.bus = bus or _Quiet()
        # Each left out is this module's value when the service is made (tests change them).
        self.rules = rules or fetcher.DOWNLOAD_RULES
        self.attempts = attempts or ATTEMPTS
        self.backoff_first = BACKOFF_FIRST_SECONDS if backoff_first is None else backoff_first
        self.backoff_longest = BACKOFF_LONGEST_SECONDS if backoff_longest is None else backoff_longest
        self.reserve_bytes = DISK_RESERVE_BYTES if reserve_bytes is None else reserve_bytes
        self.free_bytes = free_bytes or hardware._disk_free
        self.max_bytes = max_bytes if max_bytes is not None else max_dataset_bytes()
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._records: dict[str, dict] = {}
        self._workers: dict[str, _Worker] = {}
        self._claims: dict[str, int] = {}
        self._speed: dict[str, deque] = {}
        self._last_save: dict[str, float] = {}
        self._last_publish: dict[str, float] = {}
        self._last_sample: dict[str, float] = {}
        self._sample_counts: dict[str, int] = {}
        self._closed = False
        self._thread: threading.Thread | None = None
        self.settings = self._read_settings()
        self.limiter = RateLimiter(self.settings["rate_limit_bytes_per_second"])
        self._load()

    # ------------------------------------------------------------ records on disk

    def _record_path(self, download_id: str) -> Path:
        return self.root / f"{download_id}.json"

    def _samples_path(self, download_id: str) -> Path:
        return self.root / f"{download_id}.samples.jsonl"

    def part_path(self, record: dict) -> Path:
        return self.data_dir / (record["file_path"] + PART_SUFFIX)

    def file_path(self, record: dict) -> Path:
        return self.data_dir / record["file_path"]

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
                if record["state"] not in STATES or record["id"] != path.stem:
                    raise ValueError(record["state"])
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning("Skipping the download record %s, which cannot be read", path)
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

    def _save(self, record: dict) -> None:
        record["updated_at"] = _now()
        _write_json(self._record_path(record["id"]), record)
        self._last_save[record["id"]] = time.monotonic()

    def _event(self, record: dict, state: str, detail: str | None = None) -> None:
        line = {"at": _now(), "state": state}
        if detail:
            line["detail"] = detail
        record["events"] = [*record.get("events", []), line][-EVENT_LIMIT:]

    def _set_state(self, record: dict, state: str, detail: str | None = None) -> None:
        """Move `record` to `state` (with a line of history), save and announce it; call with the lock held."""
        if record["state"] != state or detail:
            self._event(record, state, detail)
        record["state"] = state
        if state in FINISHED:
            record["finished_at"] = _now()
        self._save(record)
        self._announce(record)
        self._wake.notify_all()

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
            "rate_limit_bytes_per_second": self.limiter.limit,
        }

    def plan(self) -> dict:
        """A forecast of the queue (`plan.forecast_queue`): how much is left, the speed and
        when each download should start and finish, and the disk it will leave."""
        with self._lock:
            records = sorted((r for r in self._records.values() if r["state"] in UNFINISHED), key=_queue_order)
            dtos = [self.to_dto(r) for r in records]
        phases = {"running": "active", "verifying": "active", "queued": "waiting", "paused": "paused", "needs_attention": "attention"}
        measured = sum(dto["bytes_per_second"] or 0 for dto in dtos)
        limit = self.limiter.limit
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

    # ------------------------------------------------------------ starting and controlling

    def check_room(self, needed: int) -> None:
        """Refuse, with the numbers, a download of `needed` more bytes that would leave
        less than `reserve_bytes` free (`disk_low`, 507)."""
        free = hardware._probe(self.free_bytes, self.root)
        if free is not None and free - needed < self.reserve_bytes:
            raise LabError(
                "disk_low",
                f"There is not room for this download: it needs {hardware.gigabytes(needed)} more, and the disk has "
                f"{hardware.gigabytes(free)} free, of which the lab always leaves {hardware.gigabytes(self.reserve_bytes)}.",
                "Free some space on the disk that holds the lab's data folder, or choose a smaller source.",
                status=507,
            )

    def start(
        self,
        url: str,
        title: str,
        file_name: str,
        expected_bytes: int | None = None,
        sha256: str | None = None,
        purpose: dict | None = None,
        note: str | None = None,
    ) -> dict:
        """Queue a new download of `url` (checked for its form now, and looked up and
        checked on every request); returns it. `expected_bytes` is its exact size, if
        known; `sha256` the checksum its publisher gives; `purpose` what it is for
        (`{"kind": "dataset", "dataset_id", "key"}`); `note` the first line of its history."""
        fe.check_url(url, resolve=False)
        if expected_bytes is not None and expected_bytes > self.max_bytes:
            raise LabError(
                "download_too_large",
                f"This file is {hardware.gigabytes(expected_bytes)}, more than the {hardware.gigabytes(self.max_bytes)} a dataset may take.",
                "Choose a smaller source, or raise MODELLAB_MAX_DATASET_BYTES when starting the lab.",
                status=413,
            )
        if sha256 is not None and not (len(sha256) == 64 and all(c in "0123456789abcdef" for c in sha256.lower())):
            raise ValueError(f"{sha256!r} is not a SHA-256")
        with self._lock:
            if self._closed:
                raise LabError("downloads_closed", "The lab is stopping, so no download can start.", status=503)
            self.check_room(expected_bytes or 0)
            download_id = uuid.uuid4().hex[:12]
            name = safe_file_name(file_name, "download")
            now = _now()
            record = {
                "id": download_id, "title": title, "url": url, "purpose": purpose,
                "file_path": f"{FOLDER}/{FILES}/{download_id}/{name}",
                "state": "queued", "received_bytes": 0, "total_bytes": expected_bytes, "expected_bytes": expected_bytes,
                "sha256_expected": sha256.lower() if sha256 else None, "sha256_actual": None,
                "etag": None, "last_modified": None, "served_by": None, "served_bytes": None, "resumed_at": None,
                "attempts": 0, "next_attempt_at": None, "error": None, "refetched": False,
                "placed_at": None, "placed": None,
                "created_at": now, "order": time.time_ns(), "started_at": None, "finished_at": None, "updated_at": now, "events": [],
            }  # fmt: skip
            (self.data_dir / record["file_path"]).parent.mkdir(parents=True, exist_ok=True)
            self._event(record, "queued", note)
            self._records[download_id] = record
            self._save(record)
            self._announce(record)
            self._wake.notify_all()
            return self.to_dto(record)

    def find(self, dataset_id: str, key: str, url: str, expected_bytes: int | None) -> dict | None:
        """The newest download, not cancelled, made for `dataset_id`'s `key` from `url` at
        that size, so a dataset made again carries on with the download it began."""
        with self._lock:
            found = [
                r for r in self._records.values()
                if r["state"] != "cancelled" and r["url"] == url and r.get("expected_bytes") == expected_bytes
                and (r.get("purpose") or {}).get("dataset_id") == dataset_id and (r.get("purpose") or {}).get("key") == key
                and not (r["state"] == "completed" and r.get("placed"))
            ]  # fmt: skip
            found.sort(key=_queue_order)
            return self.to_dto(found[-1]) if found else None

    def for_dataset(self, dataset_id: str) -> list[dict]:
        """Every download made for `dataset_id`, in queue order."""
        with self._lock:
            return [self.to_dto(r) for r in sorted(self._records.values(), key=_queue_order)
                    if (r.get("purpose") or {}).get("dataset_id") == dataset_id]  # fmt: skip

    def forget_dataset(self, dataset_id: str) -> None:
        """The dataset was deleted: its unfinished downloads are cancelled (their partial
        files removed) and its finished ones whose files it never took are removed."""
        with self._lock:
            for dto in self.for_dataset(dataset_id):
                if dto["state"] in UNFINISHED:
                    self.cancel(dto["id"])
                elif dto["state"] == "completed" and not dto["placed"] and not self._claims.get(dto["id"]):
                    self.remove(dto["id"])

    def pause(self, download_id: str) -> dict:
        with self._lock:
            record = self._get(download_id)
            if record["state"] == "paused":
                return self.to_dto(record)
            if record["state"] not in ("queued", "running", "verifying"):
                raise _conflict(f"This download is {record['state'].replace('_', ' ')}, so it cannot be paused.")
            worker = self._workers.get(download_id)
            if worker is not None:
                worker.wish = "pause"
                worker.stop.set()
            record["next_attempt_at"] = None
            self._set_state(record, "paused")
            return self.to_dto(record)

    def resume(self, download_id: str) -> dict:
        with self._lock:
            record = self._get(download_id)
            if record["state"] != "paused":
                raise _conflict(f"This download is {record['state'].replace('_', ' ')}, not paused.")
            record["error"] = None
            self._set_state(record, "queued")
            return self.to_dto(record)

    def cancel(self, download_id: str) -> dict:
        """Stop a download for good and remove its partial file (only the lab's own `.part`)."""
        with self._lock:
            record = self._get(download_id)
            if record["state"] not in UNFINISHED:
                raise _conflict(f"This download is {record['state']}, so there is nothing to cancel.")
            worker = self._workers.get(download_id)
            if worker is not None:
                worker.wish = "cancel"  # it removes the partial file once its handle is closed
                worker.stop.set()
            else:
                self.part_path(record).unlink(missing_ok=True)
            record["next_attempt_at"] = None
            record["received_bytes"] = 0
            self._set_state(record, "cancelled", "Cancelled; the part downloaded was removed.")
            return self.to_dto(record)

    def retry(self, download_id: str) -> dict:
        with self._lock:
            record = self._get(download_id)
            if record["state"] != "needs_attention":
                raise _conflict(f"This download is {record['state'].replace('_', ' ')}; only one that needs attention can be retried.")
            if record.get("total_bytes") is not None:
                self.check_room(max(0, record["total_bytes"] - (_size(self.part_path(record)) or 0)))
            record.update(attempts=0, next_attempt_at=None, error=None, refetched=False)
            self._set_state(record, "queued", "Retried.")
            return self.to_dto(record)

    def remove(self, download_id: str) -> None:
        """Remove a finished download from the history, with its file if it is still in
        the downloads folder (a file moved into a dataset is the dataset's)."""
        with self._lock:
            record = self._get(download_id)
            if record["state"] not in FINISHED:
                raise _conflict("Cancel this download before removing it.")
            if download_id in self._workers:
                raise _conflict("This download is still stopping. Try again in a moment.")
            if self._claims.get(download_id):
                raise _conflict("A dataset being made is using this download.", "Wait for the dataset, or cancel it first.")
            self.part_path(record).unlink(missing_ok=True)
            if not record.get("placed"):
                self.file_path(record).unlink(missing_ok=True)
            try:
                self.file_path(record).parent.rmdir()
            except OSError:
                pass  # not empty, or already gone
            self._record_path(download_id).unlink(missing_ok=True)
            self._samples_path(download_id).unlink(missing_ok=True)
            del self._records[download_id]
            self.bus.publish({"type": "download.removed", "download_id": download_id})

    def pause_all(self) -> int:
        with self._lock:
            ids = [r["id"] for r in self._records.values() if r["state"] in ("queued", "running", "verifying")]
            for download_id in ids:
                self.pause(download_id)
            return len(ids)

    def resume_all(self) -> int:
        with self._lock:
            ids = [r["id"] for r in self._records.values() if r["state"] == "paused"]
            for download_id in ids:
                self.resume(download_id)
            return len(ids)

    def update_settings(self, changes: dict) -> dict:
        """Change the speed limit (`rate_limit_bytes_per_second`, None for none) and how
        many run at once (`concurrency`, 1 to 8); returns the settings."""
        with self._lock:
            self.settings = {**self.settings, **changes}
            _write_json(self.root / SETTINGS_FILE, self.settings)
            self.limiter.set_limit(self.settings["rate_limit_bytes_per_second"])
            self.bus.publish({"type": "downloads.settings", "settings": dict(self.settings)})
            self._wake.notify_all()
            return dict(self.settings)

    # ------------------------------------------------------------ for the dataset builds

    def claim(self, download_id: str) -> None:
        """A build is waiting for, or reading, this download: it cannot be removed meanwhile."""
        with self._lock:
            self._claims[download_id] = self._claims.get(download_id, 0) + 1

    def release(self, download_id: str) -> None:
        with self._lock:
            left = self._claims.get(download_id, 0) - 1
            if left > 0:
                self._claims[download_id] = left
            else:
                self._claims.pop(download_id, None)

    def wait(self, download_id: str, should_stop, on_update=None) -> Path:
        """Wait for the download to complete and return its file. `on_update(dto)` is
        called as it moves; a cancel raises `download_cancelled`; `should_stop()` true
        raises `fetch.FetchStopped`. A paused download, or one needing attention, is
        waited for: the person can resume or retry it."""
        while True:
            with self._lock:
                record = self._get(download_id)
                dto = self.to_dto(record)
                if record["state"] == "completed":
                    return self.file_path(record)
                if record["state"] == "cancelled":
                    raise LabError(
                        "download_cancelled",
                        f"The download of {record['title']} was cancelled.",
                        "Retry the dataset to download it again.",
                    )
                if should_stop():
                    raise fe.FetchStopped
                if on_update is not None:
                    on_update(dto)
                self._wake.wait(0.2)

    def placed(self, download_id: str, where: Path | None, how: str) -> None:
        """Record what became of a completed download's file: "moved" into a dataset
        (`where`), or "removed" once its text was read."""
        with self._lock:
            record = self._get(download_id)
            record["placed"] = how
            record["placed_at"] = None if where is None else Path(where).resolve().relative_to(self.data_dir.resolve()).as_posix()
            detail = f"Moved into {record['placed_at']}." if how == "moved" else "Removed once the dataset had read it."
            self._set_state(record, "completed", detail)
            if how == "moved":
                try:
                    self.file_path(record).parent.rmdir()
                except OSError:
                    pass

    # ------------------------------------------------------------ the queue and the transfers

    def start_scheduler(self) -> None:
        """Start running the queue (the lab's start-up calls this: downloads the person
        started and has not paused carry on)."""
        with self._lock:
            if self._thread is not None or self._closed:
                return
            self._thread = threading.Thread(target=self._schedule, name="downloads", daemon=True)
            self._thread.start()

    def _schedule(self) -> None:
        with self._lock:
            while not self._closed:
                now = time.time()
                waits = []
                free = self.settings["concurrency"] - len(self._workers)
                for record in sorted(self._records.values(), key=_queue_order):
                    if record["state"] != "queued" or record["id"] in self._workers:
                        continue
                    due = _epoch(record.get("next_attempt_at")) or 0.0
                    if due > now:
                        waits.append(due - now)
                    elif free > 0:
                        free -= 1
                        self._run_worker(record)
                self._wake.wait(min([1.0, *waits]))

    def _run_worker(self, record: dict) -> None:
        worker = _Worker()
        worker.thread = threading.Thread(target=self._work, args=(record["id"], worker), name=f"download-{record['id']}", daemon=True)
        self._workers[record["id"]] = worker
        worker.thread.start()

    def _progress(self, record: dict, received: int, total: int | None) -> None:
        with self._lock:
            record["received_bytes"] = received
            if total is not None:
                record["total_bytes"] = total
            readings = self._speed.setdefault(record["id"], deque())
            now = time.monotonic()
            readings.append((now, received))
            while len(readings) > 2 and now - readings[0][0] > SPEED_WINDOW_SECONDS:
                readings.popleft()
            self._sample(record)
            if now - self._last_save.get(record["id"], 0.0) >= SAVE_SECONDS:
                self._save(record)
            if now - self._last_publish.get(record["id"], 0.0) >= PUBLISH_SECONDS:
                self._announce(record)

    def _check_disk(self) -> None:
        free = hardware._probe(self.free_bytes, self.root)
        if free is not None and free < self.reserve_bytes:
            raise fetcher.DiskLow(
                f"The disk is nearly full ({hardware.gigabytes(free)} free; the lab always leaves "
                f"{hardware.gigabytes(self.reserve_bytes)}), so the download was stopped. The part already downloaded is kept."
            )

    def _transfer(self, record: dict, worker: _Worker) -> fetcher.Transfer:
        def remember(found: dict) -> None:
            with self._lock:
                record.update(found)
                self._save(record)

        def note(detail: str) -> None:
            with self._lock:
                self._event(record, record["state"], detail)
                self._save(record)
                self._announce(record)

        return fetcher.Transfer(
            url=record["url"],
            part=self.part_path(record),
            expected_bytes=record.get("expected_bytes"),
            max_bytes=self.max_bytes,
            should_stop=worker.stop.is_set,
            throttle=self.limiter.reserve,
            progress=lambda received, total: self._progress(record, received, total),
            remember=remember,
            note=note,
            check_disk=self._check_disk,
            etag=record.get("etag"),
            last_modified=record.get("last_modified"),
            served_by=record.get("served_by"),
            served_bytes=record.get("served_bytes"),
            rules=self.rules,
        )

    def _hash(self, record: dict, worker: _Worker, path: Path | None = None) -> str:
        """The SHA-256 of the partial file (or `path`), a block at a time. `hashlib` lets
        go of Python's lock while it hashes a large block, so a training run on another
        thread keeps its speed; the stop flag is looked at between blocks."""
        digest = hashlib.sha256()
        done = 0
        with open(path or self.part_path(record), "rb") as file:
            while block := file.read(HASH_BLOCK):
                if worker.stop.is_set():
                    raise fe.FetchStopped
                digest.update(block)
                done += len(block)
                with self._lock:
                    record["checked_bytes"] = done
                    if time.monotonic() - self._last_publish.get(record["id"], 0.0) >= PUBLISH_SECONDS:
                        self._announce(record)
        return digest.hexdigest()

    def _in_place_and_whole(self, record: dict, worker: _Worker, final: Path) -> bool:
        """Whether the file already at its final name is this download, whole: its size
        and checksum (where they are known) are the ones expected."""
        expected = record.get("expected_bytes")
        if expected is not None and final.stat().st_size != expected:
            return False
        with self._lock:
            self._set_state(record, "verifying", "The file was already in place when the lab stopped; it is checked again.")
        sha256 = self._hash(record, worker, final)
        if record.get("sha256_expected") and sha256 != record["sha256_expected"]:
            return False
        record["sha256_actual"] = sha256
        return True

    def _fetch_and_check(self, record: dict, worker: _Worker) -> None:
        """Fetch until whole, then check the size and checksum; a file that fails a check
        is deleted and fetched once more from the start, then given up on."""
        for round_ in range(2):
            fetcher.run(self._transfer(record, worker))
            with self._lock:
                if worker.stop.is_set():
                    raise fe.FetchStopped
                record["checked_bytes"] = 0
                self._set_state(record, "verifying")
            size = _size(self.part_path(record)) or 0
            expected = record.get("expected_bytes")
            sha256 = self._hash(record, worker)
            problem = None
            if expected is not None and size != expected:
                problem = ("size_mismatch", f"The downloaded file is {size:,} bytes, not the {expected:,} expected")
            elif record.get("sha256_expected") and sha256 != record["sha256_expected"]:
                problem = ("checksum_mismatch", "The downloaded file did not match its published checksum")
            with self._lock:
                record["sha256_actual"] = sha256
                if problem is None:
                    return
                # Nothing of a file that failed its check is kept or continued from.
                self.part_path(record).unlink(missing_ok=True)
                record.update(received_bytes=0, etag=None, last_modified=None, served_by=None, served_bytes=None)
                if round_ == 0 and not record.get("refetched"):
                    record["refetched"] = True
                    self._set_state(record, "running", f"{problem[1]}, so it was deleted and is downloaded again from the start.")
                    continue
            raise fetcher.Attention(
                problem[0],
                f"{problem[1]}, twice: it was damaged on the way, or changed at its source. It has been deleted and nothing was kept.",
                "Try again later; if it fails again, the source may have changed.",
            )

    def _work(self, download_id: str, worker: _Worker) -> None:
        """One run of a download, on its own thread, to completed, a wait before trying
        again, needing attention, or stopped as the person (or the lab stopping) asked."""
        outcome: tuple = ("stopped",)
        with self._lock:
            record = self._records[download_id]
            started_with = record["received_bytes"]
            if worker.stop.is_set():  # paused or cancelled before it began
                self._workers.pop(download_id, None)
                self._finish(record, worker, outcome, started_with)
                return
            if record.get("started_at") is None:
                record["started_at"] = _now()
            record["next_attempt_at"] = None
            self._speed[download_id] = deque()
            self._set_state(record, "running")
            self._sample(record, force=True)
        try:
            part, final = self.part_path(record), self.file_path(record)
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                # Put in place, but the lab stopped before it said so: checked again where it is.
                if not part.exists() and self._in_place_and_whole(record, worker, final):
                    outcome = ("completed",)
                    return
                raise fetcher.Attention("file_exists", f"A file is already at {record['file_path']}; the lab will not overwrite it.")
            total = record.get("total_bytes")
            if total is not None:
                free = hardware._probe(self.free_bytes, self.root)
                needed = max(0, total - (_size(part) or 0))
                if free is not None and free - needed < self.reserve_bytes:
                    raise fetcher.DiskLow(
                        f"There is not room to carry on: {hardware.gigabytes(needed)} more is needed and the disk has "
                        f"{hardware.gigabytes(free)} free, of which the lab always leaves {hardware.gigabytes(self.reserve_bytes)}."
                    )
            self._fetch_and_check(record, worker)
            with self._lock:
                if worker.stop.is_set():
                    raise fe.FetchStopped
                os.replace(part, final)
                outcome = ("completed",)
        except fe.FetchStopped:
            outcome = ("stopped",)
        except fetcher.Retry as error:
            outcome = ("retry", str(error))
        except fetcher.Attention as error:
            outcome = ("attention", {"code": error.code, "message": error.message, "hint": error.hint})
        except OSError as error:
            if fetcher.is_disk_full(error):
                outcome = ("attention", {"code": "disk_low", "message": "The disk is full, so the download was stopped. The part already downloaded is kept.",
                                         "hint": "Free some space, then choose Retry."})  # fmt: skip
            else:
                outcome = ("attention", {"code": "download_failed", "message": f"Writing the download failed: {error.strerror or error}.",
                                         "hint": "Check that the lab may write to its data folder, then choose Retry."})  # fmt: skip
        except Exception as error:  # kept on the record for the person to see
            logger.exception("Download %s failed", download_id)
            outcome = ("attention", {"code": "download_failed", "message": f"The download failed ({type(error).__name__}).",
                                     "hint": "Choose Retry; if it fails again, the lab's log has the details."})  # fmt: skip
        finally:
            with self._lock:
                self._workers.pop(download_id, None)
                self._finish(record, worker, outcome, started_with)

    def _finish(self, record: dict, worker: _Worker, outcome: tuple, started_with: int) -> None:
        """Say how a run ended; call with the lock held."""
        self._speed.pop(record["id"], None)
        self._sample(record, force=True)
        if outcome[0] == "completed":
            record.update(error=None, attempts=0, received_bytes=record.get("total_bytes") or record["received_bytes"])
            record["total_bytes"] = record["received_bytes"]
            self._set_state(record, "completed")
            return
        if worker.wish == "cancel":
            self.part_path(record).unlink(missing_ok=True)
            self._save(record)
            return
        if worker.wish in ("pause", "shutdown") or outcome[0] == "stopped":
            self._save(record)  # its state was set by whoever stopped it; "running" at shutdown resumes next start
            self._announce(record)
            return
        if outcome[0] == "retry":
            # Attempts count failures in a row: one that brought bytes in starts the count again.
            record["attempts"] = 1 if record["received_bytes"] > started_with else record.get("attempts", 0) + 1
            if record["attempts"] >= self.attempts:
                record["error"] = {
                    "code": "gave_up",
                    "message": f"{outcome[1]} After {record['attempts']} attempts in a row the lab has stopped trying for now.",
                    "hint": "Check the connection, then choose Retry; the part already downloaded is kept.",
                }
                self._set_state(record, "needs_attention", record["error"]["message"])
                return
            wait = min(self.backoff_longest, self.backoff_first * 2 ** (record["attempts"] - 1))
            record["next_attempt_at"] = _iso(time.time() + wait)
            record["error"] = {"code": "retrying", "message": outcome[1], "hint": None}
            self._set_state(record, "queued", f"{outcome[1]} Trying again in {wait:g} s.")
            return
        record["error"] = outcome[1]
        self._set_state(record, "needs_attention", outcome[1]["message"])

    def close(self, timeout: float = 2.0) -> None:
        """The lab is stopping: stop every transfer where it is (each carries on at the
        next start) and the queue, waiting up to `timeout` for them."""
        with self._lock:
            self._closed = True
            workers = list(self._workers.values())
            for worker in workers:
                worker.wish = worker.wish or "shutdown"
                worker.stop.set()
            self._wake.notify_all()
        deadline = time.monotonic() + timeout
        for worker in workers:
            if worker.thread is not None:
                worker.thread.join(max(0.0, deadline - time.monotonic()))
        if self._thread is not None:
            self._thread.join(max(0.0, deadline - time.monotonic()))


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


# ---------------------------------------------------------------- one service per data folder

_services: dict[Path, DownloadService] = {}
_services_lock = threading.Lock()


def open_service(data_dir: Path, bus=None, **options) -> DownloadService:
    """The download manager for `data_dir`, made afresh (an earlier one is closed): the
    lab's start-up calls this, then `start_scheduler` once it is serving."""
    key = Path(data_dir).resolve()
    with _services_lock:
        old = _services.pop(key, None)
    if old is not None:
        old.close()
    service = DownloadService(data_dir, bus, **options)
    with _services_lock:
        _services[key] = service
    return service


def service_for(data_dir: Path) -> DownloadService:
    """The download manager for `data_dir`, running; made (and started) if there is none
    yet, as for a dataset built without the web app (a test, say)."""
    key = Path(data_dir).resolve()
    with _services_lock:
        service = _services.get(key)
    if service is None:
        service = open_service(data_dir)
    service.start_scheduler()
    return service


def close_service(data_dir: Path, timeout: float = 2.0) -> None:
    """Stop and forget the download manager for `data_dir`, if there is one."""
    with _services_lock:
        service = _services.pop(Path(data_dir).resolve(), None)
    if service is not None:
        service.close(timeout)
