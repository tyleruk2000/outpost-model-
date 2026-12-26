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

The records, their persistence and the views of them (`to_dto`, the lists, `detail`,
`plan`, the samples) are in `records.py`; this module starts and controls downloads, runs
the queue and the transfers, and moves records between states.
"""

import logging
import re
import threading
import time
import uuid
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from modellab import hardware
from modellab.catalogue import owner as catalogue_owner
from modellab.datasets import fetch as fe
from modellab.datasets.sources import max_dataset_bytes, safe_file_name
from modellab.downloads import fetcher
from modellab.downloads.records import (  # noqa: F401 - FOLDER and the states are this module's API too
    ATTEMPTS,
    BACKOFF_FIRST_SECONDS,
    BACKOFF_LONGEST_SECONDS,
    DISK_RESERVE_BYTES,
    FILES,
    FINISHED,
    FOLDER,
    HASH_BLOCK,
    IN_PROGRESS,
    MAX_CONCURRENCY,
    MIN_RATE_LIMIT,
    PART_SUFFIX,
    PUBLISH_SECONDS,
    QUARANTINED,
    SAVE_SECONDS,
    SETTINGS_FILE,
    SPEED_WINDOW_SECONDS,
    STATES,
    UNFINISHED,
    DownloadRecords,
    UnsafeFile,
    _epoch,
    _iso,
    _now,
    _queue_order,
    speed_history,
    thin,
)
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError

logger = logging.getLogger(__name__)
_ID_FORM = re.compile(r"[0-9a-f]{12}")


class RateLimiter:
    """One speed limit shared by every transfer: each asks before passing bytes, and is
    told how long to wait first. At most a quarter of a second's worth may go at once."""

    BURST_SECONDS = 0.25

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit
        self.generation = 0  # counts changes of the limit, so a wait under the old one can end early
        self._lock = threading.Lock()
        self._free_at = time.monotonic()

    def set_limit(self, limit: int | None) -> None:
        with self._lock:
            self.limit = limit
            self.generation += 1
            self._free_at = time.monotonic()

    def reserve(self, count: int) -> float:
        """Seconds to wait before passing `count` bytes (0 with no limit)."""
        with self._lock:
            if not self.limit:
                return 0.0
            now = time.monotonic()
            self._free_at = max(self._free_at, now - self.BURST_SECONDS) + count / self.limit
            return max(0.0, self._free_at - now - self.BURST_SECONDS)


TOTAL_ATTEMPTS = 50  # failed attempts in all, progress or not, before a download stops trying by itself
RESERVE_SECONDS = 5.0  # how often a transfer works out again the free disk it must leave


@dataclass
class _Worker:
    stop: threading.Event = field(default_factory=threading.Event)
    wish: str | None = None  # "pause", "cancel" or "shutdown": why it was stopped
    reserve: int = 0  # the free disk this run leaves, worked out as it starts and every `RESERVE_SECONDS`
    reserve_at: float = 0.0
    thread: threading.Thread | None = None
    checked_file: CompletedFile | None = None


def _unsafe_error(error: UnsafeFile) -> dict:
    return {"code": "unsafe_file", "message": f"This download's {error}, so the lab will not read or write it.",
            "hint": "Cancel the download; the lab writes only plain files in its own folder."}  # fmt: skip


def _conflict(message: str, hint: str | None = None) -> LabError:
    return LabError("download_conflict", message, hint, status=409)



class DownloadService(DownloadRecords):
    """Every download of one data folder: their records (`DownloadRecords`), their
    transfers and the queue.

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
        checkpoint_bytes=None,
    ) -> None:
        # One checkpoint's size for the run training now, or else the first queued (the
        # training worker's `checkpoint_bytes_ahead`), or None: see `reserve`.
        self.checkpoint_bytes = checkpoint_bytes or (lambda: None)
        # Each left out is this module's value when the service is made (tests change them).
        self.rules = rules or fetcher.DOWNLOAD_RULES
        self.backoff_first = BACKOFF_FIRST_SECONDS if backoff_first is None else backoff_first
        self.backoff_longest = BACKOFF_LONGEST_SECONDS if backoff_longest is None else backoff_longest
        self.max_bytes = max_bytes if max_bytes is not None else max_dataset_bytes()
        super().__init__(
            data_dir,
            bus,
            attempts or ATTEMPTS,
            DISK_RESERVE_BYTES if reserve_bytes is None else reserve_bytes,
            free_bytes or hardware._disk_free,
        )
        self._claims: dict[str, int] = {}
        self._host = catalogue_owner.current(data_dir)
        self._closed = False
        self._thread: threading.Thread | None = None
        self.limiter = RateLimiter(self.settings["rate_limit_bytes_per_second"])

    # ------------------------------------------------------------ starting and controlling

    @property
    def active_count(self) -> int:
        """Count pending transfers and workers that still have work to settle."""
        with self._lock:
            pending = {record["id"] for record in self._records.values()
                       if record["state"] in ("queued", "running", "verifying")}
            return len(pending | self._workers.keys())

    def reserve(self) -> int:
        """The free disk downloads (and dataset builds) always leave: `reserve_bytes`
        (1 GB), or three checkpoints of the run training now (or first in the queue) if
        that is more, so a download never pushes a run into its low-disk stop
        (`hardware.LowDiskGuard`, which stops a run below two)."""
        try:
            checkpoint = self.checkpoint_bytes()
        except Exception:  # an estimate that cannot be made is no reason to refuse a download
            logger.exception("Could not tell the size of a checkpoint")
            checkpoint = None
        return max(self.reserve_bytes, hardware.WARN_CHECKPOINTS * checkpoint if checkpoint else 0)

    def pending_bytes(self, except_id: str | None = None, except_dataset: str | None = None, location_id: str = "local", *, device: int | None = None) -> int:
        """What the downloads under way have still to write: every unfinished one but
        `except_id`, and but those made for `except_dataset` (counted by its build)."""
        local_device = self.local_payload_device
        if device is None:
            device = local_device if location_id == "local" else self._destination_device(location_id)
        with self._lock:
            return sum(
                max(0, r["total_bytes"] - r["received_bytes"])
                for r in self._records.values()
                if r["state"] in UNFINISHED and r["id"] != except_id and r.get("total_bytes") is not None
                and self._record_device(r, local_device) in (device, None)
                and (except_dataset is None or (r.get("purpose") or {}).get("dataset_id") != except_dataset)
            )  # fmt: skip

    def check_room(self, needed: int, except_id: str | None = None, location_id: str = "local") -> None:
        """Refuse, with the numbers, `needed` more bytes on the disk that, with what the
        other downloads under way still have to write, would leave less than the reserve
        free (`disk_low`, 507)."""
        free = self._destination_free(location_id)
        reserve, pending = self.reserve(), self.pending_bytes(except_id, location_id=location_id)
        if free is not None and free - needed - pending < reserve:
            others = f" (and {hardware.gigabytes(pending)} for the downloads already under way)" if pending else ""
            raise LabError(
                "disk_low",
                f"There is not room for this: it needs {hardware.gigabytes(needed)} more{others}, and the disk has "
                f"{hardware.gigabytes(free)} free, of which the lab always leaves {hardware.gigabytes(reserve)}.",
                "Free some space on the selected download drive, or choose a smaller source.",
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
        limit_bytes: int | None = None,
        location_id: str | None = None,
    ) -> dict:
        """Queue a new download of `url` (checked for its form now, and looked up and
        checked on every request); returns it. `expected_bytes` is its exact size, if
        known; `sha256` the checksum its publisher gives; `purpose` what it is for
        (`{"kind": "dataset", "dataset_id", "key"}`); `note` the first line of its history;
        `limit_bytes` the most a file of no stated size may be (by default the per-dataset cap)."""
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
        from modellab.locations import reserve_locations

        with self._lock, ExitStack() as stack:
            if self._closed:
                raise LabError("downloads_closed", "The lab is stopping, so no download can start.", status=503)
            lid = location_id or self.settings.get("download_location_id", "local")
            stack.enter_context(reserve_locations(self.data_dir, lid))
            self.check_room(expected_bytes or 0, location_id=lid)
            limit = min(self.max_bytes, limit_bytes) if limit_bytes is not None else self.max_bytes
            download_id = uuid.uuid4().hex[:12]
            name = safe_file_name(file_name, "download")
            now = _now()
            record = {
                "id": download_id, "title": title, "url": url, "purpose": purpose,
                "file_name": name, "file_path": self._file_key(lid, download_id, name),
                "state": "queued", "received_bytes": 0, "total_bytes": expected_bytes, "expected_bytes": expected_bytes,
                "sha256_expected": sha256.lower() if sha256 else None, "sha256_actual": None,
                "etag": None, "last_modified": None, "served_by": None, "served_bytes": None, "resumed_at": None,
                "attempts": 0, "next_attempt_at": None, "error": None, "refetched": False,
                "placed_at": None, "placed": None, "limit_bytes": limit, "attempts_made": 0, "best_bytes": 0,
                "created_at": now, "order": time.time_ns(), "started_at": None, "finished_at": None, "updated_at": now, "events": [],
            }  # fmt: skip
            if lid != "local":
                from modellab.locations import location_status
                where = location_status(self.data_dir, lid)
                record.update(location_id=lid, location_path=where["path"], location_name=where["name"])
            with self._own(record, create=True):
                pass  # the download's own folder, made now
            self._event(record, "queued", note)
            self._records[download_id] = record
            self._save(record)
            self._announce(record)
            self._wake.notify_all()
            return self.to_dto(record)

    def find(self, dataset_id: str, key: str, url: str, expected_bytes: int | None, sha256: str | None = None) -> dict | None:
        """An unfinished transfer must have the requested verification target. A completed
        one can satisfy a newly supplied checksum if its measured digest matches."""
        digest = sha256.lower() if sha256 else None

        def compatible(record: dict) -> bool:
            if record["state"] == "completed":
                # wait() checks the file against the identity or digest recorded at completion.
                return not record.get("placed") and (digest is None or record.get("sha256_actual") == digest)
            return record["state"] != "cancelled" and record.get("sha256_expected") == digest

        with self._lock:
            found = [
                r for r in self._records.values()
                if r["url"] == url and r.get("expected_bytes") == expected_bytes
                and (r.get("purpose") or {}).get("dataset_id") == dataset_id and (r.get("purpose") or {}).get("key") == key
                and compatible(r)
            ]  # fmt: skip
            found.sort(key=_queue_order)
            return self.to_dto(found[-1]) if found else None

    def find_hub_file(self, url: str, expected_bytes: int, sha256: str | None = None) -> dict | None:
        """A Hub split's Parquet file the Downloads page fetched (`hub_routes.start`) that a
        dataset may read where it is instead of fetching it again (lab-52o): completed, not
        placed, at exactly `url` (which names the conversion's commit) and `expected_bytes`,
        and checked against the SHA-256 its plan named (`sha256_expected`, measured equal on
        arrival). A file whose plan named no SHA-256 is never offered. `sha256`, when the
        build knows the Hub's own, must be that one too. `wait` checks the bytes again."""
        digest = sha256.lower() if sha256 else None
        with self._lock:
            found = [
                r for r in self._records.values()
                if (r.get("purpose") or {}).get("kind") == "hub_split" and r["state"] == "completed" and not r.get("placed")
                and r["url"] == url and r.get("expected_bytes") == expected_bytes
                and r.get("sha256_expected") and r.get("sha256_actual") == r["sha256_expected"]
                and (digest is None or r["sha256_expected"] == digest)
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
            if record.get("location_id", "local") != "local":
                with self._own(record):
                    pass
            record["error"] = None
            self._set_state(record, "queued")
            return self.to_dto(record)

    def cancel(self, download_id: str) -> dict:
        """Stop a download for good and remove its partial file (only the lab's own `.part`)."""
        with self._lock:
            record = self._get(download_id)
            if record["state"] not in UNFINISHED:
                raise _conflict(f"This download is {record['state']}, so there is nothing to cancel.")
            if record.get("location_id", "local") != "local":
                with self._own(record):
                    pass
            worker = self._workers.get(download_id)
            if worker is not None:
                worker.wish = "cancel"  # it removes the partial file once its handle is closed
                worker.stop.set()
            else:
                # Its own files only, in its own folder: the part, and a file in place not yet said to be.
                self._remove(record, self.part_path(record))
                self._remove(record, self.file_path(record))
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
                try:
                    held = self.own_size(record, self.part_path(record)) or 0
                except UnsafeFile as error:
                    raise LabError("unsafe_file", _unsafe_error(error)["message"], _unsafe_error(error)["hint"], status=409) from None
                self.check_room(max(0, record["total_bytes"] - held), download_id, record.get("location_id", "local"))
            record.update(attempts=0, attempts_made=0, best_bytes=0, next_attempt_at=None, error=None, refetched=False)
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
            self._remove(record, self.part_path(record))
            if not record.get("placed"):
                self._remove(record, self.file_path(record))
            self._remove_folder_if_empty(record)
            with self._root() as root:
                root.unlink(self._record_name(download_id))
                root.unlink(self._samples_name(download_id))
            del self._records[download_id]
            self.bus.publish({"type": "download.removed", "download_id": download_id})

    def remove_set_aside(self, record_id: str) -> None:
        """Remove a record set aside at start-up (`set_aside`): for an id of the lab's own
        form, first the download's own folder `files/<id>/` (a link there removed as a
        link; nothing it leads to touched), then the record and its reason. Refused for an
        id that is not listed, or that a live download has."""
        with self._lock:
            if record_id not in {entry["id"] for entry in self.set_aside()}:
                raise LabError("download_not_found", f"No record set aside is called {record_id!r}.", status=404)
            if record_id in self._records:
                raise _conflict(f"A download in use has the id {record_id!r}; only the record set aside could be removed.",
                                "Remove that download first, from the history.")  # fmt: skip
            with self._root() as root:
                if _ID_FORM.fullmatch(record_id):
                    # Its folder first: if that fails, the record stays listed, to be tried again.
                    with self._payload_root("local") as files:
                        files.remove_folder(record_id)
                for name in (record_id + QUARANTINED, record_id + ".json" + QUARANTINED, record_id + QUARANTINED + ".reason"):
                    root.unlink(name)
            self.bus.publish({"type": "download.removed", "download_id": record_id})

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
            if "download_location_id" in changes:
                lid = changes["download_location_id"]
                if lid != "local":
                    from modellab.locations import location_root
                    with location_root(self.data_dir, lid):
                        pass
            self.settings = {**self.settings, **changes}
            self._write_settings()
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

    def wait(self, download_id: str, should_stop, on_update=None) -> CompletedFile:
        """Wait for the download to complete and return its file. `on_update(dto)` is
        called as it moves; a cancel raises `download_cancelled`; `should_stop()` true
        raises `fetch.FetchStopped`. A paused download, or one needing attention, is
        waited for: the person can resume or retry it."""
        while True:
            with self._lock:
                record = self._get(download_id)
                dto = self.to_dto(record)
                if record["state"] == "completed":
                    try:
                        with self._own(record) as own:
                            completed = CompletedFile.capture(own, record["file_name"])
                        if completed.identity == record.get("verified_identity"):
                            return completed
                        break
                    except UnsafeFile as error:
                        raise LabError("unsafe_file", _unsafe_error(error)["message"], _unsafe_error(error)["hint"], status=409) from None
                    except FileNotFoundError:
                        raise LabError("download_missing", f"The downloaded file of {record['title']} is no longer there.",
                                       "Retry the dataset to download it again.") from None  # fmt: skip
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

        # Older records have no descriptor identity. A copied data folder can have
        # a new one too. Verify those bytes against the recorded digest outside the
        # service lock so other transfers, cancellation and progress keep working.
        def check_stop(_size: int) -> None:
            if should_stop():
                raise fe.FetchStopped

        if completed.size != record["received_bytes"] or completed.size > self.max_bytes:
            raise LabError("source_changed", "The completed download no longer has its recorded size.",
                           "Remove it from Downloads and retry the dataset.")
        expected = record.get("sha256_actual") or record.get("sha256_expected")
        if not expected or completed.sha256(HASH_BLOCK, check_stop) != expected:
            raise LabError("source_changed", "The completed download no longer matches its recorded checksum.",
                           "Remove it from Downloads and retry the dataset.")
        with self._lock:
            record = self._get(download_id)
            if record["state"] != "completed" or record.get("placed"):
                raise LabError("download_missing", "The download is no longer available for this dataset.",
                               "Retry the dataset to download it again.")
            record["verified_identity"] = completed.identity
            self._save(record)
        return completed

    def move_into(self, download_id: str, target: Path, completed: CompletedFile) -> None:
        """Move a completed download's file to `target`, a dataset's own folder in the data
        folder (on the same file system: a rename, by the folder's descriptor), and record it."""
        with self._lock:
            record = self._get(download_id)
            with self._own(record) as own:
                own.move_out(record["file_name"], target, completed)
            self.placed(download_id, target, "moved")

    @contextmanager
    def placing_files(self):
        """Publish the dataset and its download records before serving another download operation."""
        with self._lock:
            yield

    def drop_file(self, download_id: str, completed: CompletedFile) -> None:
        """Retire a Hub file after ready metadata is durable. The journal closes either
        interruption window: the file still exists, or its removal has been recorded."""
        with self._lock:
            record = self._get(download_id)
            with self._own(record) as own:
                completed.check(own.lstat(record["file_name"]))
                try:
                    self.placed(download_id, None, "removed")
                    own.unlink(record["file_name"])
                except OSError:
                    if own.lstat(record["file_name"]) is not None:
                        self._clear_placement(record)
                    raise
                own.fsync(strict=True)

    def _clear_placement(self, record: dict) -> None:
        """Save the returned file as available for the next build."""
        record = {**record, "placed": None, "placed_at": None}
        self._event(record, "completed", "Kept in Downloads.")
        self._save(record, durable=True)
        self._records[record["id"]] = record
        self._announce(record)

    def recover_placement(self, dataset_id: str, download_id: str, ready: bool) -> None:
        """Reconcile a journal entry with this dataset's own verified download.
        All names come from the registered record and its original source position.
        A renamed or copied file is checked against the transfer's checksum."""
        with self._lock:
            record = self._records.get(download_id)
            if record is None and ready:
                return  # a completed history entry may already have been removed
            purpose = (record or {}).get("purpose") or {}
            index = purpose.get("source")
            if (not record or record["state"] != "completed" or purpose.get("kind") != "dataset"
                    or purpose.get("dataset_id") != dataset_id or type(index) is not int or index < 0):
                raise UnsafeFile("The download does not belong to this dataset publication")
            if record.get("location_id", "local") != "local":
                # This file stays in its chosen Downloads folder through commit and rollback.
                return
            file_name = record["file_name"]
            retained = purpose.get("key") == f"source {index}"
            if ready == retained:
                if ready:
                    self._remove_folder_if_empty(record)
                return  # URL files move before the commit; Hub files are retired after it
            with self._own(record, create=True) as own:
                if ready:
                    if own.lstat(file_name) is None and record.get("placed") == "removed":
                        return
                    checked = CompletedFile.capture(own, file_name)
                    if checked.identity != record.get("verified_identity"):
                        self._check_placement_digest(record, checked)
                    self.drop_file(download_id, checked)
                    return
                sources = self.data_dir.resolve() / "datasets" / dataset_id / "sources"
                target = f"{index + 1}-{file_name}"
                try:
                    with Folder.registered(sources) as kept:
                        checked = CompletedFile.capture(kept, target)
                except FileNotFoundError:
                    # The process stopped before this rename, or after reversing it.
                    if record.get("placed"):
                        self._check_placement_digest(record, CompletedFile.capture(own, file_name))
                        self._clear_placement(record)
                    return
                if own.lstat(file_name) is not None:
                    raise UnsafeFile(f"Both the download and dataset have a file for {file_name}; both have been kept")
                self._check_placement_digest(record, checked)
                with Folder.registered(sources) as kept:
                    kept.move_out(target, own.path / file_name, checked)
                with self._payload_root("local") as files:
                    files.fsync(strict=True)  # the restored download's directory may have been recreated
                # A failed save may already have replaced the record on disk.
                self._clear_placement(record)

    def _check_placement_digest(self, record: dict, completed: CompletedFile) -> None:
        digest = record.get("sha256_actual")
        if (not digest or completed.size != record["received_bytes"] or completed.size > self.max_bytes
                or completed.sha256(HASH_BLOCK, lambda _: None) != digest):
            raise UnsafeFile("The file in the interrupted dataset no longer matches its download")

    def placed(self, download_id: str, where: Path | None, how: str) -> None:
        """Record what became of a completed download's file: "moved" into a dataset
        (`where`), or "removed" once its text was read."""
        with self._lock:
            record = self._get(download_id)
            if how == record.get("placed"):
                return
            record = dict(record)
            record["placed"] = how
            record["placed_at"] = None if where is None else Path(where).relative_to(self.data_dir.resolve()).as_posix()
            detail = f"Moved into {record['placed_at']}." if how == "moved" else "Removed once the dataset had read it."
            self._set_state(record, "completed", detail, durable=True)
            self._records[download_id] = record

    # ------------------------------------------------------------ the queue and the transfers

    def start_scheduler(self) -> None:
        """Start running the queue (the lab's start-up calls this: downloads the person
        started and has not paused carry on)."""
        with self._lock:
            if self._thread is not None or self._closed:
                return
            self._thread = threading.Thread(target=self._schedule, name="downloads", daemon=True)
            try:
                self._thread.start()
            except BaseException:
                self._thread = None
                raise

    def _schedule(self) -> None:
        with self._lock:
            while not self._closed:
                waits = [1.0]
                try:
                    if self._host is None:
                        self._admit(waits)
                    else:
                        with self._host.active():
                            self._admit(waits)
                except LabError as error:
                    if error.code not in {"retention_closed", "retention_unavailable"}:
                        logger.exception("The download queue met an unexpected error; it carries on")
                except Exception:  # whatever went wrong, the queue carries on for the others
                    logger.exception("The download queue met an unexpected error; it carries on")
                self._wake.wait(min(waits))

    def _admit(self, waits: list[float]) -> None:
        """Start what is due, in order, up to the slots free; call with the lock held. A
        record that cannot be ordered or started needs attention, and the rest go on."""
        now = time.time()
        free = self.settings["concurrency"] - len(self._workers)
        # Only what waits is put in order: the history, however long, is passed over.
        waiting = [r for r in self._records.values() if r["state"] == "queued" and r["id"] not in self._workers]
        try:
            waiting.sort(key=_queue_order)
        except TypeError:
            logger.exception("Downloads could not be put in order; they are taken as they are")
        for record in waiting:
            try:
                due = _epoch(record.get("next_attempt_at")) or 0.0
                if due > now:
                    waits.append(due - now)
                elif free > 0:
                    free -= 1
                    self._run_worker(record)
            except Exception:
                logger.exception("Download %s could not be started", record.get("id"))
                record["error"] = {"code": "record_damaged", "message": "This download's record could not be used to start it.",
                                   "hint": "Cancel it and make the dataset again."}  # fmt: skip
                try:
                    self._set_state(record, "needs_attention", record["error"]["message"])
                except Exception:
                    logger.exception("Download %s could not be marked as needing attention", record.get("id"))
                    record["state"] = "needs_attention"

    def _run_worker(self, record: dict) -> None:
        worker = _Worker()
        worker.thread = threading.Thread(target=self._work, args=(record["id"], worker), name=f"download-{record['id']}", daemon=True)
        self._workers[record["id"]] = worker
        try:
            catalogue_owner.start_thread(worker.thread, host=self._host)
        except BaseException:
            self._workers.pop(record["id"], None)
            raise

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

    def _check_disk(self, worker: _Worker, location_id: str = "local") -> None:
        """Every 8 MB written: the free disk against the reserve, which is worked out again
        every few seconds, so a run queued after the download began is protected too."""
        if time.monotonic() - worker.reserve_at >= RESERVE_SECONDS:
            worker.reserve, worker.reserve_at = self.reserve(), time.monotonic()
        reserve = worker.reserve
        free = self._destination_free(location_id)
        if free is not None and free < reserve:
            raise fetcher.DiskLow(
                f"The disk is nearly full ({hardware.gigabytes(free)} free; the lab always leaves "
                f"{hardware.gigabytes(reserve)}), so the download was stopped. The part already downloaded is kept."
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
            # The download's own limit (0 means nothing may be taken), else the per-dataset cap.
            max_bytes=self.max_bytes if record.get("limit_bytes") is None else min(record["limit_bytes"], self.max_bytes),
            open_part=lambda append: self.open_own(record, self.part_path(record), "ab" if append else "wb"),
            part_size=lambda: self.own_size(record, self.part_path(record)) or 0,
            should_stop=worker.stop.is_set,
            throttle=self.limiter.reserve,
            progress=lambda received, total: self._progress(record, received, total),
            remember=remember,
            note=note,
            check_disk=lambda: self._check_disk(worker, record.get("location_id", "local")),
            discard=lambda: self._remove(record, self.part_path(record)),
            limit_generation=lambda: self.limiter.generation,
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
        with self._own(record) as own:
            name = self._name_of(record, path or self.part_path(record))
            completed = CompletedFile.capture(own, name)
        done = 0

        def update(size: int) -> None:
            nonlocal done
            if worker.stop.is_set():
                raise fe.FetchStopped
            done += size
            with self._lock:
                record["checked_bytes"] = done
                if time.monotonic() - self._last_publish.get(record["id"], 0.0) >= PUBLISH_SECONDS:
                    self._announce(record)

        digest = completed.sha256(HASH_BLOCK, update)
        worker.checked_file = completed
        return digest

    def _advance(self, record: dict, worker: _Worker, expect: tuple, state: str, detail: str | None = None) -> None:
        """Move `record` to `state` for its worker: only while the worker has not been
        stopped and the record is still in one of the states `expect`ed, all under the
        lock. Otherwise the person paused or cancelled it meanwhile (or the lab is
        stopping), whose state stands: `fetch.FetchStopped` is raised and the worker
        winds down without another step, and without another request."""
        with self._lock:
            if worker.stop.is_set() or record["state"] not in expect:
                raise fe.FetchStopped
            self._set_state(record, state, detail)

    def _in_place_and_whole(self, record: dict, worker: _Worker, final: Path) -> bool:
        """Whether the file already at its final name is this download, whole: its size
        and checksum (where they are known) are the ones expected."""
        expected = record.get("expected_bytes")
        if expected is not None and self.own_size(record, final) != expected:
            return False
        self._advance(record, worker, ("running",), "verifying", "The file was already in place when the lab stopped; it is checked again.")
        sha256 = self._hash(record, worker, final)
        if record.get("sha256_expected") and sha256 != record["sha256_expected"]:
            return False
        record["sha256_actual"] = sha256
        record["verified_identity"] = worker.checked_file.identity
        return True

    def _fetch_and_check(self, record: dict, worker: _Worker) -> None:
        """Fetch until whole, then check the size and checksum; a file that fails a check
        is deleted and fetched once more from the start, then given up on."""
        for round_ in range(2):
            fetcher.run(self._transfer(record, worker))
            with self._lock:
                record["checked_bytes"] = 0
            self._advance(record, worker, ("running",), "verifying")
            size = self.own_size(record, self.part_path(record)) or 0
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
                self._remove(record, self.part_path(record))
                record.update(received_bytes=0, etag=None, last_modified=None, served_by=None, served_bytes=None)
                if round_ == 0 and not record.get("refetched"):
                    record["refetched"] = True
                    self._advance(record, worker, ("verifying",), "running",
                                  f"{problem[1]}, so it was deleted and is downloaded again from the start.")  # fmt: skip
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
            try:
                started_with = self.own_size(record, self.part_path(record)) or 0
            except UnsafeFile as error:  # made a link since the lab started: never followed
                self._workers.pop(download_id, None)
                self._finish(record, worker, ("attention", _unsafe_error(error)), 0)
                return
            if worker.stop.is_set() or record["state"] != "queued":  # paused or cancelled before it began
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
            with self._own(record, create=True):
                pass  # its own folder, made if it went missing
            if self.own_size(record, final) is not None:  # refuses a link or anything but a plain file
                # Put in place, but the lab stopped before it said so: checked again where it is.
                if self.own_size(record, part) is None and self._in_place_and_whole(record, worker, final):
                    outcome = ("completed",)
                    return
                raise fetcher.Attention("file_exists", f"A file is already at {record['file_path']}; the lab will not overwrite it.")
            total = record.get("total_bytes")
            needed = max(0, total - (self.own_size(record, part) or 0)) if total is not None else 0
            reserve = self.reserve()
            lid = record.get("location_id", "local")
            if lid != "local" and record["received_bytes"] and self.own_size(record, part) is None:
                raise LabError("download_missing", "The saved partial file is missing.",
                               "Restore the original partial file and choose Retry.", 409)
            free = self._destination_free(lid)
            pending = self.pending_bytes(record["id"], location_id=lid)
            if free is not None and free - needed - pending < reserve:
                raise fetcher.DiskLow(
                    f"There is not room to carry on: {hardware.gigabytes(needed)} more is needed (and "
                    f"{hardware.gigabytes(pending)} for the other downloads under way), and the disk has "
                    f"{hardware.gigabytes(free)} free, of which the lab leaves {hardware.gigabytes(reserve)}."
                )
            worker.reserve, worker.reserve_at = reserve, time.monotonic()
            self._fetch_and_check(record, worker)
            self._durable(record, self.part_path(record))  # on the disk itself before it takes its final name
            with self._lock:
                if worker.stop.is_set() or record["state"] != "verifying":
                    raise fe.FetchStopped
                completed = self._rename_into_place(record, worker.checked_file)
                record["verified_identity"] = completed.identity
                outcome = ("completed",)
        except fe.FetchStopped:
            outcome = ("stopped",)
        except fetcher.Retry as error:
            outcome = ("retry", str(error))
        except fetcher.Attention as error:
            hint = error.hint
            purpose = record.get("purpose") or {}
            if error.code == "not_found" and purpose.get("kind") == "dataset" and purpose.get("source_type") == "hub":
                hint = "The Hub’s Parquet conversion may have changed. Cancel the dataset build, then retry it to read the current file list."
            outcome = ("attention", {"code": error.code, "message": error.message, "hint": hint})
        except LabError as error:
            outcome = ("attention", {"code": error.code, "message": error.message, "hint": error.hint})
        except UnsafeFile as error:
            outcome = ("attention", _unsafe_error(error))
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
        """Say how a run ended; call with the lock held. A record the person paused or
        cancelled keeps that state, whatever the run came to."""
        self._speed.pop(record["id"], None)
        self._sample(record, force=True)
        if record["state"] == "cancelled":
            # Nothing of a cancelled download is kept: its part, nor a file put in place as the cancel came.
            self._remove(record, self.part_path(record))
            self._remove(record, self.file_path(record))
            self._save(record)
            return
        if record["state"] == "paused" or worker.wish in ("pause", "shutdown") or outcome[0] == "stopped":
            # Paused: its state stands (a file put in place is found and checked on resuming).
            # At shutdown it is left "running", which the next start carries on.
            self._save(record)
            self._announce(record)
            return
        if outcome[0] == "completed":
            record.update(error=None, attempts=0, received_bytes=record.get("total_bytes") or record["received_bytes"])
            record["total_bytes"] = record["received_bytes"]
            self._set_state(record, "completed", durable=True)
            self._trim_history()
            return
        if outcome[0] == "retry":
            # Attempts count failures in a row. One counts as progress, and starts the count
            # again, only if the partial file kept is larger than it has ever been: a server
            # that ignores ranges and drops at random points cannot keep it trying for ever,
            # and nor can anything else, past `TOTAL_ATTEMPTS` in all.
            record["attempts_made"] = record.get("attempts_made", 0) + 1  # failed attempts only: not pauses or restarts
            try:
                kept = self.own_size(record, self.part_path(record)) or 0
            except UnsafeFile:
                kept = 0
            grew = kept > max(started_with, record.get("best_bytes", 0))
            record["best_bytes"] = max(kept, record.get("best_bytes", 0))
            record["attempts"] = 1 if grew else record.get("attempts", 0) + 1
            if record["attempts"] >= self.attempts or record.get("attempts_made", 0) >= TOTAL_ATTEMPTS:
                record["error"] = {
                    "code": "gave_up",
                    "message": f"{outcome[1]} After {record['attempts']} attempts in a row ({record.get('attempts_made', 0)} in all) "
                    "the lab has stopped trying for now.",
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


# ---------------------------------------------------------------- one service per data folder

_services: dict[Path, DownloadService] = {}
_services_lock = threading.Lock()


# Why the download manager of a data folder could not be made, by folder: kept so that
# every later use says so at once (`downloads_unavailable`) rather than trying again.
_failures: dict[Path, str] = {}

# The data folders whose download manager the lab has closed (it is stopping): work that
# ends late is told so (`downloads_closed`) rather than making a manager, and starting its
# queue, after the lab has stopped. Opening the folder's manager again clears it.
_closed: set[Path] = set()


def unavailable(reason: str) -> LabError:
    return LabError(
        "downloads_unavailable",
        f"Downloads are not available: the lab could not read its downloads folder ({reason}).",
        "Everything else works. Check the folder `downloads` in the lab's data folder (the lab's log has the details), "
        "then start the lab again.",
        status=503,
    )


def closed_error() -> LabError:
    return LabError(
        "downloads_closed",
        "Downloads are closed: the lab is stopping.",
        "Start the lab again; a download stopped part way carries on from where it was.",
        status=503,
    )


def open_service(data_dir: Path, bus=None, **options) -> DownloadService:
    """The download manager for `data_dir`, made afresh (an earlier one is closed): the
    lab's start-up calls this, then `start_scheduler` once it is serving. Whatever stops
    it being made is raised as `downloads_unavailable`, and remembered."""
    key = Path(data_dir).resolve()
    with _services_lock:
        old = _services.pop(key, None)
        _failures.pop(key, None)
        _closed.discard(key)
    if old is not None:
        old.close()
    try:
        service = DownloadService(data_dir, bus, **options)
    except Exception as error:
        logger.exception("The download manager for %s could not start", data_dir)
        reason = f"{type(error).__name__}: {error}"[:300]
        with _services_lock:
            _failures[key] = reason
        raise unavailable(reason) from error
    with _services_lock:
        _services[key] = service
    return service


def running_service(data_dir: Path) -> DownloadService | None:
    """The download manager for `data_dir` if one is open, else None; never makes one."""
    return _services.get(Path(data_dir).resolve())


def service_for(data_dir: Path) -> DownloadService:
    """The download manager for `data_dir`, running; made (and started) if there is none
    yet, as for a dataset built without the web app (a test, say). `downloads_unavailable`
    if it could not be made; `downloads_closed` once the lab has closed it (`close_service`)."""
    key = Path(data_dir).resolve()
    with _services_lock:
        service = _services.get(key)
        failure = _failures.get(key)
        closed = key in _closed
    if service is None:
        if closed:
            raise closed_error()
        if failure is not None:
            raise unavailable(failure)
        service = open_service(data_dir)
    service.start_scheduler()
    return service


def available(data_dir: Path) -> DownloadService | None:
    """The download manager for `data_dir`, or None if it could not be made or the lab has
    closed it: for the work that only consults it (a disk check), which goes on without it."""
    try:
        return service_for(data_dir)
    except LabError as error:
        if error.code not in ("downloads_unavailable", "downloads_closed"):
            raise
        return None


def close_service(data_dir: Path, timeout: float = 2.0) -> None:
    """Stop and forget the download manager for `data_dir`, if there is one; until it is
    opened again, `service_for` refuses with `downloads_closed` rather than make another."""
    key = Path(data_dir).resolve()
    with _services_lock:
        service = _services.pop(key, None)
        _closed.add(key)
    if service is not None:
        service.close(timeout)
