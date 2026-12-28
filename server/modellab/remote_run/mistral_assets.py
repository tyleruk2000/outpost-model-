"""Mistral-7B-Instruct-v0.2's pinned files: the plan, the download on a press, the check
(lab-4gh.10, phase 4).

Nothing here connects out on its own. `MistralAssets.download()` runs only when the person
presses Download on Train → Run elsewhere (`POST /api/remote-run/mistral/download`, with
`acknowledge: true`). It starts one Downloads entry per pinned file at its exact address,
`https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/resolve/<revision>/<name>`
(the revision is a commit, never `main`), with the file's exact size and SHA-256
(`mistral_manifest.json`), so Downloads checks both on arrival and shows the progress,
Pause and Cancel. Downloads sends no token and no account: the lab's own fixed headers only.

When every file has arrived, a worker thread **moves** each one out of Downloads into a
hidden work folder (a rename on the same disk, so the 14.5 GB is never held twice), hashes
each again against the manifest, writes `receipt.json` and renames the folder into place:

- `<data>/remote-run/mistral/Mistral-7B-Instruct-v0.2-<revision's first 8>/` (12 files and the receipt)

The files are read-only (0444). A download that is cancelled, or a file that does not
match, publishes nothing; the work folder is removed.

**Room.** The design's rule for this download (decision 1, the owner's answer of 26 December
2026): at least 25 GiB of disk must stay free after it. The plan shows the space now and
after; the press is refused before anything is queued when it would leave less.

`published` reads the receipt and each file's `lstat` (size, inode, modification time)
and no file's bytes, so opening the page is cheap; `verify` hashes every file in full.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import threading
import uuid
from typing import Any, Callable, Literal

from modellab.datasets.fetch import MAX_REDIRECTS
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError

log = logging.getLogger(__name__)

MANIFEST = json.loads(Path(__file__).with_name("mistral_manifest.json").read_text())
REPOSITORY = MANIFEST["model"]
REVISION = MANIFEST["revision"]
ROOT = ("remote-run", "mistral")
FOLDER = f"{REPOSITORY.split('/')[-1]}-{REVISION[:8]}"
RECEIPT = "receipt.json"
STAGE_PREFIX = ".stage-"
MAX_RECEIPT_BYTES = 64 * 1024
BLOCK = 8 * 1024 * 1024
FILE_MODE = 0o444
POLL_SECONDS = 0.2
# Decision 1 of the design, as the owner answered it: the download only if at least 25 GiB
# of disk stays free afterwards.
KEEP_FREE_BYTES = 25 * 1024 ** 3
TITLE = "Mistral 7B Instruct v0.2 model files"
HOST = "huggingface.co"
# What a press sends. huggingface.co answers a large file's address by passing it on to its file storage
# at another address; Downloads follows that as it follows any (`datasets/fetch.py`: public https only, at most 5).
SENDS = (f"A request per file for its pinned address, which huggingface.co may pass on to another address (for the "
         f"large files, its file storage): the lab follows that only to a public https address, at most {MAX_REDIRECTS} "
         "times. No token, no account, the lab's own fixed headers only.")

State = Literal["absent", "ready", "changed"]


@dataclass(frozen=True)
class Pinned:
    name: str
    url: str
    bytes: int
    sha256: str


def pinned() -> tuple[Pinned, ...]:
    return tuple(Pinned(name, f"https://{HOST}/{REPOSITORY}/resolve/{REVISION}/{name}", item["bytes"], item["sha256"])
                 for name, item in sorted(MANIFEST["files"].items()))


TOTAL_BYTES = sum(item["bytes"] for item in MANIFEST["files"].values())


def folder_path(data_dir: Path) -> Path:
    """Where the published files are (a string the page shows; nothing is read)."""
    return Path(data_dir).resolve().joinpath(*ROOT, FOLDER)


def _open_root(data_dir: Path, *, create: bool = False) -> Folder:
    root = Folder.at(Path(data_dir).resolve(), create=create)
    try:
        for name in ROOT:
            child = root.folder(name, create=create)
            root.close()
            root = child
        return root
    except BaseException:
        root.close()
        raise


def _plain(node: os.stat_result | None) -> bool:
    return node is not None and stat.S_ISREG(node.st_mode) and node.st_nlink == 1


def _receipt_payload(nodes: dict[str, os.stat_result]) -> dict:
    return {"version": 1, "model": REPOSITORY, "revision": REVISION,
            "files": [{"name": p.name, "url": p.url, "bytes": p.bytes, "sha256": p.sha256,
                       "inode": nodes[p.name].st_ino, "modified_ns": nodes[p.name].st_mtime_ns} for p in pinned()]}


def _matches_receipt(folder: Folder) -> bool:
    files = pinned()
    if set(folder.names()) != {p.name for p in files} | {RECEIPT}:
        return False
    node = folder.lstat(RECEIPT)
    if not _plain(node) or node.st_size > MAX_RECEIPT_BYTES:
        return False
    receipt = json.loads(folder.read(RECEIPT) or b"null")
    if not isinstance(receipt, dict) or {k: receipt.get(k) for k in ("version", "model", "revision")} != \
            {"version": 1, "model": REPOSITORY, "revision": REVISION}:
        return False
    recorded = receipt.get("files")
    if not isinstance(recorded, list) or len(recorded) != len(files):
        return False
    for entry, wanted in zip(recorded, files, strict=True):
        expected = {"name": wanted.name, "url": wanted.url, "bytes": wanted.bytes, "sha256": wanted.sha256}
        if not isinstance(entry, dict) or {k: entry.get(k) for k in expected} != expected:
            return False
        found = folder.lstat(wanted.name)
        if (not _plain(found) or found.st_size != wanted.bytes or found.st_ino != entry.get("inode")
                or found.st_mtime_ns != entry.get("modified_ns")):
            return False
    return True


def published(data_dir: Path) -> State:
    """What is on disk: nothing, the published files as their receipt says, or something
    else in their place. Reads no file's bytes but the receipt's."""
    try:
        with _open_root(data_dir) as root:
            if root.lstat(FOLDER) is None:
                return "absent"
            with root.folder(FOLDER) as folder:
                return "ready" if _matches_receipt(folder) else "changed"
    except FileNotFoundError:
        return "absent"
    except (OSError, ValueError, TypeError, KeyError):
        return "changed"


def _changed() -> LabError:
    return LabError("mistral_files_changed", "The Mistral files changed after the lab checked them: a file is missing, "
                    "extra or different.", "Delete them in Storage and download them again.", status=409)


def _absent() -> LabError:
    return LabError("mistral_not_downloaded", "Mistral's files are not downloaded yet.",
                    "Press Download on Train → Run elsewhere first.", status=409)


def verify(data_dir: Path, check_stop: Callable[[], None] = lambda: None) -> Path:
    """Hash every published file in full against the manifest; return the folder."""
    try:
        with _open_root(data_dir) as root:
            if root.lstat(FOLDER) is None:
                raise _absent()
            with root.folder(FOLDER) as folder:
                if not _matches_receipt(folder):
                    raise _changed()
                for item in pinned():
                    check_stop()
                    handle = CompletedFile.capture(folder, item.name)
                    if handle.size != item.bytes or handle.sha256(BLOCK, lambda _: check_stop()) != item.sha256:
                        raise _changed()
                return folder.path
    except LabError:
        raise
    except FileNotFoundError:
        raise _absent() from None
    except (OSError, ValueError, TypeError, KeyError):
        raise _changed() from None


def _free_bytes(data_dir: Path) -> int:
    with Folder.at(Path(data_dir).resolve()) as data:
        return data.free_bytes()


def plan(data_dir: Path, *, free_bytes: Callable[[Path], int] = _free_bytes) -> dict:
    """What a press on Download would fetch, and the disk before and after. Local: nothing is sent."""
    state = published(data_dir)
    total = sum(p.bytes for p in pinned())
    needed = 0 if state == "ready" else total
    free = free_bytes(data_dir)
    return dict(
        model=REPOSITORY, revision=REVISION, licence=MANIFEST["licence"], source=MANIFEST["source"],
        host=HOST, files=[dict(name=p.name, bytes=p.bytes, sha256=p.sha256, url=p.url) for p in pinned()],
        total_bytes=total, needed_bytes=needed, free_bytes=free, free_after_bytes=free - needed,
        keep_free_bytes=KEEP_FREE_BYTES, room=free - needed >= KEEP_FREE_BYTES, folder=str(folder_path(data_dir)),
        not_downloaded=MANIFEST["not_downloaded"], sends=SENDS)


def _no_room(needed: int, free: int) -> LabError:
    from modellab.hardware import gigabytes

    return LabError("mistral_disk_space", f"Downloading Mistral needs {gigabytes(needed)}; the disk has {gigabytes(free)} free, "
                    f"which would leave less than the {gigabytes(KEEP_FREE_BYTES)} this download must leave free.",
                    "Free some space, then press Download again. Nothing was downloaded.", status=507)


@dataclass
class _Job:
    downloads: tuple[str, ...]
    stage: Literal["downloading", "verifying"] = "downloading"
    error: str | None = None
    active: bool = True
    thread: threading.Thread | None = field(default=None, repr=False)


class MistralAssets:
    """The Mistral download of one data folder: at most one at a time.

    `downloads()` returns the lab's `DownloadService` (or raises `downloads_unavailable`);
    `busy()` is true from a press until its worker has published or given up."""

    def __init__(self, data_dir: Path, *, downloads: Callable[[], Any] = lambda: None,
                 free_bytes: Callable[[Path], int] = _free_bytes) -> None:
        self.data_dir = Path(data_dir)
        self._downloads = downloads
        self._free_bytes = free_bytes
        self._lock = threading.Lock()
        self._job: _Job | None = None
        self._stop = threading.Event()
        self._closed = False
        self._holder = threading.local()

    def busy(self) -> bool:
        return self._lock.locked() and not self.held_here()

    def _service(self):
        service = self._downloads()
        if service is None:
            raise LabError("downloads_unavailable", "Downloads are not available.", status=503)
        return service

    def status(self) -> dict:
        """The plan, what is on disk and the download's progress. Local: reads no file's bytes."""
        job = self._job
        progress = dict(state="idle", downloads=[], error=None)
        if job is not None:
            progress = dict(state=job.stage if job.active else ("failed" if job.error else "idle"),
                            downloads=list(job.downloads), error=job.error)
            if job.active:
                try:
                    service = self._downloads()
                    for item in job.downloads if service is not None else ():
                        dto = service.get(item)
                        if dto["state"] == "needs_attention":
                            progress["state"] = "failed"
                            progress["error"] = (dto.get("error") or {}).get("message") or "A download needs attention."
                            break
                except LabError:
                    pass
        return dict(plan(self.data_dir, free_bytes=self._free_bytes), files_state=published(self.data_dir),
                    progress=progress)

    def download(self) -> dict:
        """Start the downloads (the person pressed Download). `{"downloads": [ids]}`; `[]`
        when the files are already published as checked. Pressed again while they run:
        retries any that need attention and returns the same ids."""
        if self._closed:
            raise LabError("mistral_assets_closed", "The lab is stopping, so no download can start.", status=503)
        if not self._lock.acquire(blocking=False):
            job = self._job
            if job is None or not job.active:
                raise LabError("mistral_download_busy", "Mistral's files are being prepared or deleted.", status=409)
            service = self._service()
            for item in job.downloads:
                try:
                    if service.get(item)["state"] == "needs_attention":
                        service.retry(item)
                except LabError:
                    pass
            return {"downloads": list(job.downloads)}
        started: list[str] = []
        service = None
        self._job = None
        try:
            service = self._service()
            if published(self.data_dir) == "ready":
                self._lock.release()
                return {"downloads": []}
            files = pinned()
            if max(p.bytes for p in files) > service.max_bytes:
                raise LabError("download_too_large", "A Mistral file is larger than the lab's download limit.",
                               "Raise MODELLAB_MAX_DATASET_BYTES when starting the lab.", status=413)
            found = {p.name: service.find(None, p.name, p.url, p.bytes, p.sha256) for p in files}
            needed = sum(p.bytes for p in files if found[p.name] is None)
            free = self._free_bytes(self.data_dir)
            if free - needed < KEEP_FREE_BYTES:
                raise _no_room(needed, free)
            service.check_room(needed)
            ids = []
            for item in files:
                existing = found[item.name]
                if existing is not None and existing["state"] == "needs_attention":
                    service.retry(existing["id"])
                if existing is None:
                    existing = service.start(
                        url=item.url, title=TITLE, file_name=item.name, expected_bytes=item.bytes, sha256=item.sha256,
                        purpose={"kind": "remote-run-mistral", "key": item.name}, limit_bytes=item.bytes,
                        note="Train here, run there: a pinned file of Mistral 7B, checked by its size and SHA-256.")
                    started.append(existing["id"])
                ids.append(existing["id"])
            job = _Job(tuple(ids))
            self._job = job
            job.thread = threading.Thread(target=self._finish, args=(job,), name="remote-run-mistral-download", daemon=True)
            job.thread.start()
            return {"downloads": ids}
        except BaseException:
            try:
                for item in started:
                    try:
                        service.cancel(item)
                    except LabError:
                        pass
            finally:
                if self._lock.locked():
                    self._lock.release()
            raise

    def rejoin(self) -> None:
        """At start: wait again for the downloads of a press the lab's stopping cut short.

        If the files are not published as checked and every pinned file has a matching entry
        in Downloads (unfinished, or completed and not yet moved), the worker waits for them
        and publishes them, as after the press, so the page shows the download under way
        rather than "Not downloaded". Starts no download and connects to nothing itself:
        Downloads carries on its own entries, as it does for every download left unfinished."""
        if self._closed:
            return
        try:
            service = self._service()
        except LabError:
            return
        if not self._lock.acquire(blocking=False):
            return
        try:
            found = [service.find(None, p.name, p.url, p.bytes, p.sha256) for p in pinned()]
            if any(item is None for item in found) or published(self.data_dir) == "ready":
                self._lock.release()
                return
            job = _Job(tuple(item["id"] for item in found))
            self._job = job
            job.thread = threading.Thread(target=self._finish, args=(job,), name="remote-run-mistral-download", daemon=True)
            job.thread.start()
        except BaseException:
            self._job = None
            if self._lock.locked():
                self._lock.release()
            raise

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise LabError("mistral_assets_stopped", "The lab is stopping.", status=503)

    def _await_all(self, service, job: _Job) -> None:
        while True:
            self._check_stop()
            states = [service.get(item)["state"] for item in job.downloads]
            if "cancelled" in states:
                raise LabError("download_cancelled", "A download of Mistral's files was cancelled, so nothing was kept.",
                               "Press Download again to start afresh.", status=409)
            if all(state == "completed" for state in states):
                return
            self._stop.wait(POLL_SECONDS)

    def _finish(self, job: _Job) -> None:
        claimed: list[str] = []
        service = None
        try:
            service = self._service()
            for item in job.downloads:
                service.claim(item)
                claimed.append(item)
            self._await_all(service, job)
            handles = {p.name: service.wait(item, self._stop.is_set) for p, item in zip(pinned(), job.downloads, strict=True)}
            job.stage = "verifying"
            _publish(self.data_dir, service, dict(zip((p.name for p in pinned()), job.downloads, strict=True)), handles,
                     self._check_stop)
        except Exception as error:
            job.error = error.message if isinstance(error, LabError) else "Mistral's files could not be downloaded and checked."
            if not isinstance(error, LabError):
                log.exception("The Mistral download failed")
            if service is not None and not self._stop.is_set():
                for item in job.downloads:
                    try:
                        if service.get(item)["state"] not in ("completed", "cancelled"):
                            service.cancel(item)
                    except LabError:
                        pass
        finally:
            job.active = False
            if service is not None:
                for item in claimed:
                    service.release(item)
            self._lock.release()

    def close(self, timeout: float = 5.0) -> None:
        self._closed = True
        self._stop.set()
        job = self._job
        if job is not None and job.thread is not None:
            job.thread.join(timeout)

    @contextmanager
    def held(self):
        """Hold the download's lock (for Storage's removal), refusing at once if it is busy."""
        if not self._lock.acquire(blocking=False):
            raise LabError("mistral_download_busy", "Mistral's files are being downloaded or checked.",
                           "Wait for that to finish, then try again.", status=409)
        self._holder.held = True
        try:
            yield
        finally:
            self._holder.held = False
            self._lock.release()

    def held_here(self) -> bool:
        return getattr(self._holder, "held", False)


def _publish(data_dir: Path, service, ids: dict[str, str], handles: dict[str, CompletedFile],
             check_stop: Callable[[], None]) -> Path:
    """Move each completed download into a work folder, hash it there against the manifest,
    write the receipt and rename the folder into place. Nothing is published unless every
    file matches; a work folder left by an earlier stop is removed first."""
    with _open_root(data_dir, create=True) as root:
        for name in root.names():
            if name.startswith(STAGE_PREFIX):
                root.remove_folder(name)
        if root.lstat(FOLDER) is not None:
            raise _changed()
        stage = STAGE_PREFIX + uuid.uuid4().hex
        root.mkdir(stage)
        try:
            for item in pinned():
                check_stop()
                try:
                    service.move_into(ids[item.name], root.path / stage / item.name, handles[item.name])
                except OSError as error:
                    raise LabError("mistral_move_failed", f"{item.name} could not be moved out of Downloads "
                                   f"({type(error).__name__}).", "Keep Downloads on the same disk as the lab's data "
                                   "folder, then press Download again.", status=409) from None
            with root.folder(stage) as work:
                for item in pinned():
                    check_stop()
                    handle = CompletedFile.capture(work, item.name)
                    if handle.size != item.bytes or handle.sha256(BLOCK, lambda _: check_stop()) != item.sha256:
                        raise LabError("mistral_download_checksum", f"{item.name} did not match: its size or SHA-256 is "
                                       "not the one the lab recorded.", "Press Download again.", status=409)
                    with work.open(item.name, "rb") as stream:
                        os.fchmod(stream.fileno(), FILE_MODE)
                nodes = {item.name: work.lstat(item.name) for item in pinned()}
                receipt = json.dumps(_receipt_payload(nodes), sort_keys=True, indent=1).encode()
                work.write(RECEIPT, receipt, durable=True, strict=True)
                work.fsync(strict=True)
            check_stop()
            root.rename_exclusive(stage, root, FOLDER)
            root.fsync(strict=True)
            return root.path / FOLDER
        finally:
            if root.lstat(stage) is not None:
                root.remove_folder(stage)


def receipt_sha256(data_dir: Path) -> str | None:
    """The published receipt's SHA-256 (what a run names as the files it used), or None."""
    try:
        with _open_root(data_dir) as root, root.folder(FOLDER) as folder:
            raw = folder.read(RECEIPT)
    except (OSError, ValueError):
        return None
    return None if raw is None else hashlib.sha256(raw).hexdigest()
