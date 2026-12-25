"""The Hub lesson's two pinned downloads: CLIPSeg's 8 files and the example picture.

Nothing here connects out on its own. `HubAssets.download(kind)` runs only when the person
presses Download CLIPSeg or Fetch the example picture (`POST /api/hub-lesson/download` and
`/picture`, each with `acknowledge: true`). It starts one Downloads entry per file at the
manifest's exact address (for the model, `resolve/<revision>/<name>`, which names the
commit, never `main`), with its exact size and SHA-256, so Downloads checks both on arrival
and shows the progress, Pause and Cancel. A worker thread waits for all of them, copies each
into a work folder while hashing it again against the manifest, writes `receipt.json` and
renames the work folder into place:

- `<data>/hub-models/clipseg-rd64-refined-999e0328/` (the 8 files and the receipt)
- `<data>/hub-models/examples/coco-000000039769.jpg` (with its own receipt)

Files are 0444 in a 0500 folder. Once published, the copies in Downloads are retired
(`DownloadService.drop_file`): the history keeps the record, the bytes are not kept twice.
A download that is cancelled, or a copy that does not match, publishes nothing.

Two checks, in two places:

- `files_state` is what the page's status route calls. It compares each published file's
  `lstat` (size, inode, modification time) with the receipt and reads no file's bytes,
  so opening the page is cheap and offline. A difference reads as "changed".
- `verify_model_folder` (and `verify_picture`) read and hash every file in full against
  the manifest. The run (plan task 5) calls it after it holds the model slot and before
  its child starts; never the status route.

Storage removes the folders through the shared deletion preview (kind
`hub-lesson-download`, registered in `deletion_model_kinds.py`); Delete lab data removes
`hub-models/` whole. Both first make the read-only folders writable again
(`make_removable`), since a folder of mode 0500 cannot be emptied.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import threading
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict

from modellab.config import REPO_ROOT
from modellab.downloads.safefs import CompletedFile, Folder, UnsafeFile
from modellab.errors import LabError
from modellab.hub_lesson import catalogue
from modellab.hub_lesson.catalogue import CLIPSEG, FileKind, FilesState

logger = logging.getLogger(__name__)

COLLECTION = "hub-models"
EXAMPLES = "examples"
PICTURE_NAME = "coco-000000039769.jpg"
RECEIPT = "receipt.json"
MAX_RECEIPT_BYTES = 64 * 1024
BLOCK = 1024 * 1024
FILE_MODE = 0o444
FOLDER_MODE = 0o500
# How often the worker looks at its downloads while it waits for all of them.
POLL_SECONDS = 0.2
def _work_prefixes(kind: FileKind) -> tuple[str, str]:
    """A kind's own work folders: each kind clears only its own, so the picture and the
    model can publish at the same time (each kind's lock keeps one publish per kind)."""
    return (f".stage-{kind}-", f".old-{kind}-")
KINDS: tuple[FileKind, ...] = ("model", "picture")


@dataclass(frozen=True)
class Pinned:
    """One file the lesson downloads: its name in the published folder, its address,
    exact size and SHA-256."""
    name: str
    url: str
    bytes: int
    sha256: str


def model_folder_name() -> str:
    """`clipseg-rd64-refined-999e0328`: the repository's name and the revision's first 8 digits."""
    facts = catalogue.manifest().models[CLIPSEG]
    return f"{facts.repository.split('/')[-1]}-{facts.revision[:8]}"


def paths(data_dir: Path) -> dict[str, str]:
    """Where step 4's commands find things on this computer: the lab's folder (the commands
    start there), the published model folder and the example picture. Strings only, no
    `stat`: the page shows them to the person, and they go in no event or log line."""
    collection = Path(data_dir).resolve() / COLLECTION
    return {"lab_folder": str(REPO_ROOT), "model_folder": str(collection / model_folder_name()),
            "example_picture": str(collection / EXAMPLES / PICTURE_NAME)}


def _place(kind: FileKind) -> str:
    return model_folder_name() if kind == "model" else EXAMPLES


def _pinned(kind: FileKind) -> tuple[Pinned, ...]:
    """The files of `kind`, from the manifest (tests replace this with small fixtures)."""
    pinned = catalogue.manifest()
    if kind == "model":
        facts = pinned.models[CLIPSEG]
        return tuple(Pinned(f.name, f"https://huggingface.co/{facts.repository}/resolve/{facts.revision}/{f.name}",
                            f.bytes, f.sha256) for f in facts.files)
    picture = pinned.picture
    return (Pinned(PICTURE_NAME, picture.url, picture.bytes, picture.sha256),)


def _title(kind: FileKind) -> str:
    return "CLIPSeg model files" if kind == "model" else "Example picture for Use a model from the Hub"


def _changed() -> LabError:
    return LabError("hub_model_files_changed",
                    "The model files changed after the lab checked them: a file is missing, extra or different.",
                    "Remove them and download CLIPSeg again from the card step.", status=409)


def _picture_changed() -> LabError:
    return LabError("hub_picture_changed", "The example picture changed after the lab checked it.",
                    "Fetch the example picture again from the card step.", status=409)


# ---------------------------------------------------------------- reading what is published


def _receipt_payload(kind: FileKind, files: tuple[Pinned, ...], nodes: dict[str, os.stat_result]) -> dict:
    return {"version": 1, "kind": kind,
            "files": [{"name": f.name, "url": f.url, "bytes": f.bytes, "sha256": f.sha256,
                       "inode": nodes[f.name].st_ino, "modified_ns": nodes[f.name].st_mtime_ns} for f in files]}


def _plain_single(node: os.stat_result | None) -> bool:
    return node is not None and stat.S_ISREG(node.st_mode) and node.st_nlink == 1


def _read_receipt(folder: Folder) -> dict:
    node = folder.lstat(RECEIPT)
    if not _plain_single(node) or node.st_size > MAX_RECEIPT_BYTES:
        raise ValueError("no plain receipt")
    raw = folder.read(RECEIPT)
    if raw is None or len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("no receipt")
    return json.loads(raw)


def _matches_receipt(folder: Folder, kind: FileKind) -> bool:
    """Whether the published folder holds exactly the pinned files, each with the size,
    inode and modification time its receipt records. Stat only, apart from the receipt."""
    files = _pinned(kind)
    if set(folder.names()) != {f.name for f in files} | {RECEIPT}:
        return False
    receipt = _read_receipt(folder)
    if not isinstance(receipt, dict) or receipt.get("version") != 1 or receipt.get("kind") != kind:
        return False
    recorded = receipt.get("files")
    expected = [{"name": f.name, "url": f.url, "bytes": f.bytes, "sha256": f.sha256} for f in files]
    if not isinstance(recorded, list) or len(recorded) != len(files):
        return False
    for entry, wanted in zip(recorded, expected, strict=True):
        if not isinstance(entry, dict) or {k: entry.get(k) for k in wanted} != wanted:
            return False
        node = folder.lstat(wanted["name"])
        if (not _plain_single(node) or node.st_size != wanted["bytes"] or node.st_ino != entry.get("inode")
                or node.st_mtime_ns != entry.get("modified_ns")):
            return False
    return True


def _published(data_dir: Path, kind: FileKind) -> Literal["absent", "ready", "changed"]:
    """What is on disk for `kind`: nothing, the published files as their receipt says, or
    something else in their place. Reads no file's bytes but the receipt's."""
    try:
        with Folder.at(data_dir) as data:
            if data.lstat(COLLECTION) is None:
                return "absent"
            with data.folder(COLLECTION) as root:
                if root.lstat(_place(kind)) is None:
                    return "absent"
                with root.folder(_place(kind)) as folder:
                    return "ready" if _matches_receipt(folder, kind) else "changed"
    except FileNotFoundError:
        return "absent"
    except (OSError, ValueError, TypeError, KeyError):
        return "changed"


def files_state(data_dir: Path, kind: FileKind, service: "HubAssets | None" = None) -> FilesState:
    """The state the page shows for the model's files or the example picture.

    While this lab is fetching them (`service`): "downloading", "verifying", or "failed"
    when one of the downloads needs attention (the Downloads error is in `progress`).
    Otherwise what is on disk ("ready", "changed" or "absent"), or "failed" if the last
    attempt failed and nothing is published. `stat` only (`_published`)."""
    progress = service.progress(kind) if service is not None else None
    if progress is not None and progress["state"] in ("downloading", "verifying"):
        return progress["state"]
    if progress is not None and progress["state"] == "failed" and service.working(kind):
        return "failed"
    on_disk = _published(data_dir, kind)
    if on_disk != "absent":
        return on_disk
    return "failed" if progress is not None and progress["state"] == "failed" else "absent"


def _verify(data_dir: Path, kind: FileKind, check_stop: Callable[[], None], absent: LabError,
            changed: Callable[[], LabError]) -> Path:
    try:
        with Folder.at(data_dir) as data:
            if data.lstat(COLLECTION) is None:
                raise absent
            with data.folder(COLLECTION) as root:
                if root.lstat(_place(kind)) is None:
                    raise absent
                with root.folder(_place(kind)) as folder:
                    if not _matches_receipt(folder, kind):
                        raise changed()
                    for pinned in _pinned(kind):
                        check_stop()
                        handle = CompletedFile.capture(folder, pinned.name)
                        if handle.size != pinned.bytes or handle.sha256(BLOCK, lambda _: check_stop()) != pinned.sha256:
                            raise changed()
                    if not _matches_receipt(folder, kind):
                        raise changed()
                    return folder.path
    except (LabError, InterruptedError):  # InterruptedError is an OSError: a Stop, not a change
        raise
    except FileNotFoundError:
        raise absent from None
    except (OSError, ValueError, TypeError, KeyError):
        raise changed() from None


def verify_model_folder(data_dir: Path, check_stop: Callable[[], None] = lambda: None) -> Path:
    """Read and hash all 8 published model files in full against the manifest; return the
    folder. Raises `hub_model_not_downloaded` (nothing published) or
    `hub_model_files_changed` (any difference), both 409. For the run (plan task 5), which
    calls it holding the model slot; `check_stop` is called between blocks."""
    return _verify(data_dir, "model", check_stop, _not_downloaded(), _changed)


def _not_downloaded() -> LabError:
    return LabError("hub_model_not_downloaded", "CLIPSeg's files are not downloaded yet.",
                    "Download CLIPSeg from the card step first.", status=409)


def verify_picture(data_dir: Path, check_stop: Callable[[], None] = lambda: None) -> Path:
    """As `verify_model_folder`, for the example picture; returns the picture's path."""
    absent = LabError("hub_picture_not_downloaded", "The example picture is not fetched yet.",
                      "Fetch the example picture from the card step first, or choose your own.", status=409)
    return _verify(data_dir, "picture", check_stop, absent, _picture_changed) / PICTURE_NAME


CARD = "README.md"


def model_card(data_dir: Path) -> str:
    """The downloaded model card's text (`README.md`, 596 bytes), for the card step.

    Reads the receipt and the card only, never the weights: the folder must match its
    receipt by `stat` (as `files_state`), and the card's own bytes must have the recorded
    size and SHA-256. Raises `hub_model_not_downloaded` or `hub_model_files_changed` (409).
    Connects to nothing."""
    pinned = next(f for f in _pinned("model") if f.name == CARD)
    try:
        with Folder.at(data_dir) as data:
            if data.lstat(COLLECTION) is None:
                raise _not_downloaded()
            with data.folder(COLLECTION) as root:
                if root.lstat(_place("model")) is None:
                    raise _not_downloaded()
                with root.folder(_place("model")) as folder:
                    if not _matches_receipt(folder, "model"):
                        raise _changed()
                    with folder.open(CARD, "rb") as file:
                        raw = file.read(pinned.bytes + 1)
    except LabError:
        raise
    except FileNotFoundError:
        raise _not_downloaded() from None
    except (OSError, ValueError, TypeError, KeyError):
        raise _changed() from None
    if len(raw) != pinned.bytes or hashlib.sha256(raw).hexdigest() != pinned.sha256:
        raise _changed()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _changed() from None


# ---------------------------------------------------------------- removing read-only folders


def _open_folder(parent: Folder, name: str) -> int:
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent._fd)


def _make_writable(parent: Folder, name: str) -> None:
    """Give the plain folder `name` in `parent` mode 0700 again, by descriptor, following
    no link; nothing for anything else (a link stays a link and is removed as one)."""
    node = parent.lstat(name)
    if node is None or not stat.S_ISDIR(node.st_mode):
        return
    descriptor = _open_folder(parent, name)
    try:
        os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)


def make_removable(data_dir: Path) -> None:
    """Make every folder directly in `<data>/hub-models/` writable, so a removal (Storage,
    Delete lab data) can empty it. Changes nothing else; no link is followed."""
    try:
        with Folder.at(data_dir) as data:
            if data.lstat(COLLECTION) is None:
                return
            with data.folder(COLLECTION) as root:
                for name in root.names():
                    _make_writable(root, name)
    except (FileNotFoundError, UnsafeFile):
        return


def _remove(root: Folder, name: str) -> None:
    _make_writable(root, name)
    root.remove_folder(name)


# ---------------------------------------------------------------- publishing


def _check_handle(handle: CompletedFile) -> None:
    with Folder.registered(handle.directory) as directory:
        handle.check(directory.lstat(handle.name))


def _publish(data_dir: Path, kind: FileKind, handles: dict[str, CompletedFile], check_stop: Callable[[], None]) -> Path:
    """Copy each downloaded file into a work folder, hashing it against the manifest as it
    goes, write the receipt and rename the folder into place (replacing a changed one).
    Nothing is published unless every file matches."""
    files = _pinned(kind)
    with Folder.at(data_dir) as data, data.folder(COLLECTION, create=True) as root:
        for name in root.names():
            if name.startswith(_work_prefixes(kind)):
                _remove(root, name)  # left by a publish the lab's stopping cut short
        needed = sum(f.bytes for f in files)
        free = root.free_bytes()
        if free < needed:
            from modellab.hardware import gigabytes

            raise LabError("hub_disk_space", f"There is not room to keep the files: they need {gigabytes(needed)} and the disk "
                           f"has {gigabytes(free)} free.", "Free some space, then download again.", status=507)
        stage = _work_prefixes(kind)[0] + uuid.uuid4().hex
        root.mkdir(stage)
        try:
            with root.folder(stage) as work:
                for pinned in files:
                    check_stop()
                    handle = handles[pinned.name]
                    _check_handle(handle)
                    digest, count = hashlib.sha256(), 0
                    with handle.open() as source, work.open(pinned.name, "xb", permissions=0o600) as output:
                        while True:
                            check_stop()
                            block = source.read(BLOCK)
                            if not block:
                                break
                            count += len(block)
                            if count > pinned.bytes:
                                break
                            output.write(block)
                            digest.update(block)
                        if count != pinned.bytes or digest.hexdigest() != pinned.sha256:
                            raise LabError("hub_download_checksum",
                                           f"{pinned.name} did not match: its size or SHA-256 is not the one the lab recorded.",
                                           "Remove it and download again.", status=409)
                        output.flush()
                        os.fsync(output.fileno())
                        os.fchmod(output.fileno(), FILE_MODE)
                nodes = {pinned.name: work.lstat(pinned.name) for pinned in files}
                receipt = json.dumps(_receipt_payload(kind, files, nodes), sort_keys=True, indent=1).encode()
                with work.open(RECEIPT, "xb", permissions=FILE_MODE) as output:
                    output.write(receipt)
                    output.flush()
                    os.fsync(output.fileno())
                work.fsync(strict=True)
                check_stop()
            place = _place(kind)
            old = None
            if root.lstat(place) is not None:
                # A changed copy is set aside first and removed once the new one is in place.
                old = _work_prefixes(kind)[1] + uuid.uuid4().hex
                _make_writable(root, place)
                root.rename_exclusive(place, root, old)
            root.rename_exclusive(stage, root, place)
            descriptor = _open_folder(root, place)
            try:
                os.fchmod(descriptor, FOLDER_MODE)
            finally:
                os.close(descriptor)
            root.fsync(strict=True)
            if old is not None:
                _remove(root, old)
            return root.path / place
        finally:
            if root.lstat(stage) is not None:
                _remove(root, stage)


# ---------------------------------------------------------------- the service


@dataclass
class _Job:
    downloads: tuple[str, ...]
    stage: Literal["downloading", "verifying"] = "downloading"
    error: str | None = None
    active: bool = True
    thread: threading.Thread | None = field(default=None, repr=False)


def downloads_off() -> bool:
    """In the lab's Docker image (`MODELLAB_CONTAINER=1`) the lesson's downloads are off:
    the container has no `sandbox-exec` for step 3 and no `uv` for step 4's script, so
    the 604.6 MB would be fetched for nothing (as the chat lesson's download is there).
    On any other computer they stay on, even without `sandbox-exec`: the card and the
    script still use the files."""
    return os.environ.get("MODELLAB_CONTAINER") == "1"


def _downloads_off_error() -> LabError:
    return LabError("hub_downloads_off",
                    "The lesson's downloads are turned off in the lab's Docker container: neither the lab's run "
                    "nor the script can use the files there.",
                    "Start the lab from a clone of the repository, not the container, to download CLIPSeg; running it in the lab needs macOS.", status=409)


def _unavailable() -> LabError:
    return LabError("downloads_unavailable", "Downloads are not available.", status=503)


class HubAssets:
    """The lesson's downloads in this data folder: at most one of each kind at a time.

    `downloads()` returns the lab's `DownloadService` (or raises `downloads_unavailable`);
    it is called on each press, so a reset that reopens Downloads needs nothing here.
    `busy()` is true from a press until its worker has published or given up, so reset,
    Storage and `/api/system` see the work."""

    def __init__(self, data_dir: Path, *, downloads: Callable[[], Any] = lambda: None) -> None:
        self.data_dir = Path(data_dir)
        self._downloads = downloads
        self._locks: dict[str, threading.Lock] = {kind: threading.Lock() for kind in KINDS}
        self._jobs: dict[str, _Job] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._stop = threading.Event()
        self._closed = False
        self._holder = threading.local()

    # ------------------------------------------------------------ what the page reads

    def busy(self) -> bool:
        return any(lock.locked() for lock in self._locks.values())

    def working(self, kind: FileKind) -> bool:
        return self._locks[kind].locked()

    def _service(self):
        service = self._downloads()
        if service is None:
            raise _unavailable()
        return service

    def progress(self, kind: FileKind) -> dict:
        """`{"state", "downloads", "error"}` for `kind`, from memory and Downloads' records
        (no file is read). `state` is "downloading", "verifying", "failed" (a download needs
        attention, or the last attempt failed) or "idle"."""
        job = self._jobs.get(kind)
        if job is None:
            return {"state": "downloading" if self.working(kind) else "idle", "downloads": [], "error": None}
        result = {"state": "idle", "downloads": list(job.downloads), "error": job.error}
        if job.active and self.working(kind):
            result["state"] = job.stage
            try:
                service = self._downloads()
                for item in job.downloads if service is not None else ():
                    dto = service.get(item)
                    if dto["state"] == "needs_attention":
                        result["state"] = "failed"
                        result["error"] = (dto.get("error") or {}).get("message") or "A download needs attention."
                        break
            except LabError:
                pass
        elif job.error is not None:
            result["state"] = "failed"
        return result

    def forget_failures(self) -> None:
        """After Delete lab data: the downloads the jobs named are gone."""
        for kind in KINDS:
            if not self.working(kind):
                self._jobs.pop(kind, None)

    # ------------------------------------------------------------ the person's press

    def download(self, kind: FileKind) -> dict:
        """Start the downloads of `kind` (the person pressed its button). Returns
        `{"downloads": [ids]}`; `[]` when the files are already published as checked.
        Pressed again while they run: retries any that need attention and returns the same ids."""
        if self._closed:
            raise LabError("hub_assets_closed", "The lab is stopping, so no download can start.", status=503)
        if downloads_off():
            raise _downloads_off_error()
        lock = self._locks[kind]
        if not lock.acquire(blocking=False):
            job = self._jobs.get(kind)
            if job is None or not job.active:
                raise LabError("hub_download_busy", "These files are already being prepared.", status=409)
            service = self._service()
            for item in job.downloads:
                try:
                    if service.get(item)["state"] == "needs_attention":
                        service.retry(item)
                except LabError:
                    pass  # gone from the history, or retried meanwhile: the worker sees it
            return {"downloads": list(job.downloads)}
        started: list[str] = []
        service = None
        self._jobs.pop(kind, None)  # a new press: the last attempt's outcome no longer stands
        try:
            if self._closed:
                raise LabError("hub_assets_closed", "The lab is stopping, so no download can start.", status=503)
            service = self._service()
            files = _pinned(kind)
            if _published(self.data_dir, kind) == "ready":
                lock.release()
                return {"downloads": []}
            largest = max(f.bytes for f in files)
            if largest > service.max_bytes:
                raise LabError("download_too_large", "These files are larger than the lab's download limit.",
                               "Raise MODELLAB_MAX_DATASET_BYTES when starting the lab.", status=413)
            found = {f.name: service.find(None, f.name, f.url, f.bytes, f.sha256) for f in files}
            # Downloads' own refusal, with the sizes, before anything is queued.
            service.check_room(sum(f.bytes for f in files if found[f.name] is None))
            ids = []
            for pinned in files:
                existing = found[pinned.name]
                if existing is not None and existing["state"] == "needs_attention":
                    service.retry(existing["id"])
                if existing is None:
                    existing = service.start(
                        url=pinned.url, title=_title(kind), file_name=pinned.name, expected_bytes=pinned.bytes,
                        sha256=pinned.sha256, purpose={"kind": "hub-lesson", "key": pinned.name},
                        note="Use a model from the Hub: a pinned file, checked by its size and SHA-256.",
                        limit_bytes=pinned.bytes)
                    started.append(existing["id"])
                ids.append(existing["id"])
            job = _Job(tuple(ids))
            self._jobs[kind] = job
            thread = threading.Thread(target=self._finish, args=(kind, job), name=f"hub-lesson-download-{kind}", daemon=True)
            job.thread = thread
            self._threads[kind] = thread
            thread.start()
            return {"downloads": ids}
        except BaseException:
            try:
                for item in started:
                    try:
                        service.cancel(item)
                    except LabError:
                        pass
            finally:
                if lock.locked():
                    lock.release()
            raise

    # ------------------------------------------------------------ the worker

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise LabError("hub_assets_stopped", "The lab is stopping.", status=503)

    def _await_all(self, service, job: _Job) -> None:
        """Wait until every download of the job has completed; raise at once if one is
        cancelled or removed, or the lab stops. One that needs attention is waited for:
        the person can retry it here or in Downloads."""
        while True:
            self._check_stop()
            states = [service.get(item)["state"] for item in job.downloads]
            if "cancelled" in states:
                raise LabError("download_cancelled", "A download of these files was cancelled, so nothing was kept.",
                               "Download again to start afresh.", status=409)
            if all(state == "completed" for state in states):
                return
            self._stop.wait(POLL_SECONDS)

    def _finish(self, kind: FileKind, job: _Job) -> None:
        claimed: list[str] = []
        service = None
        try:
            service = self._service()
            for item in job.downloads:
                service.claim(item)
                claimed.append(item)
            self._await_all(service, job)
            names = [pinned.name for pinned in _pinned(kind)]
            handles = {name: service.wait(item, self._stop.is_set) for name, item in zip(names, job.downloads, strict=True)}
            job.stage = "verifying"
            _publish(self.data_dir, kind, handles, self._check_stop)
            for name, item in zip(names, job.downloads, strict=True):
                try:
                    service.drop_file(item, handles[name])
                except (LabError, OSError):
                    logger.warning("Could not retire the Downloads copy of a Hub lesson file")
        except Exception as error:
            job.error = error.message if isinstance(error, LabError) else "The files could not be downloaded and checked."
            if not isinstance(error, LabError):
                logger.exception("The Hub lesson's %s download failed", kind)
            # The lab stopping leaves the downloads where they are, as for every download:
            # Downloads carries them on at the next start, and `rejoin` waits for them again.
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
            self._threads.pop(kind, None)
            self._locks[kind].release()

    def rejoin(self) -> None:
        """At start: wait again for the downloads of a press the lab's stopping cut short.

        For each kind not already published as checked, if every one of its pinned files
        has a matching entry in Downloads (unfinished, or completed and not yet published),
        the worker waits for them and publishes them, as after the press. Starts no
        download and connects to nothing itself; Downloads carries on its own entries, as
        it does for every download left unfinished. Anything less is left for the next press."""
        if self._closed:
            return
        try:
            service = self._service()
        except LabError:
            return
        for kind in KINDS:
            lock = self._locks[kind]
            if not lock.acquire(blocking=False):
                continue
            try:
                files = _pinned(kind)
                found = [service.find(None, f.name, f.url, f.bytes, f.sha256) for f in files]
                if any(item is None for item in found) or _published(self.data_dir, kind) == "ready":
                    lock.release()
                    continue
                job = _Job(tuple(item["id"] for item in found))
                self._jobs[kind] = job
                thread = threading.Thread(target=self._finish, args=(kind, job), name=f"hub-lesson-download-{kind}", daemon=True)
                job.thread = thread
                self._threads[kind] = thread
                thread.start()
            except BaseException:
                self._jobs.pop(kind, None)
                if lock.locked():
                    lock.release()
                raise

    def close(self, timeout: float = 5.0) -> None:
        """Stop waiting (the downloads themselves stay in Downloads) and refuse new presses."""
        self._closed = True
        self._stop.set()
        for thread in list(self._threads.values()):
            thread.join(timeout)

    @contextmanager
    def held(self):
        """Hold both kinds' locks (for Storage's removal), refusing at once if either is busy."""
        with ExitStack() as stack:
            for kind in KINDS:
                lock = self._locks[kind]
                if not lock.acquire(blocking=False):
                    raise LabError("hub_download_busy", "The lesson's files are being downloaded or checked.",
                                   "Wait for that to finish, then try again.", status=409)
                stack.callback(lock.release)
            self._holder.held = True
            try:
                yield
            finally:
                self._holder.held = False

    def held_here(self) -> bool:
        """Whether this thread holds the locks through `held` (its own hold is not work)."""
        return getattr(self._holder, "held", False)


# ---------------------------------------------------------------- routes


class Acknowledge(BaseModel):
    """The person's press: `acknowledge` must be true, and nothing else is accepted."""
    model_config = ConfigDict(extra="forbid")
    acknowledge: Literal[True]


router = APIRouter()


@router.post("/download")
def download_model(request: Request, body: Acknowledge) -> dict:
    """Download CLIPSeg's 8 pinned files through Downloads (604.6 MB)."""
    return request.app.state.hub_assets.download("model")


@router.post("/picture")
def download_picture(request: Request, body: Acknowledge) -> dict:
    """Fetch the example picture through Downloads, from its plain-http address, checked by SHA-256."""
    return request.app.state.hub_assets.download("picture")


@router.get("/card")
def card(request: Request, response: Response) -> dict:
    """The downloaded card's text, `{"text"}`: read from the lab's copy, never fetched."""
    response.headers["Cache-Control"] = "no-store"
    return {"text": model_card(request.app.state.data_dir)}


__all__ = ["COLLECTION", "PICTURE_NAME", "HubAssets", "Pinned", "files_state", "make_removable", "model_card",
           "model_folder_name", "router", "verify_model_folder", "verify_picture"]
