"""Making a dataset from its sources: in the request when it is small, else in the background.

A build has two halves:

1. **Gathering** (`_gather`), in the server: each source becomes files to read. A
   folder's files are read where they are; an upload is copied, pasted text written, and
   a web address or public text fetched, into the build's `sources/` folder (kept with
   the dataset). Fetches report `dataset.progress` (`stage: "download"`, in bytes).
   A Hugging Face Hub source (`hub.py`) fetches its split's Parquet files one at a
   time, each decoded in a child process of its own (`stage: "decode"`) into one text
   file kept in `sources/`, until its `max_bytes` is reached (`stage: "rows"`).

   A file over the 50 MB a fetch holds in memory (a web address or public text whose
   size the person confirmed, a Hub Parquet file of a split they confirmed) comes
   through a **download** instead (`modellab.downloads`): resumable, retried by itself,
   checked against its size and any published checksum, and listed on the Downloads
   page, where it can be paused and resumed. The build waits for it, reporting its
   progress as `stage: "download"`. The downloaded file is read where it is, and only
   once the dataset is ready is it moved into the dataset's `sources/` (a web address
   or public text) or removed (a Hub Parquet file, whose text is kept): a build that
   fails, is cancelled or is interrupted keeps it, so retrying carries on from it.
   Cancelling a build pauses its downloads; retrying resumes them; deleting the dataset
   cancels them.
2. **Reading** (`build_process.read_files`): extracting the text of each file, cleaning
   it with the steps the person chose (`cleaning.py`, none by default), splitting it,
   counting it and writing it as records (`records.py`). This is the CPU-heavy half.

Small text, Markdown or HTML inputs within `IN_REQUEST_BYTES` wait for the reader
child and return ready in the request. Every other build is listed as "building"
and runs on a background thread. All reading happens in a child process
(`build_process.py`: its own interpreter,
a memory cap, killed after `BUILD_SECONDS`), reporting `dataset.progress`
(`stage: "read"`, in files) and ending with `dataset.ready` or `dataset.failed`.

A build writes into `datasets/.staging-<id>…/` and only a finished build is moved into
the dataset's folder, under `builds_lock`; cancelling (`cancel_dataset`) or stopping
the lab (`stop_building`) marks the dataset failed at once, under the same lock, and a
build still running then finds it was stopped and throws its work away. What was asked
for is kept in `request.json` until the dataset is ready, so a failed, cancelled or
interrupted dataset can be made again (`retry_dataset`).
"""

import json
import logging
import os
import shutil
import signal
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from modellab import hardware
from modellab.catalogue import owner as catalogue_owner
from modellab.datasets import build_process
from modellab.datasets.build_report import Collector, interrupted_report
from modellab.datasets import extract as ex
from modellab.datasets import fetch as fe
from modellab.datasets import hub, hub_rows, records, spark
from modellab.datasets import outpost_mcp_receipts as receipts
from modellab.datasets import received_mark
from modellab.datasets import sources as src
from modellab.datasets import uploads as up
from modellab.datasets.cleaning import CleaningStep, stored_steps
from modellab.datasets.sources import max_dataset_bytes
from modellab.datasets.store import (
    _ID_PATTERN,
    SAMPLE_PATH,
    DatasetInfo,
    Processor,
    open_dataset_folder,
    datasets_dir,
    _remove_folder,
    _write_json,
    clear_half_converted,
    read_dataset,
)
from modellab.downloads import service as downloads
from modellab.downloads.safefs import CompletedFile, Folder, UnsafeFile
from modellab.errors import LabError

logger = logging.getLogger(__name__)

IN_REQUEST_BYTES = 5_000_000  # the most a build done in the request may read
BUILD_SECONDS = 120.0  # the most the reading child may take before it is ended...
READ_BYTES_PER_SECOND = 1_000_000  # ...and a second more for each this many bytes it reads past the first 100 MB
# The most the request's quick look at a folder may take; a folder not listed by then (a
# slow disk, a large tree) is built in the background, where the build can be cancelled.
QUICK_SCAN_SECONDS = 2.0
# The records a dataset is written as take about half its text (0.51 measured on
# TinyStories, 0.69 on text of random words, which compresses worse); this much is
# counted when checking a build will fit. A build that needs more than that is still
# stopped cleanly if the disk runs low while it writes (`_read_in_child`).
RECORDS_PER_TEXT_BYTE = 0.75
DISK_CHECK_SECONDS = 0.5  # how often the free disk is looked at while the reading child writes
PLACEMENT_FILE = ".publishing-downloads.json"
REQUEST_FILE = "request.json"  # what was asked for, kept until the dataset is ready
_PROGRESS_SECONDS = 0.1  # the least time between two progress events of one download
_POLL_SECONDS = 0.1  # how often the build thread looks at its child and its stop flag

# Tests only: a test that does not test the child reads in the build thread instead, to
# save the child's start-up (about a second); and a test may give the child another
# reader (a module-level function, so the child can import it), for files or (`HUB_READ`)
# for the Parquet files of a Hub source.
READ_IN_CHILD = True
READ = build_process.read_files
HUB_READ = hub_rows.read_parquet

_SOURCES = TypeAdapter(list[src.Source])
_EXPANDED_SOURCES = (src.SiteSource, src.OutpostSource, src.ZimSource, src.ExportSource)
# These suffixes are always parsed in the bounded build child, even for a tiny
# file, including the markup formats which retain their original plain text.
_CHILD_SUFFIXES = {".epub", ".docx", ".odt", ".rst", ".org", ".tex", ".csv", ".jsonl", ".pdf"}


def _child_file(name: str, kind: str | None) -> bool:
    return kind not in {None, "text", "html"} or Path(name).suffix.lower() in _CHILD_SUFFIXES


def _file_format(name: str, kind: str) -> str:
    """The source format, including Markdown and plain-text markup."""
    if kind == "text":
        suffix = Path(name).suffix.lower()
        return suffix[1:] if suffix in {".md", ".rst", ".org", ".tex"} else "text"
    return kind


class _Publisher:
    """Anything with the event bus's `publish`; this one, the default, tells nobody."""

    def publish(self, event: dict) -> None:
        pass


class _Stopped(Exception):
    """The build was cancelled, or the lab is stopping: its work is thrown away."""


# ---------------------------------------------------------------- checking the request


def _check_local_source(data_dir: Path, path: str, *, zim: bool = False) -> Path:
    """Resolve a selected filesystem source for planning and retries."""
    from modellab.path_policy import confined_path
    folder = confined_path(data_dir, Path(path))
    selected = Path(path).expanduser()
    if zim and (not selected.is_file() or selected.is_symlink() or selected.suffix.lower() != ".zim"):
        raise LabError("source_not_found", f"There is no regular ZIM archive at {path}.", "Choose a local .zim file.")
    if not zim and not folder.is_dir():
        raise LabError(
            "source_not_found",
            f"There is no folder at {path}.",
            "Check the path, or use the built-in sample.",
        )
    # The dataset is written under the data directory. A source folder that holds
    # it would be written into and would feed on earlier datasets; one inside it
    # would read the lab's own files (earlier datasets, tokenisers) as new text.
    data = Path(data_dir).resolve()
    if data.is_relative_to(folder) or folder.is_relative_to(data):
        where = "contains" if data.is_relative_to(folder) else "is inside"
        raise LabError(
            "source_contains_data",
            f"The {'archive' if zim else 'folder'} {folder} {where} the lab's own data folder ({data}), "
            "so the dataset would read or write the lab's own files.",
            "Pick a folder that neither holds the data folder nor is inside it, "
            "or set MODELLAB_DATA to a data folder somewhere else.",
        )
    return folder


def check_sources(data_dir: Path, source_dir: str | None, sources: list | None) -> list:
    """The sources to read, each checked as far as it can be without reading it.

    The old request (no `sources`) reads `source_dir`, or the sample when that is None;
    `source_dir` given beside `sources` is read first. A folder is resolved; an address
    is checked for its form and for being written as a private address (the name is
    looked up when it is fetched).
    """
    if sources is None:
        sources = [src.SampleSource(type="sample")] if source_dir is None else []
    if source_dir is not None:
        sources = [src.FolderSource(type="folder", path=source_dir), *sources]
    if not sources:
        raise LabError("no_sources", "A dataset needs at least one source.", "Add a folder, a file, some text or the sample.")
    checked = []
    confirmed = 0  # what the sources' confirmed sizes come to together, held to the cap too
    for source in sources:
        if isinstance(source, (src.UrlSource, src.PublicSource, src.HubSource)):
            manager = downloads.available(data_dir)
            lid = source.download_location_id or (manager.settings.get("download_location_id", "local") if manager else "local")
            if lid != "local":
                from modellab.locations import location_root
                with location_root(data_dir, lid):
                    pass
            source = source.model_copy(update={"download_location_id": lid})
        size = source.confirmed_bytes if isinstance(getattr(source, "confirmed_bytes", None), int) else None
        # A Hub source's confirmed bytes are a ceiling, charged a file at a time as each is
        # fetched (`hub.gather`), so a split larger than the cap can still give a small text.
        if size is not None and not isinstance(source, src.HubSource):
            confirmed += size
            if confirmed > size:
                _check_cap("The sources together", confirmed, plural=True)
        if isinstance(source, (src.FolderSource, src.OutpostSource, src.ExportSource)):
            if isinstance(source, src.FolderSource) and source.location_id:
                from modellab.datasets.linked import source_folder
                with source_folder(data_dir, source.location_id, source.path) as opened:
                    source._resolved_path = str(opened.path)
                    node = opened.stat()
                    source._root_identity = [node.st_dev, node.st_ino]
                source.storage_mode = source.storage_mode or "in_place"
                checked.append(source)
                continue
            if isinstance(source, src.FolderSource) and source.storage_mode:
                raise LabError("bad_source_folder", "This folder choice needs a registered location.",
                               "Choose a storage location for this folder.")
            folder = _check_local_source(data_dir, source.path)
            source = source.model_copy(update={"path": str(folder)})
            if isinstance(source, src.FolderSource):
                node = folder.stat()
                source._root_identity = [node.st_dev, node.st_ino]
                source._entries = None
                from modellab.datasets.export_read import MARKER

                if (folder / MARKER).exists() or (folder / MARKER).is_symlink():
                    source = src.ExportSource(type="export", path=str(folder))
        elif isinstance(source, src.ZimSource):
            path = _check_local_source(data_dir, source.path, zim=True)
            source = source.model_copy(update={"path": str(path)})
        elif isinstance(source, src.SiteSource):
            from modellab.datasets.site import check_start

            check_start(source.start_url, source.path_prefix)
        elif isinstance(source, src.OutpostMcpSource):
            receipts.read(data_dir, source.receipt_id)
        elif isinstance(source, src.UploadSource):
            up.get_upload(data_dir, source.id)
        elif isinstance(source, src.PublicSource):
            entry = src.public_text(source.id)
            if entry["bytes"] > src.MAX_BYTES and source.confirmed_bytes != entry["bytes"]:
                raise _not_confirmed(entry["title"], entry["bytes"])
            _check_cap(entry["title"], entry["bytes"])
        elif isinstance(source, src.UrlSource):
            fe.check_url(source.url, resolve=False)
            if size is not None:
                _check_cap(source.url, size)
        checked.append(source)
    return checked


def _not_confirmed(what: str, size: int | None) -> LabError:
    """`download_not_confirmed` (409): a source over 50 MB whose size the person has not confirmed."""
    if size is None:
        return LabError(
            "download_not_confirmed",
            f"{what} is more than the {src.MAX_BYTES // 1_000_000} MB the lab fetches in one go, and its server does not "
            "say how large it is, so it is downloaded in the background once you confirm that.",
            'Make the dataset again with confirmed_bytes "unknown": it is then taken up to the most a dataset may take, '
            "counted as it arrives.",
            status=409,
        )
    return LabError(
        "download_not_confirmed",
        f"{what} is {hardware.gigabytes(size)}, more than the {src.MAX_BYTES // 1_000_000} MB the lab fetches in one go, "
        "so it is downloaded in the background, once you confirm its size.",
        "Check its size, then make the dataset again with that size confirmed (confirmed_bytes).",
        status=409,
    )


def _check_cap(what: str, size: int, plural: bool = False) -> None:
    cap = max_dataset_bytes()
    if size > cap:
        raise LabError(
            "dataset_too_large",
            f"{what} {'come to' if plural else 'is'} {hardware.gigabytes(size)}, more than the {hardware.gigabytes(cap)} "
            "a dataset may take.",
            "Choose a smaller source, or start the lab with a larger MODELLAB_MAX_DATASET_BYTES.",
            status=413,
        )


def _label(data_dir: Path, source) -> str:
    """How a source is named to the person: its folder, file name, title or address."""
    if isinstance(source, (src.FolderSource, src.OutpostSource, src.ExportSource, src.ZimSource)):
        return source.path
    if isinstance(source, src.SiteSource):
        return source.start_url
    if isinstance(source, src.OutpostMcpSource):
        receipt, _ = receipts.read(data_dir, source.receipt_id)
        return f"Passage {receipt.passage_id} · {receipt.heading}"
    if isinstance(source, src.UploadSource):
        return up.get_upload(data_dir, source.id).name
    if isinstance(source, src.TextSource):
        return source.title
    if isinstance(source, src.PublicSource):
        return src.public_text(source.id)["title"]
    if isinstance(source, src.UrlSource):
        return source.url
    if isinstance(source, src.HubSource):
        return f"{source.id} ({source.config}, {source.split})"
    return "The built-in sample"


def _scan_folder(data_dir, source, *, quick, should_stop, report=None):
    """Reuse a completed scan of this root. A quick scan can defer a large tree."""
    if source._entries is None:
        Path(data_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data_dir, prefix=".dataset-scan-") as scratch:
            out = Path(scratch)
            scan = [{"root": source._resolved_path or source.path, "extensions": source.extensions, "root_identity": source._root_identity, "quick": quick}]
            if READ_IN_CHILD:
                result = _read_in_child(scan, out, should_stop, lambda *_: None, read=build_process.scan_folder,
                                        data_dir=data_dir, report=report)
            else:
                build_process.scan_folder(scan, out, None)
                result = json.loads((out / "result.json").read_text(encoding="utf-8"))
            source._entries = result["entries"]
    return source._entries


def needs_background(data_dir: Path, sources: list) -> bool:
    """Whether making the dataset needs to outlast the request. Small plain text,
    Markdown and HTML may wait for their child reader and return ready."""
    total = 0
    planning_until = time.monotonic() + 2.0
    for source in sources:
        if isinstance(source, (src.UrlSource, src.PublicSource, src.HubSource, *_EXPANDED_SOURCES)):
            return True
        if isinstance(source, src.FolderSource):
            if time.monotonic() >= planning_until:
                return True
            entries = _scan_folder(data_dir, source, quick=True, should_stop=lambda: False)
            if entries is None:
                return True
            for entry in entries:
                if _child_file(entry["path"], entry["kind"]):
                    return True
                total += entry["size"]
        elif isinstance(source, src.OutpostMcpSource):
            receipt, _ = receipts.read(data_dir, source.receipt_id)
            total += receipt.bytes
        elif isinstance(source, src.UploadSource):
            info = up.get_upload(data_dir, source.id)
            if _child_file(info.archive_path or info.name, ex.kind_for_name(info.archive_path or info.name)):
                return True
            total += info.bytes
        elif isinstance(source, src.TextSource):
            total += len(source.text.encode("utf-8"))
        else:
            total += SAMPLE_PATH.stat().st_size
        if total > IN_REQUEST_BYTES:
            return True
    return False


# ---------------------------------------------------------------- gathering


def _progress_for(dataset_id: str, index: int, bus):
    """`(stage, label) -> on_progress(done, total)`: each callback publishes
    `dataset.progress` events at most every `_PROGRESS_SECONDS` (and the last one)."""

    def progress_for(stage: str, label: str):
        last = 0.0

        def progress(done: int, total: int | None) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last >= _PROGRESS_SECONDS or done == total:
                last = now
                bus.publish({
                    "type": "dataset.progress", "dataset_id": dataset_id, "stage": stage,
                    "source": index, "label": label, "done": done, "total": total,
                })  # fmt: skip

        return progress

    return progress_for


def _download(dataset_id: str, index: int, label: str, url: str, bus, should_stop) -> fe.Fetched:
    """Fetch `url`, publishing `dataset.progress` events (`stage: "download"`)."""
    return fe.fetch(url, on_progress=_progress_for(dataset_id, index, bus)("download", label), should_stop=should_stop)


class _Budget:
    """The per-dataset cap (`sources.max_dataset_bytes`), counted across all of a
    build's sources, before each is fetched or downloaded (and, for a download of no
    stated size, as it arrives: it may take only what is left)."""

    def __init__(self) -> None:
        self.cap = max_dataset_bytes()
        self.used = 0

    def left(self) -> int:
        return max(0, self.cap - self.used)

    def take(self, size: int, what: str) -> None:
        if self.used + size > self.cap:
            raise LabError(
                "dataset_too_large",
                f"{what} would bring the dataset to {hardware.gigabytes(self.used + size)}, more than the "
                f"{hardware.gigabytes(self.cap)} a dataset may take.",
                "Make the dataset from fewer or smaller sources, or start the lab with a larger MODELLAB_MAX_DATASET_BYTES.",
                status=413,
            )
        self.used += size

    def give(self, size: int) -> None:
        """Give back what was charged for a source that was not taken after all."""
        self.used = max(0, self.used - size)


def _room_for_file(data_dir: Path, dataset_id: str, size: int, key: str, url: str, sha256: str | None, location_id: str) -> None:
    """Room for one file a Hub source is about to fetch: what of it is still to come (all
    of it, or what its download, begun before, has left), with every other download under
    way counted, the dataset's own others among them."""
    service = downloads.service_for(data_dir)
    begun = service.find(dataset_id, key, url, size, sha256)
    needed = size if begun is None else (0 if begun["state"] == "completed" else max(0, size - begun["received_bytes"]))
    lid = begun.get("location_id", "local") if begun else location_id
    if lid != "local":
        service.check_room(needed, begun["id"] if begun else None, lid)
    else:
        _check_room(data_dir, needed, 0, 0, "now", except_id=begun["id"] if begun else None)


def _check_room(
    data_dir: Path, downloaded: int, written: int, cleaned: int, when: str, except_dataset: str | None = None, except_id: str | None = None
) -> None:
    """Refuse (`disk_low`, 507), with the numbers, a build whose downloads and writing
    would leave the disk with less than the downloads' reserve free (the larger of 1 GB
    and three checkpoints of the run training now: `DownloadService.reserve`), counting
    what the other downloads under way still have to write (those of `except_dataset`,
    the dataset itself, are in `downloaded` already)."""
    service = downloads.available(data_dir)
    if service is None:  # downloads unavailable: the disk is still checked, with the 1 GB floor and nothing pending
        free, reserve, pending = hardware.probe(hardware._disk_free, Path(data_dir)), downloads.DISK_RESERVE_BYTES, 0
    else:
        free = hardware.probe(service.free_bytes, data_dir)
        reserve = service.reserve()
        pending = service.pending_bytes(except_id=except_id, except_dataset=except_dataset, device=Path(data_dir).stat().st_dev)
    if free is None:
        return
    needed = downloaded + written + cleaned
    if free - pending - needed >= reserve:
        return
    parts = [f"{hardware.gigabytes(downloaded)} downloaded"] if downloaded else []
    parts.append(f"{hardware.gigabytes(written)} for its text and records")
    if cleaned:
        parts.append(f"{hardware.gigabytes(cleaned)} for a cleaned copy while it is read")
    if pending:
        parts.append(f"{hardware.gigabytes(pending)} for the downloads already under way")
    raise LabError(
        "disk_low",
        f"There is not room to make this dataset{" " + when if when else ""}: it needs about {hardware.gigabytes(needed + pending)} "
        f"({', '.join(parts)}), and the disk has {hardware.gigabytes(free)} free, of which the lab always leaves "
        f"{hardware.gigabytes(reserve)}.",
        "Free some space on the disk that holds the lab's data folder, or make the dataset from less.",
        status=507,
    )


def _planned(data_dir: Path, sources: list, cleaning: list[dict], dataset_id: str | None = None) -> tuple[int, int, int]:
    """What a build of `sources` will put on the disk, before any of it is fetched:
    (downloaded, written, cleaned). Written is the text copied in (uploads, pasted text,
    a Hub split's text, files fetched in one go, counted at their 50 MB most) and its
    records (`RECORDS_PER_TEXT_BYTE` of all the text); cleaned is the largest file's
    cleaned copy, written only with cleaning steps. A download of no stated size counts
    nothing here, nor does a Hub split's Parquet files: they are held to the cap and the
    disk as each arrives or is about to start. A download the dataset already has (made
    again after a failure) counts only what it still has to write."""
    service = downloads.available(data_dir)
    downloaded = copied = text = largest = 0
    for index, source in enumerate(sources):
        size = 0
        if isinstance(source, _EXPANDED_SOURCES):
            # Size is unknown until the child reads the selected pages or documents.
            # Its cap is the shared remaining budget and its free disk is monitored.
            continue
        if isinstance(source, src.FolderSource):
            for entry in source._entries or []:
                largest = max(largest, entry["size"])
                size += entry["size"]
            if source.storage_mode == "copy":
                copied += size
            text += size
            continue
        if isinstance(source, src.OutpostMcpSource):
            receipt, _ = receipts.read(data_dir, source.receipt_id)
            size = receipt.bytes
            copied += size
        elif isinstance(source, src.UploadSource):
            size = up.get_upload(data_dir, source.id).bytes
            copied += size
        elif isinstance(source, src.TextSource):
            size = len(source.text.encode("utf-8"))
            copied += size
        elif isinstance(source, src.SampleSource):
            size = SAMPLE_PATH.stat().st_size
        elif isinstance(source, src.HubSource):
            size = source.max_bytes  # its text, kept in the dataset
            copied += size
        else:  # a web address or a public text
            confirmed = source.confirmed_bytes
            if isinstance(source, src.PublicSource):
                entry = src.public_text(source.id)
                confirmed, url, sha256 = entry["bytes"], entry["url"], entry.get("sha256")
            else:
                url, sha256 = source.url, None
            if isinstance(confirmed, int) and confirmed > src.MAX_BYTES:
                size = confirmed  # downloaded, then moved into the dataset: on the disk once
                begun = service.find(dataset_id, f"source {index}", url, size, sha256) if dataset_id and service else None
                lid = begun.get("location_id", "local") if begun else source.download_location_id or "local"
                if service and service._destination_device(lid) != Path(data_dir).stat().st_dev:
                    needed = size if begun is None else max(0, size - begun["received_bytes"])
                    service.check_room(needed, begun["id"] if begun else None, lid)
                elif begun is None:
                    downloaded += size
                elif begun["state"] != "completed":
                    downloaded += max(0, size - begun["received_bytes"])
            elif confirmed != "unknown":
                size = src.MAX_BYTES if not isinstance(confirmed, int) else confirmed
                if source.download_location_id in (None, "local"):
                    copied += size
        text += size
        largest = max(largest, size)
    written = copied + int(text * RECORDS_PER_TEXT_BYTE)
    return downloaded, written, largest if cleaning else 0


@dataclass
class _Used:
    """A download a build used: its file, and what becomes of it once the dataset is
    ready (moved into its `sources/` under `keep_as`, or, with None, removed)."""

    download_id: str
    completed: CompletedFile
    keep_as: str | None


@contextmanager
def _unchanged_download():
    try:
        yield
    except (FileNotFoundError, UnsafeFile) as error:
        raise LabError("source_changed", f"A downloaded file changed while the dataset was being made ({error}).",
                       "Check the download and retry the dataset.") from error


def _downloader(data_dir: Path, dataset_id: str, index: int, bus, should_stop, used: list[_Used], location_id: str = "local", *, source_type: str | None = None):
    """`download(url, size, sha256, label, key, file_name, keep_as) -> CompletedFile` for a build:
    the download made for this dataset's `key` (carried on, resumed or retried if the
    dataset was made before), else a new one; waited for, its progress published as
    `dataset.progress` (`stage: "download"`). Returns the downloaded file."""
    service = downloads.service_for(data_dir)
    progress_for = _progress_for(dataset_id, index, bus)

    def download(
        url: str, size: int | None, sha256: str | None, label: str, key: str, file_name: str, keep_as: str | None, limit: int | None = None
    ) -> CompletedFile:
        found = service.find(dataset_id, key, url, size, sha256)
        if found is None:
            found = service.start(
                url, label, file_name, expected_bytes=size, sha256=sha256,
                purpose={"kind": "dataset", "dataset_id": dataset_id, "key": key, "source": index,
                         **({"source_type": source_type} if source_type else {})},
                note=f"Started for a dataset: {label}.", limit_bytes=limit, location_id=location_id,
            )  # fmt: skip
        elif found["state"] == "paused":
            found = service.resume(found["id"])  # the person made the dataset again: they want it
        elif found["state"] == "needs_attention":
            found = service.retry(found["id"])
        service.claim(found["id"])
        progress = progress_for("download", label)
        try:
            with _unchanged_download():
                completed = service.wait(found["id"], should_stop, lambda dto: progress(dto["received_bytes"], dto["total_bytes"]))
        except BaseException:
            service.release(found["id"])
            raise
        used.append(_Used(found["id"], completed, keep_as))
        progress(completed.size, completed.size)
        return completed

    return download


@dataclass
class _Borrowed:
    """A Hub file the Downloads page fetched, read where it is by one build (lab-52o).
    Claimed, so it cannot be removed while it is read; `release` once it has been."""

    download_id: str
    completed: CompletedFile
    sha256: str
    release: Callable[[], None]


def _borrower(data_dir: Path, should_stop):
    """`reuse(url, size, sha256) -> _Borrowed | hub.CHANGED | None` for a Hub source: the
    completed Downloads-page file at exactly that address and size whose SHA-256 matched
    what its plan named (`DownloadService.find_hub_file`), with its bytes checked again
    (`wait`). `hub.CHANGED` when the file no longer matches that size and SHA-256, is not
    a plain single file, or is gone; None, as if there were none, when its folder is on a
    location that cannot be reached: the build then fetches it as before. It is never
    moved or removed: it stays in Downloads."""
    service = downloads.service_for(data_dir)

    def reuse(url: str, size: int, sha256: str | None):
        found = service.find_hub_file(url, size, sha256)
        if found is None:
            return None
        download_id = found["id"]
        service.claim(download_id)
        try:
            with _unchanged_download():
                completed = service.wait(download_id, should_stop)
            digest = service.detail(download_id)["integrity"]["sha256_actual"]
        except LabError as error:
            service.release(download_id)
            # Changed, unsafe, or gone (its file, or the whole download removed just after
            # it was found): said in the note, and fetched as before.
            if error.code in ("source_changed", "download_missing", "unsafe_file", "download_not_found"):
                return hub.CHANGED
            if error.code.startswith("location_"):
                return None  # its folder is on a drive that cannot be reached now: fetched as before
            raise
        except BaseException:
            service.release(download_id)
            raise
        return _Borrowed(download_id, completed, digest, lambda: service.release(download_id))

    return reuse


def _decoder(staging: Path, should_stop, progress_for, data_dir: Path | None = None, *, report=None):
    """`decode(entry)` for a Hub source: `hub_rows.read_parquet` on one Parquet file, in a
    child process (as reading is), each in a folder of its own under `staging`."""

    def decode(entry: dict) -> dict:
        out = staging / f".decode-{uuid.uuid4().hex[:8]}"
        out.mkdir()
        progress = progress_for("decode", entry["label"])
        try:
            if READ_IN_CHILD:
                return _read_in_child([entry], out, should_stop, lambda done, total, _: progress(done, total), HUB_READ,
                                      data_dir=data_dir, report=report)
            return HUB_READ([entry], out, lambda done, total, _: progress(done, total))
        finally:
            shutil.rmtree(out, ignore_errors=True)

    return decode


def _gather(
    data_dir: Path, dataset_id: str, sources: list, staging: Path, bus, should_stop, used: list[_Used] | None = None,
    *, report: Collector | None = None,
) -> tuple[list, list]:
    """Turn each source into files to read; returns (manifest, a summary of each source).

    Uploads, pasted text and fetched files are copied into `staging/sources/` as `N-name`
    (N counts the sources from 1, so no two share a name); folders are only read, and so
    are downloaded files, where they are, each added to `used`.
    """
    used = [] if used is None else used
    budget = _Budget()
    kept = staging / "sources"
    kept.mkdir(parents=True, exist_ok=True)
    manifest: list[build_process.Entry] = []
    summaries: list[dict] = []
    for index, source in enumerate(sources):
        if should_stop():
            raise _Stopped
        if report is not None:
            report.sample()
        number = index + 1
        summary: dict = {"type": source.type, "label": _label(data_dir, source)}

        source_index = len(summaries)

        def add(path: str, file: Path | CompletedFile, kind: ex.Kind, **more) -> None:
            more.setdefault("format", _file_format(path, kind))
            location = {"download": file, "size": file.size} if isinstance(file, CompletedFile) else {"file": str(file)}
            manifest.append({"source": source_index, "path": path, **location, "kind": kind, "encoding": "utf-8", **more})

        if isinstance(source, _EXPANDED_SOURCES):
            # Only metadata crosses into the server. Every new reader runs inside a
            # fresh process, with its own memory/CPU deadline and cancellation.
            scratch = staging / f".source-{number}"
            scratch.mkdir()
            stage = "pages" if isinstance(source, src.SiteSource) else "documents"

            def progress(done: int, total: int | None, label: str) -> None:
                bus.publish({"type": "dataset.progress", "dataset_id": dataset_id, "stage": stage,
                             "source": index, "label": label, "done": done, "total": total})

            result = _read_in_child(
                [source.model_dump()], scratch, should_stop, progress, read=build_process.prepare_source,
                options={"max_bytes": budget.left()}, data_dir=data_dir, report=report,
            )
            budget.take(result["bytes"], summary["label"])
            if isinstance(source, src.ExportSource):
                for origin in result["sources"] or [summary]:
                    # An export contains standalone passages. Its origin describes the old lab;
                    # machine-specific identities must never be adopted as live source links.
                    provenance = {k: v for k, v in origin.items() if k not in
                                  ("storage_mode", "location_id", "relative_path", "root_identity", "documents")}
                    summaries.append({**provenance, "imported_from": source.path, "_import_private": result["private"]})
                manifest.extend({**entry, "source_base": source_index, "source": source_index + entry["source"]} for entry in result["files"])
            else:
                summary.update(source.model_dump(), bytes=result["bytes"])
                if isinstance(source, src.SiteSource):
                    summary.update(pages=result["pages"], fetched_bytes=result["fetched_bytes"])
                summaries.append(summary)
                manifest.extend({**entry, "source": source_index} for entry in result["files"])
            continue

        if isinstance(source, src.FolderSource):
            summary.update(path=source.path, extensions=source.extensions, text_column=source.text_column)
            if source.location_id:
                summary.update(location_id=source.location_id, storage_mode=source.storage_mode,
                               relative_path=source.path, root_identity=source._root_identity)
            for entry in _scan_folder(data_dir, source, quick=False, should_stop=should_stop, report=report):
                relative = entry["relative"]
                budget.take(entry["size"], f"{source.path}/{relative}")
                root = source._resolved_path or source.path
                discovered = {"root": root, "relative": relative, "root_identity": source._root_identity,
                              "identity": entry["identity"]}
                if source.storage_mode == "copy":
                    copy = kept / f"{number}-{len(manifest)}-{src.safe_file_name(Path(relative).name)}"
                    with ex.open_discovered(discovered) as stream, copy.open("xb") as target:
                        from modellab.datasets.linked import version
                        initial = version(os.fstat(stream.fileno()))
                        if initial[2] != entry["size"]:
                            raise LabError("source_changed", "The original file changed size. Try again once it is settled.")
                        left = initial[2]
                        while left and (block := stream.read(min(left, 1024 * 1024))):
                            target.write(block)
                            left -= len(block)
                        if left or version(os.fstat(stream.fileno())) != initial:
                            raise LabError("source_changed", "The original file changed during the copy.")
                    add(entry["path"], copy, entry["kind"], size=entry["size"], text_column=source.text_column)
                else:
                    add(entry["path"], Path(root) / relative, entry["kind"], size=entry["size"], **discovered,
                        linked=bool(source.location_id), text_column=source.text_column)
        elif isinstance(source, src.OutpostMcpSource):
            receipt, data = receipts.read(data_dir, source.receipt_id, touch=True)
            budget.take(receipt.bytes, summary["label"])
            copy = kept / f"{number}-passage-{receipt.passage_id}.txt"
            copy.write_bytes(data)
            summary.update(receipt.provenance())
            add(summary["label"], copy, "text", format="text")
        elif isinstance(source, src.UploadSource):
            budget.take(up.get_upload(data_dir, source.id).bytes, summary["label"])
            info, path = up.use_upload(data_dir, source.id)
            copy = src.resolve_inside(kept, f"{number}-{info.name}")
            shutil.copyfile(path, copy)
            summary.update(upload_id=info.id, bytes=info.bytes, text_column=source.text_column)
            if info.archive_path:
                summary.update(archive_name=info.archive_name, archive_path=info.archive_path)
            add(info.archive_path or info.name, copy, ex.kind_for_name(info.archive_path or info.name) or "text", text_column=source.text_column)
        elif isinstance(source, src.TextSource):
            budget.take(len(source.text.encode("utf-8")), source.title)
            name = src.safe_file_name(source.title, "pasted")
            copy = src.resolve_inside(kept, f"{number}-{name}" + ("" if name.endswith(".txt") else ".txt"))
            copy.write_bytes(source.text.encode("utf-8"))
            add(source.title, copy, "text", format="text")
        elif isinstance(source, src.SampleSource):
            budget.take(SAMPLE_PATH.stat().st_size, summary["label"])
            add("sample.txt", SAMPLE_PATH, "text")
        elif isinstance(source, src.HubSource):
            progress_for = _progress_for(dataset_id, index, bus)
            decode = _decoder(staging, should_stop, progress_for, data_dir, report=report)
            if report is not None:
                report.excluded_download()
            download = _downloader(data_dir, dataset_id, index, bus, should_stop, used,
                                   source.download_location_id or "local", source_type=source.type)
            text, provenance, rows = hub.gather(
                source, kept, number, should_stop, progress_for, decode, download=download,
                reuse=_borrower(data_dir, should_stop),
                room=lambda size, key, url, sha256: _room_for_file(data_dir, dataset_id, size, key, url, sha256, source.download_location_id or "local"),
                take=budget.take, give=budget.give, **({"place_all": True} if source.download_location_id not in (None, "local") else {}),
            )  # fmt: skip
            summary.update(provenance)
            add(summary["label"], text, "text", format="parquet", hub_rows=rows)
        else:  # fetched: an address the person gave, or a public text
            sha256 = None
            if isinstance(source, src.PublicSource):
                entry = src.public_text(source.id)
                url, size, sha256 = entry["url"], entry["bytes"], entry.get("sha256")
                summary.update(public_id=entry["id"], licence=entry["licence"], origin=entry["source"])
            else:
                url, size = source.url, source.confirmed_bytes
                summary["text_column"] = source.text_column
            name = src.safe_file_name(url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0], "download")
            unknown = size == "unknown"  # the person confirmed a file whose server states no size, up to the cap
            external = source.download_location_id not in (None, "local")
            if external and size is None:
                # Ask for the size first; registering a destination does not increase the
                # amount the person authorised the lab to fetch.
                from modellab.downloads.fetcher import probe
                size = probe(url)["bytes"]
                if size is None or size > src.MAX_BYTES:
                    raise _not_confirmed(url, size)
            if external or (source.confirmed_bytes is not None and (unknown or size > src.MAX_BYTES)):
                if report is not None:
                    report.excluded_download()
                limit = None
                if unknown:
                    limit = budget.left()
                    if source.confirmed_limit_bytes is not None:
                        limit = min(limit, source.confirmed_limit_bytes)
                else:
                    budget.take(size, summary["label"])  # before any of it is fetched
                download = _downloader(data_dir, dataset_id, index, bus, should_stop, used, source.download_location_id or "local")
                completed = download(url, None if unknown else size, sha256, summary["label"], f"source {index}", name,
                                f"{number}-{name}", limit)  # fmt: skip
                if unknown:
                    budget.take(completed.size, summary["label"])
                found = downloads.service_for(data_dir).detail(used[-1].download_id)
                with _unchanged_download(), completed.open() as stream:
                    fetched = fe.fetched_from_file(url, found["source"]["final_url"] or url, found["source"]["content_type"], stream)
                summary.update(url=url, final_url=fetched.final_url, fetched_at=found["timing"]["finished_at"],
                               content_type=fetched.content_type, bytes=completed.size, download_id=used[-1].download_id,
                               sha256=found["integrity"]["sha256_actual"])  # fmt: skip
                add(summary["label"], completed, fe.fetched_kind(fetched), encoding=fe.fetched_encoding(fetched), url=url,
                    content_type=fetched.content_type, text_column=getattr(source, "text_column", "text"),
                    format=_file_format(urlsplit(fetched.final_url).path, fe.fetched_kind(fetched)))  # fmt: skip
                summaries.append(summary)
                continue
            try:
                fetched = _download(dataset_id, index, summary["label"], url, bus, should_stop)
            except fe.TooLarge as error:
                raise _not_confirmed(url, error.size) from None
            budget.take(len(fetched.data), summary["label"])
            copy = src.resolve_inside(kept, f"{number}-{name}")
            copy.write_bytes(fetched.data)
            summary.update(
                url=fetched.url,
                final_url=fetched.final_url,
                fetched_at=fetched.fetched_at,
                content_type=fetched.content_type,
                bytes=len(fetched.data),
            )
            add(
                summary["label"],
                copy,
                fe.fetched_kind(fetched),
                encoding=fe.fetched_encoding(fetched),
                url=fetched.url,
                content_type=fetched.content_type,
                text_column=getattr(source, "text_column", "text"),
                format=_file_format(urlsplit(fetched.final_url).path, fe.fetched_kind(fetched)),
            )
        summaries.append(summary)
    return manifest, summaries


# ---------------------------------------------------------------- reading, and the result


# Interactive requests share the two native readers. Search and prefix sampling
# must not each admit another pair of memory-limited processes at the same time.
_split_readers = threading.BoundedSemaphore(2)


def read_split_in_child(read, options: dict, *, busy_code: str, check_stop=None) -> dict:
    """Read a bounded result from prepared split files in an isolated process."""
    if not _split_readers.acquire(blocking=False):
        raise LabError(busy_code, "Two requests are already reading dataset text.", "Try again in a moment.", status=409)
    def stopped():
        if check_stop is not None:
            check_stop()
        return False

    try:
        with tempfile.TemporaryDirectory() as temporary:
            return _read_in_child([], Path(temporary), stopped, None, read=read, options=options, seconds_limit=8)
    finally:
        _split_readers.release()


def _staged_disk_checker(data_dir: Path, disk_path: Path | None = None, *, reader: bool = True):
    """Check the ordinary download reserve while a staged job is writing."""
    service = downloads.available(data_dir)
    reserve = service.reserve() if service is not None else downloads.DISK_RESERVE_BYTES
    looked = time.monotonic()

    def check() -> None:
        nonlocal looked
        if time.monotonic() - looked < DISK_CHECK_SECONDS:
            return
        looked = time.monotonic()
        if service is not None and disk_path is None:
            free = hardware.probe(service.free_bytes, service.root)
        else:
            free = hardware.probe(hardware._disk_free, disk_path or data_dir)
        if free is not None and free < reserve:
            cleanup = " and what it had written was removed" if reader else ""
            raise LabError(
                "disk_low",
                f"The disk ran low while the dataset was being made ({hardware.gigabytes(free)} free; the lab always "
                f"leaves {hardware.gigabytes(reserve)}), so it was stopped{cleanup}.",
                "Free some space on the disk that holds the lab's data folder, then retry the dataset.",
                status=507,
            )

    return check


def _read_in_child(
    manifest: list, out: Path, should_stop, progress, read=None, options: dict | None = None, data_dir: Path | None = None,
    *, estimated_bytes: int = 0, disk_path: Path | None = None, seconds_limit: float | None = None,
    report: Collector | None = None,
) -> dict:
    """`read` (`READ`, unless given) in a child process writing into `out`, with
    `options` as its keywords, ended if the build stops or takes too long, or (given the
    `data_dir`) if the disk falls below the downloads' reserve while it writes; returns
    the `result.json` it writes."""
    # A large build is given time by its size: the first 100 MB in the first two minutes,
    # then at least a megabyte a second (streaming reads ten to twenty times that).
    size = 0
    for entry in manifest:
        if "root" in entry or "file" not in entry:
            size += entry.get("size", 0)
            continue
        try:
            size += os.stat(entry["file"]).st_size
        except OSError:
            pass
    extra = max(0, max(size, estimated_bytes) - 100_000_000) / READ_BYTES_PER_SECOND
    seconds = BUILD_SECONDS + extra
    quick_scan = read is build_process.scan_folder and manifest[0].get("quick")
    if quick_scan:
        seconds = QUICK_SCAN_SECONDS
    if read is build_process.prepare_source and manifest[0]["type"] == "site":
        # Network waits and the mandatory one-second pauses consume wall time,
        # while parsing keeps its existing CPU budget. Slow sites can time out.
        seconds += 10 * manifest[0]["max_pages"]
    cpu_seconds = build_process.CPU_LIMIT_SECONDS + extra
    if seconds_limit is not None:
        seconds = cpu_seconds = seconds_limit
    from modellab.path_policy import snapshot
    if policy := snapshot(data_dir):
        options = {**(options or {}), "_folder_policy": policy}
    check_space = _staged_disk_checker(data_dir, disk_path) if data_dir is not None else None
    if should_stop():
        raise _Stopped
    if report is not None:
        options = {**(options or {}), "_measure_build": True}
    process, queue = build_process.start(manifest, out, read or READ, options, cpu_seconds)
    helper_possible = bool(manifest and manifest[0].get("type") == "zim")
    child = report.attach(process.pid, may_spawn=helper_possible) if report is not None else None
    deadline = time.monotonic() + seconds
    try:
        while True:
            if report is not None:
                report.sample()
            if should_stop():
                raise _Stopped
            if check_space is not None:
                check_space()
            if time.monotonic() > deadline:
                if quick_scan:
                    return {"entries": None}
                raise LabError(
                    "dataset_failed",
                    f"Reading the sources took longer than {f'{seconds:g}' if seconds < 1000 else f'{seconds:,.0f}'} seconds, so it was stopped.",
                    "Make the dataset from fewer or smaller files (PDFs are the slowest to read), "
                    "or split them across several datasets.",
                )
            try:
                message = queue.get(timeout=_POLL_SECONDS)
            except Empty:
                if not process.is_alive() and queue.empty():
                    raise LabError(
                        "dataset_failed",
                        f"The process reading the sources stopped unexpectedly (exit code {process.exitcode}).",
                        "Try again; a very large file can use up the memory it may have (about 2 GB).",
                    ) from None
                continue
            if message[0] == "progress":
                progress(*message[1:])
            elif message[0] == "measurement":
                if child is not None:
                    report.complete(child, message[1])
            elif message[0] == "ready":
                return json.loads((out / "result.json").read_text(encoding="utf-8"))
            elif message[0] == "lab_error":
                raise LabError(message[1], message[2], message[3])
            else:
                raise LabError(
                    "dataset_failed",
                    f"Reading the sources failed: {message[1]}.",
                    "Try again; if it fails again, the lab's log has the details.",
                )
    finally:
        if child is not None:
            report.sample(force=True)
        if process.is_alive():
            process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
        # Normally the reader reaps zimdump on SIGTERM. A resource limit or a
        # forced kill may have ended it first, leaving a helper in its group.
        if hasattr(os, "killpg") and manifest and manifest[0].get("type") == "zim" and process.pid:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.join(2)
        catalogue_owner.retain_child(process)
        queue.close()
        if child is not None:
            report.detach(child)
        if read is build_process.prepare_spark_files and process.is_alive():
            raise LabError("spark_failed", "The Spark preparation process could not be stopped.",
                           "Retry once the lab has finished closing the previous attempt.")


def _nothing_readable(summaries: list[dict], skipped: list[dict]) -> LabError:
    """The error for sources that gave no text, naming the first few reasons."""
    folders = [summary["label"] for summary in summaries if summary["type"] == "folder"]
    where = f"in {folders[0]}" if len(summaries) == 1 and folders else "in any of the sources"
    reasons = "; ".join(f"{skip['path']}: {skip['reason'].rstrip('.')}" for skip in skipped[:3])
    return LabError(
        "source_empty",
        f"No readable text was found {where}." + (f" Skipped: {reasons}." if reasons else ""),
        "Use Markdown, plain text (UTF-8), HTML or PDF files with a text layer, or name other extensions to read as text.",
    )


def _finished(info: DatasetInfo, sources: list, summaries: list[dict], result: dict) -> DatasetInfo:
    """The ready dataset's description, from what reading gave."""
    if not result["files"]:
        raise _nothing_readable(summaries, result["skipped"])
    private = info.private
    for summary in summaries:
        if summary.pop("_import_private", False):
            private = True
        summary.update(files=0, chars=0)
    for entry in result["files"]:
        for source, chars in entry.get("source_chars", {entry["source"]: entry["chars"]}).items():
            summary = summaries[int(source)]
            summary["files"] += 1
            summary["chars"] += chars
    total = result["stats"]["chars"]
    result["stats"]["by_source"] = [
        {"source": index, "chars": summary["chars"], "share": summary["chars"] / total if total else 0}
        for index, summary in enumerate(summaries)
    ]
    folders = [source.path for source in sources if isinstance(source, src.FolderSource)]
    for index, summary in enumerate(summaries):
        if summary.get("storage_mode") == "in_place":
            summary["documents"] = [doc.pop("original") for doc in result["files"] if doc["source"] == index and "original" in doc]
    return replace(
        info,
        source_dir=folders[0] if folders else None,
        private=private,
        files=result["files"],
        skipped=result["skipped"],
        train_chars=result["train_chars"],
        val_chars=result["val_chars"],
        preview=result["preview"],
        sources=summaries,
        stats=result["stats"],
        status="ready",
        error=None,
        format_version=result["format_version"],
        data_files=result["data_files"],
        splits=result["splits"],
        split_rule=result["split_rule"],
        cleaning=result["cleaning"],
        fingerprint=result["fingerprint"],
        processor_receipt=result.get("processor_receipt"),
    )


# ---------------------------------------------------------------- building in the background


@dataclass
class _Build:
    """One build running in the background."""

    data_dir: Path
    upload_ids: set[str]
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    directory_identity: tuple[int, int] | None = None
    report: Collector | None = None


@contextmanager
def _build_folder(directory, identity):
    """Retain write authority only for the physical folder admitted by this attempt."""
    with open_dataset_folder(directory) as folder:
        node = folder.stat()
        if identity is not None and (node.st_dev, node.st_ino) != identity:
            raise _Stopped
        yield folder


def _prepared_output(info: DatasetInfo) -> dict:
    return {"record_files": len(info.data_files), "record_bytes": sum(file["bytes"] for file in info.data_files)}


def _record_stage(data_dir, info, build, stage):
    """Keep coarse active evidence for interruption recovery, never across attempts."""
    report = build.report
    report.stage(stage)
    with builds_lock:
        if _builds.get(info.id) is not build or build.stop.is_set():
            raise _Stopped
        directory = datasets_dir(data_dir) / info.id
        with _build_folder(directory, build.directory_identity) as folder:
            current = json.loads(folder.read("info.json"))
            if current.get("id") != info.id or current.get("status") != "building":
                raise _Stopped
            snapshot = replace(info, build_report=report.report("building"))
            try:
                _write_json(directory / "info.json", asdict(snapshot), expected_folder=folder)
            except UnsafeFile as error:
                raise _Stopped from error
            except OSError:
                logger.warning("Could not save interim build measurements for %s", info.id)


# Builds running now, by dataset id. The lock also covers every change of a building
# dataset's status, so a build and a cancel never both decide how it ended.
_builds: dict[str, _Build] = {}
builds_lock = threading.RLock()  # re-entered by a retry, which starts a build
_spark_slot = threading.Lock()
# A cancelled attempt may still own the group while a retry is registered.
_spark_builds: dict[int, _Build] = {}
# Small builds have no background job. Keep their sources reserved from the first
# check until they have their own copies, or have handed the work to a background job.
_request_uploads: dict[tuple[Path, str], set[str]] = {}


def is_building(dataset_id: str) -> bool:
    """Whether a build of `dataset_id` is registered now, in any lab of this process."""
    with builds_lock:
        return dataset_id in _builds


def building_ids(data_dir: Path) -> list[str]:
    """The ids of the datasets of `data_dir` building now."""
    with builds_lock:
        return [dataset_id for dataset_id, build in _builds.items() if build.data_dir == data_dir]


def _upload_ids(sources: list | None) -> set[str]:
    ids = {source.id for source in sources or () if isinstance(source, src.UploadSource)}
    ids.update(source.receipt_id for source in sources or () if isinstance(source, src.OutpostMcpSource))
    return ids


@contextmanager
def reserve_uploads(data_dir: Path, dataset_id: str, sources: list | None):
    """Keep a dataset request's uploaded sources until the request has finished."""
    key = (Path(data_dir), dataset_id)
    with builds_lock:
        _request_uploads[key] = _upload_ids(sources)
    from modellab.locations import reserve_locations
    lids = [getattr(source, field, None) for source in sources or () for field in ("location_id", "download_location_id")]
    try:
        with reserve_locations(data_dir, *lids):
            yield
    finally:
        with builds_lock:
            del _request_uploads[key]


@contextmanager
def unused_upload(data_dir: Path, upload_id: str):
    """Hold off new builds while an upload no current dataset needs is set aside."""
    with builds_lock:
        requests = (ids for (root, _), ids in _request_uploads.items() if root == data_dir)
        active = (build.upload_ids for build in _builds.values() if build.data_dir == data_dir)
        if any(upload_id in ids for ids in requests) or any(upload_id in ids for ids in active):
            raise LabError("upload_in_use", "A dataset is being made from this upload.",
                           "Wait for it to finish or cancel the dataset before deleting the upload.", status=409)
        yield


def _interrupted() -> dict:
    return {
        "code": "dataset_interrupted",
        "message": "Making the dataset was interrupted because the lab stopped before it finished.",
        "hint": "Retry it to make it again, or delete it.",
    }


def _cancelled() -> dict:
    return {"code": "dataset_cancelled", "message": "Making the dataset was cancelled.", "hint": "Retry it, or delete it."}


@contextmanager
def _spark_lease(datasets: Path, stop: threading.Event):
    while not stop.is_set():
        if _spark_slot.acquire(timeout=_POLL_SECONDS):
            try:
                with spark.lease(datasets, stop.is_set) as lock:
                    if lock is None or stop.is_set():
                        raise _Stopped
                    spark.check_previous_attempts(lock)
                    yield lock
                    return
            finally:
                _spark_slot.release()
    raise _Stopped


def _run_spark(data_dir, info, manifest, summaries, attempt, stopped, progress, stage, options, report) -> dict:
    if stopped():
        raise _Stopped
    attempt.check()
    staging = attempt.path
    prepared = _read_in_child(manifest, staging, stopped, progress, read=build_process.prepare_spark_files,
                              options=options, data_dir=data_dir, report=report)
    if stopped():
        raise _Stopped
    if not prepared["files"]:
        raise _nothing_readable(summaries, prepared["skipped"])
    expected = prepared["spark_input"]
    # A compact output line adds 17 bytes for the second key and string delimiters.
    input_bytes = expected["serialized_bytes"]
    output_bytes = min(spark.MAX_FILE_BYTES, input_bytes + 17 * len(expected["documents"]))
    other_bytes = max(0, spark.MAX_SPARK_BYTES - input_bytes - output_bytes)
    _check_room(data_dir, 0, output_bytes + other_bytes, 0, "before Spark starts", except_dataset=info.id)
    check_space = _staged_disk_checker(data_dir, reader=False)
    if stopped():
        raise _Stopped
    stage("Splitting documents with Spark")
    runtime = spark.require_runtime()
    spark.run(attempt, runtime, stopped, check_space, report=report)
    if stopped():
        raise _Stopped
    attempt.check()
    # The extraction handoff is already in memory. The writer must supply a new result.
    attempt.directory.unlink("result.json")
    attempt.check()
    writer_options = {key: prepared.pop(key) for key in ("cleaning_steps", "spark_input")}
    writer_options.update(files=prepared["files"], engine_version=runtime.version)
    written = _read_in_child([], staging, stopped, progress, read=build_process.write_spark_files,
                             options=writer_options, data_dir=data_dir, report=report)
    attempt.check()
    return {**prepared, **written}


def _run(data_dir: Path, info: DatasetInfo, sources: list, bus, build: _Build, cleaning: list[dict]) -> None:
    """Build a "building" dataset to "ready" or "failed"; runs on its own thread."""
    directory = datasets_dir(data_dir) / info.id
    # A name of its own: a cancelled build's thread may still be ending when a retry starts.
    use_spark = info.processor == "spark"
    attempt_name = f".staging-{info.id}-{'spark-' if use_spark else ''}{uuid.uuid4().hex[:8]}"
    staging = datasets_dir(data_dir.resolve() if use_spark else data_dir) / attempt_name
    spark_attempt = None
    error: dict | None = None
    lifetime = ExitStack()
    report = Collector(info.processor)

    def progress(done: int, total: int | None, path: str, stage: str = "read") -> None:
        report.sample()
        event = {"type": "dataset.progress", "dataset_id": info.id, "stage": stage, "label": path, "done": done, "total": total}
        if use_spark:
            with builds_lock:
                if _builds.get(info.id) is build and not build.stop.is_set():
                    bus.publish(event)
        else:
            bus.publish(event)

    def spark_stage(label: str) -> None:
        _record_stage(data_dir, info, build, "spark")
        progress(0, None, label, "spark")

    used: list[_Used] = []
    try:
        with builds_lock:
            if _builds.get(info.id) is not build or build.stop.is_set():
                raise _Stopped
            build.report = report
        _record_stage(data_dir, info, build, "sources")
        if use_spark:
            progress(0, None, "Waiting for local Spark", "spark")
            lock = lifetime.enter_context(_spark_lease(staging.parent, build.stop))
            if build.stop.is_set():
                raise _Stopped
            spark_attempt = lifetime.enter_context(spark.create_attempt(lock, attempt_name))
            spark_attempt.check()
        else:
            staging.mkdir(parents=True)
        manifest, summaries = _gather(data_dir, info.id, sources, staging, bus, build.stop.is_set, used, report=report)
        options = {"cleaning": cleaning} if cleaning else {}
        # Again, now the text is all here: its records, and a cleaned copy of the largest file.
        sizes = [entry["size"] if "size" in entry else Path(entry["file"]).stat().st_size for entry in manifest
                 if "size" in entry or Path(entry["file"]).is_file()]
        _check_room(data_dir, 0, int(sum(sizes) * RECORDS_PER_TEXT_BYTE), max(sizes, default=0) if cleaning else 0, "now its sources are in",
                    except_dataset=info.id)  # fmt: skip
        _record_stage(data_dir, info, build, "read")
        if use_spark:
            result = _run_spark(data_dir, info, manifest, summaries, spark_attempt, build.stop.is_set,
                                progress, spark_stage, options, report)
            if build.stop.is_set():
                raise _Stopped
        elif READ_IN_CHILD:
            result = _read_in_child(manifest, staging, build.stop.is_set, progress, options=options,
                                    data_dir=data_dir, report=report)
        else:
            result = READ(manifest, staging, progress, **options)
        received, mark = received_mark.state(data_dir, info.id)
        for summary in summaries if received else ():
            if "imported_from" in summary:
                # Not the staging folder it was unpacked into, which is gone once it is built.
                summary["imported_from"] = received_label(mark or {})
        finished = _finished(info, sources, summaries, result)
        _record_stage(data_dir, info, build, "publish")
        # These files can be large. Flush the outputs before taking either publication
        # lock, while other downloads and dataset requests can still run.
        if spark_attempt is not None:
            spark_attempt.check()
        with nullcontext(spark_attempt.directory) if spark_attempt else open_dataset_folder(staging) as prepared:
            for name in (records.DATA_FOLDER, "sources"):
                with prepared.folder(name) as output:
                    _flush_output(output)
        with builds_lock:
            if build.stop.is_set() or _builds.get(info.id) is not build:
                raise _Stopped
            service = downloads.service_for(data_dir) if used else None
            with service.placing_files() if service else nullcontext():
                _publish_build(directory, staging, finished, used, service, spark_attempt=spark_attempt,
                               build=build)
            del _builds[info.id]
            if use_spark:
                bus.publish({"type": "dataset.ready", "dataset_id": info.id})
        if not use_spark:
            bus.publish({"type": "dataset.ready", "dataset_id": info.id})
        return
    except (_Stopped, fe.FetchStopped):
        return  # whoever stopped it has said how it ended
    except LabError as failure:
        error = {"code": failure.code, "message": failure.message, "hint": failure.hint}
    except Exception as unexpected:
        if use_spark:
            logger.error("Making Spark dataset %s failed (%s)", info.id, type(unexpected).__name__)
        else:
            logger.exception("Making dataset %s failed", info.id)
        error = {
            "code": "dataset_failed",
            "message": f"Making the dataset failed ({type(unexpected).__name__}).",
            "hint": "Try again; if it fails again, the lab's log has the details.",
        }
    finally:
        try:
            if not use_spark:
                shutil.rmtree(staging, ignore_errors=True)
        finally:
            lifetime.close()
        # Claims are held only by the running manager; once the lab has closed it (it is
        # stopping), there is nothing to give back, and no manager is made to do so.
        if used and (service := downloads.running_service(data_dir)) is not None:
            for item in used:
                service.release(item.download_id)
        # Leaving the register and saying how it ended are one step: once this build is
        # no longer the registered one (cancelled, and perhaps retried as another), the
        # dataset is not its to write.
        failed = False
        with builds_lock:
            _spark_builds.pop(id(build), None)
            if _builds.get(info.id) is build:
                del _builds[info.id]
                if error is not None and not build.stop.is_set():
                    # There is no request to send this back on, so it is kept with the dataset.
                    logger.error("Making dataset %s failed: %s", info.id, error["message"])
                    report.sample(force=True)
                    updated = replace(info, status="failed", error=error, build_report=report.report("failed"))
                    try:
                        with _build_folder(directory, build.directory_identity) as folder:
                            _write_json(directory / "info.json", asdict(updated), expected_folder=folder)
                    except (FileNotFoundError, _Stopped):
                        pass
                    else:
                        failed = True
                        if use_spark:
                            bus.publish({"type": "dataset.failed", "dataset_id": info.id})
    if failed and not use_spark:
        bus.publish({"type": "dataset.failed", "dataset_id": info.id})


def _flush_output(folder: Folder) -> None:
    """Write the staged files and their containing directories to disk, leaves first."""
    for name in folder.names():
        if stat.S_ISDIR(folder.lstat(name).st_mode):
            with folder.folder(name) as child:
                _flush_output(child)
        else:
            with folder.open(name, "rb") as stream:
                os.fsync(stream.fileno())
    folder.fsync(strict=True)


def _publish_build(
    directory: Path, staging: Path, finished: DatasetInfo, used: list[_Used], service,
    *, spark_attempt: spark.Attempt | None = None, build: _Build | None = None,
) -> None:
    """The ready manifest commits publication. Until then every downloaded byte can
    return to its original name. The journal survives both a crash and failed rollback."""
    if spark_attempt is not None:
        spark_attempt.check()
    with _build_folder(directory, build.directory_identity if build else None) as dataset:
        ids = [item.download_id for item in used]
        # Persist the path to the journal before allowing an original to leave Downloads.
        with Folder.registered(dataset.path.parent) as datasets, Folder.registered(datasets.path.parent) as root:
            datasets.fsync(strict=True)
            root.fsync(strict=True)
        dataset.write(PLACEMENT_FILE, json.dumps(ids).encode(), durable=True, strict=True)
        try:
            with nullcontext(spark_attempt.directory) if spark_attempt else open_dataset_folder(staging) as prepared:
                for name in (records.DATA_FOLDER, "sources"):
                    prepared.rename_exclusive(name, dataset, name)
                dataset.fsync(strict=True)
                prepared.fsync(strict=True)
            with _unchanged_download():
                for item in used:
                    with item.completed.open():
                        pass
                for item in used:
                    if item.keep_as is not None and service.get(item.download_id).get("location_id", "local") == "local":
                        service.move_into(item.download_id, dataset.path / "sources" / item.keep_as, item.completed)
            if spark_attempt is not None:
                spark_attempt.check()
            if build is not None and build.report is not None:
                build.report.sample(force=True)
                finished = replace(finished, build_report=build.report.report("ready", output=_prepared_output(finished)))
            _write_json(directory / "info.json", asdict(finished), expected_folder=dataset)
        except BaseException:
            # A writer may fail after its atomic rename. The visible manifest decides
            # ownership in that case, just as it would after a process interruption.
            if json.loads(dataset.read("info.json"))["status"] != "ready":
                _settle_publication(dataset, ids, service, ready=False)
                raise
        try:
            _settle_publication(dataset, ids, service, ready=True)
        except Exception:
            # The dataset already owns its output. Retain the journal and the Hub
            # originals for another cleanup attempt when the lab opens.
            logger.exception("Finishing download cleanup for dataset %s on restart", finished.id)


def _settle_publication(dataset: Folder, ids: list, service, *, ready: bool) -> None:
    """Replay a publication forward or back. The journal contains IDs, never paths."""
    if not isinstance(ids, list) or not all(isinstance(value, str) and _ID_PATTERN.fullmatch(value) for value in ids):
        raise UnsafeFile("The dataset publication does not list valid download IDs")
    if ready:
        # Flush the actual manifest and its rename before retiring any Hub original.
        with dataset.open("info.json", "rb") as info:
            os.fsync(info.fileno())
        dataset.fsync(strict=True)
    first_error = None
    for download_id in ids:
        try:
            service.recover_placement(dataset.path.name, download_id, ready)
        except (LabError, OSError) as error:
            first_error = first_error or error  # restore independent files even when one is unavailable
    if first_error:
        raise first_error
    if ready:
        dataset.unlink(REQUEST_FILE)
    else:
        # All moved downloads are home. Anything else is unpublished output, including
        # an interrupted directory rename before the first download was placed.
        for name in (records.DATA_FOLDER, "sources"):
            dataset.remove_folder(name)
    dataset.fsync(strict=True)
    dataset.unlink(PLACEMENT_FILE)
    dataset.fsync(strict=True)


def _recover_publication(directory: Path, status: str, service=None) -> None:
    """Settle any publication left by an earlier build before it can be retried."""
    with open_dataset_folder(directory) as dataset:
        journal = dataset.read(PLACEMENT_FILE)
        if journal is None:
            return
        ids = json.loads(journal)
        if ids and service is None:
            service = downloads.service_for(directory.parent.parent)
        _settle_publication(dataset, ids, service, ready=status == "ready")


def pause_downloads(data_dir: Path, dataset_id: str) -> None:
    """A build of `dataset_id` was cancelled: its downloads under way are paused, kept for a retry."""
    service = downloads.available(data_dir)
    if service is None:
        return
    for dto in service.for_dataset(dataset_id):
        if dto["state"] in ("queued", "running", "verifying"):
            service.pause(dto["id"])


def _start(data_dir: Path, info: DatasetInfo, sources: list, bus, cleaning: list[dict],
           after: Callable[[str], None] | None = None) -> None:
    build = _Build(Path(data_dir), _upload_ids(sources))

    def run() -> None:
        try:
            _run(Path(data_dir), info, sources, bus, build, cleaning)
        finally:
            if after is not None:  # on the build's own thread, so it counts as the build's work
                try:
                    after(info.id)
                except Exception:
                    logger.exception("Finishing dataset %s after its build failed", info.id)

    build.thread = threading.Thread(target=run, name=f"dataset-{info.id}", daemon=True)
    with builds_lock:
        with open_dataset_folder(datasets_dir(data_dir) / info.id) as folder:
            node = folder.stat()
            build.directory_identity = (node.st_dev, node.st_ino)
        _builds[info.id] = build
        if info.processor == "spark":
            _spark_builds[id(build)] = build
        try:
            catalogue_owner.start_thread(build.thread, host=catalogue_owner.current(data_dir))
        except BaseException:
            _builds.pop(info.id, None)
            _spark_builds.pop(id(build), None)
            raise


def _end(data_dir: Path, dataset_id: str, error: dict) -> DatasetInfo | None:
    """Stop the build of `dataset_id`, if any, and mark it failed with `error`; call with
    `builds_lock` held. None if the dataset is not building."""
    build = _builds.pop(dataset_id, None)
    if build is not None:
        build.stop.set()
    info = read_dataset(data_dir, dataset_id)
    if info.status != "building":
        return None
    outcome = "cancelled" if error == _cancelled() else "interrupted"
    report = (build.report.report(outcome) if build is not None and build.report is not None
              else interrupted_report(info.build_report))
    info = replace(info, status="failed", error=error, processor_receipt=None, build_report=report)
    directory = datasets_dir(data_dir) / dataset_id
    try:
        with _build_folder(directory, build.directory_identity if build else None) as folder:
            _write_json(directory / "info.json", asdict(info), expected_folder=folder)
    except (FileNotFoundError, _Stopped):
        return None
    return info


def cancel_dataset(data_dir: Path, dataset_id: str, bus=None) -> DatasetInfo:
    """Cancel a dataset that is building: it is "failed" (cancelled) at once, and its
    download or reading child is ended. Raises `dataset_not_building` (409) otherwise."""
    with builds_lock:
        info = _end(data_dir, dataset_id, _cancelled())
        if info is not None and info.processor == "spark":
            (bus or _Publisher()).publish({"type": "dataset.failed", "dataset_id": dataset_id})
            return info
    if info is None:
        raise LabError(
            "dataset_not_building",
            f"The dataset {read_dataset(data_dir, dataset_id).name!r} is not being made, so there is nothing to cancel.",
            "Only a dataset that is still building can be cancelled.",
            status=409,
        )
    pause_downloads(data_dir, dataset_id)
    (bus or _Publisher()).publish({"type": "dataset.failed", "dataset_id": dataset_id})
    return info


def stop_building(data_dir: Path, timeout: float = 2.0) -> None:
    """Stop every dataset being built for `data_dir`, marking each interrupted, and wait
    up to `timeout` for their threads: the lab is stopping."""
    with builds_lock:
        ours = [(dataset_id, build) for dataset_id, build in _builds.items() if build.data_dir == Path(data_dir)]
        for dataset_id, _ in ours:
            try:
                _end(data_dir, dataset_id, _interrupted())
            except LabError:
                pass  # deleted meanwhile
        threads = {id(build): build for _, build in ours}
        for attempt, build in _spark_builds.items():
            if build.data_dir == Path(data_dir):
                build.stop.set()
                threads[attempt] = build
    deadline = time.monotonic() + timeout
    for build in threads.values():
        if build.thread is not None:
            build.thread.join(max(0.0, deadline - time.monotonic()))


def fail_interrupted_builds(data_dir: Path, service=None) -> None:
    """For when the lab starts: mark as interrupted every dataset still "building" (no
    build survives a restart; it can be retried), and clear half-made and half-deleted
    folders (the lab's own, named after an id) and records left half-written by a
    conversion (`store.convert_dataset`)."""
    datasets = datasets_dir(data_dir)
    if not datasets.is_dir():
        return
    if any(spark.is_staging(path.name) for path in datasets.iterdir()):
        try:
            with spark.lease(datasets, lambda: False, wait=False) as lock:
                if lock is not None:
                    spark.sweep(lock)
        except (ImportError, OSError, LabError):
            logger.warning("Keeping unfinished Spark staging because its lease could not be checked")
    for path in datasets.iterdir():
        if spark.is_staging(path.name):
            continue
        for prefix in (".staging-", ".deleting-"):
            if path.name.startswith(prefix) and _ID_PATTERN.match(path.name.removeprefix(prefix)):
                _remove_folder(path, "a dataset left half-made or half-deleted")
                break
        else:
            try:
                info = read_dataset(data_dir, path.name)
            except LabError:
                continue
            try:
                _recover_publication(path, info.status, service)
            except (LabError, OSError, ValueError) as error:
                logger.warning("Keeping unfinished publication for dataset %s: %s", path.name, error)
            clear_half_converted(path, info)  # a conversion cut short
            if info.status == "building":
                failed = replace(info, status="failed", error=_interrupted(), processor_receipt=None,
                                 build_report=interrupted_report(info.build_report))
                _write_json(path / "info.json", asdict(failed))


# ---------------------------------------------------------------- making and retrying


def _in_background(data_dir: Path, info: DatasetInfo, sources: list, bus, cleaning: list[dict], *,
                   label: str | None = None, after: Callable[[str], None] | None = None,
                   received: dict | None = None) -> DatasetInfo:
    """List `info` as building, keep what was asked for, and start building it.
    `received`: the mark of a dataset a control lab sent, kept before its `info.json`."""
    info = replace(
        info,
        status="building",
        error=None,
        processor_receipt=None,
        build_report=None,
        sources=[{"type": source.type, "label": label or _label(data_dir, source), "files": 0, "chars": 0}
                 for source in sources],
    )
    directory = datasets_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=received is None)
    if received is not None:
        received_mark.write_mark(directory, received)
    request = {"name": info.name, "sources": [source.model_dump() for source in sources], "cleaning": cleaning,
               "processor": info.processor}
    _write_json(directory / REQUEST_FILE, request)
    _write_json(directory / "info.json", asdict(info))
    _start(data_dir, info, sources, bus, cleaning, after)
    return info


def check_cleaning(cleaning: list | None) -> list[dict]:
    """The cleaning steps asked for (`cleaning.CleaningStep`s, or their dicts), as dicts
    in the order given; `cleaning_step_twice` if one is named twice."""
    steps = [CleaningStep.model_validate(step) for step in cleaning or []]
    names = [step.name for step in steps]
    for name in names:
        if names.count(name) > 1:
            raise LabError("cleaning_step_twice", f"The cleaning step {name!r} is asked for twice.", "Ask for each step once.")
    return [{"name": step.name, **step.options()} for step in steps]


def check_processor(processor: Processor, source_dir: str | None, sources: list | None) -> None:
    if processor == "python":
        return
    if processor != "spark":
        raise LabError("invalid_request", "Choose Python or Spark to make the dataset.", status=422)
    if source_dir is not None or any(not isinstance(source, (src.SampleSource, src.TextSource, src.UploadSource))
                                     for source in sources or []):
        raise LabError("spark_unsupported_source", "Spark can split the sample, pasted text and uploaded files.",
                       "Choose only those sources, or choose Python to make the dataset.")
    spark.require_runtime()


def create(
    data_dir: Path, info: DatasetInfo, source_dir: str | None, sources: list | None, bus, cleaning: list | None = None
) -> DatasetInfo:
    """Make the dataset `info` names (see `store.create_dataset`)."""
    bus = bus or _Publisher()
    steps = check_cleaning(cleaning)
    checked = check_sources(data_dir, source_dir, sources)
    if info.processor == "spark" or needs_background(data_dir, checked):
        _check_room(data_dir, *_planned(data_dir, checked, steps, info.id), "", except_dataset=info.id)
        return _in_background(data_dir, info, checked, bus, steps)

    # Small: done here. Written into a hidden directory and renamed into place, so a
    # half-written dataset is never listed.
    datasets = datasets_dir(data_dir)
    staging = datasets / f".staging-{info.id}"
    report = Collector(info.processor)
    report.stage("sources")
    staging.mkdir(parents=True)
    try:
        manifest, summaries = _gather(data_dir, info.id, checked, staging, bus, lambda: False, report=report)
        report.stage("read")
        if READ_IN_CHILD:
            result = _read_in_child(manifest, staging, lambda: False, lambda *_: None, options={"cleaning": steps},
                                    data_dir=data_dir, report=report)
        else:
            result = build_process.read_files(manifest, staging, cleaning=steps)
        info = _finished(info, checked, summaries, result)
        report.stage("publish")
        (staging / "result.json").unlink()
        report.sample(force=True)
        info = replace(info, build_report=report.report("ready", output=_prepared_output(info)))
        (staging / "info.json").write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        if not any((staging / "sources").iterdir()):
            (staging / "sources").rmdir()
        staging.rename(datasets / info.id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return info


def received_label(received_from: dict) -> str:
    """How a dataset a control lab sent is named as a source."""
    return f"An export received from {received_from.get('controller_name') or 'a control lab'}"


def build_received_export(data_dir: Path, folder: Path, *, name: str, private: bool, received_from: dict, bus=None,
                          after: Callable[[str], None] | None = None) -> DatasetInfo:
    """Fleet only (`fleet/peer_receive.py`): build a dataset from an export a control lab
    sent, unpacked into `folder` under `<data>/fleet/incoming/`.

    This is the ordinary asynchronous build of an export source, with the same reader,
    limits, disk checks and privacy rule as an export the person adds by hand. It skips
    only `_check_local_source`, whose refusal of folders inside the data folder stays in
    force for every other caller: nothing in `check_sources` or any browser route leads
    here. `after(dataset_id)` runs on the build's thread once the build has ended.
    """
    incoming = (Path(data_dir) / "fleet" / "incoming").resolve()
    resolved = Path(folder).resolve()
    if (Path(folder).is_symlink() or not resolved.is_dir() or not resolved.is_relative_to(incoming)
            or resolved == incoming):
        raise ValueError("a received export must be a folder inside the fleet's incoming folder")
    if not received_mark.valid(received_from):
        raise ValueError("a received export needs a whole received mark")
    info = DatasetInfo(
        id=uuid.uuid4().hex[:12],
        name=name,
        source_dir=None,
        files=[],
        skipped=[],
        train_chars=0,
        val_chars=0,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        preview="",
        format_version=records.FORMAT_VERSION,
        private=private,
    )
    sources = [src.ExportSource(type="export", path=str(resolved))]
    _check_room(data_dir, *_planned(data_dir, sources, [], info.id), "", except_dataset=info.id)
    return _in_background(data_dir, info, sources, bus or _Publisher(), [], label=received_label(received_from),
                          after=after, received=dict(received_from))


def retry_dataset(data_dir: Path, dataset_id: str, bus=None) -> DatasetInfo:
    """Make a failed, cancelled or interrupted dataset again, in the background, from what
    was asked for. Raises `dataset_not_failed` (409) for one that is ready or building,
    `dataset_not_retryable` (409) if what was asked for was not kept, and the error of a
    source that can no longer be used (an upload cleared since, say)."""
    with builds_lock:
        info = read_dataset(data_dir, dataset_id)
        if info.status != "failed":
            raise LabError(
                "dataset_not_failed",
                f"The dataset {info.name!r} is {info.status}, so there is nothing to retry.",
                "Only a dataset that failed, was cancelled or was interrupted can be retried.",
                status=409,
            )
        if received_mark.is_received(data_dir, dataset_id):
            raise LabError(
                "dataset_not_retryable",
                f"The dataset {info.name!r} was sent by a control lab, and what it sent is not kept, so it cannot be "
                "retried here.",
                "Delete it; the control lab sends it again with its next run.",
                status=409,
            )
        old_separator = False
        try:
            request = json.loads((datasets_dir(data_dir) / dataset_id / REQUEST_FILE).read_text(encoding="utf-8"))
            # Asked for before each Hub row became a document of its own (docs/data-pipeline.md).
            old_separator = any(isinstance(item, dict) and item.get("type") == "hub" and item.get("join", "\n\n") != "\n\n"
                                for item in request["sources"])
            sources = _SOURCES.validate_python(request["sources"])
            processor = request.get("processor", "python")
            if processor not in ("python", "spark") or processor != info.processor:
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, LabError):
            if old_separator:
                raise LabError(
                    "dataset_not_retryable",
                    f"The dataset {info.name!r} asked for Hub rows joined by another separator. Each row of a Hub split is "
                    "now a document of its own, and documents are separated by a blank line, so it cannot be made as it was.",
                    "Delete it and make it again, choosing the Hub split again.",
                    status=409,
                ) from None
            raise LabError(
                "dataset_not_retryable",
                f"What the dataset {info.name!r} was made from was not kept, so it cannot be retried.",
                "Delete it and make it again.",
                status=409,
            ) from None
        check_processor(processor, request.get("source_dir"), sources)
        try:
            # A request kept before cleaning existed has no cleaning field.
            steps = check_cleaning(stored_steps(request.get("cleaning", [])))
        except (ValueError, LabError) as error:
            raise LabError(
                "dataset_not_retryable", f"The saved cleaning steps for {info.name!r} are invalid.",
                "Make a new dataset and choose its cleaning steps again.", status=409,
            ) from error
        try:
            _recover_publication(datasets_dir(data_dir) / dataset_id, info.status)
        except (OSError, ValueError) as error:
            raise LabError("source_changed", f"Could not restore the dataset's downloads ({error}).",
                           "Check the dataset and its downloads, then retry.", status=409) from error
        checked = check_sources(data_dir, None, sources)
        _check_room(data_dir, *_planned(data_dir, checked, steps, dataset_id), "", except_dataset=dataset_id)
        return _in_background(data_dir, info, checked, bus or _Publisher(), steps)
