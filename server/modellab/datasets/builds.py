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

A build whose sources hold no PDF, download nothing and come to at most
`IN_REQUEST_BYTES` is done in the request, both halves, and the reply is the finished
dataset. Every other build is listed at once as "building" and runs on a background
thread, with its reading in a child process (`build_process.py`: its own interpreter,
a memory cap, killed after `BUILD_SECONDS`), reporting `dataset.progress`
(`stage: "read"`, in files) and ending with `dataset.ready` or `dataset.failed`.

A build writes into `datasets/.staging-<id>…/` and only a finished build is moved into
the dataset's folder, under `_builds_lock`; cancelling (`cancel_dataset`) or stopping
the lab (`stop_building`) marks the dataset failed at once, under the same lock, and a
build still running then finds it was stopped and throws its work away. What was asked
for is kept in `request.json` until the dataset is ready, so a failed, cancelled or
interrupted dataset can be made again (`retry_dataset`).
"""

import json
import logging
import os
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from queue import Empty

from pydantic import TypeAdapter

from modellab import hardware
from modellab.datasets import build_process
from modellab.datasets import extract as ex
from modellab.datasets import fetch as fe
from modellab.datasets import hub, hub_rows, records
from modellab.datasets import sources as src
from modellab.datasets import uploads as up
from modellab.datasets.cleaning import CleaningStep, stored_steps
from modellab.datasets.sources import max_dataset_bytes
from modellab.datasets.store import (
    _ID_PATTERN,
    SAMPLE_PATH,
    DatasetInfo,
    _datasets_dir,
    _remove_folder,
    _write_json,
    clear_half_converted,
    read_dataset,
)
from modellab.downloads import service as downloads
from modellab.errors import LabError

logger = logging.getLogger(__name__)

IN_REQUEST_BYTES = 5_000_000  # the most a build done in the request may read
BUILD_SECONDS = 120.0  # the most the reading child may take before it is ended...
READ_BYTES_PER_SECOND = 1_000_000  # ...and a second more for each this many bytes it reads past the first 100 MB
# The records a dataset is written as take about half its text (0.51 measured on
# TinyStories, 0.69 on text of random words, which compresses worse); this much is
# counted when checking a build will fit. A build that needs more than that is still
# stopped cleanly if the disk runs low while it writes (`_read_in_child`).
RECORDS_PER_TEXT_BYTE = 0.75
DISK_CHECK_SECONDS = 0.5  # how often the free disk is looked at while the reading child writes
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


class _Publisher:
    """Anything with the event bus's `publish`; this one, the default, tells nobody."""

    def publish(self, event: dict) -> None:
        pass


class _Stopped(Exception):
    """The build was cancelled, or the lab is stopping: its work is thrown away."""


# ---------------------------------------------------------------- checking the request


def _check_folder(data_dir: Path, path: str) -> Path:
    """The folder `path` resolved, if it exists and is apart from the lab's data folder."""
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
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
            f"The folder {folder} {where} the lab's own data folder ({data}), "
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
        size = source.confirmed_bytes if isinstance(getattr(source, "confirmed_bytes", None), int) else None
        # A Hub source's confirmed bytes are a ceiling, charged a file at a time as each is
        # fetched (`hub.gather`), so a split larger than the cap can still give a small text.
        if size is not None and not isinstance(source, src.HubSource):
            confirmed += size
            if confirmed > size:
                _check_cap("The sources together", confirmed, plural=True)
        if isinstance(source, src.FolderSource):
            source = source.model_copy(update={"path": str(_check_folder(data_dir, source.path))})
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
    if isinstance(source, src.FolderSource):
        return source.path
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


def needs_background(data_dir: Path, sources: list) -> bool:
    """True unless every source is on this machine, none is a PDF, and together they come
    to at most `IN_REQUEST_BYTES`: only such a build is quick enough for the request."""
    total = 0
    for source in sources:
        if isinstance(source, src.UrlSource | src.PublicSource | src.HubSource):
            return True
        if isinstance(source, src.FolderSource):
            for _, path, kind in ex.find_files(Path(source.path), source.extensions):
                if kind == "pdf":
                    return True
                try:
                    total += path.stat().st_size
                except OSError:
                    pass  # it will be skipped, with the reason, when it is read
        elif isinstance(source, src.UploadSource):
            info = up.get_upload(data_dir, source.id)
            if ex.kind_for_name(info.name) == "pdf":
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


def _room_for_file(data_dir: Path, dataset_id: str, size: int, key: str, url: str) -> None:
    """Room for one file a Hub source is about to fetch: what of it is still to come (all
    of it, or what its download, begun before, has left), with every other download under
    way counted, the dataset's own others among them."""
    service = downloads.service_for(data_dir)
    begun = service.find(dataset_id, key, url, size)
    needed = size if begun is None else (0 if begun["state"] == "completed" else max(0, size - begun["received_bytes"]))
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
        free, reserve, pending = hardware._probe(hardware._disk_free, Path(data_dir)), downloads.DISK_RESERVE_BYTES, 0
    else:
        free = hardware._probe(service.free_bytes, service.root)
        reserve, pending = service.reserve(), service.pending_bytes(except_id=except_id, except_dataset=except_dataset)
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
        if isinstance(source, src.FolderSource):
            for _, path, _ in ex.find_files(Path(source.path), source.extensions):
                try:
                    largest = max(largest, path.stat().st_size)
                    size += path.stat().st_size
                except OSError:
                    pass
            text += size
            continue
        if isinstance(source, src.UploadSource):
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
                confirmed = src.public_text(source.id)["bytes"]
            if isinstance(confirmed, int) and confirmed > src.MAX_BYTES:
                size = confirmed  # downloaded, then moved into the dataset: on the disk once
                url = src.public_text(source.id)["url"] if isinstance(source, src.PublicSource) else source.url
                begun = service.find(dataset_id, f"source {index}", url, size) if dataset_id and service else None
                if begun is None:
                    downloaded += size
                elif begun["state"] != "completed":
                    downloaded += max(0, size - begun["received_bytes"])
            elif confirmed != "unknown":
                size = src.MAX_BYTES if not isinstance(confirmed, int) else confirmed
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
    path: Path
    keep_as: str | None


def _downloader(data_dir: Path, dataset_id: str, index: int, bus, should_stop, used: list[_Used]):
    """`download(url, size, sha256, label, key, file_name, keep_as) -> Path` for a build:
    the download made for this dataset's `key` (carried on, resumed or retried if the
    dataset was made before), else a new one; waited for, its progress published as
    `dataset.progress` (`stage: "download"`). Returns the downloaded file."""
    service = downloads.service_for(data_dir)
    progress_for = _progress_for(dataset_id, index, bus)

    def download(
        url: str, size: int | None, sha256: str | None, label: str, key: str, file_name: str, keep_as: str | None, limit: int | None = None
    ) -> Path:
        found = service.find(dataset_id, key, url, size)
        if found is None:
            found = service.start(
                url, label, file_name, expected_bytes=size, sha256=sha256,
                purpose={"kind": "dataset", "dataset_id": dataset_id, "key": key, "source": index},
                note=f"Started for a dataset: {label}.", limit_bytes=limit,
            )  # fmt: skip
        elif found["state"] == "paused":
            found = service.resume(found["id"])  # the person made the dataset again: they want it
        elif found["state"] == "needs_attention":
            found = service.retry(found["id"])
        service.claim(found["id"])
        progress = progress_for("download", label)
        try:
            path = service.wait(found["id"], should_stop, lambda dto: progress(dto["received_bytes"], dto["total_bytes"]))
        except BaseException:
            service.release(found["id"])
            raise
        used.append(_Used(found["id"], path, keep_as))
        progress(size or path.stat().st_size, size or path.stat().st_size)
        return path

    return download


def _decoder(staging: Path, should_stop, progress_for, data_dir: Path | None = None):
    """`decode(entry)` for a Hub source: `hub_rows.read_parquet` on one Parquet file, in a
    child process (as reading is), each in a folder of its own under `staging`."""

    def decode(entry: dict) -> dict:
        out = staging / f".decode-{uuid.uuid4().hex[:8]}"
        out.mkdir()
        progress = progress_for("decode", entry["label"])
        try:
            if READ_IN_CHILD:
                return _read_in_child([entry], out, should_stop, lambda done, total, _: progress(done, total), HUB_READ, data_dir=data_dir)
            return HUB_READ([entry], out, lambda done, total, _: progress(done, total))
        finally:
            shutil.rmtree(out, ignore_errors=True)

    return decode


def _gather(
    data_dir: Path, dataset_id: str, sources: list, staging: Path, bus, should_stop, used: list[_Used] | None = None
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
        number = index + 1
        summary: dict = {"type": source.type, "label": _label(data_dir, source)}

        def add(path: str, file: Path, kind: ex.Kind, **more) -> None:
            manifest.append({"source": index, "path": path, "file": str(file), "kind": kind, "encoding": "utf-8", **more})

        if isinstance(source, src.FolderSource):
            summary.update(path=source.path, extensions=source.extensions)
            for relative, path, kind in ex.find_files(Path(source.path), source.extensions):
                try:
                    budget.take(path.stat().st_size, f"{source.path}/{relative}")
                except OSError:
                    pass  # reading it says why
                add(relative, path, kind)
        elif isinstance(source, src.UploadSource):
            budget.take(up.get_upload(data_dir, source.id).bytes, summary["label"])
            info, path = up.use_upload(data_dir, source.id)
            copy = src.resolve_inside(kept, f"{number}-{info.name}")
            shutil.copyfile(path, copy)
            summary.update(upload_id=info.id, bytes=info.bytes)
            add(info.name, copy, ex.kind_for_name(info.name) or "text")
        elif isinstance(source, src.TextSource):
            budget.take(len(source.text.encode("utf-8")), source.title)
            name = src.safe_file_name(source.title, "pasted")
            copy = src.resolve_inside(kept, f"{number}-{name}" + ("" if name.endswith(".txt") else ".txt"))
            copy.write_bytes(source.text.encode("utf-8"))
            add(source.title, copy, "text")
        elif isinstance(source, src.SampleSource):
            add("sample.txt", SAMPLE_PATH, "text")
        elif isinstance(source, src.HubSource):
            progress_for = _progress_for(dataset_id, index, bus)
            decode = _decoder(staging, should_stop, progress_for, data_dir)
            download = _downloader(data_dir, dataset_id, index, bus, should_stop, used)
            text, provenance = hub.gather(
                source, kept, number, should_stop, progress_for, decode, download=download,
                room=lambda size, key, url: _room_for_file(data_dir, dataset_id, size, key, url), take=budget.take, give=budget.give,
            )  # fmt: skip
            summary.update(provenance)
            add(summary["label"], text, "text")
        else:  # fetched: an address the person gave, or a public text
            sha256 = None
            if isinstance(source, src.PublicSource):
                entry = src.public_text(source.id)
                url, size, sha256 = entry["url"], entry["bytes"], entry.get("sha256")
                summary.update(public_id=entry["id"], licence=entry["licence"], origin=entry["source"])
            else:
                url, size = source.url, source.confirmed_bytes
            name = src.safe_file_name(url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0], "download")
            unknown = size == "unknown"  # the person confirmed a file whose server states no size, up to the cap
            if source.confirmed_bytes is not None and (unknown or size > src.MAX_BYTES):
                if not unknown:
                    budget.take(size, summary["label"])  # before any of it is fetched
                download = _downloader(data_dir, dataset_id, index, bus, should_stop, used)
                path = download(url, None if unknown else size, sha256, summary["label"], f"source {index}", name,
                                f"{number}-{name}", budget.left() if unknown else None)  # fmt: skip
                if unknown:
                    budget.take(path.stat().st_size, summary["label"])
                found = downloads.service_for(data_dir).detail(used[-1].download_id)
                fetched = fe.fetched_from_file(url, found["source"]["final_url"] or url, found["source"]["content_type"], path)
                summary.update(url=url, final_url=fetched.final_url, fetched_at=found["timing"]["finished_at"],
                               content_type=fetched.content_type, bytes=path.stat().st_size, download_id=used[-1].download_id,
                               sha256=found["integrity"]["sha256_actual"])  # fmt: skip
                add(summary["label"], path, fe.fetched_kind(fetched), encoding=fe.fetched_encoding(fetched), url=url,
                    content_type=fetched.content_type)  # fmt: skip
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
            )
        summaries.append(summary)
    return manifest, summaries


# ---------------------------------------------------------------- reading, and the result


def _read_in_child(
    manifest: list, out: Path, should_stop, progress, read=None, options: dict | None = None, data_dir: Path | None = None
) -> dict:
    """`read` (`READ`, unless given) in a child process writing into `out`, with
    `options` as its keywords, ended if the build stops or takes too long, or (given the
    `data_dir`) if the disk falls below the downloads' reserve while it writes; returns
    the `result.json` it writes."""
    # A large build is given time by its size: the first 100 MB in the first two minutes,
    # then at least a megabyte a second (streaming reads ten to twenty times that).
    size = 0
    for entry in manifest:
        try:
            size += os.stat(entry["file"]).st_size
        except OSError:
            pass
    extra = max(0, size - 100_000_000) / READ_BYTES_PER_SECOND
    seconds = BUILD_SECONDS + extra
    cpu_seconds = build_process.CPU_LIMIT_SECONDS + extra
    process, queue = build_process.start(manifest, out, read or READ, options, cpu_seconds)
    deadline = time.monotonic() + seconds
    service = downloads.available(data_dir) if data_dir is not None else None
    reserve = service.reserve() if service is not None else 0
    looked = time.monotonic()
    try:
        while True:
            if should_stop():
                raise _Stopped
            if service is not None and time.monotonic() - looked >= DISK_CHECK_SECONDS:
                looked = time.monotonic()
                free = hardware._probe(service.free_bytes, service.root)
                if free is not None and free < reserve:
                    # Stopped before it fills the disk; what it wrote goes with the staging folder.
                    raise LabError(
                        "disk_low",
                        f"The disk ran low while the dataset was being made ({hardware.gigabytes(free)} free; the lab always "
                        f"leaves {hardware.gigabytes(reserve)}), so it was stopped and what it had written was removed.",
                        "Free some space on the disk that holds the lab's data folder, then retry the dataset.",
                        status=507,
                    )
            if time.monotonic() > deadline:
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
        if process.is_alive():
            process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
        process.join(2)
        queue.close()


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
    for index, summary in enumerate(summaries):
        mine = [entry for entry in result["files"] if entry["source"] == index]
        summary["files"] = len(mine)
        summary["chars"] = sum(entry["chars"] for entry in mine)
    folders = [source.path for source in sources if isinstance(source, src.FolderSource)]
    return replace(
        info,
        source_dir=folders[0] if folders else None,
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
    )


# ---------------------------------------------------------------- building in the background


@dataclass
class _Build:
    """One build running in the background."""

    data_dir: Path
    upload_ids: set[str]
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


# Builds running now, by dataset id. The lock also covers every change of a building
# dataset's status, so a build and a cancel never both decide how it ended.
_builds: dict[str, _Build] = {}
_builds_lock = threading.RLock()  # re-entered by a retry, which starts a build
# Small builds have no background job. Keep their sources reserved from the first
# check until they have their own copies, or have handed the work to a background job.
_request_uploads: dict[tuple[Path, str], set[str]] = {}


def _upload_ids(sources: list | None) -> set[str]:
    return {source.id for source in sources or () if isinstance(source, src.UploadSource)}


@contextmanager
def reserve_uploads(data_dir: Path, dataset_id: str, sources: list | None):
    """Keep a dataset request's uploaded sources until the request has finished."""
    key = (Path(data_dir), dataset_id)
    with _builds_lock:
        _request_uploads[key] = _upload_ids(sources)
    try:
        yield
    finally:
        with _builds_lock:
            del _request_uploads[key]


@contextmanager
def unused_upload(data_dir: Path, upload_id: str):
    """Hold off new builds while an upload no current dataset needs is set aside."""
    with _builds_lock:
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


def _run(data_dir: Path, info: DatasetInfo, sources: list, bus, build: _Build, cleaning: list[dict]) -> None:
    """Build a "building" dataset to "ready" or "failed"; runs on its own thread."""
    directory = _datasets_dir(data_dir) / info.id
    # A name of its own: a cancelled build's thread may still be ending when a retry starts.
    staging = _datasets_dir(data_dir) / f".staging-{info.id}-{uuid.uuid4().hex[:8]}"
    error: dict | None = None

    def progress(done: int, total: int, path: str) -> None:
        bus.publish({"type": "dataset.progress", "dataset_id": info.id, "stage": "read", "label": path, "done": done, "total": total})

    used: list[_Used] = []
    try:
        staging.mkdir(parents=True)
        manifest, summaries = _gather(data_dir, info.id, sources, staging, bus, build.stop.is_set, used)
        options = {"cleaning": cleaning} if cleaning else {}
        # Again, now the text is all here: its records, and a cleaned copy of the largest file.
        sizes = [Path(entry["file"]).stat().st_size for entry in manifest if Path(entry["file"]).is_file()]
        _check_room(data_dir, 0, int(sum(sizes) * RECORDS_PER_TEXT_BYTE), max(sizes, default=0) if cleaning else 0, "now its sources are in",
                    except_dataset=info.id)  # fmt: skip
        if READ_IN_CHILD:
            result = _read_in_child(manifest, staging, build.stop.is_set, progress, options=options, data_dir=data_dir)
        else:
            result = READ(manifest, staging, progress, **options)
        finished = _finished(info, sources, summaries, result)
        with _builds_lock:
            if build.stop.is_set() or _builds.get(info.id) is not build:
                raise _Stopped
            del _builds[info.id]
            for name in (records.DATA_FOLDER, "sources"):
                (staging / name).replace(directory / name)
            _place_downloads(data_dir, directory, used)
            _write_json(directory / "info.json", asdict(finished))  # last: "ready" only once complete
            (directory / REQUEST_FILE).unlink(missing_ok=True)
        bus.publish({"type": "dataset.ready", "dataset_id": info.id})
        return
    except (_Stopped, fe.FetchStopped):
        return  # whoever stopped it has said how it ended
    except LabError as failure:
        error = {"code": failure.code, "message": failure.message, "hint": failure.hint}
    except Exception as unexpected:
        logger.exception("Making dataset %s failed", info.id)
        error = {
            "code": "dataset_failed",
            "message": f"Making the dataset failed ({type(unexpected).__name__}).",
            "hint": "Try again; if it fails again, the lab's log has the details.",
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if used:
            service = downloads.service_for(data_dir)
            for item in used:
                service.release(item.download_id)
        # Leaving the register and saying how it ended are one step: once this build is
        # no longer the registered one (cancelled, and perhaps retried as another), the
        # dataset is not its to write.
        failed = False
        with _builds_lock:
            if _builds.get(info.id) is build:
                del _builds[info.id]
                if error is not None and not build.stop.is_set():
                    # There is no request to send this back on, so it is kept with the dataset.
                    logger.error("Making dataset %s failed: %s", info.id, error["message"])
                    _write_json(directory / "info.json", asdict(replace(info, status="failed", error=error)))
                    failed = True
    if failed:
        bus.publish({"type": "dataset.failed", "dataset_id": info.id})


def _place_downloads(data_dir: Path, directory: Path, used: list[_Used]) -> None:
    """Once the dataset is ready: each downloaded web address or public text is moved
    into its `sources/` (a rename within the data folder), each downloaded Hub Parquet
    file removed (its text is kept), and the download told where its file went."""
    service = downloads.service_for(data_dir)
    for item in used:
        if item.keep_as is not None:
            target = src.resolve_inside(directory / "sources", item.keep_as)
            target.parent.mkdir(parents=True, exist_ok=True)
            # A rename: the dataset's folder and the downloads folder are both in the data
            # folder, so on one file system, and a file of many gigabytes moves at once
            # without being copied. A dataset kept in another storage location (Task 35)
            # breaks that: `os.replace` fails across file systems, and moving it there
            # must copy, check the copy against the download's SHA-256, then remove the
            # original. `test_a_downloaded_file_is_moved_into_its_dataset_not_copied`
            # holds the assumption. The move is made by the download manager, which never
            # follows a link in its own folder.
            service.move_into(item.download_id, target)
        else:
            service.drop_file(item.download_id)


def pause_downloads(data_dir: Path, dataset_id: str) -> None:
    """A build of `dataset_id` was cancelled: its downloads under way are paused, kept for a retry."""
    service = downloads.available(data_dir)
    if service is None:
        return
    for dto in service.for_dataset(dataset_id):
        if dto["state"] in ("queued", "running", "verifying"):
            service.pause(dto["id"])


def _start(data_dir: Path, info: DatasetInfo, sources: list, bus, cleaning: list[dict]) -> None:
    build = _Build(Path(data_dir), _upload_ids(sources))
    build.thread = threading.Thread(
        target=_run, args=(Path(data_dir), info, sources, bus, build, cleaning), name=f"dataset-{info.id}", daemon=True
    )
    with _builds_lock:
        _builds[info.id] = build
    build.thread.start()


def _end(data_dir: Path, dataset_id: str, error: dict) -> DatasetInfo | None:
    """Stop the build of `dataset_id`, if any, and mark it failed with `error`; call with
    `_builds_lock` held. None if the dataset is not building."""
    build = _builds.pop(dataset_id, None)
    if build is not None:
        build.stop.set()
    info = read_dataset(data_dir, dataset_id)
    if info.status != "building":
        return None
    info = replace(info, status="failed", error=error)
    _write_json(_datasets_dir(data_dir) / dataset_id / "info.json", asdict(info))
    return info


def cancel_dataset(data_dir: Path, dataset_id: str, bus=None) -> DatasetInfo:
    """Cancel a dataset that is building: it is "failed" (cancelled) at once, and its
    download or reading child is ended. Raises `dataset_not_building` (409) otherwise."""
    with _builds_lock:
        info = _end(data_dir, dataset_id, _cancelled())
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
    with _builds_lock:
        ours = [(dataset_id, build) for dataset_id, build in _builds.items() if build.data_dir == Path(data_dir)]
        for dataset_id, _ in ours:
            try:
                _end(data_dir, dataset_id, _interrupted())
            except LabError:
                pass  # deleted meanwhile
    deadline = time.monotonic() + timeout
    for _, build in ours:
        if build.thread is not None:
            build.thread.join(max(0.0, deadline - time.monotonic()))


def fail_interrupted_builds(data_dir: Path) -> None:
    """For when the lab starts: mark as interrupted every dataset still "building" (no
    build survives a restart; it can be retried), and clear half-made and half-deleted
    folders (the lab's own, named after an id) and records left half-written by a
    conversion (`store.convert_dataset`)."""
    datasets = _datasets_dir(data_dir)
    if not datasets.is_dir():
        return
    for path in datasets.iterdir():
        for prefix in (".staging-", ".deleting-"):
            if path.name.startswith(prefix) and _ID_PATTERN.match(path.name.removeprefix(prefix)):
                _remove_folder(path, "a dataset left half-made or half-deleted")
                break
        else:
            try:
                info = read_dataset(data_dir, path.name)
            except LabError:
                continue
            clear_half_converted(path, info)  # a conversion cut short
            if info.status == "building":
                _write_json(path / "info.json", asdict(replace(info, status="failed", error=_interrupted())))


# ---------------------------------------------------------------- making and retrying


def _in_background(data_dir: Path, info: DatasetInfo, sources: list, bus, cleaning: list[dict]) -> DatasetInfo:
    """List `info` as building, keep what was asked for, and start building it."""
    info = replace(
        info,
        status="building",
        error=None,
        sources=[{"type": source.type, "label": _label(data_dir, source), "files": 0, "chars": 0} for source in sources],
    )
    directory = _datasets_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    request = {"name": info.name, "sources": [source.model_dump() for source in sources], "cleaning": cleaning}
    _write_json(directory / REQUEST_FILE, request)
    _write_json(directory / "info.json", asdict(info))
    _start(data_dir, info, sources, bus, cleaning)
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


def create(
    data_dir: Path, info: DatasetInfo, source_dir: str | None, sources: list | None, bus, cleaning: list | None = None
) -> DatasetInfo:
    """Make the dataset `info` names (see `store.create_dataset`)."""
    bus = bus or _Publisher()
    steps = check_cleaning(cleaning)
    checked = check_sources(data_dir, source_dir, sources)
    if needs_background(data_dir, checked):
        _check_room(data_dir, *_planned(data_dir, checked, steps, info.id), "", except_dataset=info.id)
        return _in_background(data_dir, info, checked, bus, steps)

    # Small: done here. Written into a hidden directory and renamed into place, so a
    # half-written dataset is never listed.
    datasets = _datasets_dir(data_dir)
    staging = datasets / f".staging-{info.id}"
    staging.mkdir(parents=True)
    try:
        manifest, summaries = _gather(data_dir, info.id, checked, staging, bus, lambda: False)
        info = _finished(info, checked, summaries, build_process.read_files(manifest, staging, cleaning=steps))
        (staging / "result.json").unlink()
        (staging / "info.json").write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        if not any((staging / "sources").iterdir()):
            (staging / "sources").rmdir()
        staging.rename(datasets / info.id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return info


def retry_dataset(data_dir: Path, dataset_id: str, bus=None) -> DatasetInfo:
    """Make a failed, cancelled or interrupted dataset again, in the background, from what
    was asked for. Raises `dataset_not_failed` (409) for one that is ready or building,
    `dataset_not_retryable` (409) if what was asked for was not kept, and the error of a
    source that can no longer be used (an upload cleared since, say)."""
    with _builds_lock:
        info = read_dataset(data_dir, dataset_id)
        if info.status != "failed":
            raise LabError(
                "dataset_not_failed",
                f"The dataset {info.name!r} is {info.status}, so there is nothing to retry.",
                "Only a dataset that failed, was cancelled or was interrupted can be retried.",
                status=409,
            )
        try:
            request = json.loads((_datasets_dir(data_dir) / dataset_id / REQUEST_FILE).read_text(encoding="utf-8"))
            sources = _SOURCES.validate_python(request["sources"])
            # A request kept before cleaning existed has none; an older one, every option on every step.
            steps = check_cleaning(stored_steps(request.get("cleaning")))
        except (OSError, ValueError, KeyError, TypeError, LabError):
            raise LabError(
                "dataset_not_retryable",
                f"What the dataset {info.name!r} was made from was not kept, so it cannot be retried.",
                "Delete it and make it again.",
                status=409,
            ) from None
        checked = check_sources(data_dir, None, sources)
        _check_room(data_dir, *_planned(data_dir, checked, steps, dataset_id), "", except_dataset=dataset_id)
        return _in_background(data_dir, info, checked, bus or _Publisher(), steps)
