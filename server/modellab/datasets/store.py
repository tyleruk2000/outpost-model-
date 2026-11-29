"""Build datasets from their sources and keep them under `<data>/datasets/<id>/`.

Each dataset directory holds `info.json` (a `DatasetInfo`), `train.txt` and `val.txt`,
and `sources/` with a copy of each uploaded, pasted or downloaded file it was made from
(see `sources.py` for the kinds of source). Source folders are only ever read.

A dataset made only from this machine (folders, uploads, pasted text, the sample) is
built before the request is answered. One that downloads something is listed at once as
"building", fetches on a background thread with `dataset.progress` events, and becomes
"ready" (`dataset.ready`) or "failed" with the reason (`dataset.failed`), as a byte-pair
tokeniser does. Only a "ready" dataset can be used (`get_dataset`).
"""

import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from modellab.datasets import extract as ex
from modellab.datasets import fetch as fe
from modellab.datasets import sources as src
from modellab.datasets import uploads as up
from modellab.errors import LabError

logger = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).with_name("sample.txt")
SEPARATOR = "\n\n"
VALIDATION_FRACTION = 0.1
PREVIEW_CHARS = 500
_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_PROGRESS_SECONDS = 0.1  # the least time between two progress events of one download

Status = Literal["ready", "building", "failed"]


class _Publisher:
    """Anything with the event bus's `publish`; this one, the default, tells nobody."""

    def publish(self, event: dict) -> None:
        pass


@dataclass
class DatasetInfo:
    """What a dataset holds: its sources, its files, what was skipped and why, the size of
    each split and counts over its text.

    Datasets made before sources existed have no `sources` or `stats` (empty and None).
    """

    id: str
    name: str
    source_dir: str | None  # the first folder it was read from, if any
    files: list[dict]  # {"path", "chars", "source": index into `sources`}
    skipped: list[dict]  # {"path", "reason", "source"}
    train_chars: int
    val_chars: int
    created_at: str
    preview: str
    # {"type", "label", "files", "chars"}; a download adds "url", "final_url", "fetched_at",
    # "content_type" and "bytes", and a public text its "public_id", "licence" and "origin"
    sources: list[dict] = field(default_factory=list)
    stats: dict | None = None  # `sources.text_stats` of the text read
    status: Status = "ready"
    error: dict | None = None  # {"code", "message", "hint"} when the status is "failed"


def _datasets_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "datasets"


def _write_json(path: Path, value: dict) -> None:
    """Write through a temporary file and rename it into place, so a reader never sees half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


# [excerpt: dataset_split]
def split_texts(texts: list[str]) -> tuple[str, str]:
    """Hold back the last 10% of each file for validation; join each side with a blank line.

    Splitting every file, rather than holding back whole files, means validation text
    comes from the same documents as training text, but from passages the model has
    not seen. Taking the end of each file keeps both parts as continuous prose.
    """
    train_parts, val_parts = [], []
    for text in texts:
        cut = len(text) - int(len(text) * VALIDATION_FRACTION)
        train_parts.append(text[:cut])
        val_parts.append(text[cut:])
    return SEPARATOR.join(train_parts), SEPARATOR.join(val_parts)
# [/excerpt]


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


def _check_sources(data_dir: Path, source_dir: str | None, sources: list | None) -> list:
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
    for source in sources:
        if isinstance(source, src.FolderSource):
            source = source.model_copy(update={"path": str(_check_folder(data_dir, source.path))})
        elif isinstance(source, src.UploadSource):
            up.get_upload(data_dir, source.id)
        elif isinstance(source, src.PublicSource):
            src.public_text(source.id)
        elif isinstance(source, src.UrlSource):
            fe.check_url(source.url, resolve=False)
        checked.append(source)
    return checked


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
    return "The built-in sample"


# ---------------------------------------------------------------- reading the sources


@dataclass
class _Read:
    """Everything the sources gave: texts, skips, a summary of each, and copies to keep."""

    documents: list[tuple[str, str, int]] = field(default_factory=list)  # (path, text, source index)
    skipped: list[dict] = field(default_factory=list)
    summaries: list[dict] = field(default_factory=list)
    originals: list[tuple[str, bytes]] = field(default_factory=list)  # (name under sources/, bytes)


def _read_one(read: _Read, index: int, path: str, data_or_reader, kind: ex.Kind) -> None:
    """Add one file's text (its bytes, or a function that reads them), or its skip reason."""
    try:
        data = data_or_reader() if callable(data_or_reader) else data_or_reader
        text = ex.extract(data, kind)
    except ex.Unreadable as error:
        read.skipped.append({"path": path, "reason": str(error), "source": index})
        return
    except OSError as error:
        read.skipped.append({"path": path, "reason": f"Could not be read ({error.strerror}).", "source": index})
        return
    read.documents.append((path, text, index))


def _download(dataset_id: str, index: int, label: str, url: str, bus, should_stop) -> fe.Fetched:
    """Fetch `url`, publishing `dataset.progress` events at most every `_PROGRESS_SECONDS`."""
    last = 0.0

    def progress(done: int, total: int | None) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last >= _PROGRESS_SECONDS or done == total:
            last = now
            bus.publish({"type": "dataset.progress", "dataset_id": dataset_id, "source": index, "label": label, "done": done, "total": total})

    return fe.fetch(url, on_progress=progress, should_stop=should_stop)


def _read_sources(data_dir: Path, dataset_id: str, sources: list, bus, should_stop) -> _Read:
    """Read every source in order; a download that fails fails the whole dataset."""
    read = _Read()
    for index, source in enumerate(sources):
        number = index + 1  # copies are named "1-…", "2-…" so two sources never share a name
        start_files, start_chars = len(read.documents), sum(len(text) for _, text, _ in read.documents)
        summary: dict = {"type": source.type}
        if isinstance(source, src.FolderSource):
            folder = Path(source.path)
            summary.update(label=str(folder), path=str(folder), extensions=source.extensions)
            for relative, path, kind in ex.find_files(folder, source.extensions):
                _read_one(read, index, relative, path.read_bytes, kind)
        elif isinstance(source, src.UploadSource):
            info, data = up.use_upload(data_dir, source.id)
            summary.update(label=info.name, upload_id=info.id, bytes=info.bytes)
            _read_one(read, index, info.name, data, ex.kind_for_name(info.name) or "text")
            read.originals.append((f"{number}-{info.name}", data))
        elif isinstance(source, src.TextSource):
            summary.update(label=source.title)
            read.documents.append((source.title, source.text, index))
            name = src.safe_file_name(source.title, "pasted")
            read.originals.append((f"{number}-{name}" + ("" if name.endswith(".txt") else ".txt"), source.text.encode("utf-8")))
        elif isinstance(source, src.SampleSource):
            summary.update(label=_label(data_dir, source))
            _read_one(read, index, "sample.txt", SAMPLE_PATH.read_bytes, "text")
        else:  # a download: an address the person gave, or a public text
            if isinstance(source, src.PublicSource):
                entry = src.public_text(source.id)
                url, label = entry["url"], entry["title"]
                summary.update(public_id=entry["id"], licence=entry["licence"], origin=entry["source"])
            else:
                url = label = source.url
            fetched = _download(dataset_id, index, label, url, bus, should_stop)
            read.documents.append((label, fe.fetched_text(fetched), index))
            summary.update(
                label=label,
                url=fetched.url,
                final_url=fetched.final_url,
                fetched_at=fetched.fetched_at,
                content_type=fetched.content_type,
                bytes=len(fetched.data),
            )
            name = src.safe_file_name(url.rstrip("/").rsplit("/", 1)[-1].split("?", 1)[0], "download")
            read.originals.append((f"{number}-{name}", fetched.data))
        summary["files"] = len(read.documents) - start_files
        summary["chars"] = sum(len(text) for _, text, _ in read.documents) - start_chars
        read.summaries.append(summary)
    return read


def _nothing_readable(read: _Read) -> LabError:
    """The error for sources that gave no text, naming the first few reasons."""
    folders = [summary["label"] for summary in read.summaries if summary["type"] == "folder"]
    where = f"in {folders[0]}" if len(read.summaries) == 1 and folders else "in any of the sources"
    reasons = "; ".join(f"{skip['path']}: {skip['reason'].rstrip('.')}" for skip in read.skipped[:3])
    return LabError(
        "source_empty",
        f"No readable text was found {where}." + (f" Skipped: {reasons}." if reasons else ""),
        "Use Markdown, plain text (UTF-8), HTML or PDF files with a text layer, or name other extensions to read as text.",
    )


def _build(data_dir: Path, info: DatasetInfo, sources: list, bus, should_stop, directory: Path) -> DatasetInfo:
    """Read the sources, split them and write the dataset's files into `directory`;
    returns the finished description (not yet written)."""
    read = _read_sources(data_dir, info.id, sources, bus, should_stop)
    if not read.documents:
        raise _nothing_readable(read)
    texts = [text for _, text, _ in read.documents]
    train, val = split_texts(texts)
    (directory / "train.txt").write_bytes(train.encode("utf-8"))
    (directory / "val.txt").write_bytes(val.encode("utf-8"))
    if read.originals:
        kept = directory / "sources"
        kept.mkdir(exist_ok=True)
        for name, data in read.originals:
            src.resolve_inside(kept, name).write_bytes(data)
    folders = [source.path for source in sources if isinstance(source, src.FolderSource)]
    return replace(
        info,
        source_dir=folders[0] if folders else None,
        files=[{"path": path, "chars": len(text), "source": index} for path, text, index in read.documents],
        skipped=read.skipped,
        train_chars=len(train),
        val_chars=len(val),
        preview=SEPARATOR.join(texts)[:PREVIEW_CHARS],
        sources=read.summaries,
        stats=src.text_stats(texts),
        status="ready",
    )


# ---------------------------------------------------------------- building in the background

# Builds running now, by dataset id: the data folder, a flag that asks it to stop, its thread.
_builds: dict[str, tuple[Path, threading.Event, threading.Thread]] = {}
_builds_lock = threading.Lock()


def _remove_partial(directory: Path) -> None:
    """Remove the files a build that did not finish wrote (the lab's own, never a person's)."""
    for name in ("train.txt", "val.txt"):
        (directory / name).unlink(missing_ok=True)
    shutil.rmtree(directory / "sources", ignore_errors=True)


def _interrupted() -> dict:
    return {
        "code": "dataset_interrupted",
        "message": "Making the dataset was interrupted because the lab stopped before it finished.",
        "hint": "Make the dataset again.",
    }


def _build_in_background(data_dir: Path, info: DatasetInfo, sources: list, bus, stop: threading.Event) -> None:
    """Build a "building" dataset to "ready" or "failed"; runs on its own thread."""
    directory = _datasets_dir(data_dir) / info.id
    error: dict | None = None
    try:
        finished = _build(data_dir, info, sources, bus, stop.is_set, directory)
        _write_json(directory / "info.json", asdict(finished))  # last: "ready" only once complete
        bus.publish({"type": "dataset.ready", "dataset_id": info.id})
        return
    except LabError as failure:
        error = {"code": failure.code, "message": failure.message, "hint": failure.hint}
    except fe.FetchStopped:
        error = _interrupted()
    except Exception as unexpected:
        logger.exception("Making dataset %s failed", info.id)
        error = {
            "code": "dataset_failed",
            "message": f"Making the dataset failed ({type(unexpected).__name__}).",
            "hint": "Try again; if it fails again, the lab's log has the details.",
        }
    finally:
        with _builds_lock:
            _builds.pop(info.id, None)
    # There is no request to send this back on, so it is kept with the dataset to show.
    logger.error("Making dataset %s failed: %s", info.id, error["message"])
    _remove_partial(directory)
    _write_json(directory / "info.json", asdict(replace(info, status="failed", error=error)))
    bus.publish({"type": "dataset.failed", "dataset_id": info.id})


def stop_building(data_dir: Path, timeout: float = 2.0) -> None:
    """Ask every dataset being built for `data_dir` to stop, and wait up to `timeout`: the
    lab is stopping. Each is marked failed ("interrupted"), here or at the next start."""
    with _builds_lock:
        ours = [(stop, thread) for owner, stop, thread in _builds.values() if owner == Path(data_dir)]
    for stop, _ in ours:
        stop.set()
    deadline = time.monotonic() + timeout
    for _, thread in ours:
        thread.join(max(0.0, deadline - time.monotonic()))


def fail_interrupted_builds(data_dir: Path) -> None:
    """Mark as failed every dataset still "building", and clear half-written datasets;
    for when the lab starts (no build survives a restart)."""
    datasets = _datasets_dir(data_dir)
    if not datasets.is_dir():
        return
    for path in datasets.iterdir():
        if path.name.startswith(".staging-") and _ID_PATTERN.fullmatch(path.name.removeprefix(".staging-")):
            shutil.rmtree(path, ignore_errors=True)  # a dataset built in the request, cut off
            continue
        try:
            info = read_dataset(data_dir, path.name)
        except LabError:
            continue
        if info.status == "building":
            _remove_partial(path)
            _write_json(path / "info.json", asdict(replace(info, status="failed", error=_interrupted())))


# ---------------------------------------------------------------- making, reading, listing


def create_dataset(
    data_dir: Path,
    name: str,
    source_dir: str | None = None,
    sources: list | None = None,
    bus=None,
) -> DatasetInfo:
    """Make a dataset from `sources` (see `sources.Source`), or, without them, from the
    text files under `source_dir` (the built-in sample if that is None too).

    A dataset that downloads something is returned "building" and finishes on a
    background thread, announced on `bus`; any other is returned "ready". Raises at once
    for a source that cannot be used (`source_not_found`, `source_contains_data`,
    `upload_not_found`, `public_text_not_found`, `fetch_failed` for an address that is
    not allowed) and, for a dataset built here, `source_empty`.
    """
    bus = bus or _Publisher()
    checked = _check_sources(data_dir, source_dir, sources)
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
        sources=[{"type": source.type, "label": _label(data_dir, source), "files": 0, "chars": 0} for source in checked],
        status="building",
    )
    datasets = _datasets_dir(data_dir)

    if any(isinstance(source, src.UrlSource | src.PublicSource) for source in checked):
        # Listed as "building" at once, so the person sees it while it downloads.
        directory = datasets / info.id
        directory.mkdir(parents=True)
        _write_json(directory / "info.json", asdict(info))
        stop = threading.Event()
        thread = threading.Thread(
            target=_build_in_background, args=(Path(data_dir), info, checked, bus, stop), name=f"dataset-{info.id}", daemon=True
        )
        with _builds_lock:
            _builds[info.id] = (Path(data_dir), stop, thread)
        thread.start()
        return info

    # Write into a hidden directory and rename it into place, so a half-written
    # dataset is never listed.
    staging = datasets / f".staging-{info.id}"
    staging.mkdir(parents=True)
    try:
        info = _build(data_dir, info, checked, bus, lambda: False, staging)
        (staging / "info.json").write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        staging.rename(datasets / info.id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return info


def _dataset_dir(data_dir: Path, dataset_id: str) -> Path:
    """The directory of an existing dataset; ids that are not ours never reach the filesystem."""
    path = _datasets_dir(data_dir) / dataset_id
    if not _ID_PATTERN.fullmatch(dataset_id) or not (path / "info.json").is_file():
        raise LabError(
            "dataset_not_found",
            f"There is no dataset with the id {dataset_id!r}.",
            "Choose a dataset from the list, or make a new one.",
            status=404,
        )
    return path


def read_dataset(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """The dataset with this id, whatever its status; raises `dataset_not_found` if there is none."""
    path = _dataset_dir(data_dir, dataset_id) / "info.json"
    try:
        return DatasetInfo(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        raise LabError(
            "dataset_unreadable",
            f"Dataset {dataset_id}'s info.json cannot be read ({type(error).__name__}), so it cannot be used.",
            f"Delete the folder datasets/{dataset_id} from the data folder ({Path(data_dir)}) and make it again.",
            status=500,
        ) from error


def get_dataset(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """The dataset with this id, ready to use; raises `dataset_not_found` if there is
    none and `dataset_not_ready` while it is still building or if it failed.

    Everything that reads a dataset's text (tokenisers, runs, the encoded cache) asks
    here first, so none reads one that is not complete.
    """
    info = read_dataset(data_dir, dataset_id)
    if info.status != "ready":
        reason = "is still downloading" if info.status == "building" else "could not be made"
        raise LabError(
            "dataset_not_ready",
            f"The dataset {info.name!r} {reason}, so it cannot be used.",
            "Wait for it to finish." if info.status == "building" else "Make the dataset again.",
            status=409,
        )
    return info


def list_datasets(data_dir: Path) -> list[DatasetInfo]:
    """Every dataset, whatever its status, newest first."""
    datasets = _datasets_dir(data_dir)
    if not datasets.is_dir():
        return []
    found = []
    for path in datasets.iterdir():
        if not (_ID_PATTERN.fullmatch(path.name) and (path / "info.json").is_file()):
            continue
        # One damaged or unreadable info.json must not hide every other dataset.
        try:
            found.append(read_dataset(data_dir, path.name))
        except LabError:
            continue
    return sorted(found, key=lambda info: info.created_at, reverse=True)


def load_split(data_dir: Path, dataset_id: str, split: Literal["train", "val"]) -> str:
    """The training or validation text of a ready dataset, exactly as stored."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    get_dataset(data_dir, dataset_id)  # raises dataset_not_ready
    return (_dataset_dir(data_dir, dataset_id) / f"{split}.txt").read_bytes().decode("utf-8")
