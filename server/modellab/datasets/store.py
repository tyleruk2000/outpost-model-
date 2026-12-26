"""Datasets kept under `<data>/datasets/<id>/`: reading, listing and deleting them.

Each dataset directory holds `info.json` (a `DatasetInfo`: the dataset's manifest),
`data/` with its records, Parquet files of passages for each split (`records.py`),
`sources/` with a copy of each uploaded, pasted or downloaded file it was made from
(see `sources.py` for the kinds of source), and `encoded/`, its splits as token ids in
binary shards (`encoded.py`, `shards.py`). Source folders are only ever read. How a
dataset is made, in the request or in the background, is in `builds.py`; only a
"ready" dataset can be used (`get_dataset`).

A dataset made before records existed (`format_version` 1) keeps its splits as
`train.txt` and `val.txt`, and is read from them as before; it is converted to
records only when the person asks (`convert_dataset`), and its text files are kept
until they remove them (`remove_old_files`).
"""

import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from modellab.catalogue import owner as catalogue_owner
from modellab.datasets import records
from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

logger = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).with_name("sample.txt")
SEPARATOR = "\n\n"
VALIDATION_FRACTION = 0.1
PREVIEW_CHARS = 500
_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_DELETING_PREFIX = ".deleting-"  # a dataset being deleted is renamed to this first

Status = Literal["ready", "building", "failed"]
Processor = Literal["python", "spark"]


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
    # "content_type" and "bytes", and a public text its "public_id", "licence" and "origin";
    # a Hub source has its provenance from `hub.gather` ("hub_id", "revision", "config",
    # "split", "columns", "rows", "rows_total", "taken", "licence", "fetched_at", ...)
    sources: list[dict] = field(default_factory=list)
    stats: dict | None = None  # `sources.TextStats` of the text read
    status: Status = "ready"
    error: dict | None = None  # {"code", "message", "hint"} when the status is "failed"
    # The manifest of its records (`records.describe`); a dataset kept as text files
    # (format 1) has none of these. `data_files`: [{"path", "split", "rows", "bytes",
    # "sha256"}]; `splits`: {"train"/"validation": {"rows", "chars", "text_sha256"}};
    # `cleaning`: the funnel (`cleaning.Cleaner.funnel`); `converted`: {"at",
    # "old_files": [...], "old_files_kept"} for one converted from text files.
    format_version: int = 1
    data_files: list[dict] = field(default_factory=list)
    splits: dict | None = None
    split_rule: dict | None = None
    cleaning: dict | None = None
    fingerprint: str | None = None
    converted: dict | None = None
    private: bool = False  # older manifests have no privacy mark
    processor: Processor = "python"
    processor_receipt: dict | None = None
    build_report: dict | None = None
    # Do not add, remove or rename a field: every dataset's info.json holds exactly these,
    # and the source-locked GPT-2 preparation admits a dataset only if its info.json equals
    # asdict(DatasetInfo) (`tests/test_dataset_record_shape.py`). Keep a new fact about a
    # dataset in its own file beside info.json, as `received_mark.py` does.

    def __post_init__(self) -> None:
        if self.build_report is not None:
            from modellab.datasets.build_report import validated_report

            self.build_report = validated_report(self.build_report)


def _accept_short_lived_mark(init):
    """`DatasetInfo(**stored)` also reads an info.json written on 21 December 2026 by the
    short-lived version that kept the fleet's mark in it as `received_from`: the key is
    dropped here and ignored everywhere (only `received.json` marks a dataset as received,
    `received_mark.py`)."""

    def __init__(self, *args, received_from=None, **kwargs) -> None:
        init(self, *args, **kwargs)

    __init__.__doc__ = init.__doc__
    return __init__


DatasetInfo.__init__ = _accept_short_lived_mark(DatasetInfo.__init__)


def datasets_dir(data_dir: Path) -> Path:
    """The folder of every dataset of `data_dir`."""
    return Path(data_dir) / "datasets"


def open_dataset_folder(directory: Path) -> Folder:
    """Open a dataset or staging directory. Only the configured data root may be a link."""
    datasets = directory.parent
    return Folder.registered(datasets.parent.resolve() / datasets.name / directory.name)


def _write_json(path: Path, value: dict, *, expected_folder: Folder | None = None) -> None:
    """Persist the complete manifest before replacing its name, then flush the directory."""
    with open_dataset_folder(path.parent) as dataset:
        if expected_folder is not None and not os.path.samestat(dataset.stat(), expected_folder.stat()):
            raise UnsafeFile("The dataset folder changed before publication")
        dataset.write(path.name, json.dumps(value, indent=2).encode(), durable=True, strict=True)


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


def _remove_folder(path: Path, what: str) -> None:
    """Delete the folder at `path` with everything in it, unlinking (not following) a
    link, whether `path` itself or anything inside it; `delete_failed` if it cannot."""
    try:
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)  # removes links inside as links, without going into them
    except OSError as error:
        raise LabError(
            "delete_failed",
            f"Could not remove {error.filename or path} while deleting {what}: {error.strerror or error}.",
            f"Check that the lab may change files in {path.parent}, then delete it again.",
            status=500,
        ) from error


def create_dataset(
    data_dir: Path,
    name: str,
    source_dir: str | None = None,
    sources: list | None = None,
    bus=None,
    cleaning: list | None = None,
    *,
    private: bool = False,
    processor: Processor = "python",
) -> DatasetInfo:
    """Make a dataset from `sources` (see `sources.Source`), or, without them, from the
    text files under `source_dir` (the built-in sample if that is None too).

    A small one (no PDF, no download, at most `builds.IN_REQUEST_BYTES`) is made here and
    returned "ready"; any other is returned "building" and finishes in the background,
    announced on `bus`. Raises at once for a source that cannot be used
    (`source_not_found`, `source_contains_data`, `upload_not_found`,
    `public_text_not_found`, `fetch_failed` for an address that is not allowed) and,
    for a dataset made here, `source_empty`. `cleaning` names the cleaning steps to
    apply (`cleaning.CleaningStep`s or their dicts), none by default. `private` marks
    the dataset and is recorded in the provenance of runs trained on it.
    """
    from modellab.datasets import builds  # here: `builds` imports this module

    builds.check_processor(processor, source_dir, sources)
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
        processor=processor,
    )
    with builds.reserve_uploads(data_dir, info.id, sources):
        return builds.create(data_dir, info, source_dir, sources, bus, cleaning)


def stop_building(data_dir: Path, timeout: float = 2.0) -> None:
    """`builds.stop_building`, under the name `app.py` calls when the lab stops."""
    from modellab.datasets import builds

    builds.stop_building(data_dir, timeout)


def fail_interrupted_builds(data_dir: Path, service=None) -> None:
    """`builds.fail_interrupted_builds`, under the name `app.py` calls when the lab starts."""
    from modellab.datasets import builds

    builds.fail_interrupted_builds(data_dir, service)


def _dataset_not_found(dataset_id):
    return LabError(
        "dataset_not_found",
        f"There is no dataset with the id {dataset_id!r}.",
        "Choose a dataset from the list, or make a new one.",
        status=404,
    )


def dataset_dir(data_dir: Path, dataset_id: str) -> Path:
    """The directory of an existing dataset; ids that are not ours never reach the filesystem."""
    path = datasets_dir(data_dir) / dataset_id
    if not _ID_PATTERN.fullmatch(dataset_id) or not (path / "info.json").is_file():
        raise _dataset_not_found(dataset_id)
    return path


def read_bounded_metadata(data_dir: Path, dataset_id: str, max_bytes: int) -> bytes:
    """The bytes of the dataset's `info.json`, refused if larger than `max_bytes` or changed
    while read."""
    from modellab.datasets.linked import version

    if not _ID_PATTERN.fullmatch(dataset_id):
        raise _dataset_not_found(dataset_id)
    try:
        with open_dataset_folder(datasets_dir(data_dir) / dataset_id) as folder, folder.open("info.json", "rb") as file:
            before = os.fstat(file.fileno())
            if before.st_size > max_bytes:
                raise LabError("dataset_metadata_too_large", "The saved dataset catalogue exceeds the metadata limit.",
                               "Choose a dataset with a smaller catalogue for this inspection.", status=413)
            raw = file.read(before.st_size + 1)
            if len(raw) != before.st_size or version(os.fstat(file.fileno())) != version(before):
                raise LabError("dataset_metadata_changed", "The saved dataset catalogue changed while it was read.",
                               "Try reading the selected dataset again.", status=409)
            return raw
    except FileNotFoundError as error:
        raise _dataset_not_found(dataset_id) from error


def read_dataset(data_dir: Path, dataset_id: str, *, max_metadata_bytes: int | None = None) -> DatasetInfo:
    """Read the catalogue record, optionally capping bytes on a regular descriptor before JSON parsing."""
    from modellab.catalogue import runtime as catalogue_runtime

    if catalogue_runtime.reading(data_dir):
        if not _ID_PATTERN.fullmatch(dataset_id):
            raise _dataset_not_found(dataset_id)
        try:
            with catalogue_runtime.reader_folder(data_dir, "datasets", dataset_id) as folder:
                raw = catalogue_runtime.read_bytes(folder, "info.json", max_metadata_bytes)
            return DatasetInfo(**json.loads(raw.decode("utf-8")))
        except FileNotFoundError as error:
            raise _dataset_not_found(dataset_id) from error
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise LabError("dataset_unreadable", "The saved dataset catalogue could not be read safely.",
                           "Restore the saved dataset catalogue or choose another run.", status=409) from error
    if max_metadata_bytes is not None:
        try:
            raw = read_bounded_metadata(data_dir, dataset_id, max_metadata_bytes)
            return DatasetInfo(**json.loads(raw.decode("utf-8")))
        except (OSError, ValueError, TypeError, RecursionError) as error:
            raise LabError("dataset_unreadable", "The saved dataset catalogue could not be read safely.",
                           "Restore the saved dataset catalogue or choose another run.", status=409) from error
    path = dataset_dir(data_dir, dataset_id) / "info.json"
    try:
        return DatasetInfo(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        raise LabError(
            "dataset_unreadable",
            f"Dataset {dataset_id}'s info.json cannot be read ({type(error).__name__}), so it cannot be used.",
            f"Delete the folder datasets/{dataset_id} from the data folder ({Path(data_dir)}) and make it again.",
            status=500,
        ) from error


def get_dataset(data_dir: Path, dataset_id: str, *, admit: Callable[[DatasetInfo], None] | None = None,
                max_metadata_bytes: int | None = None, verify_linked: bool = True) -> DatasetInfo:
    """The dataset with this id, ready to use; raises `dataset_not_found` if there is
    none and `dataset_not_ready` while it is still building or if it failed.
    An optional admission check sees the record before any linked originals are opened.
    A reader verifying them later can defer the linked check.

    Everything that reads a dataset's text (tokenisers, runs, the encoded cache) asks
    here first, so none reads one that is not complete.
    """
    info = read_dataset(data_dir, dataset_id, max_metadata_bytes=max_metadata_bytes)
    if info.id != dataset_id:
        raise LabError("dataset_unreadable", "The dataset manifest names a different dataset.",
                       "Restore the original dataset manifest.", status=409)
    if admit is not None:
        admit(info)
    if info.status != "ready":
        reason = "is still downloading" if info.status == "building" else "could not be made"
        raise LabError(
            "dataset_not_ready",
            f"The dataset {info.name!r} {reason}, so it cannot be used.",
            "Wait for it to finish." if info.status == "building" else "Retry it, or delete it and make it again.",
            status=409,
        )
    if verify_linked:
        from modellab.datasets.linked import check_originals
        check_originals(data_dir, info)
    return info


def list_datasets(data_dir: Path) -> list[DatasetInfo]:
    """Every dataset, whatever its status, newest first."""
    datasets = datasets_dir(data_dir)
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


def split_source(data_dir: Path, info: DatasetInfo, split: Literal["train", "val"], *, stored: bool = False) -> dict:
    """Where a ready dataset's split is kept, in a form a child process can be given:
    `{"kind": "records", "files": [paths]}` or, for a dataset kept as text files,
    `{"kind": "text", "path": path}`. With `stored=True`, describe the prepared
    split for bounded inspection, including when its source folder is linked."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    directory = dataset_dir(data_dir, info.id)
    # How long the split's text is, in characters, so a reader of it in pieces can say how far it has got.
    chars = info.train_chars if split == "train" else info.val_chars
    if stored:
        # Every modern dataset has already prepared its cleaned train and validation
        # records. Reading those avoids decoding a linked document's entire training
        # portion just to reach its validation opening. get_dataset checks its originals.
        files = ([entry for entry in info.data_files if entry["split"] == records.FILE_SPLITS[split]]
                 if info.format_version >= 2 else None)
        return {"kind": "stored", "directory": str(directory), "files": files, "split": split, "chars": chars}
    from modellab.datasets.linked import direct_source
    if linked := direct_source(data_dir, info, split, chars):
        return linked
    if info.format_version >= 2:
        files = [str(path) for path in records.split_files(directory, info.data_files, split)]
        return {"kind": "records", "files": files, "chars": chars}
    return {"kind": "text", "path": str(directory / f"{split}.txt"), "chars": chars}


def _read_sample(manifest, out: Path, progress, *, source: dict, chars: int) -> None:
    """Read one extra character in the limited child to detect a truncated prefix."""
    remaining = chars + 1
    parts = []
    try:
        with closing(iter_source(source, piece_chars=remaining)) as stream:
            for piece in stream:
                part = piece[:remaining]
                parts.append(part)
                remaining -= len(part)
                if not remaining:
                    break
    except (OSError, ValueError, KeyError, TypeError, LabError) as error:
        raise LabError("split_unavailable", "The stored split could not be read.",
                       "Restore the dataset files or make the dataset again.") from error
    result = {"text": "".join(parts)[:chars], "truncated": remaining == 0}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def split_sample(data_dir: Path, dataset_id: str, split: Literal["train", "val"], chars: int) -> dict:
    """Read the exact opening of a ready split through a time- and resource-limited child."""
    from modellab.datasets import builds

    info = get_dataset(data_dir, dataset_id)
    try:
        source = split_source(data_dir, info, split, stored=True)
        sample = builds.read_split_in_child(_read_sample, {"source": source, "chars": chars}, busy_code="sample_busy")
    except (LabError, OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, LabError):
            if error.code == "sample_busy":
                raise
            if error.code == "dataset_failed":
                raise LabError("sample_failed", "The reader could not finish the sample within its limits.",
                               "Try again or check the stored split files.", status=503) from error
        raise LabError("split_unavailable", f"The {split} split of {info.name!r} could not be read.",
                       "Restore the dataset files or make the dataset again.", status=409) from error
    return {"dataset_id": info.id, "split": split, **sample}


def read_source(source: dict) -> str:
    """The text a `split_source` describes (records rebuilt into the split's text)."""
    if source["kind"] in ("stored", "linked", "snapshot"):
        return "".join(iter_source(source))
    if source["kind"] == "records":
        return records.read_split_text([Path(path) for path in source["files"]])
    return Path(source["path"]).read_bytes().decode("utf-8")


def _stored_pieces(source: dict, piece_chars: int):
    """Read checked local files a passage at a time, preserving document separators."""
    from modellab.datasets.export_read import record_groups

    from contextlib import nullcontext

    opened = source.get("opened_folder")
    context = nullcontext(opened) if opened is not None else open_dataset_folder(Path(source["directory"]))
    with context as folder:
        if source["files"] is None:
            # newline="" preserves the exact CR/LF characters of a legacy split.
            with folder.open(f"{source['split']}.txt", "rb") as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as text:
                while piece := text.read(piece_chars):
                    yield piece
            return
        if not source["files"]:
            return
        with folder.folder(records.DATA_FOLDER) as data:
            groups = record_groups(data, source["files"], source["split"], {"file": 0, "group": 0}, batch_rows=1)
            previous = None
            with closing(groups):
                for rows, _ in groups:
                    for row in rows:
                        if previous is not None and row["doc_index"] != previous:
                            yield SEPARATOR
                        yield row["text"]
                        previous = row["doc_index"]


class TextLimit(ValueError):
    """The actual logical UTF-8 source exceeds the caller's byte budget."""


@dataclass(frozen=True)
class CheckedText:
    """One small split, frozen during its byte admission scan for a subsequent encoder."""

    utf8: bytes
    chars: int
    sha256: str

    @property
    def utf8_bytes(self):
        return len(self.utf8)

    @classmethod
    def read_split(cls, data_dir, dataset, split, max_bytes, *, on_piece=None):
        buffer = io.BytesIO()
        chars = 0
        # For records and legacy text, the checked stored reader opens regular
        # files by descriptor and reads one Parquet row at a time. A direct linked
        # source must still be measured from its actual originals.
        source = split_source(data_dir, dataset, split)
        if source["kind"] != "linked":
            source = split_source(data_dir, dataset, split, stored=True)
        with closing(iter_source(source, piece_chars=min(32_768, max_bytes + 1))) as stream:
            for piece in stream:
                encoded = piece.encode("utf-8")
                if buffer.tell() + len(encoded) > max_bytes:
                    raise TextLimit("The logical text exceeds its checked size.")
                if on_piece:
                    on_piece(len(piece))
                buffer.write(encoded)
                chars += len(piece)
        data = buffer.getvalue()
        return cls(data, chars, hashlib.sha256(data).hexdigest())

    def source(self):
        # This description is passed to the spawned BPE encoder too. It contains
        # the checked characters themselves, so neither encoder reopens a path.
        return {"kind": "snapshot", "utf8": self.utf8, "chars": self.chars}


def iter_source(source: dict, piece_chars: int = 4_000_000):
    """`read_source`, a piece at a time (about `piece_chars` characters each), so a large
    split is never held whole; the pieces joined are `read_source`'s text."""
    import codecs

    if source["kind"] == "snapshot":
        raw = source["utf8"]
        block = min(piece_chars, 32_768)
        decoder = codecs.getincrementaldecoder("utf-8")()
        for start in range(0, len(raw), block):
            if piece := decoder.decode(raw[start:start+block]):
                yield piece
        if tail := decoder.decode(b"", final=True):
            yield tail
        return
    if source["kind"] == "stored":
        yield from _stored_pieces(source, piece_chars)
        return
    if source["kind"] == "linked":
        from modellab.datasets.linked import pieces
        yield from pieces(source, piece_chars)
        return
    if source["kind"] == "records":
        yield from records.iter_split_text([Path(path) for path in source["files"]], piece_chars)
        return
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(source["path"], "rb") as file:
        while block := file.read(piece_chars):
            if text := decoder.decode(block):
                yield text
    if tail := decoder.decode(b"", final=True):
        yield tail


_text_hashes: dict[tuple[str, int, int], str] = {}  # (path, size, mtime) -> SHA-256


def text_file_sha256(path: Path) -> str:
    """The SHA-256 of an older dataset's `train.txt` or `val.txt`, worked out once while
    its size and modification time stay the same (hashing 50 MB takes about 0.1 s)."""
    stat = Path(path).stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _text_hashes:
        _text_hashes[key] = records.file_sha256(Path(path))
    return _text_hashes[key]


def split_text_sha256(data_dir: Path, info: DatasetInfo, split: Literal["train", "val"]) -> str:
    """The SHA-256 of a ready dataset's split text, from its manifest (records) or its text file."""
    if info.format_version >= 2:
        return info.splits[records.FILE_SPLITS[split]]["text_sha256"]
    from modellab.catalogue.runtime import reader_folder

    with reader_folder(data_dir, "datasets", info.id) as folder:
        if folder is not None:
            with folder.open(f"{split}.txt", "rb") as file:
                return hashlib.file_digest(file, "sha256").hexdigest()
    return text_file_sha256(dataset_dir(data_dir, info.id) / f"{split}.txt")


def load_split(data_dir: Path, dataset_id: str, split: Literal["train", "val"]) -> str:
    """The training or validation text of a ready dataset, exactly as it was made."""
    info = get_dataset(data_dir, dataset_id)  # raises dataset_not_ready
    return read_source(split_source(data_dir, info, split))


_readers: Counter[tuple[Path, str]] = Counter()  # guarded by the build/deletion lock


def being_read(data_dir: Path, dataset_id: str) -> bool:
    """Whether a caller holds the dataset through `using_dataset`. Ask under
    `builds.builds_lock`, the lock that count is kept under."""
    return bool(_readers[(Path(data_dir).resolve(), dataset_id)])


@contextmanager
def using_dataset(data_dir: Path, dataset_id: str, *, admit: Callable[[DatasetInfo], None] | None = None,
                  max_metadata_bytes: int | None = None, verify_linked: bool = True):
    """Keep a ready dataset until a caller opens its inputs or publishes its reference.

    Deletion checks this count under the same lock. Reading text, opening files and
    publishing records all happen after releasing the lock.
    """
    from modellab.datasets.builds import builds_lock

    key = (Path(data_dir).resolve(), dataset_id)
    with builds_lock:
        if max_metadata_bytes is None:
            dataset_dir(data_dir, dataset_id)
        _readers[key] += 1
    try:
        yield get_dataset(data_dir, dataset_id, admit=admit, max_metadata_bytes=max_metadata_bytes,
                          verify_linked=verify_linked)
    finally:
        with builds_lock:
            _readers[key] -= 1
            if not _readers[key]:
                del _readers[key]


def dataset_users(data_dir: Path, dataset_id: str) -> list[str]:
    """What uses the dataset: tokenisers trained on it and runs that train on it."""
    # Here: both of these read datasets through this module.
    from modellab.tokenisers.store import list_tokenisers
    from modellab.training.runs import RunStore

    users = [f"tokeniser {info.id}" for info in list_tokenisers(data_dir) if info.dataset_id == dataset_id]
    users += [f"run {run_id}" for run_id in RunStore(data_dir).runs_using("dataset_id", dataset_id)]
    return users


def delete_dataset(data_dir: Path, dataset_id: str) -> None:
    """Remove the dataset's folder, `datasets/<dataset_id>/` (its splits, its copies of
    uploaded, pasted and downloaded files and its encoded cache), and nothing else.

    Refused with `dataset_building` (409) while it is being made (cancel it first) and
    with `dataset_in_use` (409) while a tokeniser or run uses it. The folders it was read
    from are never touched. As with runs, the folder is renamed to a hidden name first,
    so a removal cut short never leaves a dataset listed with half its files.
    """
    from modellab.datasets import builds
    from modellab.datasets.encoded import is_encoding

    with builds.builds_lock:  # so a build cannot finish into a folder being deleted
        info = read_dataset(data_dir, dataset_id)
        directory = dataset_dir(data_dir, dataset_id)
        if conversion_state(data_dir, dataset_id) == {"state": "converting"}:
            raise LabError(
                "dataset_converting",
                f"The dataset {info.name!r} is being converted to records, so it cannot be deleted yet.",
                "Wait for the conversion to finish, then delete it.",
                status=409,
            )
        if info.status == "building":
            raise LabError(
                "dataset_building",
                f"The dataset {info.name!r} is still being made, so it cannot be deleted yet.",
                "Cancel it first, then delete it.",
                status=409,
            )
        if _readers[(Path(data_dir).resolve(), dataset_id)] or is_encoding(data_dir, dataset_id):
            raise LabError(
                "dataset_in_use", f"A task is using dataset {info.name!r}.",
                "Wait for the task to finish, then try deleting the dataset again.", status=409,
            )
        users = dataset_users(data_dir, dataset_id)
        if users:
            shown = ", ".join(users[:5]) + (f" and {len(users) - 5} more" if len(users) > 5 else "")
            raise LabError(
                "dataset_in_use",
                f"The dataset {info.name!r} is used by {shown}, so it cannot be deleted.",
                "Delete what uses it first.",
                status=409,
            )
        if not directory.is_symlink():
            from modellab.datasets.token_location import remove_dataset_files
            from modellab.downloads import service as downloads
            if service := downloads.available(data_dir):
                for item in service.for_dataset(dataset_id):
                    if item.get("location_connected") is False:
                        raise LabError("location_offline", "A download belonging to this dataset is unavailable.",
                                       "Reconnect its original location before deleting the dataset.", 409)
            remove_dataset_files(data_dir, dataset_id)
        if directory.is_symlink():
            _remove_folder(directory, f"the dataset {dataset_id}")
            staged = None
        else:
            staged = datasets_dir(data_dir) / f"{_DELETING_PREFIX}{dataset_id}-{uuid.uuid4().hex[:8]}"
            try:
                os.rename(directory, staged)
            except OSError as error:
                raise LabError(
                    "delete_failed",
                    f"Could not move the dataset {dataset_id}'s folder aside to delete it: {error.strerror or error}.",
                    f"Check that the lab may change files in {datasets_dir(data_dir)}, then delete it again.",
                    status=500,
                ) from error
    if staged is not None:
        _remove_folder(staged, f"the dataset {dataset_id}")
    _forget_downloads(data_dir, dataset_id)


def _forget_downloads(data_dir: Path, dataset_id: str) -> None:
    """The deleted dataset's downloads go too: those under way are cancelled, finished
    ones it never took are removed (a file it took went with its folder)."""
    # Here: the download manager imports this package.
    from modellab.downloads import service as downloads

    if (Path(data_dir) / downloads.FOLDER).is_dir() and (service := downloads.available(data_dir)) is not None:
        service.forget_dataset(dataset_id)


CONVERT_IN_REQUEST_BYTES = 5_000_000  # an older dataset larger than this converts in the background
_converting: set[tuple[str, str]] = set()  # (data folder, dataset id) of conversions under way
_conversion_failures: dict[tuple[str, str], dict] = {}  # why the latest background conversion failed
_converting_lock = threading.Lock()


def converting_ids(data_dir: Path) -> list[str]:
    """The ids of the datasets of `data_dir` converting in the background now."""
    with _converting_lock:
        return [dataset_id for folder, dataset_id in _converting if Path(folder) == data_dir]


def conversion_state(data_dir: Path, dataset_id: str) -> dict | None:
    """`{"state": "converting"}` while a dataset converts in the background, `{"state":
    "failed", "error"}` if its latest conversion failed (it is still usable as it was), else None."""
    key = (str(Path(data_dir)), dataset_id)
    with _converting_lock:
        if key in _converting:
            return {"state": "converting"}
        if key in _conversion_failures:
            return {"state": "failed", "error": _conversion_failures[key]}
    return None


def clear_half_converted(directory: Path, info: DatasetInfo) -> None:
    """Remove what a conversion cut short left in a dataset's folder: its staging folders,
    and a `data/` folder in a dataset still kept as text files (format 1 never has one,
    so it can only be the lab's own records, moved in before the manifest was written)."""
    for staging in directory.glob(".data-converting-*"):
        shutil.rmtree(staging, ignore_errors=True)
    if info.format_version < 2 and (directory / records.DATA_FOLDER).is_dir():
        shutil.rmtree(directory / records.DATA_FOLDER, ignore_errors=True)


def convert_dataset(data_dir: Path, dataset_id: str, bus=None) -> tuple[DatasetInfo, bool]:
    """Convert a dataset kept as `train.txt` and `val.txt` (format 1) to records
    (`records.py`), only when the person asks. Its text files are kept, untouched,
    until they remove them (`remove_old_files`); its runs, tokenisers and everything
    else stay as they are. Returns the dataset and whether the conversion goes on in the
    background: one of more than `CONVERT_IN_REQUEST_BYTES` is converted on a thread of
    its own, publishing `dataset.progress` (`stage: "convert"`, in documents) on `bus`
    and then `dataset.converted` or `dataset.conversion_failed` (with its `error`).

    The documents are found again from the lengths in its `files` list (each split's
    part of a file is known from the file's length), so the records say which file each
    passage came from; if the lengths do not add up, each split is kept as one
    document. The records' text is checked against the text files before anything is
    changed. Raises `dataset_already_records` (409) for a dataset that has them, and
    `dataset_converting` (409) while it is being converted.
    """
    info = get_dataset(data_dir, dataset_id)
    if info.format_version >= 2:
        raise LabError(
            "dataset_already_records",
            f"The dataset {info.name!r} is already kept as records, so there is nothing to convert.",
            "Only a dataset made before records existed can be converted.",
            status=409,
        )
    key = (str(Path(data_dir)), dataset_id)
    with _converting_lock:
        if key in _converting:
            raise LabError("dataset_converting", f"The dataset {info.name!r} is being converted already.",
                           "Wait for it to finish.", status=409)  # fmt: skip
        _converting.add(key)
        _conversion_failures.pop(key, None)
    directory = dataset_dir(data_dir, dataset_id)
    try:
        clear_half_converted(directory, info)
        size = sum((directory / f"{split}.txt").stat().st_size for split in ("train", "val"))
    except BaseException:
        with _converting_lock:
            _converting.discard(key)
        raise
    if size <= CONVERT_IN_REQUEST_BYTES:
        try:
            return _convert(data_dir, info, directory, None), False
        finally:
            with _converting_lock:
                _converting.discard(key)
    thread = threading.Thread(target=_convert_in_background, args=(data_dir, info, directory, bus, key),
                              name=f"convert-{dataset_id}", daemon=True)
    try:
        catalogue_owner.start_thread(thread, host=catalogue_owner.current(data_dir))
    except BaseException:
        with _converting_lock:
            _converting.discard(key)
        raise
    return info, True


def _convert_in_background(data_dir: Path, info: DatasetInfo, directory: Path, bus, key: tuple[str, str]) -> None:
    """`_convert` on its own thread, saying how it ended on `bus`."""

    def progress(done: int, total: int) -> None:
        if bus is not None:
            bus.publish({"type": "dataset.progress", "dataset_id": info.id, "stage": "convert", "label": info.name,
                         "done": done, "total": total})  # fmt: skip

    error = None
    try:
        _convert(data_dir, info, directory, progress)
    except LabError as failure:
        error = {"code": failure.code, "message": failure.message, "hint": failure.hint}
    except Exception as unexpected:
        logger.exception("Converting dataset %s failed", info.id)
        error = {"code": "conversion_failed", "message": f"Converting the dataset failed ({type(unexpected).__name__}).",
                 "hint": "Nothing was changed: it is still usable as it was. The lab's log has the details."}  # fmt: skip
    with _converting_lock:
        _converting.discard(key)
        if error is not None:
            _conversion_failures[key] = error
    if bus is not None:
        if error is None:
            bus.publish({"type": "dataset.converted", "dataset_id": info.id})
        else:
            bus.publish({"type": "dataset.conversion_failed", "dataset_id": info.id, "error": error})


def _convert(data_dir: Path, info: DatasetInfo, directory: Path, progress) -> DatasetInfo:
    """Write the records of a format-1 dataset and switch its manifest to them.

    The order cannot strand it: the records are written and checked in a staging folder;
    then, under `builds.builds_lock`, the folder is renamed to `data/` and the manifest
    rewritten. Stopped between the two, the dataset is still format 1 with a `data/`
    folder, which `clear_half_converted` removes (at start-up, and before the next
    conversion), so it can always be converted again.
    """
    from modellab.datasets import builds

    staging = directory / f".data-converting-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        results, old_hashes = {}, {}
        total = 2 * max(1, len(info.files))
        done = 0
        for number, split in enumerate(("train", "val"), start=1):
            data = (directory / f"{split}.txt").read_bytes()
            old_hashes[records.FILE_SPLITS[split]] = hashlib.sha256(data).hexdigest()
            text = data.decode("utf-8")
            del data
            writer = records.SplitWriter(staging, split)
            parts = records.old_parts(info.files, text, VALIDATION_FRACTION, held_back=split == "val")
            if parts is None:
                writer.add(0, 0, f"{split}.txt", 0, text)
            else:
                for doc_index, offset, part in parts:
                    entry = info.files[doc_index]
                    writer.add(doc_index, entry.get("source", 0), entry["path"], offset, part)
                    done += 1
                    if progress is not None:
                        progress(done, total)
            results[split] = writer.close()
            done = number * total // 2  # a split kept as one document counts as all its documents
            if progress is not None:
                progress(done, total)
        manifest = records.describe(results["train"], results["val"], [])
        if {name: split["text_sha256"] for name, split in manifest["splits"].items()} != old_hashes:
            raise LabError(
                "conversion_failed",
                f"The records made from the dataset {info.name!r} do not give back its text, so it was not converted.",
                "Nothing was changed. Keep using it as it is.",
                status=500,
            )
        with builds.builds_lock:  # so it cannot be deleted half-way through
            current = get_dataset(data_dir, info.id)
            if current.format_version >= 2:
                raise LabError("dataset_already_records", f"The dataset {info.name!r} was converted meanwhile.",
                               "Nothing more to do.", status=409)  # fmt: skip
            # A data/ folder left by an earlier conversion cut short (not this one's staging).
            shutil.rmtree(directory / records.DATA_FOLDER, ignore_errors=True)
            try:
                os.rename(staging, directory / records.DATA_FOLDER)
            except OSError as error:
                raise LabError(
                    "conversion_failed",
                    f"The records of the dataset {info.name!r} could not be moved into place: {error.strerror or error}.",
                    f"Nothing was changed. Check that the lab may change files in {directory}, then convert it again.",
                    status=500,
                ) from error
            converted = replace(
                current,
                **manifest,
                converted={
                    "at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "old_files": ["train.txt", "val.txt"],
                    "old_files_kept": True,
                },
            )
            try:
                _write_json(directory / "info.json", asdict(converted))
            except OSError as error:
                shutil.rmtree(directory / records.DATA_FOLDER, ignore_errors=True)  # back as it was
                raise LabError(
                    "conversion_failed",
                    f"The manifest of the dataset {info.name!r} could not be written: {error.strerror or error}.",
                    f"Nothing was changed. Check that the lab may change files in {directory}, then convert it again.",
                    status=500,
                ) from error
        return converted
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def remove_old_files(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """Delete the `train.txt` and `val.txt` a converted dataset kept, once its records
    are checked against its manifest. Raises `no_old_files` (409) for a dataset with none
    to remove and `records_damaged` (409) if a record file does not match."""
    from modellab.datasets import builds

    with builds.builds_lock:
        info = get_dataset(data_dir, dataset_id)
        if info.format_version < 2 or not (info.converted or {}).get("old_files_kept"):
            raise LabError(
                "no_old_files",
                f"The dataset {info.name!r} has no old text files to remove.",
                "Only a dataset converted to records keeps its old text files.",
                status=409,
            )
        directory = dataset_dir(data_dir, dataset_id)
        problems = records.check_files(directory, info.data_files)
        if problems:
            raise LabError(
                "records_damaged",
                f"The old text files were kept because the records do not match the manifest: {'; '.join(problems)}.",
                "Keep the text files; delete the dataset and make it again to have new records.",
                status=409,
            )
        for name in info.converted["old_files"]:
            (directory / name).unlink(missing_ok=True)
        info = replace(info, converted={**info.converted, "old_files_kept": False})
        _write_json(directory / "info.json", asdict(info))
        return info
