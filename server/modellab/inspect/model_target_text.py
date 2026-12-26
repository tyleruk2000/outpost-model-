"""Read a bounded prepared split and retain only the requested excerpt and its origins."""

import hashlib
import io
import json
import os
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from modellab.datasets import builds, export_read, records, sources, store
from modellab.datasets.linked import version
from modellab.errors import LabError

MAX_TEXT_BYTES = 16 * 1024**2
MAX_PREPARED_BYTES = 32 * 1024**2
MAX_PARQUET_PART_BYTES = 8 * 1024**2
MAX_PARQUET_ROWS = 256 * 1024
MAX_FILES = 128
MAX_DOCUMENTS = 2048
MAX_CHARS = 256
READ_BYTES = 64 * 1024
PARQUET_COLUMNS = ("doc_index", "doc", "position", "text", "source")


@dataclass(frozen=True)
class Origin:
    """Excerpt-relative code-point bounds in a prepared document or separator."""

    kind: Literal["document", "separator"]
    start: int
    end: int
    source_index: int | None = None
    document_index: int | None = None
    document_start: int | None = None


@dataclass(frozen=True)
class PreparedText:
    """The scanned split identity and a bounded excerpt of those same bytes."""

    sha256: str
    chars: int
    text: str
    origins: tuple[Origin, ...]


@dataclass(frozen=True)
class RetainedText:
    """Original plain text from the verified location of one prepared excerpt."""

    text: str
    document_start: int


def budget(message):
    return LabError("target_read_budget", message,
                    "Choose a smaller saved split or a smaller batch window.", status=413)


def unavailable():
    return LabError("split_unavailable", "The saved prepared text could not be read or verified.",
                    "Restore the original dataset files or choose another run.", status=409)


def admit_dataset(info, split):
    """Reject oversized stored data before opening source descriptors or decoding rows."""
    chars = info.train_chars if split == "train" else info.val_chars
    if type(chars) is not int or chars < 0:
        raise unavailable()
    if chars > MAX_TEXT_BYTES:
        raise budget("The prepared split exceeds the 16 MiB text limit.")
    if len(info.data_files) > MAX_FILES or len(info.sources) > MAX_DOCUMENTS:
        raise budget("The dataset has too many files or source records for this read.")
    physical = rows = 0
    for entry in info.data_files:
        if entry["split"] == records.FILE_SPLITS[split]:
            size, count = entry["bytes"], entry["rows"]
            if type(size) is not int or size < 0 or type(count) is not int or count <= 0:
                raise unavailable()
            physical += size
            rows += count
    if physical > MAX_PREPARED_BYTES:
        raise budget("The prepared split exceeds the 32 MiB file limit.")
    if rows > MAX_PARQUET_ROWS:
        raise budget("The prepared split has too many records for this read.")
    linked = [source for source in info.sources if source.get("storage_mode") == "in_place"]
    if sum(len(source.get("documents", [])) for source in linked) > MAX_DOCUMENTS:
        raise budget("The dataset has too many linked documents for this read.")


def _legacy_pieces(source, *, versions=None):
    # This is the same retained text as store.iter_source. Check its size before
    # decoding and preserve CR/LF with the native prepared split's text policy.
    with store.open_dataset_folder(Path(source["directory"])) as folder:
        leaf = f"{source['split']}.txt"
        with folder.open(leaf, "rb") as raw:
            before = os.fstat(raw.fileno())
            if before.st_size > MAX_TEXT_BYTES:
                raise budget("The prepared split exceeds the 16 MiB text limit.")
            with io.TextIOWrapper(raw, encoding="utf-8", newline="") as file:
                while piece := file.read(READ_BYTES // 4):
                    yield piece, None
                if version(os.fstat(raw.fileno())) != version(before):
                    raise unavailable()
                if versions is not None:
                    versions.append((leaf, version(before)))


def _captured_file(folder, leaf, entry, versions):
    """Use the same bounded immutable bytes for the physical receipt and Arrow."""
    with folder.open(leaf, "rb") as file:
        before = os.fstat(file.fileno())
        size = entry["bytes"]
        if type(size) is not int or not 0 < size <= MAX_PREPARED_BYTES or before.st_size != size:
            raise unavailable()
        raw = file.read(size + 1)
        if len(raw) != size or version(os.fstat(file.fileno())) != version(before):
            raise unavailable()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise unavailable()
    if versions is not None:
        versions.append((leaf, version(before)))
    return raw


def _admit_parquet(metadata, *, expected_rows):
    """Check native counts and decoded sizes before asking Arrow for values."""
    if (metadata.num_rows != expected_rows or metadata.num_columns != len(records.record_schema())
            or not 0 < metadata.num_row_groups <= metadata.num_rows):
        raise unavailable()
    selected = tuple(index for index, name in enumerate(records.record_schema().names) if name in PARQUET_COLUMNS)
    rows = 0
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        if group.num_rows <= 0 or group.num_columns != metadata.num_columns:
            raise unavailable()
        sizes = [group.total_byte_size, *(group.column(column).total_uncompressed_size for column in selected)]
        if min(sizes) < 0:
            raise unavailable()
        if max(sizes) > MAX_PARQUET_PART_BYTES:
            raise budget("A prepared row group or column exceeds the 8 MiB expanded limit.")
        rows += group.num_rows
    if rows != expected_rows:
        raise unavailable()


def _record_pieces(source, *, versions=None):
    from pyarrow import BufferReader

    files = source["files"]
    if not files:
        return
    previous = None
    split = source["split"]
    synthetic_document = f"{split}.txt" if source.get("converted") else None

    with store.open_dataset_folder(Path(source["directory"])) as folder, folder.folder(records.DATA_FOLDER) as data:
        for index, entry in enumerate(files):
            leaf = f"{records.FILE_SPLITS[split]}-{index:05d}-of-{len(files):05d}.parquet"
            if entry["path"] != f"{records.DATA_FOLDER}/{leaf}":
                raise unavailable()
            rows = entry["rows"]
            if type(rows) is not int or rows <= 0:
                raise unavailable()
            if rows > MAX_PARQUET_ROWS:
                raise budget("The prepared split has too many records for this read.")
            raw = _captured_file(data, leaf, entry, versions)
            with BufferReader(raw) as frozen:
                try:
                    table = export_read.checked_parquet(frozen, rows, size=len(raw),
                                                        preflight=partial(_admit_parquet, expected_rows=rows))
                except LabError as error:
                    if error.code == "invalid_dataset_export":
                        raise unavailable() from error
                    raise
                for batch in table.iter_batches(columns=list(PARQUET_COLUMNS), batch_size=1, use_threads=False):
                    row, = batch.to_pylist()
                    if previous is not None and row["doc_index"] != previous:
                        yield records.SEPARATOR, "separator"
                    previous = row["doc_index"]
                    # A flattened legacy split has the converter's placeholder,
                    # not a known source or document. The old format had no flag
                    # for an original document with this same placeholder name.
                    flattened = (synthetic_document is not None and row["doc"] == synthetic_document
                                 and row["doc_index"] == row["source"] == 0)
                    yield row["text"], None if flattened else row
                del table
            del raw


def _read_prepared(manifest, out, progress, *, source, start, count, pin_versions=False):
    """Scan in the limited dataset reader, keeping at most one small excerpt."""
    try:
        versions = [] if pin_versions else None
        reader = _legacy_pieces if source["files"] is None else _record_pieces
        pieces = reader(source) if versions is None else reader(source, versions=versions)
        digest = hashlib.sha256()
        size = position = 0
        parts, origins = [], []
        with closing(pieces):
            for piece, origin in pieces:
                if len(piece) > MAX_TEXT_BYTES - size:
                    raise budget("The prepared split exceeds the 16 MiB text limit.")
                # A code point uses up to four UTF-8 bytes. Keep each encoding
                # allocation small while enforcing the exact cumulative limit.
                chunk_chars = READ_BYTES // 4
                for offset in range(0, len(piece), chunk_chars):
                    encoded = piece[offset:offset + chunk_chars].encode("utf-8")
                    size += len(encoded)
                    if size > MAX_TEXT_BYTES:
                        raise budget("The prepared split exceeds the 16 MiB text limit.")
                    digest.update(encoded)
                following = position + len(piece)
                begin, end = max(start, position), min(start + count, following)
                if begin < end:
                    parts.append(piece[begin - position:end - position])
                    if origin == "separator":
                        origins.append(Origin("separator", begin - start, end - start))
                    elif origin is not None:
                        origins.append(Origin("document", begin - start, end - start, origin["source"],
                                              origin["doc_index"], origin["position"] + begin - position))
                position = following
        if position != source["chars"]:
            raise unavailable()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise unavailable() from error
    result = {"sha256": digest.hexdigest(), "chars": position, "text": "".join(parts),
              "origins": [asdict(origin) for origin in origins]}
    if versions is not None:
        result["versions"] = versions
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def _prepared_claim(source, versions):
    directory = Path(source["directory"])
    records_folder = records.DATA_FOLDER if source["files"] is not None else None
    expected = tuple((leaf, tuple(stamp)) for leaf, stamp in versions)

    def check_folder(folder):
        for leaf, stamp in expected:
            with folder.open(leaf, "rb") as stream:
                if tuple(version(os.fstat(stream.fileno()))) != stamp:
                    raise unavailable()

    def check() -> None:
        try:
            with store.open_dataset_folder(directory) as folder:
                if records_folder is None:
                    check_folder(folder)
                else:
                    with folder.folder(records_folder) as data:
                        check_folder(data)
        except OSError as error:
            raise unavailable() from error

    return check


def read_prepared(data_dir, info, split, *, start=0, count=0, check_stop=None, pin_versions=None) -> PreparedText:
    """Measure the selected split and capture a bounded excerpt, without preparing new data."""
    try:
        source = store.split_source(data_dir, info, split, stored=True)
        source["converted"] = info.converted is not None
        cancellation = {} if check_stop is None else {"check_stop": check_stop}
        options = {"source": source, "start": start, "count": count}
        if pin_versions is not None:
            options["pin_versions"] = True
        result = builds.read_split_in_child(_read_prepared, options,
                                            busy_code="target_text_busy", **cancellation)
        if pin_versions is not None:
            pin_versions.append(_prepared_claim(source, result["versions"]))
    except LabError as error:
        # The shared worker transports error code, message and hint but omits status.
        if error.code == "target_read_budget":
            raise budget(error.message) from None
        if error.code == "split_unavailable":
            raise unavailable() from None
        if error.code == "dataset_failed":
            raise LabError("target_text_failed", "The prepared split could not be read within the reader's limits.",
                           "Try again or choose a smaller saved dataset.", status=503) from None
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise unavailable() from error
    return PreparedText(result["sha256"], result["chars"], result["text"],
                        tuple(Origin(**origin) for origin in result["origins"]))


def retained_original(data_dir, info, prepared: PreparedText) -> RetainedText | None:
    """Offer original text when a copied, uncleaned pasted source confirms the same span."""
    if (len(prepared.origins) != 1 or prepared.origins[0].kind != "document"
            or (info.cleaning or {}).get("steps")
            or any("imported_from" in source for source in info.sources)):
        return None
    origin, = prepared.origins
    index, start = origin.source_index, origin.document_start
    if index is None or start is None or not 0 <= index < len(info.sources) or start < 0:
        return None
    source = info.sources[index]
    if source.get("type") != "text" or not isinstance(source.get("label"), str):
        return None
    # Pasted sources have this lab-owned name. They are UTF-8 and were kept as
    # written. The prepared record has already been checked against its digest.
    name = sources.safe_file_name(source["label"], "pasted")
    leaf = f"{index + 1}-{name}" + ("" if name.endswith(".txt") else ".txt")
    try:
        with store.open_dataset_folder(store.dataset_dir(data_dir, info.id)) as folder, folder.folder("sources") as copies:
            with copies.open(leaf, "rb") as raw:
                before = os.fstat(raw.fileno())
                if before.st_size > MAX_TEXT_BYTES:
                    return None
                # Bound the byte read independently of the character offset.
                held = raw.read(before.st_size + 1)
                if len(held) != before.st_size or version(os.fstat(raw.fileno())) != version(before):
                    return None
        value = held.decode("utf-8")[start:start + len(prepared.text)]
    except (OSError, ValueError, LabError):
        return None
    return RetainedText(value, start) if value == prepared.text else None
