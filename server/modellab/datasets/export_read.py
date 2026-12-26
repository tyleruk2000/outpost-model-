"""Read a portable Model lab dataset from its Parquet shards in the limited build child."""

import gzip
import inspect
import json
import os
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from itertools import groupby, islice
from operator import itemgetter
from pathlib import Path

from modellab.datasets import records
from modellab.datasets.hub_rows import _check_parts
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

MARKER = "model-lab-export.json"
MARKER_BYTES = 32 * 1024**2


def _invalid():
    return LabError("invalid_dataset_export", "The folder does not contain a complete Model lab dataset export.",
                    "Choose the exported folder containing its card, manifest and data directory.")


def _too_large():
    return LabError("dataset_too_large", "The exported dataset exceeds the space allowed for this source.",
                    "Choose a smaller export or increase MODELLAB_MAX_DATASET_BYTES.")


def checked_parquet(file, row_budget, *, size=None, preflight=None):
    """Check a primitive schema and footer from a regular descriptor or a bounded in-memory capture."""
    import pyarrow.parquet as pq

    # Arrow reads the entire footer before applying its Thrift decoding limits.
    if (os.fstat(file.fileno()).st_size if size is None else size) < 12:
        raise _invalid()
    file.seek(-8, os.SEEK_END)
    footer_size = int.from_bytes(file.read(4), "little")
    if footer_size > 8 * 1024**2 or file.read(4) != b"PAR1":
        raise _invalid()
    file.seek(0)
    options = {"thrift_string_size_limit": 8 * 1024**2, "thrift_container_size_limit": 100_000}
    if "arrow_extensions_enabled" in inspect.signature(pq.ParquetFile).parameters:
        options["arrow_extensions_enabled"] = False
    parquet = pq.ParquetFile(file, **options)
    if parquet.metadata.num_rows > row_budget or not parquet.schema_arrow.equals(records.record_schema()):
        raise _invalid()
    if preflight is None:
        _check_parts(parquet.metadata, None)
    else:
        preflight(parquet.metadata)
    return parquet


def record_groups(folder, files, split, cursor, *, batch_rows=32, guard=None, with_source=False, with_chars=False):
    """Yield successive groups from verified regular files, without opening earlier groups."""
    file_number, group = cursor["file"], cursor["group"]
    if file_number >= len(files):
        raise ValueError("Stored split does not match the requested file or row group.")
    for index in range(file_number, len(files)):
        entry = files[index]
        leaf = f"{records.FILE_SPLITS[split]}-{index:05d}-of-{len(files):05d}.parquet"
        if entry["path"] != f"data/{leaf}":
            raise ValueError("Stored split does not match the requested file or row group.")
        with folder.open(leaf, "rb") as file, (guard(index, file) if guard else nullcontext()):
            if os.fstat(file.fileno()).st_size != entry["bytes"]:
                raise ValueError("Stored split does not match the requested file or row group.")
            table = checked_parquet(file, entry["rows"])
            if group >= table.num_row_groups:
                raise ValueError("Stored split does not match the requested file or row group.")
            for number in range(group, table.num_row_groups):
                if number + 1 < table.num_row_groups:
                    following = {"file": index, "group": number + 1}
                elif index + 1 < len(files):
                    following = {"file": index + 1, "group": 0}
                else:
                    following = None
                columns = ["doc_index", "doc", "position", "text"] + (["source"] if with_source else [])
                if with_chars:
                    columns.append("chars")
                rows = table.iter_batches(row_groups=[number], columns=columns,
                                          batch_size=batch_rows, use_threads=False)
                yield (row for batch in rows for row in batch.to_pylist()), following
            group = 0


def batches(file, row_budget):
    """Read bounded batches from a portable shard."""
    yield from checked_parquet(file, row_budget).iter_batches(batch_size=64, use_threads=False)


def _manifest(root, max_bytes):
    with root.open(MARKER, "rb") as file:
        raw = file.read(min(max_bytes, MARKER_BYTES) + 1)
    if len(raw) > max_bytes:
        raise _too_large()
    if len(raw) > MARKER_BYTES:
        raise _invalid()
    marker = json.loads(raw)
    if not isinstance(marker, dict) or type(marker.get("version")) is not int or marker["version"] != 1 or type(marker.get("private")) is not bool:
        raise _invalid()
    sources = marker.get("sources")
    if not isinstance(sources, list) or not all(
        isinstance(s, dict) and isinstance(s.get("type"), str) and isinstance(s.get("label", ""), str)
        for s in sources
    ):
        raise _invalid()
    if not isinstance(marker.get("files"), list) or not marker["files"]:
        raise _invalid()
    return marker, len(raw)


@dataclass
class _Budget:
    limit: int
    input_bytes: int
    rows_left: int
    text_bytes: int = 0
    row_bytes: int = 0
    gzip_bytes: int = 0

    def used(self):
        # A short compressed label may appear in millions of rows. Charge the
        # full staged row representation, including repeated document names.
        return max(self.input_bytes, self.text_bytes + max(self.row_bytes, self.gzip_bytes))

    def check(self):
        if self.used() > self.limit:
            raise _too_large()


class _CompressedOutput:
    """Bound the gzip header, compressed blocks and trailer before they reach disk."""

    def __init__(self, file, budget):
        self.file, self.budget = file, budget

    def write(self, data):
        self.budget.gzip_bytes += len(data)
        self.budget.check()
        return self.file.write(data)


def _shard_rows(shards, split, count, budget):
    if type(count) is not int or not 1 <= count <= 99_999:
        raise _invalid()
    for number in range(count):
        name = f"{split}-{number:05d}-of-{count:05d}.parquet"
        with shards.open(name, "rb") as file:
            budget.input_bytes += os.fstat(file.fileno()).st_size
            budget.check()
            for batch in batches(file, budget.rows_left):
                budget.rows_left -= batch.num_rows
                yield from batch.to_pylist()


def _documents(manifest, out, limit):
    entries = []
    stored = manifest.get("stored_split_rows", False)
    if type(stored) is not bool:
        raise _invalid()
    for index, doc in enumerate(manifest["files"]):
        if not isinstance(doc, dict):
            raise _invalid()
        path, source = doc["path"], doc.get("source", 0)
        if (not isinstance(path, str) or not isinstance(doc.get("format", "text"), str)
                or type(doc["chars"]) is not int or doc["chars"] < 0
                or type(source) is not int or not 0 <= source < max(1, len(manifest["sources"]))):
            raise _invalid()
        entry = {"file": str(out / f"{index}.txt"), "path": path, "source": source,
                 "kind": "text", "encoding": "utf-8", "format": doc.get("format", "text"),
                 "size": 0, "chars": 0, "train_chars": 0}
        parts = doc.get("stored_documents")
        if parts is not None and (not stored or not isinstance(parts, dict) or
                                  any(type(parts.get(k)) is not int or not 1 <= parts[k] <= limit + 1
                                      for k in records.FILE_SPLITS)):
            raise _invalid()
        # A historical conversion with no recoverable boundaries has one
        # logical component, and older exports did not count its split documents.
        if parts is not None or (stored and len(manifest["files"]) == 1):
            entry.update(stored_rows={}, stored_documents={}, stored_source_chars={})
        entries.append(entry)
    if stored and (type(manifest.get("train_chars")) is not int or not any("stored_rows" in e for e in entries)):
        raise _invalid()
    return entries


def _write_component(groups, short, base, count, idx, entry, document, out, budget, source_count):
    """Consume one logical document, which may hold several old per-split documents."""
    historical = "stored_rows" in entry
    seen = 0
    with ExitStack() as opened:
        target = opened.enter_context(open(entry["file"], "xb" if short == "train" else "ab"))
        if historical:
            local = out / f"{idx}-{short}-rows.jsonl.gz"
            entry["stored_rows"][short] = str(local)
            raw = opened.enter_context(local.open("xb"))
            saved = opened.enter_context(gzip.GzipFile(filename="", fileobj=_CompressedOutput(raw, budget),
                                                       mode="wb", compresslevel=1))
        for raw_index, rows in islice(groups, count):
            if type(raw_index) is not int or raw_index != base + seen:
                raise _invalid()
            expected_position = None
            for row in rows:
                text, source = row["text"], row["source"]
                if (not isinstance(text, str) or len(text) > records.PASSAGE_CHARS or "\x00" in text
                        or not isinstance(row["doc"], str) or type(row["position"]) is not int or row["position"] < 0
                        or type(source) is not int or not 0 <= source < max(1, source_count) or len(text) != row["chars"]):
                    raise _invalid()
                if historical:
                    if expected_position is not None and expected_position != row["position"]:
                        raise _invalid()
                    # Source numbers refer to the entire export. Within the
                    # component each split's first document starts at zero.
                    if len(row["doc"]) > budget.limit - budget.row_bytes:
                        raise _too_large()
                    line = (json.dumps({**row, "doc_index": seen}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                    # Check before writing or increasing the running total. If
                    # refused here, gzip can still finish its preceding blocks.
                    if budget.text_bytes + budget.row_bytes + len(line) > budget.limit:
                        raise _too_large()
                    budget.row_bytes += len(line)
                    saved.write(line)
                    if expected_position is None and seen:
                        text = records.SEPARATOR + text
                    counts = entry["stored_source_chars"]
                    counts[source] = counts.get(source, 0) + len(text)
                    expected_position = row["position"] + row["chars"]
                elif row["doc"] != entry["path"] or source != entry["source"] or row["position"] != entry["chars"]:
                    raise _invalid()
                if entry["chars"] + len(text) > document["chars"]:
                    raise _invalid()
                encoded = text.encode("utf-8")
                if budget.text_bytes + max(budget.row_bytes, budget.gzip_bytes) + len(encoded) > budget.limit:
                    raise _too_large()
                budget.text_bytes += len(encoded)
                target.write(encoded)
                entry["size"] += len(encoded)
                entry["chars"] += len(text)
            seen += 1
    if seen == 0 or (count is not None and seen != count):
        raise _invalid()
    if historical:
        entry["stored_documents"][short] = seen
    if short == "train":
        entry["train_chars"] = entry["chars"]
    return seen


def _read(folder, out, max_bytes):
    with Folder.anchored(folder) as root, root.folder("data") as shards:
        manifest, marker_bytes = _manifest(root, max_bytes)
        entries = _documents(manifest, out, max_bytes)
        docs = manifest["files"]
        expected_chars = sum(doc["chars"] for doc in docs)
        if expected_chars > max_bytes:
            raise _too_large()
        budget = _Budget(max_bytes, marker_bytes, expected_chars + 2 * len(entries))
        for short, split in records.FILE_SPLITS.items():
            rows = _shard_rows(shards, split, manifest["shards"][split], budget)
            groups = groupby(rows, itemgetter("doc_index"))
            base = 0
            for idx, (entry, doc) in enumerate(zip(entries, docs, strict=True)):
                count = (doc.get("stored_documents") or {}).get(short) if "stored_rows" in entry else 1
                base += _write_component(groups, short, base, count, idx, entry, doc, out, budget, len(manifest["sources"]))
            if next(groups, None) is not None:
                raise _invalid()
        train_chars = sum(e["train_chars"] for e in entries) + len(records.SEPARATOR) * (len(entries) - 1)
        if manifest.get("stored_split_rows") and train_chars != manifest["train_chars"]:
            raise _invalid()
        if any(e["chars"] != doc["chars"] for e, doc in zip(entries, docs, strict=True)):
            raise _invalid()
    return {"private": manifest["private"], "sources": manifest["sources"], "files": entries, "bytes": budget.used()}


def read_export(folder: Path, out: Path, max_bytes: int) -> dict:
    """Reassemble each original document in a new private staging directory.

    Display names from the export are used only as labels. Numbered local filenames
    preserve order even when documents share a title. train_chars is the original
    split point in characters. The caller owns the staging directory and its cleanup.
    """
    import pyarrow

    try:
        out.mkdir(mode=0o700)
        return _read(Path(folder), out, max_bytes)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, pyarrow.ArrowException) as error:
        raise _invalid() from error
