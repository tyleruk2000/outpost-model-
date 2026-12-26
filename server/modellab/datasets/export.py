"""Write Hub-style Parquet shards, JSON lines, split text and a dataset card in the export child."""

import hashlib
import html
import io
import json
import os
import re
import zipfile
from importlib.metadata import version
from pathlib import Path

from modellab.datasets import records
from modellab.datasets.export_read import MARKER, MARKER_BYTES, batches
from modellab.datasets.sources import max_dataset_bytes
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

SHARD_BYTES = 100_000_000


def _damaged():
    return LabError("dataset_unreadable", "The dataset files do not match their manifest.",
                    "Check the original dataset or make it again before exporting.")


def _stored_rows(folder, info, short):
    name = records.FILE_SPLITS[short]
    with folder.folder(records.DATA_FOLDER) as data:
        files = [f for f in info.data_files if f["split"] == name]
        if not files or len(files) > 99_999:
            raise _damaged()
        for index, entry in enumerate(files):
            leaf = f"{name}-{index:05d}-of-{len(files):05d}.parquet"
            if entry["path"] != f"data/{leaf}":
                raise _damaged()
            with data.open(leaf, "rb") as file:
                if os.fstat(file.fileno()).st_size != entry["bytes"]:
                    raise _damaged()
                if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                    raise _damaged()
                file.seek(0)
                for batch in batches(file, entry["rows"]):
                    yield from batch.to_pylist()


def _legacy_layout_matches(folder, info):
    """Confirm both splits' actual document boundaries before attributing passages."""
    if not info.files:
        return False
    for short in records.FILE_SPLITS:
        expected = []
        for doc in info.files:
            cap = doc["chars"]
            held = int(cap * records.SPLIT_RULE["validation_fraction"])
            expected.append((cap - held, held) if short == "val" else (0, cap - held))
        if sum(length for _, length in expected) + (len(expected) - 1) * len(records.SEPARATOR) != (
            info.val_chars if short == "val" else info.train_chars
        ):
            return False
        if info.format_version == 1:
            with folder.open(f"{short}.txt", "rb") as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
                for index, (_, left) in enumerate(expected):
                    if index and stream.read(len(records.SEPARATOR)) != records.SEPARATOR:
                        return False
                    while left:
                        seen = stream.read(min(left, 100_000))
                        if not seen:
                            return False
                        left -= len(seen)
                if stream.read(1):
                    return False
        else:
            # Conversion could store one split as a single document when its
            # separators were missing, even if the other split still matched.
            last, used = -1, 0
            for row in _stored_rows(folder, info, short):
                index = row["doc_index"]
                if index != last:
                    if index != last + 1 or index >= len(expected) or (last >= 0 and used != expected[last][1]):
                        return False
                    last, used = index, 0
                if (index < 0 or row["doc"] != info.files[index]["path"] or row["position"] != expected[index][0] + used
                        or row["source"] != info.files[index].get("source", 0)):
                    return False
                used += len(row["text"])
            if last != len(expected) - 1 or used != expected[last][1]:
                return False
    return True


def _describe_legacy(info, fallback):
    """Keep the old folder origin and distinguish unrecorded passage associations."""
    if not info.sources:
        info.sources = ([{"type": "folder", "label": info.source_dir, "path": info.source_dir}] if info.source_dir else
                        [{"type": "unknown", "label": "Original source not recorded"}])
    if fallback:
        source = 0
        if len(info.sources) > 1:
            unknown = {"type": "unknown", "label": "Source of the combined document not recorded"}
            source = next((i for i, origin in enumerate(info.sources)
                           if origin.get("type") == unknown["type"] and origin.get("label") == unknown["label"]), len(info.sources))
            if source == len(info.sources):
                info.sources.append(unknown)
        info.files = [{"path": "Dataset text", "chars": info.train_chars + info.val_chars, "source": source}]


def _pieces_to_rows(pieces, path, index, source, offset):
    wrote = False
    for position, text in records.stream_passages(pieces, offset):
        wrote = True
        yield {"text": text, "doc": path, "source": source, "doc_index": index,
               "chars": len(text), "position": position}
    if not wrote:
        yield {"text": "", "doc": path, "source": source, "doc_index": index,
               "chars": 0, "position": offset}


def _rows(folder, info, short, fallback):
    if info.format_version < 2:
        yield from _old_rows(folder, info, short, fallback)
    else:
        # An older conversion may store a whole split as a single document.
        # These rows remain exactly as recorded in the portable Parquet files.
        yield from _stored_rows(folder, info, short)


def _old_rows(folder, info, short, fallback):
    # Older datasets kept the two whole split texts. Read each document boundary
    # from its recorded length, checking the blank-line joins as we go.
    held_back = short == "val"
    total = info.val_chars if held_back else info.train_chars
    documents = info.files
    with folder.open(f"{short}.txt", "rb") as raw, io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
        counted = 0
        for i, doc in enumerate(documents):
            chars = doc["chars"]
            cut = chars - int(chars * records.SPLIT_RULE["validation_fraction"]) if not fallback else info.train_chars
            offset, length = (cut, chars - cut) if held_back else (0, cut)
            if length < 0 or (i and stream.read(2) != records.SEPARATOR):
                raise _damaged()
            counted += length + (2 if i else 0)

            def pieces(left):
                while left:
                    piece = stream.read(min(left, 100_000))
                    if not piece:
                        raise _damaged()
                    left -= len(piece)
                    yield piece

            yield from _pieces_to_rows(pieces(length), doc["path"], i, doc.get("source", 0), offset)
        if stream.read(1) or counted != total:
            raise _damaged()


def _write_split(root, info, folder, short, fallback):
    import pyarrow as pa
    import pyarrow.parquet as pq

    name = records.FILE_SPLITS[short]
    directory = root / "data"
    shards = []
    writer = None
    pending = []
    held = shard_bytes = size = rows = 0
    limit = max_dataset_bytes()
    last = None
    try:
        with (root / f"{name}.txt").open("xb") as plain, (root / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as lines:
            for row in _rows(folder, info, short, fallback):
                if not isinstance(row["text"], str) or len(row["text"]) > records.PASSAGE_CHARS:
                    raise _damaged()
                text = row["text"].encode("utf-8")
                if last is not None and last != row["doc_index"]:
                    plain.write(b"\n\n")
                plain.write(text)
                lines.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                last = row["doc_index"]
                size += len(text)
                if size > limit:
                    raise _damaged()
                if writer is None:
                    path = directory / f".{name}-{len(shards):05d}"
                    writer = pq.ParquetWriter(path, records.record_schema(), compression="zstd")
                    shards.append(path)
                pending.append(row)
                held += len(text)
                rows += 1
                if held >= records.ROW_GROUP_CHARS or len(pending) >= 2048:
                    writer.write_table(pa.Table.from_pylist(pending, schema=records.record_schema()))
                    shard_bytes += held
                    pending, held = [], 0
                    if shard_bytes >= SHARD_BYTES:
                        writer.close()
                        writer, shard_bytes = None, 0
            if pending:
                writer.write_table(pa.Table.from_pylist(pending, schema=records.record_schema()))
    finally:
        if writer is not None:
            writer.close()
    for index, path in enumerate(shards):
        path.rename(directory / f"{name}-{index:05d}-of-{len(shards):05d}.parquet")
    return len(shards), rows, (root / f"{name}.txt").stat().st_size


def _label(value):
    """Quote untrusted labels in card prose (one line, with no Markdown links or images)."""
    return re.sub(r"([\\`*_{}\[\]()#!|>~])", r"\\\1", html.escape(" ".join(str(value).splitlines())))


def _card(info, results, private, fallback):
    lines = [f"# {_label(info.name)}", "", f"Text passages exported with Model lab {version('modellab')}.", ""]
    if private:
        lines += ["This dataset is private. It contains the original writing. A model trained on it may repeat that writing word for word.", ""]
    rule = ("The original training and validation text has been preserved as one document. "
            "The original document boundaries were unavailable.") if fallback else (info.split_rule or records.SPLIT_RULE)["rule"]
    if fallback and info.format_version >= 2:
        rule += (" The Parquet and JSON-lines files keep the rows saved by the original conversion; "
                 "source numbers on a split saved as one document do not identify individual passages.")
    lines += [f"Split rule: {_label(rule)}", ""]
    for name, (_, rows, size) in results.items():
        lines.append(f"- {name.capitalize()}: {rows:,} passages, {size:,} bytes of UTF-8 text.")
    lines += ["", "## Sources", ""]
    for index, source in enumerate(info.sources):
        origins = [source[key] for key in ("label", "path", "origin", "final_url", "url", "start_url", "hub_id", "revision")
                   if isinstance(source.get(key), str) and source[key]]
        title = " · ".join(dict.fromkeys(_label(v) for v in origins)) or _label(source.get("type", "Source"))
        lines.append(f"- {index}. {title}. Licence: {_label(source.get('licence') or 'not recorded')}.")
    lines += ["", f"The full recorded source details and document names are in `{MARKER}`.",
              "", "## Reading the data", "",
              "Each Parquet or JSON-lines row holds the passage text, source number, document name and index, "
              "character position and length. In the plain text splits, a blank line separates documents.",
              "", "From this folder, load the Parquet shards with Hugging Face Datasets:", "",
              "```python", "from datasets import load_dataset", "",
              'dataset = load_dataset("parquet", data_files={',
              '    "train": "data/train-*.parquet",', '    "validation": "data/validation-*.parquet",', "})", "```", ""]
    return "\n".join(lines)


def write_export(manifest, out, progress, *, dataset, info, identity, zipped):
    """Produce an export inside fresh, private staging. Only the worker loads PyArrow."""
    from modellab.datasets.store import DatasetInfo

    info = DatasetInfo(**info)
    root = out / "export"
    root.mkdir(mode=0o700)
    (root / "data").mkdir()
    with Folder.anchored(Path(dataset)) as folder:
        found = folder.stat()
        if (found.st_dev, found.st_ino) != tuple(identity):
            raise _damaged()
        # A Hub split read a row a document (`records.RowSplit`) has several documents in
        # each split: an import keeps those rows as they are, as it keeps imported ones.
        retained = bool((info.split_rule or {}).get("stored_split_rows")) or any(
            "stored_documents" in doc for doc in info.files)
        fallback = (
            (info.format_version == 1 or info.converted is not None) and not _legacy_layout_matches(folder, info)
        )
        _describe_legacy(info, fallback)
        results = {}
        for short, split in records.FILE_SPLITS.items():
            results[split] = _write_split(root, info, folder, short, fallback)
            progress(len(results), 2, split)
    private = info.private
    marker = {"version": 1, "private": private, "sources": info.sources, "files": info.files,
              "shards": {name: result[0] for name, result in results.items()}}
    if retained or (fallback and info.format_version >= 2):
        marker["stored_split_rows"] = True
        marker["train_chars"] = info.train_chars
    marker_text = json.dumps(marker, ensure_ascii=False).encode("utf-8")
    if len(marker_text) > MARKER_BYTES:
        raise _damaged()
    (root / MARKER).write_bytes(marker_text)
    (root / "README.md").write_text(_card(info, results, private, fallback), encoding="utf-8")
    if zipped:
        with zipfile.ZipFile(out / "dataset.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(root),
                                  compress_type=zipfile.ZIP_STORED if file.suffix == ".parquet" else zipfile.ZIP_DEFLATED)
    (out / "result.json").write_text("{}", encoding="utf-8")
