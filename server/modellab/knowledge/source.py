"""Measure and copy only checked, saved split text in the bounded reader process."""

import hashlib
import os
import re
import time
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from modellab.datasets import builds, records
from modellab.datasets.export_read import record_groups
from modellab.datasets.linked import version
from modellab.datasets.store import DatasetInfo, open_dataset_folder
from modellab.embeddings.store import strict_json
from modellab.errors import LabError

from . import chunks, lexical, limits
from .types import (
    DatasetIdentity, PreviewRequest, Record, RowGroups, RowRange, Snapshot, SnapshotTotals, SourceLabel, SplitIdentity,
    canonical_bytes, content_digest, label_bytes, text_digest,
)

_HASH = re.compile(r"[0-9a-f]{64}")
_SPLIT_LABEL = {"train": "Saved training split", "val": "Saved validation split"}


def source_unavailable():
    return LabError("knowledge_source_unavailable", "The saved source or its provenance could not be verified.",
                    "Choose another ready dataset or restore the saved dataset files.", 409)


def source_limit():
    return LabError("knowledge_source_limit", "The saved splits exceed 512 KiB of UTF-8 text.",
                    "Make a smaller dataset or choose a smaller saved dataset.", 413)


def record_limit():
    return LabError("knowledge_record_limit", "The saved splits contain more than 128 source records.",
                    "Choose a dataset with fewer saved split records.", 413)


def imported_rows_limit():
    """`record_limit` for an import of an export that kept a Hub split's rows as documents:
    the import is read a document a record, not in row groups (`_row_plan`)."""
    return LabError("knowledge_record_limit",
                    f"This dataset holds more than {limits.MAX_RECORDS} documents, the most a knowledge source reads: "
                    "it was imported from an export, and the import keeps each row taken from a Hugging Face Hub "
                    "split as a document of its own.",
                    "Only a dataset made from the Hub split itself is read in groups of rows. Make the dataset "
                    "from the Hub again, or import an export of fewer rows.", 413)


def _imported_rows(info) -> bool:
    """Whether an import keeps more documents than a source reads, some of them a Hub split's rows."""
    total, hub = 0, False
    for item in info.files:
        parts = item.get("stored_documents") if type(item) is dict else None
        if type(parts) is not dict:
            total += len(records.FILE_SPLITS)
            continue
        kept = sum(value for value in parts.values() if _count(value))
        total += kept
        source = item.get("source", 0)
        origin = info.sources[source] if _count(source) and source < len(info.sources) else None
        # An older Hub split kept as one document holds one in each split; rows hold more.
        hub = hub or (kept > len(records.FILE_SPLITS) and type(origin) is dict and origin.get("type") == "hub"
                      and "imported_from" in origin)
    return hub and total > limits.MAX_RECORDS


def private_confirmation():
    return LabError("knowledge_private_confirmation", "This operation uses a private copy of saved text or model evidence.",
                    "Confirm private content before continuing.", 403)


def snapshot_limit():
    return LabError("knowledge_snapshot_limit", "The verified snapshot takes more than 8 MiB to store.",
                    "Make a smaller dataset or reduce chunk overlap.", 413)


def _valid(condition: bool):
    if not condition:
        raise source_unavailable()


def _count(value):
    return type(value) is int and value >= 0


def _digest(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _bound_file(folder, name, max_bytes, oversized):
    with folder.open(name, "rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > max_bytes:
            raise oversized()
        raw = stream.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise oversized()
        now = folder.lstat(name)
        _valid(now is not None and version(before) == version(os.fstat(stream.fileno())) == version(now)
               and len(raw) == before.st_size)
        return raw


def _manifest(folder, dataset_id, confirm_private):
    raw = _bound_file(folder, "info.json", limits.MAX_METADATA_BYTES, lambda: LabError(
        "knowledge_metadata_limit", "The saved dataset catalogue exceeds 2 MiB.",
        "Choose a smaller saved dataset.", 413))
    info = DatasetInfo(**strict_json(raw))
    _valid(info.id == dataset_id and type(info.private) is bool and isinstance(info.name, str))
    if info.status != "ready":
        raise LabError("dataset_not_ready", "The selected dataset is not ready.",
                       "Wait for it to finish or choose another ready dataset.", 409)
    if info.private and not confirm_private:
        raise private_confirmation()
    _valid(type(info.format_version) is int and info.format_version in (1, 2))
    _valid(_count(info.train_chars) and _count(info.val_chars))
    if info.train_chars + info.val_chars > limits.MAX_SOURCE_BYTES:
        raise source_limit()
    _valid(type(info.sources) is list and type(info.files) is list)
    if len(info.sources) > limits.MAX_RECORDS:
        raise record_limit()
    plan = _row_plan(info)
    if plan is None and _imported_rows(info):
        raise imported_rows_limit()

    sources = []
    for origin in info.sources:
        _valid(type(origin) is dict)
        if "imported_from" in origin:
            label_bytes(origin["imported_from"])
        sources.append(SourceLabel(
            kind=origin["type"], label=origin.get("label", ""),
            archive_name=origin.get("archive_name"), archive_path=origin.get("archive_path"),
            portable_import="imported_from" in origin,
        ))
    return info, hashlib.sha256(raw).hexdigest(), tuple(sources), plan


def rows_per_record(other: int, parts: list[int]) -> int:
    """The fewest rows a record must hold so that `other` records and, for each part of a
    Hub split (`parts`, its rows), one record a run of that many rows fit in `MAX_RECORDS`.
    Refused only when a record for each whole part is already too many."""
    if other + len(parts) > limits.MAX_RECORDS:
        raise record_limit()

    def fits(size):
        return other + sum(-(-rows // size) for rows in parts) <= limits.MAX_RECORDS

    low, high = 1, max(parts, default=1)
    while low < high:
        middle = (low + high) // 2
        if fits(middle):
            high = middle
        else:
            low = middle + 1
    return low


@dataclass(frozen=True)
class _RowPlan:
    """How a row-rule dataset's Hub splits are read: `per_record` consecutive rows of one
    part to a record. `entries` are the Hub splits' positions in the manifest's `files`."""
    per_record: int
    entries: frozenset[int]


def _row_plan(info) -> _RowPlan | None:
    """The row groups of a dataset that read its Hub splits a row a document (the row rule,
    `records.RowSplit`); None for every other dataset, whose records are read as ever."""
    if not (type(info.split_rule) is dict and info.split_rule.get("hub_unit") == "row"):
        return None
    _valid(type(info.files) is list)
    entries, other, parts = set(), 0, []
    for position, item in enumerate(info.files):
        _valid(type(item) is dict)
        stored, source = item.get("stored_documents"), item.get("source", 0)
        if (type(stored) is dict and _count(source) and source < len(info.sources)
                and type(info.sources[source]) is dict and info.sources[source].get("type") == "hub"):
            _valid(set(stored) == set(records.FILE_SPLITS) and all(_count(value) and value > 0 for value in stored.values()))
            entries.add(position)
            parts.extend(stored[split] for split in records.FILE_SPLITS)
        elif type(stored) is dict:
            other += sum(value for value in stored.values() if _count(value))
        else:
            other += len(records.FILE_SPLITS)
    if not entries:
        return None
    return _RowPlan(rows_per_record(other, parts), frozenset(entries))


@dataclass(frozen=True)
class _Rows:
    """A record of consecutive Hub rows the reader expects: `documents` rows of the split,
    from row `first`, numbered as `RowRange` numbers them."""
    label: str
    source: int
    first: int
    documents: int


@dataclass
class _Budget:
    size: int = 0
    count: int = 0

    def take(self, size):
        self.size += size
        if self.size > limits.MAX_SOURCE_BYTES:
            raise source_limit()

    def record(self):
        self.count += 1
        if self.count > limits.MAX_RECORDS:
            raise record_limit()


@dataclass
class _Document:
    """One document of a split, or the consecutive Hub rows of a row group (`next_row`)."""
    index: int
    source: int
    label: str
    start: int
    characters: int = 0
    pieces: list[str] = field(default_factory=list)
    members: int = 1
    member_start: int | None = None  # where the latest row of a group starts in its own document
    member_offset: int = 0  # and in this record's text

    def append(self, row):
        start = self.start if self.member_start is None else self.member_start
        _valid(row["doc"] == self.label and row["source"] == self.source
               and row["position"] == start + self.characters - self.member_offset
               and (not self.pieces or bool(row["text"]) and bool(self.pieces[0])))
        self.pieces.append(row["text"])
        self.characters += len(row["text"])

    def next_row(self, position):
        """Begin the group's next row, which starts at `position` in its own document: the
        blank line between rows goes in first, as the split holds it."""
        self.pieces.append(records.SEPARATOR)
        self.characters += len(records.SEPARATOR)
        self.members += 1
        self.member_start, self.member_offset = position, self.characters


def _record(dataset_id, split, text, document=None, *, source_available=True):
    digest = text_digest(text)
    index = document.index if document else None
    label = document.label if document else _SPLIT_LABEL[split]
    start = document.start if document else 0
    return Record(
        id=content_digest([dataset_id, split, index, start, digest])[:32],
        split=split, origin="prepared_document" if document else "flattened_split",
        document_index=index, document=label, source_index=document.source if document and source_available else None,
        document_start=start, text=text, characters=len(text), utf8_bytes=len(text.encode("utf-8")), digest=digest,
    )


def _legacy(folder, info, split, budget):
    raw = _bound_file(folder, f"{split}.txt", limits.MAX_SOURCE_BYTES - budget.size, source_limit)
    budget.take(len(raw))
    budget.record()
    text = raw.decode("utf-8")
    _valid(len(text) == getattr(info, f"{split}_chars"))
    return [_record(info.id, split, text)], SplitIdentity(
        split=split, text_sha256=text_digest(text), characters=len(text), utf8_bytes=len(raw), separator_characters=0,
    )


def _shard_lists(info):
    _valid(type(info.data_files) is list and type(info.splits) is dict
           and set(info.splits) == set(records.FILE_SPLITS.values()))
    by_split = {name: [] for name in records.FILE_SPLITS.values()}
    size = 0
    for descriptor in info.data_files:
        _valid(type(descriptor) is dict)
        name = descriptor["split"]
        _valid(name in by_split and _count(descriptor["bytes"]) and _count(descriptor["rows"])
               and descriptor["rows"] > 0 and _digest(descriptor["sha256"]))
        size += descriptor["bytes"]
        if size > limits.MAX_SHARD_BYTES:
            raise LabError("knowledge_shard_limit", "The prepared Parquet shards exceed 8 MiB.",
                           "Choose a smaller saved dataset.", 413)
        by_split[name].append(descriptor)
    return by_split


def _expected_documents(info, split, plan=None):
    """Provenance that the ordinary builder can establish for this split; with a row plan,
    a `_Rows` for each group of a Hub split's rows."""
    expected = []
    for position, item in enumerate(info.files):
        _valid(type(item) is dict and isinstance(item["path"], str) and _count(item["chars"]))
        label_bytes(item["path"])
        source = item.get("source", 0)
        _valid(_count(source) and source < max(1, len(info.sources)))
        if plan is not None and position in plan.entries:
            parts = item["stored_documents"]
            rows, before = parts[split], parts["train"] if split == "val" else 0
            groups = -(-rows // plan.per_record)
            if groups > limits.MAX_RECORDS - len(expected):
                raise record_limit()
            expected.extend(_Rows(item["path"], source, before + first + 1, min(plan.per_record, rows - first))
                            for first in range(0, rows, plan.per_record))
        elif "stored_documents" in item:
            # Portable imports can retain different old boundaries in each split.
            parts = item["stored_documents"]
            _valid(type(parts) is dict and set(parts) == set(records.FILE_SPLITS)
                   and all(_count(value) and value > 0 for value in parts.values()))
            if parts[split] > limits.MAX_RECORDS - len(expected):
                raise record_limit()
            expected.extend([None] * parts[split])
        else:
            expected.append((item["path"], source))
    return expected


def _rows_record(info, split, doc, shape: _Rows):
    text = "".join(doc.pieces)
    count = shape.documents
    if not text:
        # A one-row split holds nothing back: its held-back part is one empty document, not a
        # row (a row is never empty), numbered after the one training row.
        _valid(split == "val" and shape.documents == 1 and shape.first == 2)
        count = 0
    rows = RowRange(first=shape.first, count=count)
    digest = text_digest(text)
    return Record(
        id=content_digest([info.id, split, doc.index, doc.start, digest, rows.first, rows.count])[:32],
        split=split, origin="hub_rows", document_index=doc.index, document=doc.label,
        source_index=doc.source if info.sources else None, document_start=doc.start, text=text,
        characters=len(text), utf8_bytes=len(text.encode("utf-8")), digest=digest, rows=rows,
    )


def _mapped_documents(info, split, docs, plan=None):
    expected = _expected_documents(info, split, plan)
    matches = len(docs) == len(expected) and all(
        shape is None or (doc.label, doc.source, doc.members) == (shape.label, shape.source, shape.documents)
        if isinstance(shape, _Rows) else shape is None or shape == (doc.label, doc.source)
        for doc, shape in zip(docs, expected)
    )
    if not matches:
        # Historical conversion can fail to recover a split's boundaries. Its
        # one generated row identity says that the data is a flattened split.
        _valid(isinstance(info.converted, dict) and len(docs) == 1
               and docs[0].label == f"{split}.txt" and docs[0].start == 0 and docs[0].source == 0)
        return [_record(info.id, split, "".join(docs[0].pieces))]
    result = []
    for doc, shape in zip(docs, expected, strict=True):
        if isinstance(shape, _Rows):
            result.append(_rows_record(info, split, doc, shape))
            continue
        _valid(doc.members == 1)
        text = "".join(doc.pieces)
        imported_flattened = (shape is None and len(docs) == 1 and doc.start == 0
                              and doc.label in (f"{split}.txt", "Dataset text"))
        result.append(_record(info.id, split, text, None if imported_flattened else doc,
                              source_available=bool(info.sources)))
    return result


def _validate_document_provenance(info, all_records, observed, plan=None):
    """Check document extents and the source totals retained by portable imports and Hub
    splits. A row group's characters include the blank lines between its rows, so its
    groups add up to what its rows do."""
    if info.converted and any(record.origin == "flattened_split" for record in all_records):
        return  # Reconstructed origins are unavailable for at least one whole split.
    train, val = (iter(components) for components in observed)
    for position, item in enumerate(info.files):
        if "stored_documents" in item:
            expected = item["stored_documents"]
            if plan is not None and position in plan.entries:
                expected = {split: -(-rows // plan.per_record) for split, rows in expected.items()}
            source_chars: Counter[str] = Counter()
            for split, found in (("train", train), ("val", val)):
                for index in range(expected[split]):
                    doc = next(found)
                    source_chars[str(doc.source)] += doc.characters + (len(records.SEPARATOR) if index else 0)
            stored_totals = item.get("source_chars")
            _valid(type(stored_totals) is dict and all(_count(count) for count in stored_totals.values())
                   and stored_totals == dict(source_chars) and sum(source_chars.values()) == item["chars"])
        else:
            first, second = next(train), next(val)
            _valid(first.start == 0 and second.start == first.characters
                   and first.characters + second.characters == item["chars"])


def _read_groups(folder, info, split, files, budget, sizes=None):
    """The split's documents, checked as they are read; with `sizes` (a row plan: how many
    documents each record holds, in order), a Hub split's consecutive rows are read into
    one record. The split's own identity is counted a document at a time either way."""
    documents = []
    logical = hashlib.sha256()
    byte_count = char_count = join_chars = rows_seen = shard_rows = begun = 0
    current = None

    @contextmanager
    def guard(index, stream):
        nonlocal shard_rows
        descriptor = files[index]
        start = os.fstat(stream.fileno())
        _valid(start.st_size == descriptor["bytes"])
        _valid(hashlib.file_digest(stream, "sha256").hexdigest() == descriptor["sha256"])
        stream.seek(0)
        shard_rows = 0
        yield
        leaf = descriptor["path"].split("/")[1]  # record_groups already checked the exact generated name
        observed = folder.lstat(leaf)
        _valid(observed is not None and version(start) == version(os.fstat(stream.fileno())) == version(observed)
               and shard_rows == descriptor["rows"])

    separator = records.SEPARATOR.encode("utf-8")
    with closing(record_groups(folder, files, split, {"file": 0, "group": 0}, batch_rows=1,
                               guard=guard, with_source=True, with_chars=True)) as groups:
        for rows, _ in groups:
            for row in rows:
                index, source, position, text = (row[key] for key in ("doc_index", "source", "position", "text"))
                _valid(_count(index) and _count(position) and _count(source) and source < max(1, len(info.sources))
                       and isinstance(text, str) and len(text) <= records.PASSAGE_CHARS
                       and type(row["chars"]) is int and row["chars"] == len(text)
                       and isinstance(row["doc"], str))
                if current != index:
                    _valid(index == begun)
                    begun, current = begun + 1, index
                    if documents:
                        budget.take(len(separator))
                        byte_count += len(separator)
                        char_count += len(records.SEPARATOR)
                        join_chars += len(records.SEPARATOR)
                        logical.update(separator)
                    size = sizes[len(documents) - 1] if sizes is not None and 0 < len(documents) <= len(sizes) else 1
                    if documents and documents[-1].members < size:
                        documents[-1].next_row(position)
                    else:
                        budget.record()
                        documents.append(_Document(index, source, label_bytes(row["doc"]), position))
                piece = text.encode("utf-8")
                budget.take(len(piece))
                logical.update(piece)
                documents[-1].append(row)
                char_count += len(text)
                byte_count += len(piece)
                rows_seen += 1
                shard_rows += 1
    return documents, logical.hexdigest(), byte_count, char_count, join_chars, rows_seen


def _modern(folder, info, split, files, budget, plan=None):
    claimed = info.splits[records.FILE_SPLITS[split]]
    _valid(type(claimed) is dict and _count(claimed["rows"]) and _count(claimed["chars"])
           and _digest(claimed["text_sha256"]) and sum(file["rows"] for file in files) == claimed["rows"])
    sizes = None if plan is None else [
        shape.documents if isinstance(shape, _Rows) else 1 for shape in _expected_documents(info, split, plan)]
    if files:
        with folder.folder(records.DATA_FOLDER) as shards:
            docs, digest, size, chars, joins, rows = _read_groups(shards, info, split, files, budget, sizes)
    else:
        docs, digest, size, chars, joins, rows = [], text_digest(""), 0, 0, 0, 0
    _valid(digest == claimed["text_sha256"] and chars == claimed["chars"] == getattr(info, f"{split}_chars")
           and rows == claimed["rows"])
    return _mapped_documents(info, split, docs, plan), docs, SplitIdentity(
        split=split, text_sha256=digest, characters=chars, utf8_bytes=size, separator_characters=joins,
    )


def _fingerprint(info, splits):
    hashes = {records.FILE_SPLITS[part.split]: part.text_sha256 for part in splits}
    if info.format_version == 1:
        return records.fingerprint(hashes, [], records.SPLIT_RULE)
    cleaning = info.cleaning if info.cleaning is not None else {}
    _valid(type(cleaning) is dict and type(cleaning.get("steps", [])) is list and type(info.split_rule) is dict)
    steps = [{"name": step["name"], "options": step["options"]} for step in cleaning.get("steps", [])]
    _valid(all(isinstance(step["name"], str) and isinstance(step["options"], dict) for step in steps))
    result = records.fingerprint(hashes, steps, info.split_rule)
    _valid(result == info.fingerprint)
    return result


def _read(_manifest_input, out, _progress, *, directory, dataset_id, confirm_private):
    import pyarrow

    try:
        with open_dataset_folder(Path(directory)) as folder:
            info, metadata_sha, sources, plan = _manifest(folder, dataset_id, confirm_private)
            budget = _Budget()
            all_records, splits, observed = [], [], []
            by_split = _shard_lists(info) if info.format_version == 2 else None
            for split, name in records.FILE_SPLITS.items():
                if by_split is None:
                    found, identity = _legacy(folder, info, split, budget)
                else:
                    found, docs, identity = _modern(folder, info, split, by_split[name], budget, plan)
                    observed.append(docs)
                all_records.extend(found)
                splits.append(identity)
            if observed:
                _validate_document_provenance(info, all_records, observed, plan)
            # Recheck the current manifest path before using the checked provenance.
            check_raw = _bound_file(folder, "info.json", limits.MAX_METADATA_BYTES, source_unavailable)
            _valid(hashlib.sha256(check_raw).hexdigest() == metadata_sha)
            dataset = DatasetIdentity(
                id=info.id, name=info.name, format_version=info.format_version,
                fingerprint=_fingerprint(info, splits), metadata_sha256=metadata_sha,
                sources=sources, splits=tuple(splits),
            )
        result = {"dataset": dataset.model_dump(mode="json"), "private": info.private,
                  "records": [record.model_dump(mode="json") for record in all_records]}
        if plan is not None:
            result["row_groups"] = RowGroups(rows_per_record=plan.per_record).model_dump(mode="json")
        raw = canonical_bytes(result)
        # Source UTF-8 and labels may have JSON escape overhead. Bound the
        # temporary result before the launcher reads it back into the parent.
        if len(raw) > limits.MAX_SNAPSHOT_BYTES:
            raise snapshot_limit()
        (out / "result.json").write_bytes(raw)
    except LabError as error:
        if error.code == "invalid_embedding_jsonl":
            raise source_unavailable() from None
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, pyarrow.ArrowException):
        raise source_unavailable() from None


_CHILD_STATUSES = {
    "knowledge_source_unavailable": 409, "knowledge_private_confirmation": 403,
    "knowledge_source_limit": 413, "knowledge_metadata_limit": 413, "knowledge_record_limit": 413,
    "knowledge_shard_limit": 413, "knowledge_snapshot_limit": 413, "dataset_not_ready": 409,
}


# The lab has two shared dataset readers (`builds.read_split_in_child`); a search and a
# sample can hold both. A preview or a save waits for one this long, a little at a time,
# before it is refused.
BUSY_RETRY_SECONDS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)


def _read_waiting_for_a_reader(options: dict, check_stop) -> dict:
    for delay in (*BUSY_RETRY_SECONDS, None):
        try:
            return builds.read_split_in_child(_read, options, busy_code="knowledge_read_busy", check_stop=check_stop)
        except LabError as error:
            if error.code != "knowledge_read_busy":
                raise
            if delay is None:
                waited = sum(BUSY_RETRY_SECONDS)
                raise LabError("knowledge_read_busy",
                               "Both of the lab's dataset readers were still busy (with a search or a sample, "
                               f"for example) after waiting {waited:g} seconds.",
                               "Try again when they finish.", 409) from None
            check_stop()
            time.sleep(delay)
            check_stop()
    raise AssertionError("unreachable")


def read_snapshot(data_dir: Path, selection: PreviewRequest, *, check_stop) -> Snapshot:
    """Read a complete set of verified source records and prepare its immutable chunks."""
    try:
        result = _read_waiting_for_a_reader(
            {"directory": str(data_dir / "datasets" / selection.dataset_id),
             "dataset_id": selection.dataset_id, "confirm_private": selection.confirm_private}, check_stop)
    except LabError as error:
        # The shared child protocol marshals the code, message and hint.
        if error.code == "dataset_failed":
            raise LabError("knowledge_read_failed", "The saved source could not be read within the reader limits.",
                           "Choose a smaller dataset or try again when the machine is less busy.", 503) from None
        if error.code not in _CHILD_STATUSES:
            raise
        raise LabError(error.code, error.message, error.hint, _CHILD_STATUSES[error.code]) from None
    try:
        dataset = DatasetIdentity.model_validate_json(canonical_bytes(result["dataset"]))
        source_records = tuple(Record.model_validate(row) for row in result["records"])
        row_groups = RowGroups.model_validate(result["row_groups"]) if "row_groups" in result else None
    except (ValidationError, TypeError, KeyError, ValueError):
        raise source_unavailable() from None
    prepared = chunks.chunk_records(source_records, selection.recipe, check_stop)
    if not prepared:
        raise LabError("knowledge_source_empty", "The saved splits contain no prepared text.",
                       "Choose a dataset containing text.", 409)
    # The blank lines inside a row group are its text; only those between records are left out of every chunk.
    inside = sum(max(row.rows.count - 1, 0) * len(records.SEPARATOR) for row in source_records if row.rows is not None)
    totals = SnapshotTotals(
        records=len(source_records), chunks=len(prepared), empty_records=sum(not row.text for row in source_records),
        characters=sum(part.characters for part in dataset.splits), utf8_bytes=sum(part.utf8_bytes for part in dataset.splits),
        separator_characters=sum(part.separator_characters for part in dataset.splits) - inside,
    )
    grouped = {} if row_groups is None else {"row_groups": row_groups}
    snapshot = Snapshot.seal(dataset=dataset, recipe=selection.recipe, private=result["private"],
                             records=source_records, chunks=prepared, totals=totals,
                             lexical=lexical.index(prepared, check_stop=check_stop), **grouped)
    if len(canonical_bytes(snapshot)) > limits.MAX_SNAPSHOT_BYTES:
        raise snapshot_limit()
    return snapshot
