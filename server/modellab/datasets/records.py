"""A dataset's text as records: Parquet files of passages, with fixed splits and a manifest.

This is the form real training data is kept in between "raw sources" and "token ids":
one row per passage of cleaned text, in a columnar file format (Apache Parquet), the
training and validation splits fixed in separate files, and a manifest saying what is
in each file and how it was made. Under `datasets/<id>/`:

- `data/train-0000N-of-0000M.parquet` and `data/validation-0000N-of-0000M.parquet`,
  each about `PIECE_BYTES` of text at most, the Hugging Face Hub's own naming;
- `info.json`, the manifest (`store.DatasetInfo`): the files with their sizes, row
  counts and SHA-256 hashes, the sources and their provenance, the cleaning steps
  applied (`cleaning.py`), the split rule, and the dataset's fingerprint (a hash of
  its content: each split's text, the cleaning and the split rule).

Each row holds `text` (the passage), `source` (the index of the source it came from),
`doc` (the file, page or Hub split it came from, as listed in `files`), `doc_index`
(that document's place in `files`), `position` (where the passage starts in the
document, in characters) and `chars` (its length).

The text a model trains on is exactly what the lab has always made (`store.split_texts`):
each document's part of a split, documents joined by a blank line. A passage keeps the
blank line that ended it, so a document's rows put end to end are its part again, and
a part that is empty (a very short document has no validation text) is one empty row,
so the joins between documents come back too. `read_split_text` rebuilds the text this
way; the split's `text_sha256` in the manifest is the hash of that text, the same as
the hash of the `train.txt` or `val.txt` an older dataset kept.

Writing needs `pyarrow`, imported only inside the functions that use it, so neither
the server's start-up nor a request that does not read records loads it (about 70 ms
the first time it is imported).
"""

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

FORMAT_VERSION = 2  # the manifest's format: 1 is a dataset kept as train.txt and val.txt
DATA_FOLDER = "data"
# How a split is named in a file name (as on the Hub) and in the lab's API.
FILE_SPLITS = {"train": "train", "val": "validation"}
PIECE_BYTES = 64 * 1024**2  # a file is closed once it holds about this much text
PASSAGE_CHARS = 100_000  # the longest passage kept in one row; a longer one is cut
ROW_GROUP_CHARS = 1_000_000  # text buffered before it is written out as a row group
SEPARATOR = "\n\n"  # between two documents of a split (as `store.SEPARATOR`)
_BATCH_ROWS = 1024  # rows read at a time when a split is read a piece at a time

# A passage ends after a blank line (two or more line breaks, either kind).
_BREAK = re.compile(r"(?:\r?\n){2,}")

SPLIT_RULE = {
    "rule": "The last 10% of each document, by characters, is held back for validation.",
    "validation_fraction": 0.1,
    "unit": "document",
    "seed": None,  # the rule takes nothing at random, so there is no seed
}
# The row rule (from 20 December 2026): a Hugging Face Hub split is read as one document
# per row, and its rows are held back whole (`RowSplit`). A dataset that reads a Hub
# split records it as `hub_unit: "row"` in its split rule; one made before, without that
# record, kept each Hub split as one document cut by `SPLIT_RULE`, and keeps it so.
HUB_ROWS = (
    "Each row of a Hugging Face Hub split is a document of its own, and its rows are held back whole: "
    "the split is cut at the row boundary nearest the start of its last 10% of characters, and the rows after "
    "the cut go to validation."
)
_STORED_RULE = "Retain the imported training and validation rows. Hold back the final tenth of each new document."


def split_rule(*, hub_rows: bool = False, stored: bool = False) -> dict:
    """The split rule a new dataset records: `SPLIT_RULE`, unless it read a Hub split
    (`hub_rows`: the row rule is added) or kept an imported dataset's rows (`stored`).
    A dataset with neither records exactly `SPLIT_RULE`, as every dataset did before, so
    its fingerprint is what it always was."""
    if stored:
        rule = {"rule": _STORED_RULE, "unit": "document", "validation_fraction": None, "seed": None, "stored_split_rows": True}
    else:
        rule = dict(SPLIT_RULE)
    if hub_rows:
        rule["rule"] = f"{rule['rule']} {HUB_ROWS}"
        rule["hub_unit"] = "row"
    return rule


class RowSplit:
    """Which rows of one Hub split are held back for validation, whole, decided a row
    at a time in the split's order, so millions of rows need no more memory than one.

    `rows` is how many rows there are and `chars` their characters (the rows' own, not
    the blank lines put between them). The cut is where the last tenth of those
    characters starts, worked as `split_texts` works it (`chars - int(chars * 0.1)`),
    moved to the nearest row boundary (on a tie, the earlier one, so the row is held
    back). With two rows or more the first always trains and the last is always held
    back; a single row trains, and nothing of it is held back.
    """

    def __init__(self, rows: int, chars: int) -> None:
        self.rows = rows
        self.cut = chars - int(chars * SPLIT_RULE["validation_fraction"])
        self._index = self._start = 0

    def held_back(self, length: int) -> bool:
        """Whether the next row, `length` characters long, is held back."""
        index, start = self._index, self._start
        end = start + length
        self._index, self._start = index + 1, end
        if self.rows < 2 or index == 0:
            return False
        if index == self.rows - 1:
            return True
        if end <= self.cut:
            return False
        if start >= self.cut:
            return True
        return self.cut - start <= end - self.cut


def passages(text: str, start: int = 0) -> Iterator[tuple[int, str]]:
    """Cut `text` into passages: (where each starts, plus `start`; its text).

    A passage ends after a blank line, which it keeps, and is at most `PASSAGE_CHARS`
    long; put end to end the passages are `text` exactly. Empty text gives nothing.
    """
    begin = 0
    ends = [match.end() for match in _BREAK.finditer(text)]
    if not ends or ends[-1] != len(text):
        ends.append(len(text))
    for end in ends:
        while end - begin > PASSAGE_CHARS:
            yield start + begin, text[begin : begin + PASSAGE_CHARS]
            begin += PASSAGE_CHARS
        if end > begin:
            yield start + begin, text[begin:end]
            begin = end


def _unsafe_start(carry: str, cut: int, breaks: set[int]) -> bool:
    """Whether scanning `carry` again from `cut` might cut passages differently from a
    scan of the whole text: `cut` is inside a run of line breaks (a cut of a long
    passage with line breaks on both sides), or ends one that a lone `\r` at the end of
    `carry` may yet carry on (its `\n` in the next piece)."""
    if cut in breaks:
        return carry[cut:] == "\r"
    return carry[cut - 1] in "\r\n" and carry[cut] in "\r\n"


def stream_passages(pieces: Iterable[str], start: int = 0) -> Iterator[tuple[int, str]]:
    """`passages` of a text that arrives in `pieces`, never held whole: exactly the
    passages (and positions) `passages` gives for the pieces joined.

    The last passage found so far is held back, since the next piece may carry it on (a
    blank line can even straddle two pieces). Scanning starts again where the held
    passage starts, which is a place the whole text's scan would also have started a
    passage: after a blank line, or a cut of a long passage at `PASSAGE_CHARS` that is
    not inside a run of line breaks (one that is, is held back too, so the run is never
    split between two scans). The text held is at most about one piece and one passage.
    """
    carry, carry_at = "", start
    for piece in pieces:
        if not piece:
            continue
        carry += piece
        found = list(passages(carry))
        breaks = {match.end() for match in _BREAK.finditer(carry)}
        hold = len(found) - 1
        while hold > 0 and _unsafe_start(carry, found[hold][0], breaks):
            hold -= 1
        for position, text in found[:hold]:
            yield carry_at + position, text
        if hold > 0:
            cut = found[hold][0]
            carry, carry_at = carry[cut:], carry_at + cut
    for position, text in passages(carry):
        yield carry_at + position, text


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, read through a reusable buffer."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fingerprint(text_hashes: dict[str, str], cleaning: list[dict], split_rule: dict) -> str:
    """The dataset's fingerprint: a SHA-256 over what it holds, not how it is stored:
    the hash of each split's text (`text_hashes`, by split name), the cleaning steps
    applied (`[{"name", "options"}]`) and the split rule. It changes when one character
    of the text does, and not when the same text is written again by another version of
    `pyarrow` (whose name is in every Parquet file) or kept as text files instead of
    records. Each file's own SHA-256 is kept in the manifest beside it, for checking
    the files themselves."""
    content = {"splits": {name: text_hashes[name] for name in sorted(text_hashes)}, "cleaning": cleaning, "split_rule": split_rule}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def _schema():
    import pyarrow

    # [excerpt: dataset_record]
    return pyarrow.schema([
        ("text", pyarrow.string()),
        ("source", pyarrow.int32()),
        ("doc", pyarrow.string()),
        ("doc_index", pyarrow.int32()),
        ("position", pyarrow.int64()),
        ("chars", pyarrow.int64()),
    ])  # fmt: skip
    # [/excerpt]


class SplitWriter:
    """Writes one split's records into `folder`, a document's part at a time.

    Files are written under temporary names and given their final names
    (`train-00001-of-00002.parquet`) by `close`, once it is known how many there are.
    """

    def __init__(self, folder: Path, split: str) -> None:
        self.folder = Path(folder)
        self.name = FILE_SPLITS[split]
        self.rows = 0
        self.chars = 0  # of the split's text, joins between documents included
        self._text_hash = hashlib.sha256()
        self._docs = 0
        self._columns: dict[str, list] = {name: [] for name in ("text", "source", "doc", "doc_index", "position", "chars")}
        self._buffered = 0
        self._writer = None
        self._file_text = 0  # characters of text in the file being written
        self._file_rows: list[int] = []

    def add(self, doc_index: int, source: int, doc: str, offset: int, part: str) -> None:
        """Add one document's part of this split (`part`, which starts at `offset` in the document)."""
        joiner = SEPARATOR if self._docs else ""
        self._docs += 1
        self._text_hash.update((joiner + part).encode("utf-8"))
        self.chars += len(joiner) + len(part)
        pieces = list(passages(part, offset)) or [(offset, "")]  # an empty part is still a row
        for position, text in pieces:
            self._row(text, source, doc, doc_index, position)

    def add_stream(self, doc_index: int, source: int, doc: str, offset: int, pieces: Iterable[str]) -> None:
        """`add`, for a document's part that arrives in `pieces` (a large file read a
        piece at a time): the same rows, hash and counts, without the part held whole."""
        joiner = SEPARATOR if self._docs else ""
        self._docs += 1
        self._text_hash.update(joiner.encode("utf-8"))
        self.chars += len(joiner)

        def counted() -> Iterator[str]:
            for piece in pieces:
                self._text_hash.update(piece.encode("utf-8"))
                self.chars += len(piece)
                yield piece

        any_row = False
        for position, text in stream_passages(counted(), offset):
            any_row = True
            self._row(text, source, doc, doc_index, position)
        if not any_row:
            self._row("", source, doc, doc_index, offset)  # an empty part is still a row

    @property
    def next_document(self) -> int:
        """Index of the next document, including those imported from a stored split."""
        return self._docs

    def add_stored(self, rows: Iterable[dict], source_base: int) -> None:
        """Append validated historical rows without changing their passage boundaries.

        Older conversions sometimes recovered different sets of documents from
        the two splits. Each writer maintains its own document numbering.
        """
        base = self.next_document
        previous = None
        for row in rows:
            index, text = row["doc_index"], row["text"]
            if index != previous:
                if self._docs:
                    self._text_hash.update(SEPARATOR.encode("utf-8"))
                    self.chars += len(SEPARATOR)
                self._docs += 1
                previous = index
            self._text_hash.update(text.encode("utf-8"))
            self.chars += len(text)
            self._row(text, source_base + row["source"], row["doc"], base + index, row["position"])

    def _row(self, text: str, source: int, doc: str, doc_index: int, position: int) -> None:
        for name, value in (("text", text), ("source", source), ("doc", doc), ("doc_index", doc_index),
                            ("position", position), ("chars", len(text))):  # fmt: skip
            self._columns[name].append(value)
        self._buffered += len(text)
        self.rows += 1
        if self._buffered >= ROW_GROUP_CHARS:
            self._flush()

    def _flush(self) -> None:
        import pyarrow
        import pyarrow.parquet

        if not self._columns["text"]:
            return
        if self._writer is None:
            path = self.folder / f".{self.name}-{len(self._file_rows):05d}.parquet.tmp"
            self._file_rows.append(0)
            # Dictionaries suit repeated source labels. A dictionary and min/max
            # strings for passage text duplicate the longest passages in memory.
            self._writer = pyarrow.parquet.ParquetWriter(
                path, _schema(), use_dictionary=["source", "doc", "doc_index"],
                write_statistics=["source", "doc", "doc_index", "position", "chars"],
            )
        table = pyarrow.table(self._columns, schema=_schema())
        self._writer.write_table(table)
        self._file_rows[-1] += table.num_rows
        self._file_text += self._buffered
        self._columns = {name: [] for name in self._columns}
        self._buffered = 0
        if self._file_text >= PIECE_BYTES:
            self._writer.close()
            self._writer, self._file_text = None, 0

    def close(self) -> dict:
        """Finish the split's files; returns `{"files", "rows", "chars", "text_sha256"}`,
        each file as `{"path" (from the dataset's folder), "split", "rows", "bytes", "sha256"}`."""
        self._flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        files = []
        count = len(self._file_rows)
        for index, rows in enumerate(self._file_rows):
            temporary = self.folder / f".{self.name}-{index:05d}.parquet.tmp"
            final = self.folder / f"{self.name}-{index:05d}-of-{count:05d}.parquet"
            os.replace(temporary, final)
            files.append({
                "path": f"{DATA_FOLDER}/{final.name}",
                "split": self.name,
                "rows": rows,
                "bytes": final.stat().st_size,
                "sha256": file_sha256(final),
            })  # fmt: skip
        return {"files": files, "rows": self.rows, "chars": self.chars, "text_sha256": self._text_hash.hexdigest()}


def describe(train: dict, val: dict, cleaning: list[dict], split_rule: dict | None = None) -> dict:
    """The manifest's part about the records, from the two `SplitWriter.close` results
    and the cleaning steps applied (`[{"name", "options"}]`): `format_version`,
    `data_files`, `splits`, `split_rule` and `fingerprint`."""
    rule = split_rule or SPLIT_RULE
    files = train["files"] + val["files"]
    hashes = {FILE_SPLITS[split]: result["text_sha256"] for split, result in (("train", train), ("val", val))}
    return {
        "format_version": FORMAT_VERSION,
        "data_files": files,
        "splits": {
            FILE_SPLITS[split]: {"rows": result["rows"], "chars": result["chars"], "text_sha256": result["text_sha256"]}
            for split, result in (("train", train), ("val", val))
        },
        "split_rule": dict(rule),
        "fingerprint": fingerprint(hashes, cleaning, rule),
    }


def split_files(directory: Path, data_files: list[dict], split: str) -> list[Path]:
    """The Parquet files of one split ("train" or "val"), in order."""
    name = FILE_SPLITS[split]
    return [Path(directory) / entry["path"] for entry in data_files if entry["split"] == name]


def iter_rows(paths: list[Path], columns: list[str] | None = None, batch_rows: int = 4096) -> Iterator[dict]:
    """Every row of the files at `paths`, in order, as a dict of the `columns` asked for."""
    import pyarrow.parquet

    for path in paths:
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=columns):
            yield from batch.to_pylist()


def read_split_text(paths: list[Path]) -> str:
    """The split's text, rebuilt from its records exactly as it was made: each
    document's rows put end to end, documents joined by a blank line."""
    return "".join(iter_split_text(paths))


def iter_split_text(paths: list[Path], piece_chars: int = 4_000_000) -> Iterator[str]:
    """`read_split_text`, a piece of about `piece_chars` characters at a time, so a large
    split is never held whole. Rows are read a small batch at a time: a row is a
    passage, up to `PASSAGE_CHARS` long."""
    import pyarrow.parquet

    pieces: list[str] = []
    size = 0
    last_doc = None
    for path in paths:
        file = pyarrow.parquet.ParquetFile(path, buffer_size=64 * 1024)
        # A row group at a time, on this thread: left to itself, pyarrow reads ahead
        # across row groups on threads of its own, holding several times as much.
        batches = (
            batch
            for group in range(file.num_row_groups)
            for batch in file.iter_batches(batch_size=_BATCH_ROWS, row_groups=[group], columns=["text", "doc_index"], use_threads=False)
        )
        for batch in batches:
            texts = batch.column("text").to_pylist()
            docs = batch.column("doc_index").to_pylist()
            for text, doc in zip(texts, docs, strict=True):
                if last_doc is not None and doc != last_doc:
                    pieces.append(SEPARATOR)
                    size += len(SEPARATOR)
                pieces.append(text)
                size += len(text)
                last_doc = doc
            if size >= piece_chars:
                yield "".join(pieces)
                pieces, size = [], 0
    if pieces:
        yield "".join(pieces)


def first_rows(path: Path, count: int) -> list[dict]:
    """The first `count` rows of one Parquet file (for showing what a record looks like)."""
    import pyarrow.parquet

    for batch in pyarrow.parquet.ParquetFile(path).iter_batches(batch_size=count):
        return batch.to_pylist()
    return []


def check_files(directory: Path, data_files: list[dict]) -> list[str]:
    """What does not match the manifest: for each file missing, of another size or hash, a line."""
    problems = []
    for entry in data_files:
        path = Path(directory) / entry["path"]
        if not path.is_file():
            problems.append(f"{entry['path']} is missing")
        elif path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            problems.append(f"{entry['path']} has changed since it was made")
    return problems


def old_parts(files: list[dict], text: str, fraction: float, held_back: bool) -> list[tuple[int, int, str]] | None:
    """An old dataset's split text cut back into its documents' parts, from the lengths
    in its `files` list: [(doc_index, offset in the document, part)], or None if the
    lengths do not add up to `text` (then it is kept as one document).

    `held_back` is True for the validation split (the last `fraction` of each file).
    """
    parts, at = [], 0
    for index, entry in enumerate(files):
        chars = entry["chars"]
        cut = chars - int(chars * fraction)
        offset, length = (cut, chars - cut) if held_back else (0, cut)
        if index:
            if text[at : at + len(SEPARATOR)] != SEPARATOR:
                return None
            at += len(SEPARATOR)
        parts.append((index, offset, text[at : at + length]))
        at += length
    return parts if at == len(text) else None
