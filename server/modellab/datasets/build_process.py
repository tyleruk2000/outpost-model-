"""Read a dataset's files into its two splits and its statistics, file by file, in a
a resource-limited child process.

Extracting text (PDF above all: milliseconds a page for a plain one, ten to fifty
times that for a real book), splitting it and counting it is plain Python, and Python
runs one thread of Python code at a time. On a thread of the server a large build would
slow a training run on another thread and every request, with no way to stop it. So a
build runs `read_files` in a child process of its own, as byte-pair training does
(`tokenisers/bpe_process.py`):

- started with "spawn" (a fresh Python), importing only the dataset code, never the web
  app or PyTorch;
- given a list of files to read (`manifest`): the person's folders are read where they
  are; uploads, pasted text and downloads were copied into the dataset's folder first;
- cleaning each file's text with the steps the person chose (`cleaning.py`; none unless
  asked) and writing its records, Parquet files of passages (`records.py`), and
  `result.json` into a folder the parent names, a file at a time (nothing large goes
  through the pipe), and sending its progress, then one last message, through a queue;
- limited, where the system allows it, to `MEMORY_LIMIT_BYTES` of address space, and
  ended by the parent if it runs longer than its time limit or the build is cancelled.

Small text builds wait for their child and return ready in the request. Other builds
finish in the background. Folder scans, crawls, libraries and portable imports also
run in bounded children.

**Large files are never held whole.** A plain-text file over `STREAM_ABOVE_BYTES` is read
a piece at a time (`extract.decode_stream`), in three passes: once to check it is text
throughout (so nothing is counted from a file that turns out not to be), once to clean it
a run of passages at a time (`records.stream_passages`, `Cleaner.clean_passages`) while
counting it (`TextStats.add_stream`), and once to split it into its training and
validation records (`SplitWriter.add_stream`). With cleaning steps the cleaned text is
written to a temporary file between the last two passes (as large as the file at most,
removed after); with none, nothing is written but the records. Each stage gives exactly
what the whole file read at once would: the same passages, rows, hashes and counts.
What stays in memory is a few pieces and the counts (and, if asked for, the duplicate
steps' memory of passages seen). A page or PDF over the 50 MB a fetch holds cannot be
read in pieces and is not read. The bytes read from all the sources are counted against
the per-dataset cap (`sources.max_dataset_bytes`).
"""

import gzip
import hashlib
import json
import multiprocessing
import os
import signal
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from multiprocessing.context import SpawnProcess
from pathlib import Path
from queue import Queue

from modellab.datasets import records, spark
from modellab.datasets.cleaning import Cleaner, CleaningStep
from modellab.datasets.extract import Unreadable, decode_stream, discover_files, extract, open_discovered
from modellab.datasets.records import SEPARATOR
from modellab.datasets.sources import MAX_BYTES, TextStats, max_dataset_bytes
from modellab.errors import LabError

MEMORY_LIMIT_BYTES = 2 * 1024**3  # about 2 GB of address space for the child
# Seconds of CPU the child may use: a little over the parent's wall-clock limit
# (`builds.BUILD_SECONDS`, more for a large build), so a child left behind by a server
# that died hard still ends.
CPU_LIMIT_SECONDS = 130
PREVIEW_CHARS = 500
STREAM_ABOVE_BYTES = 64 * 1024**2  # a plain-text file larger than this is read a piece at a time
PIECE_BYTES = 8 * 1024**2  # read this much of a large file at a time
CLEAN_CHARS = 4_000_000  # passages cleaned together, about this many characters at a time

# What one entry of a manifest holds: which source it came from, the path to show, the
# file to read, how to read it, and, for a download, the address it came from (a
# download that gives no text fails the dataset, naming the address, where a file in a
# folder is only skipped).
Entry = dict  # {"source", "path", "file", "kind", "encoding"}, and for a download "url", "content_type"

Progress = Callable[[int, int, str], None]  # (files done, files in all, the path just read)


def scan_folder(manifest, out: Path, progress: Progress) -> None:
    """Directory discovery worker. Only bounded metadata goes back to the server."""
    plan = manifest[0]
    try:
        entries = discover_files(Path(plan["root"]), plan["extensions"], plan["root_identity"], quick=plan["quick"])
    except OSError as error:
        raise LabError("source_changed", "The selected folder could no longer be safely opened.",
                       "Select the folder again and check that the lab may read it.") from error
    (out / "result.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")


def _opened_files(manifest, skipped, progress):
    for done, entry in enumerate(manifest, start=1):
        if "download" in entry:
            # Check both before and after the read: even the already-open inode
            # may change while the records are being made.
            try:
                with entry["download"].open() as handle:
                    yield done, entry, handle
            except OSError as error:
                raise LabError("source_changed", "The downloaded file could no longer be safely read.",
                               "Check the download and retry the dataset.") from error
            continue
        with ExitStack() as opened:
            try:
                file = open_discovered(entry) if "root" in entry else open(entry["file"], "rb")
                handle = opened.enter_context(file)
            except OSError as error:
                skipped.append({"path": entry["path"], "source": entry["source"], "reason": f"Could not be read ({error.strerror or error})."})
                if progress:
                    progress(done, len(manifest), entry["path"])
                continue
            if entry.get("linked"):
                from modellab.datasets.linked import version
                entry["version"] = version(os.fstat(handle.fileno()))
            yield done, entry, handle
            if entry.get("linked") and version(os.fstat(handle.fileno())) != entry["version"]:
                raise LabError("source_changed", f"The source file {entry['path']} changed during preparation.",
                               "Try again after the source has finished changing.")


def prepare_source(manifest: list[Entry], out: Path, progress: Progress, max_bytes: int) -> None:
    """Expand one crawl, library or exported folder into the child’s private staging area.

    Returned paths are generated by the lab. A document title is display text only.
    Large text travels through files, while the parent receives counts and provenance.
    """
    source = manifest[0]
    kind = source["type"]
    documents = out / "documents"
    if kind == "site":
        from modellab.datasets.site import crawl

        result = crawl(source["start_url"], path_prefix=source["path_prefix"], max_pages=source["max_pages"],
                       out=documents, max_bytes=max_bytes, progress=progress)
        result = {"files": result["entries"], "pages": result["pages"], "fetched_bytes": result["bytes"],
                  "bytes": max(result["bytes"], result["text_bytes"])}
    elif kind == "export":
        from modellab.datasets.export_read import read_export

        result = read_export(Path(source["path"]), documents, max_bytes)
    else:
        from modellab.datasets.outpost import read_outpost, read_zim

        raw_bytes = 0

        def count_bytes(size: int) -> None:
            nonlocal raw_bytes
            raw_bytes += size

        options = {key: value for key, value in source.items() if key not in {"type", "path"}}
        reader = read_zim if kind == "zim" else read_outpost
        if kind == "outpost":
            options["work_dir"] = out
        documents.mkdir()
        entries, text_bytes = [], 0
        for index, (name, text, fmt) in enumerate(reader(Path(source["path"]), byte_limit=max_bytes, on_bytes=count_bytes, **options)):
            encoded = text.encode("utf-8")
            text_bytes += len(encoded)
            if max(text_bytes, raw_bytes) > max_bytes:
                raise LabError("dataset_too_large", "The selected documents exceed the remaining dataset byte limit.",
                               "Choose fewer documents or start the lab with a larger MODELLAB_MAX_DATASET_BYTES.")
            path = documents / f"{index}.txt"
            path.write_bytes(encoded)
            entries.append({"path": name, "file": str(path), "kind": "text", "format": fmt})
            progress(index + 1, source.get("article_count"), name)
        result = {"files": entries, "bytes": max(raw_bytes, text_bytes)}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def _stored_passages(entry: Entry, train, val) -> None:
    """Replay the bounded, verified row streams produced by the export reader."""
    for split, writer in (("train", train), ("val", val)):
        with gzip.open(entry["stored_rows"][split], "rt", encoding="utf-8") as saved:
            writer.add_stored(map(json.loads, saved), entry["source_base"])


def read_files(
    manifest: list[Entry], out: Path, progress: Progress | None = None, cleaning: list[dict] | None = None,
    *, _spark_input: spark.InputWriter | None = None,
) -> dict:
    """Read every file of `manifest` in order, clean it with the steps `cleaning` names
    (`cleaning.CleaningStep`s as dicts; none by default), and write its records into
    `out/data/` (`records.py`): the last tenth of each file to validation, as
    `store.split_texts` does. Returns what was read; the same is written to
    `out/result.json`.

    The result: `files` [{path, chars, source}], `skipped` [{path, reason, source}],
    `train_chars`, `val_chars`, `preview`, `stats` (`TextStats`), `cleaning` (the
    funnel), and the records' manifest (`records.describe`). Raises `fetch_failed` for
    a download that gives no text.
    """
    # Here, not at the top: `store` starts this module's children.
    from modellab.datasets.store import split_texts

    out = Path(out)
    files, skipped = [], []
    stats = TextStats()
    preview = ""
    cleaner = Cleaner([CleaningStep(**step) for step in cleaning or []])
    if _spark_input is None:
        data = out / records.DATA_FOLDER
        data.mkdir(parents=True, exist_ok=True)
        train, val = records.SplitWriter(data, "train"), records.SplitWriter(data, "val")
    cap, read, text_bytes = max_dataset_bytes(), 0, 0
    by_format = Counter()

    def add_file(entry: Entry, chars: int) -> None:
        fmt = entry.get("format", entry["kind"])
        fmt = {"txt": "text", "htm": "html", "xhtml": "html"}.get(fmt, fmt)
        doc = {"path": entry["path"], "chars": chars, "source": entry["source"], "format": fmt}
        if "stored_rows" in entry and not cleaner.steps:
            if "stored_documents" in entry:
                doc["stored_documents"] = entry["stored_documents"]
            doc["source_chars"] = {int(index) + entry["source_base"]: count for index, count in entry["stored_source_chars"].items()}
        if "stored_documents" in entry and "hub_rows" in entry:
            # A Hub split: one entry, a document per row in each split (as an export keeps it).
            doc["stored_documents"] = entry["stored_documents"]
            doc["source_chars"] = {entry["source"]: chars}
        if entry.get("linked"):
            doc["original"] = {"relative": entry["relative"], "version": entry["version"], "kind": entry["kind"],
                               "path": entry["path"], "chars": chars}
        files.append(doc)
        by_format[fmt] += chars

    def count_text(bytes_read: int) -> None:
        nonlocal text_bytes
        text_bytes += bytes_read
        if text_bytes > cap:
            raise LabError("dataset_too_large", f"The extracted text exceeds the dataset limit of {cap:,} bytes.",
                           "Choose fewer or smaller documents.")

    for done, entry, handle in _opened_files(manifest, skipped, progress):
        if "hub_rows" in entry:
            size = entry["hub_rows"]["bytes"]  # the text taken; its JSON lines escape some characters
        else:
            size = entry["download"].size if "download" in entry else os.fstat(handle.fileno()).st_size
        read += size
        if read > cap:
            raise LabError(
                "dataset_too_large",
                f"The sources come to more than {cap:,} bytes, the most a dataset may take (stopped at {entry['path']}).",
                "Make the dataset from fewer or smaller sources, or start the lab with a larger MODELLAB_MAX_DATASET_BYTES.",
            )
        if "hub_rows" in entry:
            if _spark_input is not None:
                raise spark.invalid_input()  # Spark takes no Hub source (`spark.SOURCE_TYPES`)
            outcome = _read_hub_rows(entry, handle, out, cleaner, stats, train, val, count_text)
            if outcome is None:
                skipped.append({"path": entry["path"], "reason": "Cleaning removed every passage of it.", "source": entry["source"]})
            else:
                chars, start = outcome
                if len(preview) < PREVIEW_CHARS:
                    preview = (preview + (SEPARATOR if files else "") + start)[:PREVIEW_CHARS]
                add_file(entry, chars)
            if progress is not None:
                progress(done, len(manifest), entry["path"])
            continue
        if size > STREAM_ABOVE_BYTES and entry["kind"] == "text":
            if _spark_input is not None:
                raise spark.input_limit()
            outcome = _read_large(entry, handle, size, out, len(files), cleaner, stats, train, val, count_text)
            if isinstance(outcome, str):
                skipped.append({"path": entry["path"], "reason": outcome, "source": entry["source"]})
            else:
                chars, start = outcome
                if len(preview) < PREVIEW_CHARS:
                    preview = (preview + (SEPARATOR if files else "") + start)[:PREVIEW_CHARS]
                add_file(entry, chars)
            if progress is not None:
                progress(done, len(manifest), entry["path"])
            continue
        if size > MAX_BYTES and entry["kind"] != "text":
            reason = (f"It is {size / 1_000_000:,.0f} MB: a structured document larger than {MAX_BYTES // 1_000_000} MB is not read "
                      "(only plain text is read a piece at a time).")  # fmt: skip
            if entry.get("url"):
                raise LabError("source_too_large", f"{entry['url']}: {reason}", "Use a plain-text version of it.")
            skipped.append({"path": entry["path"], "reason": reason, "source": entry["source"]})
            if progress is not None:
                progress(done, len(manifest), entry["path"])
            continue
        try:
            raw = handle.read(size + 1)
            if len(raw) > size:
                raise Unreadable("The file changed size while it was being read. Retry once it has finished changing.")
            # An empty part is a valid document in an exported historical dataset.
            if not raw and "train_chars" in entry:
                text = ""
            else:
                text = extract(raw, entry["kind"], entry.get("encoding") or "utf-8", text_column=entry.get("text_column", "text"))
        except Unreadable as error:
            if entry.get("url"):
                called = f" (the server called it {entry['content_type']})" if entry.get("content_type") else ""
                raise LabError(
                    "fetch_failed",
                    f"Could not fetch {entry['url']}: what came back{called} gave no text: {str(error).rstrip('.')}.",
                    "The lab reads plain text, Markdown, HTML and PDF. Check the address leads to one of those.",
                ) from None
            skipped.append({"path": entry["path"], "reason": str(error), "source": entry["source"]})
            text = None
        except OSError as error:
            skipped.append({"path": entry["path"], "reason": f"Could not be read ({error.strerror}).", "source": entry["source"]})
            text = None
        if text is not None:
            try:
                count_text(len(text) if text.isascii() else len(text.encode("utf-8")))
            except UnicodeEncodeError:
                if _spark_input is not None:
                    raise spark.invalid_input() from None
                raise
            cleaned = cleaner.clean(text)
            if not cleaned and text and cleaner.steps:
                skipped.append({"path": entry["path"], "reason": "Cleaning removed every passage of it.", "source": entry["source"]})
                text = None
            else:
                text = cleaned
        if text is not None:
            # One file at a time, by the same rule as a whole dataset.
            if _spark_input is not None:
                _spark_input.add(text)
            elif "stored_rows" in entry and not cleaner.steps:
                _stored_passages(entry, train, val)
            else:
                if "train_chars" in entry and not cleaner.steps:
                    cut = entry["train_chars"]
                    train_part, val_part = text[:cut], text[cut:]
                else:
                    train_part, val_part = split_texts([text])
                train.add(train.next_document, entry["source"], entry["path"], 0, train_part)
                val.add(val.next_document, entry["source"], entry["path"], len(train_part), val_part)
            if len(preview) < PREVIEW_CHARS:
                preview = (preview + (SEPARATOR if files else "") + text)[:PREVIEW_CHARS]
            stats.add(text)
            add_file(entry, len(text))
        if progress is not None:
            progress(done, len(manifest), entry["path"])
    counts = stats.result()
    counts["by_format"] = [
        {"format": fmt, "chars": chars, "share": chars / stats.chars if stats.chars else 0}
        for fmt, chars in sorted(by_format.items())
    ]
    result = {
        "files": files,
        "skipped": skipped,
        "preview": preview,
        "stats": counts,
        "cleaning": cleaner.funnel(),
    }
    if _spark_input is not None:
        result.update(cleaning_steps=cleaner.recorded(), spark_input=_spark_input.metadata())
    else:
        train_result, val_result = train.close(), val.close()
        # Without a Hub split or imported rows this is exactly `records.SPLIT_RULE`, as ever.
        split_rule = records.split_rule(
            hub_rows=any("hub_rows" in entry for entry in manifest),
            stored=not cleaner.steps and any("stored_rows" in entry for entry in manifest),
        )
        result.update(_record_summary(train_result, val_result, cleaner.recorded(), split_rule))
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _record_summary(train: dict, val: dict, cleaning: list[dict], split_rule: dict | None = None) -> dict:
    return {"train_chars": train["chars"], "val_chars": val["chars"], **records.describe(train, val, cleaning, split_rule)}


def _row_lines(stream):
    """The rows of a Hub source's file (`hub.gather`): one JSON string a line."""
    for line in stream:
        row = json.loads(line)
        if not isinstance(row, str):
            raise LabError("source_changed", "A Hub source's saved rows could not be read.", "Make the dataset again.")
        yield row


def _read_hub_rows(entry: Entry, handle, out: Path, cleaner: Cleaner, stats: TextStats, train, val, count_text) -> tuple[int, str] | None:
    """A Hub split's rows, each a document of its own, held back whole (`records.RowSplit`).

    The rule needs the rows' number and characters before the first is placed. Without
    cleaning they are what the decoder counted (`entry["hub_rows"]`), checked as the rows
    go by; with cleaning, a first pass cleans each row (a row it empties is dropped) into
    a temporary file beside the records, counting them, and the second reads that. Either
    way a row at a time is held in memory, so a split of millions of rows needs no more
    than its longest row. Statistics are counted over the rows joined by a blank line,
    the text the dataset holds before it is split.

    Returns (the characters this entry gives the splits, the start of its text), or None
    when cleaning removed every row. The entry's `stored_documents` says how many
    documents (rows) each split holds; a split with no row held back gets one empty
    document, as a short document's empty part does, so the joins come back.
    """
    temporary = None
    if cleaner.steps:
        temporary = out / f".hub-rows-{entry['source']}.jsonl"
        rows = chars = 0
        with open(temporary, "w", encoding="utf-8", newline="\n") as kept:
            for row in _row_lines(handle):
                count_text(len(row.encode("utf-8")))
                cleaned = cleaner.clean(row)
                if cleaned:
                    kept.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
                    rows += 1
                    chars += len(cleaned)
        if rows == 0:
            temporary.unlink()
            return None
    else:
        rows, chars = entry["hub_rows"]["rows"], entry["hub_rows"]["chars"]
    cut = records.RowSplit(rows, chars)
    placed = {"train": 0, "val": 0}
    sides = {"train": 0, "val": 0}  # characters of each split's part, blank lines between rows included
    seen = seen_chars = 0
    start = ""

    def joined(lines):
        nonlocal seen, seen_chars, start
        buffered, size = [], 0
        for row in lines:
            if temporary is None:
                count_text(len(row.encode("utf-8")))
                cleaner.clean(row)  # counts its passages in the funnel; with no steps it changes nothing
            split = "val" if cut.held_back(len(row)) else "train"
            writer = val if split == "val" else train
            writer.add(writer.next_document, entry["source"], entry["path"], 0, row)
            sides[split] += (len(SEPARATOR) if placed[split] else 0) + len(row)
            placed[split] += 1
            if len(start) < PREVIEW_CHARS:
                start = (start + (SEPARATOR if seen else "") + row)[:PREVIEW_CHARS]
            buffered.append((SEPARATOR if seen else "") + row)
            size += len(buffered[-1])
            seen += 1
            seen_chars += len(row)
            if size >= CLEAN_CHARS:
                yield "".join(buffered)
                buffered, size = [], 0
        if buffered:
            yield "".join(buffered)

    try:
        if temporary is None:
            stats.add_stream(joined(_row_lines(handle)))
        else:
            with open(temporary, "rb") as stream:
                stats.add_stream(joined(_row_lines(stream)))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if (seen, seen_chars) != (rows, chars):
        raise LabError("source_changed", f"The saved rows of {entry['path']} changed while the dataset was being made.",
                       "Make the dataset again.")
    if not placed["val"]:
        # One row: it trains, and the held-back part of this split is empty.
        val.add(val.next_document, entry["source"], entry["path"], sides["train"], "")
        placed["val"] = 1
    entry["stored_documents"] = dict(placed)
    return sides["train"] + sides["val"], start


def prepare_spark_files(manifest, out: Path, progress: Progress, *, cleaning=None) -> None:
    """Run the ordinary extraction and cleaning loop without creating records."""
    with spark.InputWriter(out / "spark" / "documents.jsonl") as sink:
        read_files(manifest, out, progress, cleaning, _spark_input=sink)


def write_spark_files(_manifest, out: Path, _progress: Progress, *, files, cleaning_steps, spark_input, engine_version) -> None:
    """Write ordinary records only after verifying the complete Spark result."""
    rows, receipt = spark.read_result(out / "spark" / "result", spark_input, engine_version=engine_version)
    data = out / records.DATA_FOLDER
    data.mkdir()
    train, val = records.SplitWriter(data, "train"), records.SplitWriter(data, "val")
    for doc, (train_part, val_part) in zip(files, rows, strict=True):
        train.add(train.next_document, doc["source"], doc["path"], 0, train_part)
        val.add(val.next_document, doc["source"], doc["path"], len(train_part), val_part)
    result = {"processor_receipt": receipt, **_record_summary(train.close(), val.close(), cleaning_steps)}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def _unreadable_download(entry: Entry, error: Unreadable) -> LabError:
    called = f" (the server called it {entry['content_type']})" if entry.get("content_type") else ""
    return LabError(
        "fetch_failed",
        f"Could not fetch {entry['url']}: what came back{called} gave no text: {str(error).rstrip('.')}.",
        "The lab reads plain text, Markdown, HTML and PDF. Check the address leads to one of those.",
    )


def _passage_runs(text_pieces, chars: int):
    """The document's passages (`records.stream_passages`) gathered into runs of about `chars`."""
    run, size = [], 0
    for _, passage in records.stream_passages(text_pieces):
        run.append(passage)
        size += len(passage)
        if size >= chars:
            yield run
            run, size = [], 0
    if run:
        yield run


def _text_pieces(path: Path):
    """A UTF-8 file the lab wrote, a piece at a time."""
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")()
    with open(path, "rb") as file:
        while block := file.read(PIECE_BYTES):
            if text := decoder.decode(block):
                yield text
    if tail := decoder.decode(b"", final=True):
        yield tail


class _Cut:
    """Pieces of a text up to character `at` (`before`), then the rest (`after`)."""

    def __init__(self, pieces, at: int) -> None:
        self.pieces, self.at, self.left = iter(pieces), at, ""

    def before(self):
        done = 0
        for piece in self.pieces:
            if done + len(piece) >= self.at:
                yield piece[: self.at - done]
                self.left = piece[self.at - done :]
                return
            done += len(piece)
            yield piece

    def after(self):
        if self.left:
            yield self.left
        yield from self.pieces


def _read_large(entry: Entry, handle, size: int, out: Path, doc: int, cleaner: Cleaner, stats: TextStats, train, val, count_text) -> tuple[int, str] | str:
    """Read one large plain-text file a piece at a time into the records (see the module
    docstring): (its characters, its first `PREVIEW_CHARS`), or why it was skipped."""
    from modellab.datasets.store import (
        VALIDATION_FRACTION,  # here: `store` starts this module's children
    )

    encoding = entry.get("encoding") or "utf-8"
    reference = None
    first_bytes = first_chars = 0

    def pieces():
        # A pinned descriptor cannot change its target, but another writer can
        # edit the same inode. Bound every pass as it arrives and compare the
        # actual decoded UTF-8 text before accepting the records.
        nonlocal reference, first_bytes, first_chars
        digest = hashlib.sha256()
        text_bytes = chars = 0
        for piece in decode_stream(handle, encoding, PIECE_BYTES, size=size):
            utf8 = piece.encode("utf-8")
            text_bytes += len(utf8)
            chars += len(piece)
            if reference is None:
                count_text(len(utf8))
            elif text_bytes > first_bytes or chars > first_chars:
                raise changed()
            digest.update(utf8)
            yield piece
        if reference is None:
            reference, first_bytes, first_chars = digest.digest(), text_bytes, chars
        elif digest.digest() != reference:
            raise changed()

    def changed():
        return LabError("source_changed", f"{entry['path']} changed while it was being read.",
                        "Retry after the source files have finished changing.")

    try:
        for _ in pieces():
            pass  # validate the complete first pass before counting or writing it
    except Unreadable as error:
        if entry.get("url"):
            raise _unreadable_download(entry, error) from None
        return str(error)
    except OSError as error:
        return f"Could not be read ({error.strerror})."
    if not cleaner.steps:
        # Nothing to clean: counted as it is read, then split from the file itself, with
        # no copy of it written (a copy would need as much room again as the file).
        chars, start = 0, ""

        def counted():
            nonlocal chars, start
            for run in _passage_runs(pieces(), CLEAN_CHARS):
                text = cleaner.clean_passages(run)  # counts the passages, changes nothing
                chars += len(text)
                if len(start) < PREVIEW_CHARS:
                    start = (start + text)[:PREVIEW_CHARS]
                yield text

        stats.add_stream(counted())
        if "stored_rows" in entry:
            _stored_passages(entry, train, val)
            return chars, start
        cut = entry.get("train_chars", chars - int(chars * VALIDATION_FRACTION))
        parts = _Cut(pieces(), cut)
        train.add_stream(train.next_document, entry["source"], entry["path"], 0, parts.before())
        val.add_stream(val.next_document, entry["source"], entry["path"], cut, parts.after())
        return chars, start
    cleaned_path = out / f".cleaned-{doc}.txt"
    chars, start = 0, ""
    try:
        with open(cleaned_path, "w", encoding="utf-8", newline="") as cleaned_file:

            def cleaned():
                nonlocal chars, start
                for run in _passage_runs(pieces(), CLEAN_CHARS):
                    text = cleaner.clean_passages(run)
                    cleaned_file.write(text)
                    chars += len(text)
                    if len(start) < PREVIEW_CHARS:
                        start = (start + text)[:PREVIEW_CHARS]
                    yield text

            stats.add_stream(cleaned())
        if chars == 0 and cleaner.steps:
            return "Cleaning removed every passage of it."
        # The last tenth to validation, by the same rule as `store.split_texts`.
        cut = chars - int(chars * VALIDATION_FRACTION)
        parts = _Cut(_text_pieces(cleaned_path), cut)
        train.add_stream(train.next_document, entry["source"], entry["path"], 0, parts.before())
        val.add_stream(val.next_document, entry["source"], entry["path"], cut, parts.after())
    finally:
        cleaned_path.unlink(missing_ok=True)
    return chars, start


def _limit_resources(cpu_seconds: float = CPU_LIMIT_SECONDS) -> None:
    """Cap the child's address space and CPU time (`cpu_seconds`) where the system lets a process do so.

    Linux honours both; macOS refuses to set `RLIMIT_AS` (or ignores it), and Windows
    has no `resource` module: there the child runs without that cap, each limit being
    tried on its own.
    """
    try:
        import resource
    except ImportError:
        return
    for name, wanted in (("RLIMIT_AS", MEMORY_LIMIT_BYTES), ("RLIMIT_CPU", int(cpu_seconds))):
        try:
            which = getattr(resource, name)
            soft, hard = resource.getrlimit(which)
            limit = wanted if hard == resource.RLIM_INFINITY else min(wanted, hard)
            resource.setrlimit(which, (limit, hard))
        except (ValueError, OSError, AttributeError):
            pass


def _received_export(snapshot, entry) -> bool:
    """An export a control lab sent, which the lab itself unpacked into its own staging
    folder (`<data>/fleet/incoming/`; `builds.build_received_export`). The chosen-folder
    rule is for folders a person names; a person can never name this one, because the
    parent refuses every folder inside the data folder (`source_contains_data`)."""
    incoming = Path(snapshot.canonical_dir).joinpath("fleet", "incoming")
    path = Path(entry["path"])
    return (entry.get("type") == "export" and path.is_absolute() and ".." not in path.parts
            and path.is_relative_to(incoming) and path != incoming)


def read_in_child(
    read: Callable, manifest: list[Entry], out: str, queue: Queue, options: dict | None = None, cpu_seconds: float = CPU_LIMIT_SECONDS
) -> None:
    """The child's whole job: `read(manifest, out, progress, **options)`, with messages on `queue`.

    Messages: `("progress", done, total, path)` after each file, an opt-in
    measurement before exit, then exactly one of
    `("ready",)`, `("lab_error", code, message, hint)` or `("error", description)`.
    """
    # A ZIM reader can spawn zimdump. Its own session lets the parent stop both
    # the reader and the tool when the build is cancelled or its deadline expires.
    if hasattr(os, "setsid") and manifest and manifest[0].get("type") == "zim":
        os.setsid()

        def stop_zim_reader(signum, frame):
            # Let the generator's finally block stop and reap its local helper.
            raise SystemExit(1)

        signal.signal(signal.SIGTERM, stop_zim_reader)
    _limit_resources(cpu_seconds)
    options = dict(options or {})
    report = options.pop("_measure_build", False)
    try:
        if snapshot := options.pop("_folder_policy", None):
            from modellab.path_policy import WorkerPolicy, check_allowed
            policy = WorkerPolicy(snapshot)
            for entry in manifest:
                if "root" in entry:
                    check_allowed(snapshot[0], Path(entry["root"]))
                elif entry.get("type") in {"outpost", "export", "zim"} and not _received_export(snapshot, entry):
                    check_allowed(snapshot[0], Path(entry["path"]))
        read(manifest, Path(out), lambda done, total, path: queue.put(("progress", done, total, path)), **options)
        terminal = ("ready",)
    except LabError as error:
        terminal = ("lab_error", error.code, error.message, error.hint)
    except MemoryError:
        terminal = ("error", f"it ran out of memory (the limit is {MEMORY_LIMIT_BYTES // 1024**3} GB)")
    except Exception as error:  # noqa: BLE001 - passed on as text for the parent to store
        terminal = ("error", f"{type(error).__name__}: {error}")
    if report:
        try:
            from modellab.datasets.build_report import child_measurement

            queue.put(("measurement", child_measurement()))
        except (OSError, MemoryError):
            pass  # A failed sensor does not change the reader's normal outcome.
    queue.put(terminal)


def start(
    manifest: list[Entry], out: Path, read: Callable = read_files, options: dict | None = None, cpu_seconds: float = CPU_LIMIT_SECONDS
) -> tuple[SpawnProcess, Queue]:
    """Start a child reading `manifest` into `out`, with `cpu_seconds` of processor time;
    returns it and its queue. `read` is `read_files` unless a test supplies another (a
    module-level function); `options` are passed to it as keywords (the cleaning steps,
    for `read_files`)."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    # A daemon: if the server itself dies, the child goes with it.
    process = context.Process(
        target=read_in_child, args=(read, manifest, str(out), queue, options, cpu_seconds), name="modellab-dataset", daemon=True
    )
    process.start()
    return process, queue
