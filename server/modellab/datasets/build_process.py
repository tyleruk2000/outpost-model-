"""Read a dataset's files into its two splits and its statistics, file by file, in a
child process when the work is large.

Extracting text (PDF above all: milliseconds a page for a plain one, ten to fifty
times that for a real book), splitting it and counting it is plain Python, and Python
runs one thread of Python code at a time. On a thread of the server a large build would
slow a training run on another thread and every request, with no way to stop it. So a
large build, or any that holds a PDF or downloads something, runs `read_files` in a
child process of its own, as byte-pair training does (`tokenisers/bpe_process.py`):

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

A small build (no PDF, no download, at most a few megabytes) calls `read_files` in the
request itself: the same code, just not in a child.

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

import json
import multiprocessing
import os
from collections.abc import Callable
from multiprocessing.context import SpawnProcess
from pathlib import Path
from queue import Queue

from modellab.datasets import records
from modellab.datasets.cleaning import Cleaner, CleaningStep
from modellab.datasets.extract import Unreadable, decode_stream, extract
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


def read_files(manifest: list[Entry], out: Path, progress: Progress | None = None, cleaning: list[dict] | None = None) -> dict:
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
    data = out / records.DATA_FOLDER
    data.mkdir(parents=True, exist_ok=True)
    train, val = records.SplitWriter(data, "train"), records.SplitWriter(data, "val")
    cap, read = max_dataset_bytes(), 0
    for done, entry in enumerate(manifest, start=1):
        try:
            size = os.stat(entry["file"]).st_size
        except OSError:
            size = 0  # reading it says why
        read += size
        if read > cap:
            raise LabError(
                "dataset_too_large",
                f"The sources come to more than {cap:,} bytes, the most a dataset may take (stopped at {entry['path']}).",
                "Make the dataset from fewer or smaller sources, or start the lab with a larger MODELLAB_MAX_DATASET_BYTES.",
            )
        if size > STREAM_ABOVE_BYTES and entry["kind"] == "text":
            outcome = _read_large(entry, out, len(files), cleaner, stats, train, val)
            if isinstance(outcome, str):
                skipped.append({"path": entry["path"], "reason": outcome, "source": entry["source"]})
            else:
                chars, start = outcome
                if len(preview) < PREVIEW_CHARS:
                    preview = (preview + (SEPARATOR if files else "") + start)[:PREVIEW_CHARS]
                files.append({"path": entry["path"], "chars": chars, "source": entry["source"]})
            if progress is not None:
                progress(done, len(manifest), entry["path"])
            continue
        if size > MAX_BYTES and entry["kind"] != "text":
            reason = (f"It is {size / 1_000_000:,.0f} MB: a page or PDF larger than {MAX_BYTES // 1_000_000} MB is not read "
                      "(only plain text is read a piece at a time).")  # fmt: skip
            if entry.get("url"):
                raise LabError("source_too_large", f"{entry['url']}: {reason}", "Use a plain-text version of it.")
            skipped.append({"path": entry["path"], "reason": reason, "source": entry["source"]})
            if progress is not None:
                progress(done, len(manifest), entry["path"])
            continue
        try:
            text = extract(Path(entry["file"]).read_bytes(), entry["kind"], entry.get("encoding") or "utf-8")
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
            cleaned = cleaner.clean(text)
            if not cleaned and text and cleaner.steps:
                skipped.append({"path": entry["path"], "reason": "Cleaning removed every passage of it.", "source": entry["source"]})
                text = None
            else:
                text = cleaned
        if text is not None:
            # One file at a time, by the same rule as a whole dataset.
            train_part, val_part = split_texts([text])
            doc = len(files)
            train.add(doc, entry["source"], entry["path"], 0, train_part)
            val.add(doc, entry["source"], entry["path"], len(train_part), val_part)
            if len(preview) < PREVIEW_CHARS:
                preview = (preview + (SEPARATOR if files else "") + text)[:PREVIEW_CHARS]
            stats.add(text)
            files.append({"path": entry["path"], "chars": len(text), "source": entry["source"]})
        if progress is not None:
            progress(done, len(manifest), entry["path"])
    train_result, val_result = train.close(), val.close()
    result = {
        "files": files,
        "skipped": skipped,
        "train_chars": train_result["chars"],
        "val_chars": val_result["chars"],
        "preview": preview,
        "stats": stats.result(),
        "cleaning": cleaner.funnel(),
        **records.describe(train_result, val_result, cleaner.recorded()),
    }
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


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


def _read_large(entry: Entry, out: Path, doc: int, cleaner: Cleaner, stats: TextStats, train, val) -> tuple[int, str] | str:
    """Read one large plain-text file a piece at a time into the records (see the module
    docstring): (its characters, its first `PREVIEW_CHARS`), or why it was skipped."""
    from modellab.datasets.store import (
        VALIDATION_FRACTION,  # here: `store` starts this module's children
    )

    path, encoding = Path(entry["file"]), entry.get("encoding") or "utf-8"
    try:
        for _ in decode_stream(path, encoding, PIECE_BYTES):
            pass  # first, that it is text throughout, so nothing is counted from a file that is not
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
            for run in _passage_runs(decode_stream(path, encoding, PIECE_BYTES), CLEAN_CHARS):
                text = cleaner.clean_passages(run)  # counts the passages, changes nothing
                chars += len(text)
                if len(start) < PREVIEW_CHARS:
                    start = (start + text)[:PREVIEW_CHARS]
                yield text

        stats.add_stream(counted())
        cut = chars - int(chars * VALIDATION_FRACTION)
        parts = _Cut(decode_stream(path, encoding, PIECE_BYTES), cut)
        train.add_stream(doc, entry["source"], entry["path"], 0, parts.before())
        val.add_stream(doc, entry["source"], entry["path"], cut, parts.after())
        return chars, start
    cleaned_path = out / f".cleaned-{doc}.txt"
    chars, start = 0, ""
    try:
        with open(cleaned_path, "w", encoding="utf-8", newline="") as cleaned_file:

            def cleaned():
                nonlocal chars, start
                for run in _passage_runs(decode_stream(path, encoding, PIECE_BYTES), CLEAN_CHARS):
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
        train.add_stream(doc, entry["source"], entry["path"], 0, parts.before())
        val.add_stream(doc, entry["source"], entry["path"], cut, parts.after())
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


def read_in_child(
    read: Callable, manifest: list[Entry], out: str, queue: Queue, options: dict | None = None, cpu_seconds: float = CPU_LIMIT_SECONDS
) -> None:
    """The child's whole job: `read(manifest, out, progress, **options)`, with messages on `queue`.

    Messages: `("progress", done, total, path)` after each file; then exactly one of
    `("ready",)`, `("lab_error", code, message, hint)` or `("error", description)`.
    """
    _limit_resources(cpu_seconds)
    try:
        read(manifest, Path(out), lambda done, total, path: queue.put(("progress", done, total, path)), **(options or {}))
        queue.put(("ready",))
    except LabError as error:
        queue.put(("lab_error", error.code, error.message, error.hint))
    except MemoryError:
        queue.put(("error", f"it ran out of memory (the limit is {MEMORY_LIMIT_BYTES // 1024**3} GB)"))
    except Exception as error:  # noqa: BLE001 - passed on as text for the parent to store
        queue.put(("error", f"{type(error).__name__}: {error}"))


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
