"""Encode a long text with a byte-pair tokeniser in a child process.

Byte-pair encoding is plain Python (see `bpe.py`), and Python runs one thread of
Python code at a time (the "global interpreter lock"). On a thread of the server,
encoding Outpost's guides (about 1 MB) took about a second during which a training run
on another thread crawled about 165 times slower; a 50 MB text would take about a
minute. In a process of its own it has an interpreter and a CPU core of its own.

As in `bpe_process.py`, the child is started with "spawn" and imports only this module
and the tokeniser code, never the web app or PyTorch. It reads the text from its file,
encodes it chunk by chunk exactly as `BPETokeniser.encode` does, sends its progress
through a queue, and writes the ids to a file as 32-bit integers, which the parent reads
into a tensor (`datasets/encoded.py`).
"""

import multiprocessing
from array import array
from multiprocessing.context import SpawnProcess
from pathlib import Path
from queue import Queue

from modellab.tokenisers.bpe import CHUNK_PATTERN, BPETokeniser

# How often the child reports, in characters of text: about 250 reports for a 50 MB
# text, a handful for a small one.
PROGRESS_CHARS = 200_000


def encode_in_child(tokeniser_json: dict, source: str, out: str, queue: Queue) -> None:
    """The child's whole job: encode the UTF-8 text at `source` and write its ids to
    `out` as 32-bit integers, putting messages on `queue` as it goes.

    Messages: `("progress", done, total)` in characters, then exactly one of
    `("ready", count)` or `("error", description)`.
    """
    try:
        tokeniser = BPETokeniser.from_json(tokeniser_json)
        text = Path(source).read_bytes().decode("utf-8")
        total = len(text)
        ids = array("i")
        reported = 0
        queue.put(("progress", 0, total))  # loaded: encoding starts now
        # The same chunks `encode` cuts, one at a time, so progress can be told.
        for match in CHUNK_PATTERN.finditer(text):
            ids.extend(tokeniser._encode_chunk(match.group().encode("utf-8")))
            if match.end() - reported >= PROGRESS_CHARS:
                reported = match.end()
                queue.put(("progress", reported, total))
        with open(out, "wb") as file:
            ids.tofile(file)
        queue.put(("progress", total, total))
        queue.put(("ready", len(ids)))
    except Exception as error:  # noqa: BLE001 - passed on as text for the parent to raise
        queue.put(("error", f"{type(error).__name__}: {error}"))


def start(tokeniser_json: dict, source: Path, out: Path) -> tuple[SpawnProcess, Queue]:
    """Start a child encoding the text at `source` into `out`; returns it and its queue."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    # A daemon: if the server itself dies, the child goes with it.
    process = context.Process(
        target=encode_in_child,
        args=(tokeniser_json, str(source), str(out), queue),
        name="modellab-encode",
        daemon=True,
    )
    process.start()
    return process, queue
