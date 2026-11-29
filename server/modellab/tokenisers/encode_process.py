"""Encode a long text with a byte-pair tokeniser in a child process.

Byte-pair encoding is plain Python (see `bpe.py`), and Python runs one thread of
Python code at a time (the "global interpreter lock"). On a thread of the server,
encoding Outpost's guides (about 1 MB) took about a second during which a training run
on another thread crawled about 165 times slower; a 50 MB text would take about a
minute. In a process of its own it has an interpreter and a CPU core of its own.

As in `bpe_process.py`, the child is started with "spawn" and imports only this module,
the tokeniser code and the code that reads a dataset's records, never the web app or
PyTorch. It reads the split's text a piece at a time (rebuilt from its Parquet records, or from
the text file an older dataset kept; never held whole), encodes it chunk by chunk exactly
as `BPETokeniser.encode` does (`bpe_stream`), sends its progress through a queue, and writes the ids into flat binary shards
(`ShardWriter`), which the parent maps (`datasets/shards.py`).

The shards are written one at a time, each under a temporary name and renamed into
place, and after each one the child records how far it has got
(`.<split>.progress.json`). An encode that is stopped (the person stopped waiting, or
the lab closed) therefore resumes from the last finished shard next time, as long as
the text and the tokeniser are what they were. `ShardWriter` is used the same way for a
character tokeniser, which is encoded on a thread of the server (`datasets/encoded.py`).
"""

import hashlib
import json
import multiprocessing
import os
import sys
from array import array
from collections.abc import Iterator
from multiprocessing.context import SpawnProcess
from pathlib import Path
from queue import Queue

from modellab.tokenisers.bpe import CHUNK_PATTERN, BPETokeniser

# How often the child reports, in characters of text: about 250 reports for a 50 MB
# text, a handful for a small one.
PROGRESS_CHARS = 200_000

# How each dtype a shard may hold is written: unsigned, 2 or 4 bytes, little-endian.
TYPECODES = {"uint16": "H", "uint32": "I" if array("I").itemsize == 4 else "L"}
ITEM_BYTES = {"uint16": 2, "uint32": 4}
WRITE_BYTES = 64 * 1024  # coalesce short BPE chunks before a write


def shard_name(split_name: str, index: int) -> str:
    """The file name of a split's shard number `index` (from 0): `train-00000.bin`."""
    return f"{split_name}-{index:05d}.bin"


def progress_path(folder: Path, split_name: str) -> Path:
    """Where an unfinished encode records the shards it has written."""
    return Path(folder) / f".{split_name}.progress.json"


class ShardWriter:
    """Writes a split's token ids into numbered shards of at most `shard_tokens` ids each
    (a piece larger than that on its own gets a shard of its own), recording after each
    shard how far into the text it reached, so an encode cut short can resume.

    `made_from` describes the text and tokeniser; a progress record made from anything
    else is ignored and the split is encoded from the start.
    """

    def __init__(self, folder: Path, split_name: str, dtype: str, shard_tokens: int, made_from: dict) -> None:
        self.folder, self.split_name, self.dtype = Path(folder), split_name, dtype
        self.shard_tokens, self.made_from = shard_tokens, made_from
        self.shards: list[dict] = []  # {"file", "tokens", "end_char", "sha256"}
        self.resume_char = 0  # where in the text to carry on from
        try:
            kept = json.loads(progress_path(folder, split_name).read_text(encoding="utf-8"))
            if kept["made_from"] == made_from and all(self._intact(shard) for shard in kept["shards"]):
                self.shards = kept["shards"]
                self.resume_char = self.shards[-1]["end_char"] if self.shards else 0
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass  # nothing to resume
        self._buffer = array(TYPECODES[dtype])
        self._end_char = self.resume_char
        self._tokens = 0
        self._digest = hashlib.sha256()
        self._partial = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # An interrupted encode resumes from its last published shard. The next
        # attempt truncates any unfinished temporary file before writing its bytes.
        if self._partial is not None:
            self._partial.close()

    def _intact(self, shard: dict) -> bool:
        """Whether a shard recorded as finished is there, whole and unchanged (its size and SHA-256)."""
        path = self.folder / shard["file"]
        if not path.is_file() or path.stat().st_size != shard["tokens"] * ITEM_BYTES[self.dtype]:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == shard["sha256"]

    def add(self, end_char: int, ids: list[int]) -> None:
        """Add the ids of the text up to `end_char`; a full shard is written first."""
        if self._tokens and self._tokens + len(ids) > self.shard_tokens:
            self._write()
        self._buffer.fromlist(ids)
        self._tokens += len(ids)
        self._end_char = end_char
        if len(self._buffer) * self._buffer.itemsize >= WRITE_BYTES:
            self._flush()

    def _flush(self) -> None:
        """Append packed ids to the unpublished shard, hashing those same bytes."""
        name = shard_name(self.split_name, len(self.shards))
        if self._partial is None:
            self._partial = (self.folder / f".{name}.tmp").open("wb")
        if sys.byteorder != "little":
            self._buffer.byteswap()
        self._partial.write(self._buffer)
        self._digest.update(self._buffer)
        self._buffer = array(self._buffer.typecode)

    def _write(self) -> None:
        name = shard_name(self.split_name, len(self.shards))
        self._flush()
        temporary = Path(self._partial.name)
        self._partial.close()
        self._partial = None
        os.replace(temporary, self.folder / name)  # a new file: a reader's map of an old one stays valid
        self.shards.append({"file": name, "tokens": self._tokens, "end_char": self._end_char,
                            "sha256": self._digest.hexdigest()})  # fmt: skip
        self._tokens = 0
        self._digest = hashlib.sha256()
        record = progress_path(self.folder, self.split_name)
        temporary = record.with_name(record.name + ".tmp")
        temporary.write_text(json.dumps({"made_from": self.made_from, "shards": self.shards}), encoding="utf-8")
        os.replace(temporary, record)

    def close(self) -> list[dict]:
        """Write the last shard; returns every shard of the split, in order."""
        if self._tokens:
            self._write()
        return self.shards


def bpe_pieces(tokeniser: BPETokeniser, text: str, start: int) -> Iterator[tuple[int, list[int]]]:
    """(end of chunk, its ids) for each chunk of `text` from `start`, which must be where
    an earlier chunk ended (or 0): chunks are found exactly as `encode` finds them, and
    the pattern looks at nothing before where it starts, so this gives the same ids."""
    for match in CHUNK_PATTERN.finditer(text, start):
        yield match.end(), tokeniser._encode_chunk(match.group().encode("utf-8"))


def bpe_stream(tokeniser: BPETokeniser, pieces, start: int) -> Iterator[tuple[int, list[int]]]:
    """`bpe_pieces` for a text that arrives in `pieces` (never held whole), from `start`.

    The last chunk found in what has arrived is held back, since the next piece may carry
    it on (" " then "word" is one chunk, " word"); every chunk before it ends at white
    space the next piece cannot change, and the scan starts again where the held chunk
    starts, where the whole text's scan would also start one.
    """
    held, at = "", 0  # `at`: where `held` starts in the text
    for piece in pieces:
        if at + len(piece) <= start:
            at += len(piece)
            continue
        if at < start:
            piece, at = piece[start - at :], start
        held += piece
        matches = list(CHUNK_PATTERN.finditer(held))
        for match in matches[:-1]:
            yield at + match.end(), tokeniser._encode_chunk(match.group().encode("utf-8"))
        if len(matches) > 1:
            cut = matches[-1].start()
            held, at = held[cut:], at + cut
    for match in CHUNK_PATTERN.finditer(held):
        yield at + match.end(), tokeniser._encode_chunk(match.group().encode("utf-8"))


def encode_in_child(tokeniser_json: dict, source: dict, job: dict, queue: Queue) -> None:
    """The child's whole job: encode the split `source` describes (`store.split_source`)
    into shards, as `job` says (`folder`, `split_name`, `dtype`, `shard_tokens`,
    `made_from`), putting messages on `queue` as it goes.

    Messages: `("progress", done, total)` in characters, then exactly one of
    `("ready", count)` or `("error", description)`. The shards and their progress
    record are on disk; the parent writes the manifest.
    """
    try:
        from modellab.datasets.store import iter_source  # here: only the child needs it

        tokeniser = BPETokeniser.from_json(tokeniser_json)
        # Read a piece at a time, so a large split is never held whole.
        total = source["chars"]
        with ShardWriter(Path(job["folder"]), job["split_name"], job["dtype"], job["shard_tokens"], job["made_from"]) as writer:
            reported = writer.resume_char
            queue.put(("progress", reported, total))  # loaded: encoding starts now
            for end, ids in bpe_stream(tokeniser, iter_source(source), writer.resume_char):
                writer.add(end, ids)
                if end - reported >= PROGRESS_CHARS:
                    reported = end
                    queue.put(("progress", reported, total))
            shards = writer.close()
        queue.put(("progress", total, total))
        queue.put(("ready", sum(shard["tokens"] for shard in shards)))
    except Exception as error:  # noqa: BLE001 - passed on as text for the parent to raise
        queue.put(("error", f"{type(error).__name__}: {error}"))


def start(tokeniser_json: dict, source: dict, job: dict) -> tuple[SpawnProcess, Queue]:
    """Start a child encoding the split `source` describes as `job` says; returns it and its queue."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    # A daemon: if the server itself dies, the child goes with it.
    process = context.Process(
        target=encode_in_child,
        args=(tokeniser_json, source, job, queue),
        name="modellab-encode",
        daemon=True,
    )
    process.start()
    return process, queue
