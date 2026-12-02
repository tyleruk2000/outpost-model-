"""Token ids in flat binary shards, and the loader that draws training windows from them.

Real training does not tokenise text as it trains: the whole dataset is encoded once
into token ids and kept as flat binary files ("shards"), which the training loop's
data loader then reads from, usually by mapping them into memory. The lab does the
same. Under `datasets/<id>/encoded/<tokeniser_id>/`:

- `train-00000.bin`, `train-00001.bin`, ... and `validation-00000.bin`, ...: each a run of
  token ids, nothing else, as unsigned little-endian integers of 16 bits when the
  vocabulary fits (at most 65,536 tokens) and 32 bits otherwise; about `SHARD_BYTES`
  each. A shard's ids follow on from the one before: the split is one long sequence.
- `manifest.json`: the dtype, the tokeniser (id, vocabulary size and the SHA-256 of its
  `tokeniser.json`), and for each split its token count, its shards (file, tokens,
  SHA-256, where in the text it ends) and what it was made from (the SHA-256 of the
  split's text and the sizes and times of its files), so a stale encode is never used.

`encoded.py` makes them (a byte-pair encode in a child process, shard by shard,
resumable). This module reads them:

- `TokenSource` is one split's ids as one sequence. A small split is read into memory
  whole; a larger one is mapped (`numpy.memmap`), so only the windows asked for are
  read from disk. Slicing it gives int64 tensors, as slicing a tensor of the ids does,
  so the training loop's `get_batch` draws exactly the same windows from it as from
  the ids in memory, for the same seed.
- `EpochOrder` is the second way of choosing windows, as pretraining does: the text cut
  into sequences that do not overlap, each used once per pass over the data ("epoch"),
  in a shuffled order, instead of the lab's default of independent random starts.

Sharing and deleting: a `TokenSource` never changes once made (until its owner closes
it), so any number of threads may read it at once. Each caller of
`encoded.token_source` is given a source of its own over the same files. A mapped split holds one file handle
per shard while it is open: a 5 GB split in 64 MB shards is about 80, well under any
system's limit; the worker closes a run's sources when the run ends. Shards are never written in place: a new encode writes new files
and renames them over the old names, so a reader's map keeps the file it opened. When
a dataset is deleted while a reader still holds a map, the files disappear from the
folder but, on Linux and macOS, the mapped data stays readable until the reader lets it
go; on Windows the folder cannot be removed while a file in it is mapped, and the
delete fails (`delete_failed`) instead.
"""

import bisect
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy
import torch
from torch import Tensor

from modellab.datasets import token_location
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

SHARD_BYTES = 64 * 1024**2  # about this many bytes of ids per shard
MAP_ABOVE_BYTES = 16 * 1024**2  # a split larger than this is mapped, not read into memory
MANIFEST = "manifest.json"
SAMPLING_MODES = ("random", "epochs")

_NUMPY_TYPES = {"uint16": numpy.dtype("<u2"), "uint32": numpy.dtype("<u4")}


def dtype_for(vocab_size: int) -> str:
    """The narrowest unsigned type every id of a `vocab_size` vocabulary fits in."""
    return "uint16" if vocab_size <= 2**16 else "uint32"


def shard_tokens(dtype: str) -> int:
    """How many ids a shard of `dtype` holds at most."""
    return SHARD_BYTES // _NUMPY_TYPES[dtype].itemsize


def read_manifest(folder: Path) -> dict | None:
    """The shards' manifest in `folder`, or None if there is none or it cannot be read."""
    try:
        manifest = json.loads((Path(folder) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


@dataclass(frozen=True)
class SourceIdentity:
    """The inputs used to choose or build an opened split in the encoding cache."""

    dataset_id: str
    tokeniser_id: str
    tokeniser_sha256: str
    split: str
    text_sha256: str
    location_id: str


class TokenSource:
    """One split's token ids, read from its shards: `len(source)` ids, and
    `source[start:stop]` an int64 tensor of the ids from `start` up to `stop`, which may
    run across shards.

    Immutable once made, so it is safe to share between threads for reading.
    """

    def __init__(self, arrays: list[numpy.ndarray], *, shards: list[dict] | None = None) -> None:
        self.identity: SourceIdentity | None = None
        self.catalogue_identity: tuple[int, int] | None = None
        self._check_mapped_read = None
        self._shards = None if shards is None else tuple((row["tokens"], row.get("sha256")) for row in shards)
        self._arrays = [array for array in arrays if len(array)]
        self._offsets = [0]  # where each array starts in the sequence, and where the last ends
        for array in self._arrays:
            self._offsets.append(self._offsets[-1] + len(array))

    @classmethod
    def open(cls, folder: Path | Folder, shards: list[dict], dtype: str, map_above: int | None = None,
             *, require_identity: bool | None = None) -> "TokenSource":
        """The ids of `shards` (manifest entries: `file`, `tokens`) in `folder`, read
        into memory if they come to at most `map_above` bytes (`MAP_ABOVE_BYTES`), else mapped."""
        kind = _NUMPY_TYPES[dtype]
        limit = MAP_ABOVE_BYTES if map_above is None else map_above
        whole = sum(shard["tokens"] for shard in shards) * kind.itemsize <= limit
        arrays = []
        opened = isinstance(folder, Folder)
        if require_identity is None:
            require_identity = opened
        for shard in shards:
            if shard["tokens"] == 0:
                continue  # an empty file cannot be mapped; it holds nothing anyway
            file = folder.open(shard["file"], "rb") if opened else (Path(folder) / shard["file"]).open("rb")
            with file as stream:
                node = os.fstat(stream.fileno())
                if (node.st_size != shard["tokens"] * kind.itemsize
                        or require_identity and shard.get("identity") != token_location.version(node)):
                    raise token_location.unavailable()
                array = (numpy.fromfile(stream, dtype=kind, count=shard["tokens"]) if whole else
                         numpy.memmap(stream, dtype=kind, mode="r", shape=(shard["tokens"],)))
                if len(array) != shard["tokens"]:
                    raise token_location.unavailable()
                arrays.append(array)
        return cls(arrays, shards=shards)

    @classmethod
    def from_ids(cls, ids: Tensor | list[int], vocab_size: int) -> "TokenSource":
        """The ids given, held in memory in the type a shard would hold them (for tests and small texts)."""
        values = ids.tolist() if isinstance(ids, Tensor) else list(ids)
        return cls([numpy.array(values, dtype=_NUMPY_TYPES[dtype_for(vocab_size)])])

    def __len__(self) -> int:
        return self._offsets[-1]

    def close(self) -> None:
        """Let go of the shards: this source's maps and file handles are released once
        nothing else holds them, and it is empty from then on. Every caller of
        `encoded.token_source` gets a source of its own, so closing one (the worker, when
        a run ends) never touches another reader's; only the source's owner closes it."""
        self._arrays, self._offsets = [], [0]
        self._check_mapped_read = None

    @property
    def itemsize(self) -> int:
        """Bytes used by a stored token before it is expanded to a training tensor."""
        return self._arrays[0].dtype.itemsize if self._arrays else 0

    @property
    def mapped(self) -> bool:
        """Whether any of the ids are read from a mapped file rather than held in memory."""
        return any(isinstance(array, numpy.memmap) for array in self._arrays)

    def protect_mapped_reads(self, check, close) -> None:
        """Guard mapped reads, detach returned arrays and release once every map dies."""
        import threading
        import weakref

        mappings = {id(array._mmap): array._mmap for array in self._arrays if isinstance(array, numpy.memmap)}
        remaining = len(mappings)
        lock = threading.Lock()
        process = os.getpid()

        def release():
            nonlocal remaining
            if os.getpid() != process:
                return
            with lock:
                remaining -= 1
                if remaining == 0:
                    close()

        if remaining == 0:
            close()
        else:
            self._check_mapped_read = check
            for mapping in mappings.values():
                weakref.finalize(mapping, release)

    def read(self, start: int, stop: int) -> numpy.ndarray:
        """The ids from `start` up to `stop` (0 <= start <= stop <= len), in their stored type."""
        check = self._check_mapped_read
        if check is not None:
            check()
        if start >= stop:
            return numpy.zeros(0, dtype=self._arrays[0].dtype if self._arrays else numpy.uint16)
        first = bisect.bisect_right(self._offsets, start) - 1  # the array `start` falls in
        parts = []
        while start < stop:
            begin, end = self._offsets[first], self._offsets[first + 1]
            parts.append(self._arrays[first][start - begin : min(stop, end) - begin])
            start = min(stop, end)
            first += 1
        values = parts[0] if len(parts) == 1 else numpy.concatenate(parts)
        if check is not None:
            # Immutable bytes detach this slice without pulling in the rest of the split.
            return numpy.frombuffer(values.tobytes(), dtype=values.dtype)
        return values

    def verified_chunks(self, split_name, chunk_ids, check_stop):
        """On exhaustion, every stored shard has matched its encoder checksum on this reader's bytes."""
        start = 0
        spans = self._shards if self._shards is not None else ((len(self), None),)
        for count, expected in spans:
            end = start + count
            digest = hashlib.sha256() if self._shards is not None else None
            while start < end:
                check_stop()
                stop = min(start + chunk_ids, end)
                chunk = self.read(start, stop)
                if digest is not None:
                    # A slice across two read-only evaluation buffers can have native byte order.
                    digest.update(chunk.astype(chunk.dtype.newbyteorder("<"), copy=False))
                yield chunk
                start = stop
            if digest is not None and digest.hexdigest() != expected:
                raise LabError("input_evidence_mismatch", f"A {split_name} token file differs from its encoder checksum.",
                               "Restore the original token files or choose a new token location to encode the dataset again.", 409)

    def __getitem__(self, key: slice) -> Tensor:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("a TokenSource is read by a slice without a step, as ids[start:stop]")
        # `get_batch` slices with 0-d tensors, as it does a tensor; `int` takes them.
        start = None if key.start is None else int(key.start)
        stop = None if key.stop is None else int(key.stop)
        start, stop, _ = slice(start, stop).indices(len(self))
        # int64, as the model's embedding expects and as a tensor of the ids would give.
        return torch.from_numpy(self.read(start, max(start, stop)).astype(numpy.int64))  # (stop - start,)

    def tensor(self) -> Tensor:
        """Every id, in memory, as one int64 tensor (N,)."""
        return self[0 : len(self)]


def check_sampling(config: dict) -> str:
    """The run's sampling mode ("random" unless it says "epochs"); `bad_sampling` if it names another."""
    mode = config.get("sampling", "random")
    if mode not in SAMPLING_MODES:
        raise LabError(
            "bad_sampling",
            f"There is no sampling mode {mode!r}.",
            "Choose random windows (\"random\") or every window once per pass (\"epochs\").",
        )
    return mode


class EpochOrder:
    """Window starts for sampling in epochs, as pretraining reads its data: the split's
    token stream cut into sequences that do not overlap, every one used once per pass
    (an "epoch"), in an order shuffled afresh for each pass.

    A sequence is `block_size` inputs and one more token for the last target; sequences
    start `block_size` apart, so every token is an input at most once per pass (the
    extra target token is the next sequence's first input). Each pass first moves the
    cut by an offset in [0, block_size), so the cuts fall in other places from pass to
    pass and no boundary is always a boundary. A pass holds the same number of
    sequences whatever its offset, `(tokens - block_size) // block_size`, so every pass
    has the same number of steps and a step's place follows from its number. Some
    tokens are therefore not used in a pass: those before the offset, at the tail up to
    one more sequence that would fit for a small offset, and the
    `sequences % batch_size` sequences left over after the last whole batch (other ones
    each pass, since the order is shuffled), so every step is a full batch. Using that
    one extra sequence would make passes of different lengths, and the step-to-pass
    arithmetic a running count; it is left out for that.

    The lab's default, random windows, is different: every window starts at an
    independent random place, so in any short run some text is seen many times and
    some never, and windows overlap freely. Over a long run both see the text about
    equally often.

    The offset and order of pass `e` come from a generator seeded with the run's seed
    and `e`, so the starts of any step follow from the step alone: a run stopped and
    carried on continues the same pass at the same place. A pass's order is one int32
    per sequence, made when the pass is first reached.
    """

    def __init__(self, tokens: int, block_size: int, batch_size: int, seed: int) -> None:
        self.block_size, self.batch_size, self.seed = block_size, batch_size, seed
        self.sequences = (tokens - block_size) // block_size  # sequences in every pass
        if self.sequences < batch_size:
            raise ValueError(f"a pass holds {self.sequences} sequences, fewer than one batch of {batch_size}")
        self.steps_per_epoch = self.sequences // batch_size
        self.tokens_per_epoch = self.steps_per_epoch * batch_size * block_size  # input tokens a pass uses
        self._passes: dict[int, tuple[int, Tensor]] = {}

    def _pass(self, epoch: int) -> tuple[int, Tensor]:
        """Pass `epoch`'s (from 0) offset and shuffled sequence order (sequences,); the latest two are kept."""
        if epoch not in self._passes:
            generator = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
            offset = int(torch.randint(0, self.block_size, (1,), generator=generator))
            order = torch.randperm(self.sequences, generator=generator, dtype=torch.int32)
            self._passes[epoch] = (offset, order)
            for old in [key for key in self._passes if key < epoch - 1]:
                del self._passes[old]
        return self._passes[epoch]

    def starts(self, step: int) -> Tensor:
        """The window starts (B,) of training step `step` (from 1), int64."""
        epoch, index = divmod(step - 1, self.steps_per_epoch)
        offset, order = self._pass(epoch)
        picked = order[index * self.batch_size : (index + 1) * self.batch_size].long()  # (B,) sequence numbers
        return offset + picked * self.block_size  # (B,)

    def epoch(self, step: int) -> int:
        """Which pass (from 1) step `step` is in."""
        return (step - 1) // self.steps_per_epoch + 1

    def epochs_done(self, step: int) -> float:
        """How many passes the steps up to `step` come to (1.5: one and a half)."""
        return step / self.steps_per_epoch


def sampling_plan(config: dict, train_tokens: int | None) -> dict:
    """What a run's steps come to against its training text: `{"mode", "train_tokens",
    "tokens_per_step", "tokens_per_epoch", "steps_per_epoch", "epochs", "summary"}`.

    For epochs, an epoch is one pass over the sequences (`EpochOrder`). For random
    windows there are no passes; `epochs` is how many times the training text the run's
    input tokens add up to, with repeats, and `steps_per_epoch` the steps one text's
    worth takes. Everything but the mode and tokens per step is None when the number of
    training tokens is not known (a byte-pair split not encoded yet).
    """
    mode = check_sampling(config)
    batch_size, block_size, steps = config["batch_size"], config["block_size"], config["steps"]
    plan = {"mode": mode, "train_tokens": train_tokens, "tokens_per_step": batch_size * block_size,
            "tokens_per_epoch": None, "steps_per_epoch": None, "epochs": None, "summary": None}  # fmt: skip
    if train_tokens is None:
        plan["summary"] = "The number of training tokens is not known until the dataset is encoded for this tokeniser."
        return plan
    if mode == "epochs":
        try:
            order = EpochOrder(train_tokens, block_size, batch_size, 0)
        except ValueError:
            plan["summary"] = f"The training text is too short for one batch of {batch_size} sequences of {block_size} tokens."
            return plan
        epochs = steps / order.steps_per_epoch
        plan.update(tokens_per_epoch=order.tokens_per_epoch, steps_per_epoch=order.steps_per_epoch, epochs=epochs,
                    summary=f"{epochs:,.2f} epochs: {order.steps_per_epoch:,} steps make one pass over the text.")  # fmt: skip
        return plan
    epochs = steps * batch_size * block_size / train_tokens
    plan.update(tokens_per_epoch=train_tokens, steps_per_epoch=max(1, round(train_tokens / (batch_size * block_size))),
                epochs=epochs, summary=f"About {epochs:,.2f} times the training text, with repeats.")  # fmt: skip
    return plan
