"""A dataset's splits as token ids, encoded once per tokeniser and kept.

Training, One step and the neuron index all need a dataset split as the token ids a
tokeniser cuts it into. Encoding is plain Python: a byte-pair tokeniser takes about a
second per megabyte, and on a thread of the server that second holds Python's lock, so
a training run on another thread all but stops. So the ids are kept, and made away from
the server:

- `encoded_split` reads `datasets/<id>/encoded/<tokeniser_id>.<split>.pt` when it is
  there and still matches (its header names the tokeniser, its vocabulary size and the
  size and modification time of the text it was made from); otherwise it makes it.
- A byte-pair tokeniser encodes in a child process (`tokenisers/encode_process.py`),
  which has its own interpreter, so the server keeps its speed meanwhile. A character
  tokeniser is a dictionary lookup per character, quick enough to do here, in slices.
- Two callers asking for the same split share one encode: the first starts it, the
  others wait for the same result. A caller may stop waiting (`should_stop`); the encode
  is stopped only once nobody is waiting for it.
- Progress is published as `{"type": "encoding.progress", "dataset_id", "tokeniser_id",
  "split", "done", "total"}`, in characters, on the bus the app registered for its data
  folder (`publish_to`).

Datasets and tokenisers never change once made, and the lab cannot delete either yet;
the header catches a text edited by hand. Deleting a dataset's folder takes its cache
with it. The files are written under a temporary name and renamed into place; temporary
files left by a stop are cleared at start-up (`clear_temporary_files`).
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty
from typing import Literal

import torch
from torch import Tensor

from modellab.datasets.store import get_dataset
from modellab.errors import LabError
from modellab.tokenisers import encode_process
from modellab.tokenisers.store import Publisher, get_tokeniser, load_tokeniser

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
CHAR_SLICE = 1_000_000  # characters a character tokeniser encodes between looks at the stop flag
_POLL_SECONDS = 0.1  # how often a waiter looks at its stop flag, and the encoder at the child

Split = Literal["train", "val"]


class EncodeStopped(Exception):
    """An encode was stopped before it finished, because nobody was waiting for it."""


@dataclass
class _Job:
    """One encode in progress, shared by everyone waiting for it."""

    key: tuple[Path, str, str, str]
    waiters: int = 0
    done: int = 0  # characters encoded so far
    total: int = 0  # characters in the text
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    result: Tensor | None = None
    error: BaseException | None = None
    child_started: bool = False  # a child process has loaded the text and is encoding it


_jobs: dict[tuple[Path, str, str, str], _Job] = {}
_jobs_lock = threading.Lock()
_publishers: dict[Path, Publisher] = {}

# How many encodes have been made (for the tests, which check the cache is shared).
encodes = 0


def publish_to(data_dir: Path, bus: Publisher) -> None:
    """Publish the progress of encodes for `data_dir` on `bus` (the app does this)."""
    _publishers[Path(data_dir)] = bus


def cache_path(data_dir: Path, dataset_id: str, tokeniser_id: str, split: Split) -> Path:
    """Where the ids of one split under one tokeniser are kept."""
    return Path(data_dir) / "datasets" / dataset_id / "encoded" / f"{tokeniser_id}.{split}.pt"


def clear_temporary_files(data_dir: Path) -> list[Path]:
    """Delete the temporary files an encode cut short left behind; for when the lab starts."""
    removed = []
    for path in (Path(data_dir) / "datasets").glob("*/encoded/*.tmp"):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


def _header(source: Path, tokeniser_id: str, vocab_size: int) -> dict:
    """What a kept file must say to be the ids of `source` as it is now."""
    stat = source.stat()
    return {
        "version": CACHE_VERSION,
        "tokeniser_id": tokeniser_id,
        "vocab_size": vocab_size,
        "source_bytes": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
    }


def _read(path: Path, expected: dict) -> Tensor | None:
    """The kept ids at `path` if its header matches `expected` (and its token count
    matches its ids), else None."""
    if not path.is_file():
        return None
    try:
        kept = torch.load(path, map_location="cpu", weights_only=True)
        header, ids = kept["header"], kept["ids"]
    except Exception:
        logger.warning("The encoded split %s cannot be read; it is made again", path, exc_info=True)
        return None
    if {key: header.get(key) for key in expected} != expected or header.get("tokens") != len(ids):
        return None
    return ids.long()  # (N,)


def encoded_split(
    data_dir: Path,
    dataset_id: str,
    tokeniser_id: str,
    split: Split,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Tensor:
    """The token ids (N,) of a dataset's `split` under a tokeniser, kept or made now.

    While it is being made, `on_progress(done, total)` is called about ten times a
    second (characters) and `should_stop()` asked as often; when it is true this caller
    stops waiting and `EncodeStopped` is raised. Raises `dataset_not_found`,
    `tokeniser_not_found`, `tokeniser_not_ready`, or `encoding_failed`.
    """
    data_dir = Path(data_dir)
    get_dataset(data_dir, dataset_id)  # raises dataset_not_found
    info = get_tokeniser(data_dir, tokeniser_id)  # raises tokeniser_not_found
    source = data_dir / "datasets" / dataset_id / f"{split}.txt"
    path = cache_path(data_dir, dataset_id, tokeniser_id, split)
    key = (data_dir, dataset_id, tokeniser_id, split)
    while True:
        found = _read(path, _header(source, tokeniser_id, info.vocab_size))
        if found is not None:
            return found
        tokeniser = load_tokeniser(data_dir, tokeniser_id)  # raises tokeniser_not_ready
        with _jobs_lock:
            job = _jobs.get(key)
            if job is None:
                job = _jobs[key] = _Job(key)
                threading.Thread(
                    target=_make, args=(job, tokeniser, info.type, source, path), name="encode", daemon=True
                ).start()
            job.waiters += 1
            job.cancel.clear()  # someone wants it again, if it was about to be stopped
        stopped = False
        try:
            while not job.finished.wait(_POLL_SECONDS):
                if on_progress is not None:
                    on_progress(job.done, job.total)
                if should_stop is not None and should_stop():
                    stopped = True
                    raise EncodeStopped
        finally:
            with _jobs_lock:
                job.waiters -= 1
                if stopped and job.waiters == 0:
                    job.cancel.set()
        if isinstance(job.error, EncodeStopped):
            continue  # stopped for its last waiter just as this one joined: start again
        if job.error is not None:
            raise job.error
        return job.result


def _publish(job: _Job) -> None:
    data_dir, dataset_id, tokeniser_id, split = job.key
    bus = _publishers.get(data_dir)
    if bus is not None:
        bus.publish({
            "type": "encoding.progress",
            "dataset_id": dataset_id,
            "tokeniser_id": tokeniser_id,
            "split": split,
            "done": job.done,
            "total": job.total,
        })


def _encode_here(job: _Job, tokeniser, text: str) -> Tensor:
    """A character tokeniser's ids for `text`, in slices, looking at `job.cancel` between them."""
    ids: list[int] = []
    for start in range(0, len(text), CHAR_SLICE):
        if job.cancel.is_set():
            raise EncodeStopped
        # Characters are encoded one by one, so slices join up exactly.
        ids.extend(tokeniser.encode(text[start : start + CHAR_SLICE]))
        job.done = min(start + CHAR_SLICE, len(text))
        _publish(job)
    return torch.tensor(ids, dtype=torch.long)  # (N,)


def _encode_in_child(job: _Job, tokeniser, source: Path, out: Path) -> Tensor:
    """A byte-pair tokeniser's ids for the text at `source`, from a child process that
    writes them to `out`; the child is ended if `job.cancel` is set meanwhile."""
    process, queue = encode_process.start(tokeniser.to_json(), source, out)
    try:
        while True:
            if job.cancel.is_set():
                raise EncodeStopped
            try:
                message = queue.get(timeout=_POLL_SECONDS)
            except Empty:
                if not process.is_alive() and queue.empty():
                    raise LabError(
                        "encoding_failed",
                        f"The process encoding the text stopped unexpectedly (exit code {process.exitcode}).",
                        "Try again; a very large dataset can run the machine out of memory.",
                        status=500,
                    ) from None
                continue
            if message[0] == "progress":
                job.done, job.total = message[1], message[2]
                job.child_started = True
                _publish(job)
            elif message[0] == "ready":
                data = out.read_bytes()
                # `frombuffer` refuses an empty buffer, and an empty split (a dataset of a
                # few characters has an empty validation text) is no error.
                ids = torch.frombuffer(bytearray(data), dtype=torch.int32) if data else torch.zeros(0, dtype=torch.int32)
                if len(ids) != message[1]:
                    raise LabError("encoding_failed", "The encoded text was cut short.", "Try again.", status=500)
                return ids.long()
            else:
                raise LabError("encoding_failed", f"Encoding the text failed: {message[1]}", "Try again.", status=500)
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        queue.close()
        out.unlink(missing_ok=True)


def _make(job: _Job, tokeniser, tokeniser_type: str, source: Path, path: Path) -> None:
    """Encode the split and keep it: runs on its own thread for `job`'s waiters."""
    global encodes
    try:
        header = _header(source, job.key[2], tokeniser.vocab_size)  # taken before the text is read
        path.parent.mkdir(exist_ok=True)
        encodes += 1
        started = time.monotonic()
        if tokeniser_type == "bpe":
            # The child reads the text and reports its length; it is not held here as well.
            ids = _encode_in_child(job, tokeniser, source, path.with_name(f".{path.name}.ids.tmp"))
        else:
            text = source.read_bytes().decode("utf-8")
            job.total = len(text)
            _publish(job)
            ids = _encode_here(job, tokeniser, text)
            del text
        logger.info("Encoded %s (%d tokens) in %.1f s", source, len(ids), time.monotonic() - started)
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            torch.save({"header": {**header, "tokens": len(ids)}, "ids": ids.to(torch.int32)}, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        job.result = ids
    except BaseException as error:  # noqa: BLE001 - handed to every waiter, who raises it
        job.error = error
    finally:
        with _jobs_lock:
            _jobs.pop(job.key, None)
        job.finished.set()
