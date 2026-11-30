"""Train a byte-pair tokeniser in a child process, so the server stays quick meanwhile.

Byte-pair training is plain Python counting (see `bpe.py`), and Python runs only one
thread of Python code at a time (the "global interpreter lock"). Trained on a thread of
the server, it took the server's Python for itself: on Outpost's guides that is about a
minute and a half during which a model run crawled and every request was slow. In a
process of its own it has its own interpreter and a CPU core of its own.

The child is started with "spawn" (a fresh Python, the same on macOS and Linux) and
imports only this module and `bpe.py`, never the web app. It sends its progress and its
result back through a queue; the parent's watcher thread (`tokenisers/store.py`) relays
them to the event bus and stores the tokeniser.
"""

import multiprocessing
from collections.abc import Callable
from multiprocessing.context import SpawnProcess
from queue import Queue

from modellab.errors import LabError
from modellab.tokenisers.bpe import BPETokeniser, Merge

# What the child runs to train: `BPETokeniser.train`, unless a test supplies another
# (a module-level function, so the child can import it by name).
Train = Callable[[str, int, Callable[[Merge], None]], BPETokeniser]


def _train(text: str, vocab_size: int, on_merge: Callable[[Merge], None]) -> BPETokeniser:
    """`BPETokeniser.train`, as a plain function the child can be handed."""
    return BPETokeniser.train(text, vocab_size, on_merge=on_merge)


def train_in_child(train: Train, text: str, vocab_size: int, progress_every: int, queue: Queue) -> None:
    """The child's whole job: train, and put messages on `queue` as it goes.

    Messages: `("progress", done)` every `progress_every` merges; then exactly one of
    `("ready", tokeniser_json)`, `("lab_error", code, message, hint)` or
    `("error", description)`.
    """

    def report(merge: Merge) -> None:
        done = merge["index"] + 1
        if done % progress_every == 0:
            queue.put(("progress", done))

    try:
        tokeniser = train(text, vocab_size, report)
        queue.put(("ready", tokeniser.to_json()))
    except LabError as error:
        queue.put(("lab_error", error.code, error.message, error.hint))
    except Exception as error:  # anything else is passed on as text for the parent to store
        queue.put(("error", f"{type(error).__name__}: {error}"))


def abandon_start(process: SpawnProcess | None, queue) -> None:
    """Release a startup attempt that did not hand its own child and queue to a watcher."""
    try:
        if process is not None and process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
    finally:
        queue.close()


def start(text: str, vocab_size: int, progress_every: int, train: Train = _train) -> tuple[SpawnProcess, Queue]:
    """Start a child training to `vocab_size` on `text`; returns it and its queue."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = None
    try:
        # A daemon: if the server itself dies, the child goes with it.
        process = context.Process(
            target=train_in_child,
            args=(train, text, vocab_size, progress_every, queue),
            name="modellab-bpe",
            daemon=True,
        )
        process.start()
    except BaseException:
        abandon_start(process, queue)
        raise
    return process, queue
