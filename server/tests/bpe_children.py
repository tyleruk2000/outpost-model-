"""Trainers for byte-pair tokeniser tests to hand the training child in place of
`BPETokeniser.train`. A module of its own, light to import: the child imports it by name."""

import os
import time
from pathlib import Path

from modellab.tokenisers.bpe import BPETokeniser


def broken_train(text, vocab_size, on_merge):
    raise RuntimeError("out of bytes")


def dying_train(text, vocab_size, on_merge):
    os._exit(3)  # as if the operating system had killed it


def busy_train(text, vocab_size, on_merge):
    """Count in pure Python, holding this interpreter's GIL as byte-pair training does,
    until the test makes the file `release` in MODELLAB_TEST_BUSY_DIR; then train."""
    folder = Path(os.environ["MODELLAB_TEST_BUSY_DIR"])
    (folder / "pid").write_text(str(os.getpid()))
    deadline = time.monotonic() + 60
    counted = 0
    while not (folder / "release").exists() and time.monotonic() < deadline:
        for _ in range(100_000):
            counted += 1
    return BPETokeniser.train(text, vocab_size, on_merge=on_merge)
