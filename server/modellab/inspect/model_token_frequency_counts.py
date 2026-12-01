"""Count each ID of a bounded, already verified and immutable token stream."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from modellab.datasets.input_evidence import CHUNK_IDS, mismatch
from modellab.errors import LabError
from modellab.ngram.limits import MAX_VOCAB

MAX_IDS = 8 * 1024**2


@dataclass(frozen=True)
class FrequencyCounts:
    """Exact split length and one integer count per frozen vocabulary ID."""

    observed_ids: int
    counts: tuple[int, ...]


def count_verified_ids(
    chunks: Iterable[NDArray], *, vocab_size: int, expected_tokens: int,
    check_stop: Callable[[], None] = lambda: None,
    progress: Callable[[int, int], None] = lambda _done, _total: None,
) -> FrequencyCounts:
    """Exhaust every supplied chunk before returning its count vector."""
    if not (type(vocab_size) is int and 0 < vocab_size <= MAX_VOCAB and
            type(expected_tokens) is int and 0 <= expected_tokens <= MAX_IDS):
        raise LabError("token_frequency_limit", "The recorded split exceeds this token count's limits.",
                       "Choose a save with a smaller recorded split or vocabulary.", status=413)
    observed = 0
    counts = np.zeros(vocab_size, dtype=np.int64)
    check_stop()
    for values in chunks:
        if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in "iu":
            raise mismatch("Expected a one-dimensional stream of integer token IDs.")
        if values.size > CHUNK_IDS or observed + values.size > expected_tokens:
            raise mismatch("The opened ID stream exceeds its recorded scope.")
        if values.size:
            if int(values.min()) < 0 or int(values.max()) >= vocab_size:
                raise mismatch("A stored token ID is outside the frozen vocabulary.")
            counts += np.bincount(values.astype(np.int64, copy=False), minlength=vocab_size)
            observed += values.size
            progress(observed, expected_tokens)
        check_stop()
    if observed != expected_tokens or int(counts.sum()) != observed:
        raise mismatch("The counted IDs differ from the recorded split length.")
    return FrequencyCounts(observed, tuple(counts.tolist()))
