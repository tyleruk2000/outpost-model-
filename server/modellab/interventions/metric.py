"""The arithmetic of activation patching: margins, restored shares, flips, differences.

Pure functions on numbers and tensors.

- The **margin** (logit difference) of a run is the clean answer's score minus the
  corrupted answer's score, both read at the prompt's last position.
- The **restored share** of a patched run is
  (margin(patched) - margin(corrupted)) / (margin(clean) - margin(corrupted)):
  0 means the patch changed nothing, 1 that the clean run's margin came back in full.
  It is passed on exactly as computed. Above 1, the patched run's margin is larger than
  the clean run's; below 0, it is further from the clean answer than the corrupted
  run's. Shares do not add up: patching two places together can restore more or less
  than their two shares added, so nothing here sums them.
"""

# [excerpt: restored_share]
from torch import Tensor


def margin(logits: Tensor, clean_answer: int, corrupted_answer: int) -> float:
    """The clean answer's score minus the corrupted answer's, from one run's
    last-position scores `logits` (V,)."""
    return float(logits[clean_answer] - logits[corrupted_answer])


def margins(logits: Tensor, clean_answer: int, corrupted_answer: int) -> list[float]:
    """`margin` for each row of a batch of last-position scores (B, V)."""
    return (logits[:, clean_answer] - logits[:, corrupted_answer]).tolist()


def restored_share(patched: float, *, clean: float, corrupted: float) -> float:
    """How much of the clean margin a patched run brings back, unclamped.

    Raises ValueError when the two runs' margins are equal: there is nothing to
    restore. (The pair checks refuse a pair long before that, when the gap is under
    the lesson's threshold; see `pairs.py`.)
    """
    gap = clean - corrupted
    if gap == 0:
        raise ValueError("The clean and corrupted margins are equal, so there is nothing to restore.")
    return (patched - corrupted) / gap


def flips(logits: Tensor, clean_answer: int) -> list[bool]:
    """For each row of last-position scores (B, V), whether its top token is the clean answer."""
    return (logits.argmax(dim=-1) == clean_answer).tolist()


def relative_difference(clean: Tensor, corrupted: Tensor) -> float | None:
    """||clean - corrupted|| / ||clean|| over the whole tensor (a vector, or a (T, D)
    slice, where it is the Frobenius norm); None ("undefined") when ||clean|| is 0."""
    size = float(clean.double().norm())
    if size == 0:
        return None
    return float((clean.double() - corrupted.double()).norm()) / size


# [/excerpt]
