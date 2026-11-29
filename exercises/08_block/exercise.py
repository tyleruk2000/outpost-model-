"""Build one transformer block from two residual additions."""

from collections.abc import Callable

from torch import Tensor


def block(
    x: Tensor, norm1: Callable[[Tensor], Tensor], attention: Callable[[Tensor], Tensor],
    norm2: Callable[[Tensor], Tensor], feed_forward: Callable[[Tensor], Tensor],
) -> Tensor:
    """Update the stream x (B, T, C), returning the same shape.

    Each supplied function takes one tensor and preserves its shape. Give
    attention the stream normalised by norm1. Add its output to the original
    stream. Give feed_forward that updated stream normalised by norm2. Add its
    output to the updated stream and return the result.
    """
    raise NotImplementedError("Normalise before each branch and add both updates to the stream.")
