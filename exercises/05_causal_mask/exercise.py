"""Stop attention from reading the token it is learning to predict."""

from torch import Tensor


def causal_mask(scores: Tensor) -> Tensor:
    """Mask a floating-point tensor of attention scores of shape (..., T, T).

    The last two axes are query position i and key position j. Keep the input
    score where j <= i and put minus infinity where j > i. Return scores with
    the same shape, ready for a softmax over the keys.
    """
    raise NotImplementedError("Keep the scores for the current and earlier positions.")
