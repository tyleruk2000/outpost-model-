"""Exercise 4. Compute one head's attention weights and gathered values."""

from collections.abc import Callable
import math

import torch
from torch import Tensor


def attention_head(
    q: Tensor, k: Tensor, v: Tensor, mask: Callable[[Tensor], Tensor] | None = None
) -> tuple[Tensor, Tensor]:
    """Return (output, weights) for one attention head, keeping gradients for training.

    Each input has shape (B, T, D) for B sequences, T tokens and head width D.
    In each sequence, compare every query with every key by their dot product
    divided by the square root of D. If supplied, mask(scores) returns a
    (B, T, T) score tensor with forbidden entries set to minus infinity.
    Without a mask, every key is visible.

    Take softmax over keys to get weights (B, T, T), with rows summing to one.
    The output (B, T, D) contains one weighted sum of values per query.
    """
    raise NotImplementedError("Compute scaled dot-product attention in exercise 04.")
