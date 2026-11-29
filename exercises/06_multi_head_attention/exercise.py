"""Run several attention heads side by side, then mix what they gathered."""

from collections.abc import Callable

from torch import Tensor, nn


def multi_head_attention(
    x: Tensor, qkv: nn.Linear, proj: nn.Linear, n_heads: int,
    head: Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]],
) -> Tensor:
    """Return an attention update of shape (B, T, C) for stream x of that shape.

    qkv maps C to 3C in query, key, value order. Each of those three groups
    has n_heads adjacent chunks of width D = C // n_heads (C is divisible by n_heads).
    Give each head's (B, T, D) queries, keys and values to the supplied head.
    It returns gathered values (B, T, D) and weights (B, T, T). Join the
    gathered values in head order and apply proj, which maps C back to C.
    """
    raise NotImplementedError("Split the projections by head, gather values and mix the heads.")
