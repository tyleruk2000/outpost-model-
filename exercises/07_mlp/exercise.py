"""Give each token a small network of its own, with shared weights."""

from torch import Tensor, nn


def mlp(x: Tensor, fc: nn.Linear, proj: nn.Linear) -> Tensor:
    """Transform each token of x (B, T, C) independently, returning (B, T, C).

    Use the supplied fc layer to widen each vector from C to 4C, apply the
    exact GELU function to each number, then use proj to bring 4C back to C.
    Return this update so a block can add it to its stream.
    """
    raise NotImplementedError("Widen each token, apply GELU and project back to its width.")
