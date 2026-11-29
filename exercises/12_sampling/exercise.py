import torch
from torch import Tensor


def sample_token(
    logits: Tensor, temperature: float, top_k: int | None, generator: torch.Generator
) -> int:
    """Draw one next-token id from a single position's CPU scores (V,).

    Keep the top k scores (None, 0 or k >= V keeps all). For non-negative
    temperatures below 0.0001, return an id with the highest score. Otherwise
    divide the kept scores by temperature, apply softmax and draw one id in
    proportion to its probability using the supplied CPU generator.
    """
    raise NotImplementedError("Adjust the scores and draw a next-token id.")
