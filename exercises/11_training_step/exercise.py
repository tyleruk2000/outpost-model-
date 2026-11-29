from collections.abc import Callable

import torch
from torch import Tensor, nn


def training_step(
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
) -> float:
    """Update the model once and return this batch's loss before the update.

    Clear old gradients. The model turns input ids (B, T) into raw scores
    (B, T, V). Pass these and the aligned target ids (B, T) to loss_fn, which
    returns a scalar tensor. Backpropagate it, take one step with the supplied
    optimiser at its current learning rate and return the loss as a float.
    """
    raise NotImplementedError("Use this batch's loss to update the model once.")
