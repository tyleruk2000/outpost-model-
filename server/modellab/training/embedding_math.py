"""Pure CPU FP32 contrastive arithmetic for both embedding trainers."""

from dataclasses import dataclass

import torch
from torch import Tensor


class InvalidContrastiveBatch(ValueError):
    """The score shape, masks or temperature cannot define the objective."""


class NonfiniteContrastiveScores(ValueError):
    """The training scores overflowed or contain an invalid value."""


@dataclass(frozen=True)
class ContrastiveLoss:
    """Measured loss and probabilities over the same masked score rows."""

    allowed_logsumexp: Tensor
    positive_logsumexp: Tensor
    probabilities: Tensor
    positive_mass: Tensor
    per_query: Tensor
    mean: Tensor


def masked_contrastive_loss(cosine: Tensor, positive_mask: Tensor, allowed_mask: Tensor, *,
                            temperature: float) -> ContrastiveLoss:
    """Measure the negative log probability mass on all known positives in each row."""
    if type(temperature) not in (float, int) or not 0.05 <= temperature <= 1:
        raise InvalidContrastiveBatch("Temperature must be between 0.05 and 1.")
    if (cosine.ndim != 2 or not all(cosine.shape)
            or positive_mask.shape != cosine.shape or allowed_mask.shape != cosine.shape
            or positive_mask.dtype != torch.bool or allowed_mask.dtype != torch.bool
            or cosine.dtype != torch.float32 or any(t.device.type != "cpu" for t in (cosine, positive_mask, allowed_mask))
            or (positive_mask & ~allowed_mask).any()
            or not positive_mask.any(dim=1).all()
            or not (allowed_mask & ~positive_mask).any(dim=1).all()):
        raise InvalidContrastiveBatch("Every score row needs a known positive and a reviewed negative.")

    logits = cosine / temperature  # (B, P)
    if not torch.isfinite(logits).all():
        raise NonfiniteContrastiveScores("The training score matrix contains non-finite values.")
    allowed_logits = logits.masked_fill(~allowed_mask, -torch.inf)  # (B, P)
    positive_logits = logits.masked_fill(~positive_mask, -torch.inf)  # (B, P)
    # Excluded scores contribute neither probability nor gradient. A known
    # positive counts in both sums, so lowering the loss favours the whole set.
    allowed = torch.logsumexp(allowed_logits, dim=1)  # (B,)
    known = torch.logsumexp(positive_logits, dim=1)  # (B,)
    per_query = allowed - known  # (B,)
    probabilities = torch.softmax(allowed_logits, dim=1)  # (B, P)
    positive_mass = probabilities.masked_fill(~positive_mask, 0.0).sum(dim=1)  # (B,)
    return ContrastiveLoss(allowed, known, probabilities, positive_mass, per_query, per_query.mean())
