"""Logistic regression, fitted by gradient descent, written out step by step.

The model gives each feature column a weight. For one row it adds up weight × value
for every column, plus a bias: that sum is the row's *score* (also called its logit).
The sigmoid squashes any score into a chance between 0 and 1. Training lowers the
log loss, the same quantity the GPT's cross-entropy measures when only two outcomes
are possible, by moving each weight a little against its gradient, many times.
"""

from dataclasses import dataclass

import numpy as np

# A full pass over every training row per step, so the loss curve is smooth and every
# run on the same table gives the same weights.
STEPS = 400
# The features are standardised (below), so a step of 1.0 is stable here; plain
# gradient descent on raw counts would need a much smaller step for the long column.
LEARNING_RATE = 1.0


def sigmoid(score: np.ndarray) -> np.ndarray:
    """1 / (1 + e^(−score)), computed without overflow for large negative scores."""
    score = np.asarray(score, dtype=np.float64)
    # exp of a large positive number overflows; for negative scores use the equal form
    # e^score / (1 + e^score), whose exponent is then never positive.
    positive = score >= 0
    out = np.empty_like(score)
    out[positive] = 1.0 / (1.0 + np.exp(-score[positive]))
    e = np.exp(score[~positive])
    out[~positive] = e / (1.0 + e)
    return out


def log_loss_from_scores(score: np.ndarray, target: np.ndarray) -> float:
    """Mean binary log loss in nats, from scores (logits) rather than chances.

    −[y ln p + (1 − y) ln(1 − p)] with p = sigmoid(score) simplifies to
    ln(1 + e^score) − y × score. Working from the score keeps a very confident wrong
    answer finite instead of taking the log of a chance that rounded to zero.
    """
    score = np.asarray(score, dtype=np.float64)  # (R,)
    return float(np.mean(np.logaddexp(0.0, score) - target * score))


@dataclass(frozen=True)
class LogisticModel:
    """A fitted model: how to standardise each column, the weights and the loss curve.

    `weights` multiply the *standardised* columns, so their sizes can be compared:
    each says how much one standard deviation of that column moves the score.
    """

    mean: np.ndarray  # (F,) each column's training mean
    scale: np.ndarray  # (F,) each column's training standard deviation (1 where constant)
    weights: np.ndarray  # (F,)
    bias: float
    losses: list[float]  # training log loss before step 1 and after every step

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Each row's score: bias + Σ weight × standardised value. (R, F) to (R,)."""
        standard = (features - self.mean) / self.scale  # (R, F)
        return self.bias + standard @ self.weights  # (R,)

    def chances(self, features: np.ndarray) -> np.ndarray:
        """Each row's chance that the next piece starts a word. (R, F) to (R,)."""
        return sigmoid(self.scores(features))


# [excerpt: classic_logistic]
def fit_logistic(features: np.ndarray, target: np.ndarray, *, steps: int = STEPS,
                 learning_rate: float = LEARNING_RATE) -> LogisticModel:
    """Fit weights and a bias by full-batch gradient descent on the mean log loss."""
    features = np.asarray(features, dtype=np.float64)  # (R, F)
    target = np.asarray(target, dtype=np.float64)  # (R,)
    # Standardise: subtract each column's mean and divide by its spread. Columns then
    # sit on the same scale, so one learning rate suits them all and the weights can
    # be compared with each other. A constant column has no spread; dividing by 1
    # leaves it at zero, where it cannot affect the score.
    mean = features.mean(axis=0)  # (F,)
    scale = features.std(axis=0)  # (F,)
    scale = np.where(scale > 0, scale, 1.0)
    standard = (features - mean) / scale  # (R, F)
    rows = len(target)
    weights = np.zeros(features.shape[1])  # (F,) start from "no opinion": every chance 0.5
    bias = 0.0
    losses = [log_loss_from_scores(np.zeros(rows), target)]  # ln 2 before any step
    for _ in range(steps):
        chance = sigmoid(bias + standard @ weights)  # (R,)
        # The gradient of the mean log loss with respect to a row's score is simply
        # (chance − answer): too high a chance for a "no" pushes the score down.
        error = chance - target  # (R,)
        weights -= learning_rate * (standard.T @ error) / rows  # (F,)
        bias -= learning_rate * float(error.mean())
        losses.append(log_loss_from_scores(bias + standard @ weights, target))
    return LogisticModel(mean, scale, weights, bias, losses)
# [/excerpt]
