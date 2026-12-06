"""Gradient boosting with small regression trees, for a yes-or-no answer.

Start every row at the same score: the log-odds of the training share of "yes".
Then, round after round, fit a small tree to what is still wrong and add a fraction
of its answer to every row's score. "What is still wrong" is the negative gradient
of the log loss with respect to each row's score, which is simply answer − chance:
each tree pushes up the rows that were too doubtful and down the ones too sure.
This is Friedman's gradient boosting (2001) for the binomial log loss; the number in
each leaf is his one-step Newton estimate, Σ(answer − chance) / Σ chance × (1 − chance),
which is also what scikit-learn's GradientBoostingClassifier uses.
"""

from dataclasses import dataclass

import numpy as np

from modellab.classic.logistic import log_loss_from_scores, sigmoid
from modellab.classic.tree import Node, fit_regression_tree, leaf_of

# Each tree's answer is shrunk by this much before it is added. scikit-learn's
# default; smaller steps need more rounds but overfit later.
LEARNING_RATE = 0.1
MAX_ROUNDS = 200
MAX_DEPTH = 4


@dataclass(frozen=True)
class BoostedModel:
    """The starting score, the trees in order, and the log loss after each round.

    `train_losses[0]` and `held_losses[0]` are before any tree; entry k is after k trees.
    """

    base_score: float
    learning_rate: float
    trees: list[list[Node]]
    train_losses: list[float]
    held_losses: list[float]

    def scores(self, features: np.ndarray, rounds: int | None = None) -> np.ndarray:
        """Each row's score after the first `rounds` trees (all of them by default)."""
        features = np.asarray(features, dtype=np.float64)  # (R, F)
        score = np.full(len(features), self.base_score)  # (R,)
        for nodes in self.trees[:rounds]:
            values = np.array([n.value for n in nodes])  # (M,)
            score += self.learning_rate * values[leaf_of(nodes, features)]
        return score


# [excerpt: classic_boosting]
def fit_boosting(features: np.ndarray, target: np.ndarray, held_features: np.ndarray, held_target: np.ndarray,
                 *, rounds: int, max_depth: int, learning_rate: float = LEARNING_RATE,
                 check_stop=lambda: None) -> BoostedModel:
    """Add `rounds` trees of depth `max_depth`, measuring both log losses after each."""
    features = np.asarray(features, dtype=np.float64)  # (R, F)
    target = np.asarray(target, dtype=np.float64)  # (R,)
    held_features = np.asarray(held_features, dtype=np.float64)  # (H, F)
    share = float(np.clip(target.mean(), 1e-6, 1 - 1e-6))  # kept off 0 and 1 so the log is finite
    base = float(np.log(share / (1 - share)))  # the log-odds every row starts from
    score = np.full(len(target), base)  # (R,)
    held_score = np.full(len(held_features), base)  # (H,)
    trees: list[list[Node]] = []
    train_losses = [log_loss_from_scores(score, target)]
    held_losses = [log_loss_from_scores(held_score, held_target)]
    for _ in range(rounds):
        check_stop()
        chance = sigmoid(score)  # (R,)
        residual = target - chance  # (R,) the negative gradient of the log loss

        def newton_step(rows, chance=chance, residual=residual):
            # One Newton step for the rows in this leaf: the summed gradient over the
            # summed curvature. A leaf of rows already certain has no curvature; it
            # gets no change rather than a division by zero.
            curvature = float((chance[rows] * (1 - chance[rows])).sum())
            return float(residual[rows].sum()) / curvature if curvature > 1e-150 else 0.0

        nodes = fit_regression_tree(features, residual, max_depth, newton_step)
        values = np.array([n.value for n in nodes])  # (M,)
        score += learning_rate * values[leaf_of(nodes, features)]
        held_score += learning_rate * values[leaf_of(nodes, held_features)]
        trees.append(nodes)
        train_losses.append(log_loss_from_scores(score, target))
        held_losses.append(log_loss_from_scores(held_score, held_target))
    return BoostedModel(base, learning_rate, trees, train_losses, held_losses)
# [/excerpt]
