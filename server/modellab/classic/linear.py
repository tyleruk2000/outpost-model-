"""Least-squares linear regression: the straight-line fit, for predicting a number.

The model predicts y ≈ b + w₁x₁ + w₂x₂. Least squares chooses b and the weights that
make the sum of squared misses (residuals) as small as possible. Setting the
gradient of that sum to zero gives the *normal equations*, (XᵀX) w = Xᵀy, where X is
the table with a column of ones in front for the bias. With two features that is
three equations in three unknowns, solved exactly here.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearModel:
    """The fitted bias and weights, in the units of the target per unit of each feature."""

    bias: float
    weights: np.ndarray  # (F,)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """b + Σ wⱼ xⱼ for every row. (R, F) to (R,)."""
        return self.bias + np.asarray(features, dtype=np.float64) @ self.weights


# [excerpt: classic_linear]
def fit_least_squares(features: np.ndarray, target: np.ndarray) -> LinearModel:
    """Solve the normal equations (XᵀX) w = Xᵀy for the bias and weights."""
    features = np.asarray(features, dtype=np.float64)  # (R, F)
    target = np.asarray(target, dtype=np.float64)  # (R,)
    x = np.column_stack([np.ones(len(target)), features])  # (R, F + 1) the ones column carries the bias
    # A column that is a copy of another (or of the ones column: a feature that never
    # changes) leaves no single best answer. The rank counts the independent columns;
    # with rounding, an exactly repeated column might not make `solve` fail, so check.
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise np.linalg.LinAlgError("The feature columns are not independent.")
    gram = x.T @ x  # (F + 1, F + 1)
    moment = x.T @ target  # (F + 1,)
    # np.linalg.solve does Gaussian elimination on this small square system.
    solution = np.linalg.solve(gram, moment)  # (F + 1,)
    return LinearModel(float(solution[0]), solution[1:])
# [/excerpt]
