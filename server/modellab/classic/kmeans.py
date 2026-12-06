"""k-means clustering: group rows so each is close to its group's centre.

Choose k starting centres, then repeat two steps until nothing moves: give every row
to its nearest centre, and move every centre to the average of the rows it was given.
Each pass can only lower the *inertia*, the sum of squared distances from rows to
their centres, so the loop always settles, though not always at the best grouping
possible. The starting centres are chosen by k-means++ (Arthur and Vassilvitskii,
2007): the first at random, each next one with chance proportional to its squared
distance from the centres already chosen, so they start spread out.
"""

from dataclasses import dataclass

import numpy as np

MAX_ITERATIONS = 100
MAX_K = 12


def squared_distances(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Squared distance from every row to every centre. (V, C), (K, C) to (V, K)."""
    # |a − b|² = |a|² − 2 a·b + |b|², which needs one matrix product instead of a
    # (V, K, C) array of differences; tiny negatives from rounding are clipped to 0.
    d = (points**2).sum(axis=1)[:, None] - 2 * points @ centres.T + (centres**2).sum(axis=1)[None, :]  # (V, K)
    return np.maximum(d, 0.0)


def plus_plus(points: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k starting centres chosen by k-means++ with a seeded generator. (V, C) to (K, C)."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(points)))]
    nearest = squared_distances(points, points[chosen])[:, 0]  # (V,)
    for _ in range(1, k):
        total = nearest.sum()
        # All rows already sit on a centre: any further choice is as good as another.
        pick = int(rng.integers(len(points))) if total <= 0 else int(rng.choice(len(points), p=nearest / total))
        chosen.append(pick)
        nearest = np.minimum(nearest, squared_distances(points, points[[pick]])[:, 0])
    return points[chosen].copy()  # (K, C)


@dataclass(frozen=True)
class Clustering:
    """Where k-means settled: the centres, each row's cluster and the inertia."""

    centres: np.ndarray  # (K, C)
    labels: np.ndarray  # (V,)
    inertia: float
    iterations: int
    initial: np.ndarray  # (K, C) the k-means++ starting centres, to repeat the run elsewhere


# [excerpt: classic_kmeans]
def fit_kmeans(points: np.ndarray, k: int, *, seed: int = 0, max_iterations: int = MAX_ITERATIONS,
               initial: np.ndarray | None = None) -> Clustering:
    """Lloyd's algorithm from k-means++ starting centres (or the `initial` ones given)."""
    points = np.asarray(points, dtype=np.float64)  # (V, C)
    if not 1 <= k <= len(points):
        raise ValueError("k must be between 1 and the number of rows.")
    start = plus_plus(points, k, seed) if initial is None else np.asarray(initial, dtype=np.float64)
    centres = start.copy()  # (K, C)
    labels = np.full(len(points), -1)
    for iteration in range(1, max_iterations + 1):
        distance = squared_distances(points, centres)  # (V, K)
        new_labels = distance.argmin(axis=1)  # (V,) the nearest centre; ties go to the lower number
        if np.array_equal(new_labels, labels):
            break  # nobody changed group, so no centre will move either
        labels = new_labels
        for j in range(k):
            members = points[labels == j]  # (n_j, C)
            if len(members):
                centres[j] = members.mean(axis=0)
            else:
                # An empty group: move its centre to the row farthest from its own
                # centre, so all k groups stay in use.
                far = int(distance[np.arange(len(points)), labels].argmax())
                centres[j] = points[far]
    inertia = float(squared_distances(points, centres)[np.arange(len(points)), labels].sum())
    return Clustering(centres, labels, inertia, iteration, start)
# [/excerpt]
