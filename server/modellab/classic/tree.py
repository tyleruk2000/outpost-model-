"""A decision tree, grown greedily one split at a time (the CART way), in NumPy.

A tree asks a question about one column ("is the previous piece's length at most
2.5?"), sends each row left (yes) or right (no), and asks another question on each
side, until it reaches the depth limit or a side holds only one kind of answer. The
last boxes are *leaves*; a row's prediction is read from the leaf it lands in.

Two kinds of tree share the same split search:

- a **classification tree** (`fit_tree`) for the yes-or-no answer, choosing at each
  box the split that most lowers the training log loss of the two sides;
- a **regression tree** (`fit_regression_tree`) for the numbers gradient boosting
  needs, choosing the split that most lowers the squared error.
"""

from dataclasses import dataclass

import numpy as np

MAX_DEPTH = 6
# A gain this small is rounding, not a better split.
_TINY = 1e-12


@dataclass
class Node:
    """One box of a tree.

    `rows` training rows reached it and `positives` of them had the answer 1 (for a
    regression tree, `positives` is unused and `value` is the leaf's number). A split
    box sends rows with `features[:, feature] <= threshold` to `left`, the rest to
    `right`; a leaf has `feature` None.
    """

    index: int
    depth: int
    rows: int
    positives: float
    value: float
    feature: int | None = None
    threshold: float | None = None
    left: int | None = None
    right: int | None = None
    gain: float = 0.0


def _entropy(positives: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Total log loss (nats) of predicting each side's own share: rows × H(share)."""
    share = np.divide(positives, rows, out=np.zeros_like(positives), where=rows > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(share > 0, share * np.log(share), 0.0)
              + np.where(share < 1, (1 - share) * np.log(1 - share), 0.0))
    return rows * h


# [excerpt: classic_split]
def candidate_splits(column: np.ndarray, *sums: np.ndarray):
    """Every way to cut one column in two, with running totals for the left side.

    Sorting the distinct values u₁ < u₂ < … gives one candidate cut between each
    neighbouring pair, at their midpoint (as scikit-learn does). For each `sums`
    array (one value per row) the left side's total at each cut is a running sum over
    the sorted values, so every cut is scored in one pass instead of one per cut.
    Returns (thresholds (S,), left row counts (S,), [left totals (S,) for each sum]).
    """
    values, which = np.unique(column, return_inverse=True)  # (U,), (R,)
    if len(values) < 2:
        return np.empty(0), np.empty(0), [np.empty(0) for _ in sums]
    counts = np.bincount(which, minlength=len(values)).astype(np.float64)  # (U,) rows per value
    thresholds = (values[:-1] + values[1:]) / 2  # (S,) with S = U − 1
    left_rows = np.cumsum(counts)[:-1]  # (S,)
    left_sums = [np.cumsum(np.bincount(which, weights=s, minlength=len(values)))[:-1] for s in sums]
    return thresholds, left_rows, left_sums
# [/excerpt]


def _best_classification_split(features, target):
    """(feature, threshold, gain) of the split that most lowers the log loss, or None."""
    rows = float(len(target))
    positives = float(target.sum())
    before = float(_entropy(np.array([positives]), np.array([rows]))[0])
    best = None
    for f in range(features.shape[1]):
        thresholds, left_rows, (left_pos,) = candidate_splits(features[:, f], target)
        if not len(thresholds):
            continue
        after = _entropy(left_pos, left_rows) + _entropy(positives - left_pos, rows - left_rows)  # (S,)
        k = int(np.argmin(after))  # the first of equals, so ties go to the lowest cut
        gain = before - float(after[k])
        # Strictly greater: of two equal gains the earlier column is kept.
        if gain > _TINY and (best is None or gain > best[2] + _TINY):
            best = (f, float(thresholds[k]), gain)
    return best


def _best_regression_split(features, residual):
    """(feature, threshold, gain) of the split that most lowers the squared error, or None.

    For a side with n rows summing to S, the squared error around its mean is
    Σr² − S²/n; Σr² is the same whichever cut is made, so the best cut is the one with
    the largest S_left²/n_left + S_right²/n_right.
    """
    rows = float(len(residual))
    total = float(residual.sum())
    before = total * total / rows
    best = None
    for f in range(features.shape[1]):
        thresholds, left_rows, (left_sum,) = candidate_splits(features[:, f], residual)
        if not len(thresholds):
            continue
        right_sum = total - left_sum
        score = left_sum**2 / left_rows + right_sum**2 / (rows - left_rows)  # (S,)
        k = int(np.argmax(score))
        gain = float(score[k]) - before
        if gain > _TINY and (best is None or gain > best[2] + _TINY):
            best = (f, float(thresholds[k]), gain)
    return best


def _grow(features, target, max_depth, best_split, leaf_value):
    """Grow a tree breadth-first; return its nodes in the order they were made."""
    nodes: list[Node] = []
    queue = [(np.arange(len(target)), 0)]  # (rows reaching a box, its depth)
    while queue:
        rows, depth = queue.pop(0)
        node = Node(index=len(nodes), depth=depth, rows=len(rows), positives=float(target[rows].sum()),
                    value=leaf_value(rows))
        nodes.append(node)
        split = best_split(features[rows], target[rows]) if depth < max_depth and len(rows) > 1 else None
        if split is None:
            continue
        node.feature, node.threshold, node.gain = split
        goes_left = features[rows, node.feature] <= node.threshold  # (rows,)
        # The children are made later in the queue; their indexes are known now
        # because every box is appended in the order it leaves the queue.
        node.left = len(nodes) + len(queue)
        node.right = node.left + 1
        queue.append((rows[goes_left], depth + 1))
        queue.append((rows[~goes_left], depth + 1))
    return nodes


# [excerpt: classic_tree]
def fit_tree(features: np.ndarray, target: np.ndarray, max_depth: int) -> list[Node]:
    """A classification tree: each split is the one that most lowers the log loss.

    A leaf's chance is (positives + 1) / (rows + 2): one imagined "yes" and one
    imagined "no" are added, as the N-gram lab adds a smoothing amount to its counts,
    so a leaf that saw only "no" never says a "yes" is impossible (which would make
    the held-back log loss infinite).
    """
    features = np.asarray(features, dtype=np.float64)  # (R, F)
    target = np.asarray(target, dtype=np.float64)  # (R,)
    return _grow(features, target, max_depth, _best_classification_split,
                 lambda rows: (float(target[rows].sum()) + 1) / (len(rows) + 2))
# [/excerpt]


def fit_regression_tree(features: np.ndarray, residual: np.ndarray, max_depth: int, leaf_value) -> list[Node]:
    """A regression tree on `residual`; `leaf_value(rows)` sets each box's number."""
    return _grow(np.asarray(features, dtype=np.float64), np.asarray(residual, dtype=np.float64),
                 max_depth, _best_regression_split, leaf_value)


def leaf_of(nodes: list[Node], features: np.ndarray) -> np.ndarray:
    """The index of the leaf each row lands in. (R, F) to (R,)."""
    where = np.zeros(len(features), dtype=np.int64)  # (R,) every row starts at the root
    for node in nodes:  # parents always come before their children
        if node.feature is None:
            continue
        here = where == node.index
        left = features[:, node.feature] <= node.threshold
        where[here & left] = node.left
        where[here & ~left] = node.right
    return where


def predict(nodes: list[Node], features: np.ndarray) -> np.ndarray:
    """Each row's leaf value: a chance for a classification tree. (R, F) to (R,)."""
    values = np.array([node.value for node in nodes])  # (M,)
    return values[leaf_of(nodes, np.asarray(features, dtype=np.float64))]


def path(nodes: list[Node], row: np.ndarray) -> list[int]:
    """The boxes one row passes through, root first, ending at its leaf."""
    at = [0]
    node = nodes[0]
    while node.feature is not None:
        node = nodes[node.left if row[node.feature] <= node.threshold else node.right]
        at.append(node.index)
    return at


def describe(nodes: list[Node]) -> list[dict]:
    """The tree as plain numbers for the screen."""
    return [{"index": n.index, "depth": n.depth, "rows": n.rows, "positives": n.positives, "value": n.value,
             "feature": n.feature, "threshold": n.threshold, "left": n.left, "right": n.right, "gain": n.gain}
            for n in nodes]
