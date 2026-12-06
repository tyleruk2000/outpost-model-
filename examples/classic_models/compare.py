"""Fit the lab's hand-written classic models and scikit-learn's on the same table, and compare.

Run from this folder, after `uv sync` (which downloads scikit-learn; the lab itself
never needs it):

    uv run python compare.py [path/to/text.txt]

With no path it uses the lab's README. The text is read one character per piece (a
character tokeniser), the first 90% becomes the training rows and the next 128
positions the held-back rows, as on the Classic models screen. It prints each pair of
results (held-back log loss, leaf shares, inertia or intercept) and how far apart they are.
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))

from modellab.classic import boosting, kmeans, linear, logistic, scoring, table, tree  # noqa: E402

HELD = 128


def tables(text: str):
    """(train, held) tables from `text`, one character per piece."""
    pieces = sorted(set(text))
    ids = np.array([pieces.index(c) for c in text])
    facts = table.piece_facts(pieces)
    cut = int(len(ids) * 0.9)
    train = table.build_table(ids[:cut], facts, min(cut - 1, 50_000))
    held = table.build_table(ids[cut:], facts, min(HELD, len(ids) - cut - 1))
    return train, held


def compare(text: str) -> dict:
    """Each model's held-back log loss, the lab's and scikit-learn's, and k-means and least squares results."""
    from sklearn.cluster import KMeans
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    train, held = tables(text)
    out = {}
    # Logistic regression: no penalty, as the lab's has none. The lab stops after 400
    # gradient steps; scikit-learn solves to convergence, so they agree only closely.
    lab = logistic.fit_logistic(train.features, train.target)
    standard = (train.features - lab.mean) / lab.scale
    ref = LogisticRegression(penalty=None, max_iter=10_000).fit(standard, train.target)
    ref_scores = ref.decision_function((held.features - lab.mean) / lab.scale)
    out["logistic"] = (scoring.score_metrics(lab.scores(held.features), held.target)["log_loss"],
                       scoring.score_metrics(ref_scores, held.target)["log_loss"])
    # Decision tree: the same criterion (entropy = log loss). Leaves differ on purpose
    # (the lab adds one yes and one no), so compare the raw training shares per row.
    nodes = tree.fit_tree(train.features, train.target, 3)
    raw = np.array([n.positives / n.rows for n in nodes])[tree.leaf_of(nodes, held.features)]
    ref_tree = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=0).fit(train.features, train.target)
    out["tree_share"] = (raw, ref_tree.predict_proba(held.features)[:, 1])
    # Gradient boosting: the same loss, learning rate, depth and Newton leaves.
    lab_boost = boosting.fit_boosting(train.features, train.target, held.features, held.target, rounds=50, max_depth=3)
    ref_boost = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=0)
    ref_boost.fit(train.features, train.target)
    out["boosting"] = (lab_boost.held_losses[-1],
                       scoring.score_metrics(ref_boost.decision_function(held.features), held.target)["log_loss"])
    # k-means from the lab's own starting centres, so both run Lloyd's algorithm from the same place.
    rng = np.random.default_rng(0)
    points = rng.normal(size=(200, 4))
    lab_k = kmeans.fit_kmeans(points, 4, seed=0)
    ref_k = KMeans(n_clusters=4, init=lab_k.initial, n_init=1, algorithm="lloyd").fit(points)
    out["kmeans_inertia"] = (lab_k.inertia, float(ref_k.inertia_))
    # Least squares on seeded random points around a known plane, y = 2 + 3a − b + noise.
    x = rng.normal(size=(100, 2))
    y = 2 + 3 * x[:, 0] - x[:, 1] + rng.normal(scale=0.1, size=100)
    out["least_squares_bias"] = (linear.fit_least_squares(x, y).bias, float(LinearRegression().fit(x, y).intercept_))
    return out


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "README.md"
    for name, (mine, theirs) in compare(source.read_text(encoding="utf-8")).items():
        gap = float(np.max(np.abs(np.asarray(mine) - np.asarray(theirs))))
        print(f"{name:20} lab {np.round(mine, 4) if np.ndim(mine) == 0 else '(per row)'}  "
              f"scikit-learn {np.round(theirs, 4) if np.ndim(theirs) == 0 else '(per row)'}  largest gap {gap:.2e}")
