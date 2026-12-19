"""The classic models' arithmetic against values worked out by hand on small tables."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from modellab.classic import boosting, kmeans, linear, logistic, table, tree

# The authored 27-letter fixture: a character tokeniser's view of a short line.
TEXT = "the cat sat. a hat on a mat"
PIECES = sorted(set(TEXT))
IDS = np.array([PIECES.index(c) for c in TEXT])


def test_fixture_is_27_letters():
    assert len(TEXT) == 27 and len(IDS) == 27


def test_table_rows_match_the_text_by_hand():
    facts = table.piece_facts(PIECES)
    t = table.build_table(IDS, facts, 26)
    assert t.features.shape == (26, len(table.FEATURES))
    # Row 0 asks about position 1 ("h") after "t": no word start seen yet, so one piece so far.
    assert list(t.features[0]) == [1, 1, 0, 1, 0] and t.target[0] == 0
    # Position 3 is the space after "the": three pieces since the (missing) start, ends in a letter.
    assert list(t.features[2]) == [3, 1, 0, 1, 0] and t.target[2] == 1
    # Position 4 ("c") follows the space, which starts a word: since resets to 1.
    assert list(t.features[3]) == [1, 1, 1, 0, 0] and t.target[3] == 0
    # Position 12 (the space after "sat.") follows a full stop: punctuation column is 1.
    assert TEXT[11] == "." and list(t.features[11]) == [5, 1, 0, 0, 1] and t.target[11] == 1
    # Seven spaces in positions 1..26, so seven "yes" answers.
    assert t.target.sum() == TEXT[1:].count(" ") == 7
    assert list(t.positions[:3]) == [1, 2, 3]


def test_table_never_uses_the_piece_it_asks_about():
    facts = table.piece_facts(PIECES)
    changed = IDS.copy()
    changed[10] = PIECES.index("z") if "z" in PIECES else PIECES.index("q") if "q" in PIECES else PIECES.index("a")
    a = table.build_table(IDS, facts, 26)
    b = table.build_table(changed, facts, 26)
    # Row 9 asks about position 10; its features stop at position 9.
    assert np.array_equal(a.features[:10], b.features[:10])


def test_preview_carries_the_text():
    facts = table.piece_facts(PIECES)
    t = table.build_table(IDS, facts, 26)
    rows = table.preview(t, IDS, PIECES, 3)
    assert rows[0] == {"position": 1, "piece_before_that": None, "previous_piece": "t", "next_piece": "h",
                       "features": [1.0, 1.0, 0.0, 1.0, 0.0], "target": 0}
    assert rows[2]["piece_before_that"] == "h" and rows[2]["next_piece"] == " "


def test_starts_word():
    assert table.starts_word(" the") and table.starts_word("\n") and not table.starts_word("the")
    assert not table.starts_word("")


def test_sigmoid_and_log_loss_by_hand():
    assert logistic.sigmoid(np.array([0.0]))[0] == 0.5
    assert logistic.sigmoid(np.array([-800.0]))[0] == 0.0  # no overflow warning
    # One row, answer 1, score 0: −ln 0.5 = ln 2.
    assert logistic.log_loss_from_scores(np.array([0.0]), np.array([1.0])) == pytest.approx(math.log(2))
    # Score 2, answer 0: ln(1 + e²) − 0.
    assert logistic.log_loss_from_scores(np.array([2.0]), np.array([0.0])) == pytest.approx(math.log(1 + math.e**2))


def test_one_gradient_step_by_hand():
    x = np.array([[0.0], [2.0]])  # mean 1, spread 1, so standardised −1 and +1
    y = np.array([0.0, 1.0])
    model = logistic.fit_logistic(x, y, steps=1, learning_rate=1.0)
    # Chances start at 0.5; errors (0.5 − 0, 0.5 − 1) = (0.5, −0.5).
    # Weight gradient = (−1 × 0.5 + 1 × −0.5) / 2 = −0.5, so the weight becomes 0.5.
    assert model.weights[0] == pytest.approx(0.5) and model.bias == pytest.approx(0.0)
    assert model.losses[0] == pytest.approx(math.log(2))
    assert model.losses[1] == pytest.approx(math.log(1 + math.exp(-0.5)))
    assert list(model.mean) == [1.0] and list(model.scale) == [1.0]


def test_logistic_learns_the_fixture_and_loss_falls():
    t = table.build_table(IDS, table.piece_facts(PIECES), 26)
    model = logistic.fit_logistic(t.features, t.target)
    assert model.losses[-1] < model.losses[0] and all(b <= a + 1e-12 for a, b in zip(model.losses, model.losses[1:]))
    chances = model.chances(t.features)
    # Better than always answering "no" (19 of 26 right): a straight-line score cannot
    # tell "a" (a one-letter word) from the first letter of a longer one.
    assert ((chances > 0.5) == (t.target == 1)).sum() > 19


def test_a_constant_column_gets_no_weight():
    x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    model = logistic.fit_logistic(x, np.array([0.0, 0.0, 1.0]), steps=50)
    assert model.weights[1] == 0.0 and model.scale[1] == 1.0


def test_tree_split_by_hand():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    nodes = tree.fit_tree(x, y, max_depth=3)
    root = nodes[0]
    assert (root.feature, root.threshold) == (0, 2.5)
    # Before: 4 × ln 2 nats. After: both sides pure, 0 nats. The gain is all of it.
    assert root.gain == pytest.approx(4 * math.log(2))
    left, right = nodes[root.left], nodes[root.right]
    assert (left.rows, left.positives, right.rows, right.positives) == (2, 0, 2, 2)
    # Pure sides stop growing; their chances are (0 + 1) / (2 + 2) and (2 + 1) / (2 + 2).
    assert left.feature is None and left.value == pytest.approx(0.25) and right.value == pytest.approx(0.75)
    assert list(tree.predict(nodes, np.array([[0.0], [9.0]]))) == [0.25, 0.75]
    assert tree.path(nodes, np.array([3.0])) == [0, 2]


def test_tree_depth_limit_and_order():
    t = table.build_table(IDS, table.piece_facts(PIECES), 26)
    for depth in range(1, 4):
        nodes = tree.fit_tree(t.features, t.target, max_depth=depth)
        assert max(n.depth for n in nodes) <= depth
        for n in nodes:
            if n.feature is not None:
                assert nodes[n.left].rows + nodes[n.right].rows == n.rows
                assert nodes[n.left].depth == n.depth + 1


def test_boosting_first_round_by_hand():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0.0, 0.0, 0.0, 1.0])
    model = boosting.fit_boosting(x, y, x, y, rounds=1, max_depth=1, learning_rate=0.1)
    # Start: share 1/4, log-odds ln(1/3); every chance 0.25.
    assert model.base_score == pytest.approx(math.log(1 / 3))
    nodes = model.trees[0]
    # Residuals (−0.25, −0.25, −0.25, 0.75); best cut separates the last row (3.5).
    assert nodes[0].threshold == 3.5
    # Left leaf: Σr = −0.75, Σp(1 − p) = 3 × 0.1875 → −4/3. Right: 0.75 / 0.1875 = 4.
    assert nodes[nodes[0].left].value == pytest.approx(-4 / 3)
    assert nodes[nodes[0].right].value == pytest.approx(4.0)
    expected = model.base_score + 0.1 * np.array([-4 / 3, -4 / 3, -4 / 3, 4.0])
    assert np.allclose(model.scores(x), expected)
    assert model.train_losses[1] == pytest.approx(logistic.log_loss_from_scores(expected, y))
    assert model.train_losses[1] < model.train_losses[0] and model.held_losses == model.train_losses


def test_boosting_on_fixture_keeps_lowering_training_loss():
    t = table.build_table(IDS, table.piece_facts(PIECES), 26)
    model = boosting.fit_boosting(t.features, t.target, t.features[:5], t.target[:5], rounds=20, max_depth=2)
    assert len(model.trees) == 20 and len(model.train_losses) == 21
    assert model.train_losses[-1] < model.train_losses[0]
    assert np.allclose(model.scores(t.features, 0), model.base_score)


def test_kmeans_by_hand():
    points = np.array([[0.0], [1.0], [10.0], [11.0]])
    result = kmeans.fit_kmeans(points, 2, initial=np.array([[0.0], [11.0]]))
    assert sorted(result.centres[:, 0]) == [0.5, 10.5]
    # Each row is 0.5 from its centre: 4 × 0.25 = 1.
    assert result.inertia == pytest.approx(1.0)
    assert list(result.labels) == [0, 0, 1, 1]


def test_kmeans_plus_plus_is_seeded_and_never_worse_with_more_clusters_here():
    rng = np.random.default_rng(3)
    points = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    a = kmeans.fit_kmeans(points, 2, seed=7)
    b = kmeans.fit_kmeans(points, 2, seed=7)
    assert np.array_equal(a.labels, b.labels) and a.inertia == b.inertia
    assert len(set(a.labels[:20])) == 1 and a.labels[0] != a.labels[-1]
    assert kmeans.fit_kmeans(points, 1).inertia > a.inertia


def test_least_squares_recovers_an_exact_line():
    x = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 3.0], [3.0, 1.0]])
    y = 2 + 3 * x[:, 0] - 1 * x[:, 1]
    model = linear.fit_least_squares(x, y)
    assert model.bias == pytest.approx(2) and np.allclose(model.weights, [3, -1])
    assert np.allclose(model.predict(x), y)


def test_least_squares_by_hand_one_feature():
    # Points (0, 1), (1, 2), (2, 2): slope 0.5, intercept 7/6, from the normal equations
    # [[3, 3], [3, 5]] (b, w) = (5, 6).
    model = linear.fit_least_squares(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 2.0, 2.0]))
    assert model.bias == pytest.approx(7 / 6) and model.weights[0] == pytest.approx(0.5)


def test_the_standalone_example_can_import_the_scorers_without_pytorch():
    """examples/classic_models installs only NumPy and scikit-learn, and its compare.py
    imports these modules: loading them must not need PyTorch (only the GPT scorer does)."""
    code = ("import sys; sys.modules['torch'] = None\n"
            "from modellab.classic import boosting, kmeans, linear, logistic, scoring, table, tree\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0, result.stderr


def test_least_squares_refuses_a_column_that_never_changes():
    with pytest.raises(np.linalg.LinAlgError):
        linear.fit_least_squares(np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]]), np.array([1.0, 2.0, 3.0]))
