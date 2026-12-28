"""The copying task: the text the lab writes, the pairs it writes, and the linear probe."""

import pytest
import torch

from modellab.interventions import copying
from modellab.interventions.copying import (
    CHANGED, FORMS, LETTERS, LINES, PROMPT_LENGTH, WrittenPair, copying_text, dataset_title, parse_title,
    probe_accuracy, probe_splits, written_pairs,
)


@pytest.mark.parametrize("form", FORMS)
def test_the_same_seed_writes_the_same_text(form):
    assert copying_text(form, 0, lines=200) == copying_text(form, 0, lines=200)
    assert copying_text(form, 0, lines=200) != copying_text(form, 1, lines=200)


def halves(line: str) -> tuple[str, str]:
    first, bar, second = line.partition("|")
    assert bar == "|", line
    return first, second


def test_the_fixed_form_copies_eight_different_letters():
    for line in copying_text("fixed", 3, lines=500).splitlines():
        first, second = halves(line)
        assert first == second and len(first) == 8 and len(set(first)) == 8
        assert set(first) <= set(LETTERS)


def test_the_varying_form_copies_four_to_twelve_different_letters():
    lengths = set()
    for line in copying_text("varying", 3, lines=2_000).splitlines():
        first, second = halves(line)
        assert first == second and len(set(first)) == len(first)
        lengths.add(len(first))
    assert lengths == set(range(4, 13))


def test_the_full_text_is_about_a_third_of_a_megabyte_and_uses_every_letter():
    for form in FORMS:
        text = copying_text(form, 0)
        assert len(text.splitlines()) == LINES
        assert 250_000 < len(text.encode()) < 400_000, len(text)
        assert set(text) == set(LETTERS) | {"|", "\n"}


def test_a_written_pair_differs_in_its_fourth_letter_only():
    pairs = written_pairs(5, 100)
    assert len({pair.clean for pair in pairs}) == 100
    for pair in pairs:
        assert isinstance(pair, WrittenPair)
        assert len(pair.clean) == len(pair.corrupted) == PROMPT_LENGTH == 13
        differ = [i for i, (a, b) in enumerate(zip(pair.clean, pair.corrupted)) if a != b]
        assert differ == [CHANGED] == [4]
        # Each prompt starts a line, as every line of the copying text follows a newline.
        assert pair.clean[0] == pair.corrupted[0] == "\n"
        first, copied = halves(pair.clean[1:])
        assert len(first) == 8 and len(set(first)) == 8 and copied == first[:3]
        # The new letter is not elsewhere in the line, so "the letter after" is never ambiguous.
        assert pair.corrupted_answer not in first and len(set(halves(pair.corrupted[1:])[0])) == 8
        assert (pair.clean_answer, pair.corrupted_answer) == (pair.clean[CHANGED], pair.corrupted[CHANGED])


def test_the_probe_splits_share_no_line_with_each_other_or_the_averaged_pairs():
    train, test = probe_splits()
    averaged = written_pairs(copying.AVERAGE_SEED, copying.AVERAGE_PAIRS)
    assert len(train) == copying.PROBE_TRAIN == 1_500 and len(test) == copying.PROBE_TEST == 400
    seen = [{pair.clean for pair in group} for group in (train, test, averaged)]
    assert not seen[0] & seen[1] and not seen[0] & seen[2] and not seen[1] & seen[2]
    # The corrupted prompts too, so no prompt of one set is a prompt of another.
    every = [pair.clean for pair in train + test] + [pair.corrupted for pair in train + test]
    assert len(set(every)) == len(every)


def test_the_title_names_the_form_seed_and_lines_and_reads_back():
    title = dataset_title("varying", 7, 20_000)
    assert title == "Copying task, varying length (4 to 12 letters), seed 7, 20,000 lines"
    assert parse_title(title) == ("varying", 7, 20_000)
    assert parse_title(dataset_title("fixed", 0, 20_000)) == ("fixed", 0, 20_000)
    assert parse_title("Copying task, fixed length, seed x, 20,000 lines") is None
    assert parse_title("My notes") is None


def test_the_probe_reads_a_separable_label_and_its_shuffled_control_does_not():
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 26, (900,), generator=generator)
    centres = torch.randn(26, 16, generator=generator) * 3
    points = centres[labels] + 0.3 * torch.randn(900, 16, generator=generator)
    readable = probe_accuracy(points[:600], labels[:600], points[600:], labels[600:])
    assert readable["accuracy"] > 0.95
    shuffled = probe_accuracy(points[:600], labels[:600], points[600:], labels[600:], shuffle=True)
    assert shuffled["accuracy"] < 0.15, shuffled
    noise = probe_accuracy(torch.randn(600, 16, generator=generator), labels[:600],
                           torch.randn(300, 16, generator=generator), labels[600:])
    assert noise["accuracy"] < 0.15
    assert readable["right"] == round(readable["accuracy"] * 300) and readable["tested"] == 300


def test_the_probe_is_the_same_for_the_same_inputs():
    generator = torch.Generator().manual_seed(1)
    points, labels = torch.randn(200, 8, generator=generator), torch.randint(0, 26, (200,), generator=generator)
    assert probe_accuracy(points[:150], labels[:150], points[150:], labels[150:]) == \
        probe_accuracy(points[:150], labels[:150], points[150:], labels[150:])


def test_a_constant_feature_does_not_divide_by_zero():
    points = torch.zeros(100, 4)
    labels = torch.arange(100) % 26
    found = probe_accuracy(points[:80], labels[:80], points[80:], labels[80:])
    assert 0 <= found["accuracy"] <= 1


def test_the_probe_map_trains_on_one_split_and_scores_the_other(monkeypatch):
    """The activations the probe is scored on are the test split's, never the training split's,
    and its control is scored on the same test split (review of phase 4: a probe scored on its
    own training pairs passed every other test)."""
    ids = {c: i for i, c in enumerate(LETTERS + "|\n")}
    read: list[list[list[int]]] = []
    scored: list[tuple] = []

    def fake_rows(model, rows, check_stop=None):
        read.append([list(row) for row in rows])
        generator = torch.Generator().manual_seed(len(read))
        return torch.randn(2, len(rows), PROMPT_LENGTH, 4, generator=generator)

    def fake_probe(train_x, train_y, test_x, test_y, *, shuffle=False, **options):
        scored.append((train_x.shape[1], train_y.tolist(), test_x.shape[1], test_y.tolist(), shuffle))
        return [{"right": 0, "tested": len(test_y), "accuracy": 0.0}] * train_x.shape[0]

    monkeypatch.setattr(copying, "residual_rows", fake_rows)
    monkeypatch.setattr(copying, "probe_accuracies", fake_probe)
    copying.probe_map(None, ids)
    train, test = probe_splits()
    assert read == [[[ids[c] for c in pair.clean] for pair in group] for group in (train, test)]
    letter = {c: i for i, c in enumerate(LETTERS)}
    expected_train = [letter[pair.clean_answer] for pair in train]
    expected_test = [letter[pair.clean_answer] for pair in test]
    assert scored == [(1_500, expected_train, 400, expected_test, False), (1_500, expected_train, 400, expected_test, True)]


def test_the_probes_accuracy_is_its_count_of_right_test_pairs_worked_by_hand():
    """Two letters on one number: below the training mean is letter 0, above it letter 1. After
    standardising on the training set, the test points -1 and 30 fall on either side of the
    cut, and the third test point (11, just above the mean of 10) does too, but its label says 0:
    2 of 3 right."""
    train_x = torch.tensor([[8.0], [9.0], [11.0], [12.0]])
    train_y = torch.tensor([0, 0, 1, 1])
    test_x, test_y = torch.tensor([[-1.0], [30.0], [11.0]]), torch.tensor([0, 1, 0])
    found = probe_accuracy(train_x, train_y, test_x, test_y, classes=2)
    assert found == {"right": 2, "tested": 3, "accuracy": 2 / 3}


# Section 6's third map: the probe beside a single pair's maps, only for a pair of the written shape.


def test_every_written_pair_has_the_written_shape():
    for pair in written_pairs(0, 50):
        assert copying.written_shape(pair.clean, pair.corrupted)
    assert copying.written_shape("\nabcdefgh|abc", "\nabczefgh|abc")


@pytest.mark.parametrize("clean, corrupted", [
    ("\nabcdefgh|abc", "\nabcdefgh|abc"),  # nothing changed
    ("\nabcdefgh|abc", "\nabzdefgh|abz"),  # the third letter changed, not the fourth
    ("\nabcdefgh|abc", "\nabczefgh|abd"),  # the copy changed as well
    ("\nabcdefgh|abc", "\nabcfefgh|abc"),  # the new letter is already in the line
    ("abcdefgh|abc", "abczefgh|abc"),  # no newline in front
    ("\nabcdefgh|ab", "\nabczefgh|ab"),  # two letters copied, not three
    ("\nabcdefgg|abc", "\nabczefgg|abc"),  # a letter twice
    ("\nabcdefgh|abc", "\nabczefgh|abc "),  # lengths differ
    ("\nABCDEFGH|ABC", "\nABCZEFGH|ABC"),  # not the lab's letters
])
def test_a_pair_of_another_shape_is_not_the_written_shape(clean, corrupted):
    assert not copying.written_shape(clean, corrupted)


def test_the_position_labels_name_the_line_start_the_changed_letter_and_the_bar():
    labels = copying.position_labels()
    assert len(labels) == PROMPT_LENGTH and labels[0] == "line start"
    assert labels[CHANGED] == "letter 4 (changed)" and labels[9] == "bar" and labels[-1] == "copy 3"
