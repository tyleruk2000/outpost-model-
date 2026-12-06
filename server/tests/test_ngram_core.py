"""Worked counts, ordered fit and seeded sampling on real token IDs."""

import math
from itertools import pairwise

import numpy
import pytest

from modellab.ngram.core import FitCancelled, continuation, fit_counts
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser

IDS = [0, 1, 0, 1, 0, 2]


def fit(chunks=(IDS,), *, order=3, alpha=1, vocab_size=3, **callbacks):
    return fit_counts(chunks, order=order, alpha=alpha, vocab_size=vocab_size, **callbacks)


def test_bigram_row_matches_worked_counts_and_arithmetic():
    model = fit(order=2)
    rows = [model.inspect([2, 0], candidate_id) for candidate_id in range(3)]

    assert rows[0]["history_ids"] == [0]
    assert rows[0]["row_total"] == 3
    assert rows[0]["alpha"] == 1
    assert rows[0]["vocab_size"] == 3
    assert rows[0]["numerator"] == 1
    assert rows[0]["denominator"] == 6
    assert [row["candidate_count"] for row in rows] == [0, 2, 1]
    assert [row["probability"] for row in rows] == [1 / 6, 3 / 6, 2 / 6]
    assert rows[0]["candidates"] == [
        {"id": 1, "count": 2, "probability": 3 / 6},
        {"id": 2, "count": 1, "probability": 2 / 6},
        {"id": 0, "count": 0, "probability": 1 / 6},
    ]


def test_trigram_keeps_both_lengths_without_falling_back_from_unseen_full_history():
    model = fit()

    assert [model.probability([0], t) for t in range(3)] == [1 / 6, 3 / 6, 2 / 6]
    assert [model.probability([2, 1, 0], t) for t in range(3)] == [1 / 5, 2 / 5, 2 / 5]
    assert [model.probability([2, 0], t) for t in range(3)] == [1 / 3] * 3
    assert model.inspect([2, 0], 1)["row_total"] == 0
    # Bigram contexts 0 and 1, trigram contexts (0, 1) and (1, 0).
    assert model.training_tokens == 6
    assert model.context_count == 4
    assert model.pair_count == 6
    assert sum(row.total for row in model.rows.values()) == 9


@pytest.mark.parametrize("order", [2, 3])
def test_every_chunk_partition_has_the_same_rows_as_one_stream(order):
    single = fit(order=order)
    for mask in range(1 << (len(IDS) - 1)):
        cuts = [0, *(i for i in range(1, len(IDS)) if mask & (1 << (i - 1))), len(IDS)]
        chunks = [numpy.array(IDS[start:stop], dtype=numpy.uint32) for start, stop in pairwise(cuts)]
        # A physical separator, including an empty chunk, is not a history boundary.
        assert fit([[], *chunks, []], order=order) == single


@pytest.mark.parametrize("alpha", [0.000001, 1.0, 1000.0])
def test_positive_finite_probabilities_normalise_at_the_full_bpe_vocabulary(alpha):
    model = fit(alpha=alpha, vocab_size=8192)
    for history in ([1, 0], [2, 0]):
        probabilities = [model.probability(history, token) for token in range(8192)]
        assert all(p > 0 and math.isfinite(p) for p in probabilities)
        assert math.fsum(probabilities) == pytest.approx(1.0, rel=1e-14)


def test_inspection_selects_a_candidate_outside_the_displayed_top_candidates():
    model = fit(vocab_size=8192)
    row = model.inspect([1, 0], 8191)

    assert row["candidate_id"] == 8191
    assert row["candidate_count"] == 0
    assert row["probability"] == 1 / 8194
    displayed_ids = [item["id"] for item in row["candidates"]]
    assert displayed_ids == [1, 2, 0, *range(3, 20)]


def test_progress_reports_real_counts_and_advances_across_chunks():
    reported = []
    fit([[0, 1], [], [0, 1], [0, 2]], progress=reported.append)

    assert [(p.training_tokens, p.context_count, p.pair_count) for p in reported] == [
        (2, 1, 1), (4, 4, 4), (6, 4, 6),
    ]


def test_cancelled_fit_does_not_read_another_chunk_or_return_a_model():
    reported = []

    def chunks():
        yield [0, 1, 0]
        pytest.fail("fit tried to read another chunk after cancellation")

    with pytest.raises(FitCancelled):
        fit(chunks(), progress=reported.append, should_stop=lambda: bool(reported))
    assert reported[0].training_tokens == 3


def test_fit_can_cancel_inside_a_single_large_read():
    consumed = 0

    def chunk():
        nonlocal consumed
        for _ in range(50_000):
            consumed += 1
            yield 0

    with pytest.raises(FitCancelled):
        fit([chunk()], should_stop=lambda: consumed >= 2000)
    assert consumed < 10_000


@pytest.mark.parametrize("order", [0, 1, 4, 2.0, True])
def test_invalid_order_is_rejected(order):
    with pytest.raises(ValueError, match="order"):
        fit(order=order)


@pytest.mark.parametrize("vocab_size", [0, -1, 3.0, True])
def test_invalid_vocabulary_size_is_rejected(vocab_size):
    with pytest.raises(ValueError, match="vocabulary"):
        fit(vocab_size=vocab_size)


@pytest.mark.parametrize("alpha", [-1, 0, math.inf, math.nan, True, "1", 1e308])
def test_invalid_smoothing_is_rejected(alpha):
    with pytest.raises(ValueError, match="alpha"):
        fit(alpha=alpha)


@pytest.mark.parametrize("token_id", [-1, 3, 1.0, True, numpy.bool_(True)])
def test_invalid_ids_are_rejected_in_training_prompts_and_targets(token_id):
    with pytest.raises(ValueError, match="id"):
        fit([[0, 1, token_id]])
    model = fit()
    # A discarded prompt prefix still has to consist of valid IDs.
    with pytest.raises(ValueError, match="id"):
        model.inspect([token_id, 0, 1], 0)
    with pytest.raises(ValueError, match="id"):
        model.probability([0], token_id)


@pytest.mark.parametrize(("order", "ids"), [(2, []), (2, [0]), (3, [0, 1])])
def test_train_stream_must_have_at_least_order_tokens(order, ids):
    with pytest.raises(ValueError, match=f"at least {order}"):
        fit([ids], order=order)


def test_empty_prompt_needs_at_least_one_token():
    model = fit()
    with pytest.raises(ValueError, match="at least one"):
        model.inspect([], 0)
    with pytest.raises(ValueError, match="at least one"):
        model.probability([], 0)
    with pytest.raises(ValueError, match="at least one"):
        next(continuation(model, CharTokeniser(["a", "b"]), [], max_new_tokens=1))


def test_seeded_draws_are_repeatable_on_independently_fitted_models():
    first = fit()
    second = fit([[0], [1, 0], [1, 0, 2]])
    tokeniser = CharTokeniser(["a", "b"])
    options = {"temperature": 0.8, "top_k": None, "max_new_tokens": 40}
    first_steps = list(continuation(first, tokeniser, [0], seed=12, **options))

    assert first_steps == list(continuation(second, tokeniser, [0], seed=12, **options))
    assert first_steps != list(continuation(second, tokeniser, [0], seed=13, **options))
    assert first == fit()  # draws do not change the fitted probabilities or rows


@pytest.mark.parametrize("top_k", [None, 1, 2])
def test_greedy_ties_favour_lowest_id_and_report_fitted_and_sampled_probabilities(top_k):
    tokeniser = CharTokeniser(["a", "b"])
    step = next(continuation(fit(), tokeniser, [2, 0], temperature=0, top_k=top_k))

    assert step == {
        "index": 0,
        "history_ids": [2, 0],
        "token": {"id": 0, "text": "�"},
        "fitted_probability": 1 / 3,
        "sampled_probability": 1,
    }


@pytest.mark.parametrize("top_k", [None, 1])
def test_greedy_follows_the_count_order_even_with_large_smoothing(top_k):
    model = fit([[0, 1]], order=2, alpha=1e15, vocab_size=2)
    assert model.probability([0], 1) > model.probability([0], 0)

    step = next(continuation(model, CharTokeniser(["a"]), [0], temperature=0, top_k=top_k))

    assert step["token"]["id"] == 1
    assert step["fitted_probability"] == model.probability([0], 1)
    assert step["sampled_probability"] == 1.0


def test_n_gram_continuation_uses_the_seeded_double_precision_draw():
    # This unseen history is uniform. Seed 0's float64 draw is about 0.970
    # (ID 2), while its default float32 draw is about 0.496 (ID 1).
    step = next(continuation(fit(), CharTokeniser(["a", "b"]), [2, 0], seed=0))

    assert step["token"]["id"] == 2
    assert step["sampled_probability"] == pytest.approx(1 / 3)


def test_top_k_keeps_every_token_tied_with_the_kth_so_no_id_is_favoured():
    # Changed on purpose (6 Dec 2026): top-k used to cut a tie by ID, so an unseen
    # history (every count 0) kept only the lowest IDs. Equal counts are now kept or
    # dropped together, and the unseen history keeps all three tokens.
    model = fit()
    tokeniser = CharTokeniser(["a", "b"])
    steps = [
        next(continuation(model, tokeniser, [2, 0], seed=seed, temperature=1, top_k=2))
        for seed in range(40)
    ]

    assert {step["token"]["id"] for step in steps} == {0, 1, 2}
    assert all(step["sampled_probability"] == pytest.approx(1 / 3) for step in steps)
    assert {step["fitted_probability"] for step in steps} == {1 / 3}


def test_top_k_still_drops_tokens_counted_less_than_the_kth():
    # After 0 this text has 1 twice and 2 once, so top-k 1 keeps only 1.
    model = fit([[0, 1, 0, 1, 0, 2]], order=2, vocab_size=3)
    steps = [next(continuation(model, CharTokeniser(["a", "b"]), [0], seed=seed, temperature=1, top_k=1)) for seed in range(20)]
    assert {step["token"]["id"] for step in steps} == {1}


def test_default_sampling_probabilities_agree_with_fitted_ones():
    model = fit()
    tokeniser = CharTokeniser(["a", "b"])
    step = next(continuation(model, tokeniser, [0], temperature=1))

    assert step["sampled_probability"] == pytest.approx(
        step["fitted_probability"], rel=1e-14,
    )


def test_generated_bpe_ids_can_decode_across_token_boundaries_without_reencoding():
    tokeniser = BPETokeniser([(195, 169, 2)])
    model = fit([[ord("a"), 195, 169]], order=2, vocab_size=tokeniser.vocab_size)
    prompt_ids = tokeniser.encode("a")
    steps = list(continuation(model, tokeniser, prompt_ids, temperature=0, max_new_tokens=2))
    actual_ids = prompt_ids + [step["token"]["id"] for step in steps]

    assert actual_ids == [ord("a"), 195, 169]
    assert steps[1]["history_ids"] == [195]
    assert [step["token"]["text"] for step in steps] == ["�", "�"]
    assert tokeniser.decode(actual_ids) == "aé"
    assert tokeniser.encode("aé") == [ord("a"), 256]


def test_continuation_can_stop_between_draws():
    stopped = False
    drawing = continuation(fit(), CharTokeniser(["a", "b"]), [0], should_stop=lambda: stopped)

    assert next(drawing)["index"] == 0
    stopped = True
    assert list(drawing) == []


def test_python_continuation_can_exceed_the_proposed_interactive_budget():
    result = continuation(
        fit(), CharTokeniser(["a", "b"]), [0], temperature=0, max_new_tokens=4097,
    )

    assert sum(1 for _ in result) == 4097


@pytest.mark.parametrize(("options", "error"), [
    ({"temperature": math.inf}, "Temperature"),
    ({"temperature": math.nan}, "Temperature"),
    ({"temperature": -0.01}, "Temperature"),
    ({"temperature": True}, "Temperature"),
    ({"temperature": 10**400}, "Temperature"),
    ({"top_k": -1}, "Top-k"),
    ({"top_k": True}, "Top-k"),
    ({"seed": True}, "Seed"),
    ({"seed": 1 << 64}, "Seed"),
    ({"max_new_tokens": -1}, "number of new tokens"),
])
def test_invalid_sampling_settings_are_rejected_before_drawing(options, error):
    with pytest.raises(ValueError, match=error):
        next(continuation(fit(), CharTokeniser(["a", "b"]), [0], **options))


def test_temperature_adjusts_the_sampled_odds_without_changing_fitted_odds():
    # The fitted weights after 0 are [1, 3, 2]. Halving temperature squares them.
    step = next(continuation(fit(), CharTokeniser(["a", "b"]), [0], temperature=0.5))
    target = step["token"]["id"]

    assert step["fitted_probability"] == [1 / 6, 3 / 6, 2 / 6][target]
    assert step["sampled_probability"] == pytest.approx(
        [1 / 14, 9 / 14, 4 / 14][target], rel=1e-14,
    )
