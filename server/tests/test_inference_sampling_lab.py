"""The inference lesson's sampling measures (`modellab/inference/sampling_lab.py`), phase 2.

Each pure function is tested against values worked by hand in the test. The models are
small random GPTs built in the test, on the CPU, so nothing needs model files.
"""

import json
import math

import pytest
import torch

from modellab.inference import sampling_lab
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser

TEXT = "the quick brown fox jumps over the lazy dog. THE END!"


def f64(values: list[float]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def logits_of(probabilities: list[float]) -> torch.Tensor:
    # Logits whose softmax is exactly these probabilities (they sum to 1).
    return torch.log(f64(probabilities))


# Top-p on hand-made distributions. Probabilities are sums of powers of two, so every
# running total is exact and the cut can be worked out by hand.


def test_top_p_keeps_through_the_token_where_the_total_reaches_p():
    probs = f64([0.125, 0.5, 0.25, 0.125])
    logits = torch.log(probs)
    # Likeliest first: id 1 (0.5), id 2 (0.25, total 0.75), then ids 0 and 3 (0.125 each).
    # p = 0.75 is reached exactly at id 2, so ids 1 and 2 are kept, then scaled to sum 1.
    kept = sampling_lab.top_p_keep(probs, 0.75, logits)
    assert kept.tolist() == [False, True, True, False]
    assert sampling_lab.top_p(probs, 0.75, logits).tolist() == [0.0, 2 / 3, 1 / 3, 0.0]
    # Just above 0.75 the total needs the next token too.
    assert sampling_lab.top_p_keep(probs, 0.76, logits).sum() == 3


def test_top_p_breaks_ties_by_logit_then_by_id():
    # Four tokens of equal probability. By raw score, ids 1 and 3 (score 2) come first,
    # lowest id first, then id 2, then id 0: at p = 0.5 ids 1 and 3 are kept.
    probs = f64([0.25, 0.25, 0.25, 0.25])
    assert sampling_lab.top_p_keep(probs, 0.5, f64([0.0, 2.0, 1.0, 2.0])).tolist() == [False, True, False, True]
    # With equal scores too, lowest id first: ids 0 and 1.
    assert sampling_lab.top_p_keep(probs, 0.5, f64([1.0] * 4)).tolist() == [True, True, False, False]


def test_top_p_of_one_keeps_every_token_without_reading_the_total():
    # In float32 these add up to a hair below 1, so a running total would never reach 1.
    probs = torch.full((41,), 1 / 41, dtype=torch.float32)
    assert float(probs.cumsum(0)[-1]) < 1.0
    assert bool(sampling_lab.top_p_keep(probs, 1.0, torch.zeros(41)).all())
    assert sampling_lab.top_p(probs, 1.0, torch.zeros(41)) is probs  # left exactly as it was


def test_a_tiny_p_keeps_only_the_likeliest_token():
    probs = f64([0.125, 0.5, 0.25, 0.125])
    assert sampling_lab.top_p(probs, 1e-9, torch.log(probs)).tolist() == [0.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize("p", [0.0, -0.5, 1.5, math.nan])
def test_p_outside_zero_to_one_is_refused(p):
    with pytest.raises(ValueError):
        sampling_lab.top_p(f64([0.5, 0.5]), p, f64([0.0, 0.0]))


# The settings applied in order: top-k, then temperature (`sampling.adjust`), then top-p


def test_apply_is_top_k_then_temperature_then_top_p():
    # Probabilities 0.4, 0.3, 0.2, 0.1. Top-k 3 drops id 3; temperature 1 leaves
    # 0.4, 0.3, 0.2 scaled to 4/9, 3/9, 2/9; top-p 0.7: 4/9 then 7/9 >= 0.7, so ids 0
    # and 1 are kept, scaled to 4/7 and 3/7.
    probs = sampling_lab.apply(logits_of([0.4, 0.3, 0.2, 0.1]), temperature=1.0, top_k=3, top_p=0.7)
    assert probs.tolist() == pytest.approx([4 / 7, 3 / 7, 0.0, 0.0], abs=1e-12)


def test_apply_with_top_p_one_is_the_labs_own_adjust():
    from modellab.model.sampling import adjust

    logits = torch.randn(50, generator=torch.Generator().manual_seed(3))
    assert torch.equal(sampling_lab.apply(logits, temperature=0.8, top_k=10, top_p=1.0), adjust(logits, 0.8, 10))


def test_the_distribution_measures_by_hand():
    # As above: kept ids 0 and 1 with 4/7 and 3/7.
    measures = sampling_lab.distribution(logits_of([0.4, 0.3, 0.2, 0.1]), temperature=1.0, top_k=3, top_p=0.7)
    assert measures["kept"] == [0, 1]
    assert measures["tokens_left"] == 2
    assert measures["top_probability"] == pytest.approx(4 / 7, abs=1e-12)
    assert measures["entropy"] == pytest.approx(-(4 / 7 * math.log(4 / 7) + 3 / 7 * math.log(3 / 7)), abs=1e-12)
    # The cuts removed ids 2 and 3: 0.2 + 0.1 of the probability after temperature.
    assert measures["mass_cut"] == pytest.approx(0.3, abs=1e-12)


def test_the_mass_cut_counts_top_ks_cut_too():
    # Top-k 1 alone keeps id 0: the other 0.3 + 0.2 + 0.1 of the probability is cut.
    measures = sampling_lab.distribution(logits_of([0.4, 0.3, 0.2, 0.1]), temperature=1.0, top_k=1, top_p=1.0)
    assert measures["kept"] == [0]
    assert measures["mass_cut"] == pytest.approx(0.6, abs=1e-12)
    # At temperature 2 the probabilities before any cut are sqrt(p) scaled: with top-k 1
    # the cut is 1 − sqrt(0.4) / (sqrt(0.4) + sqrt(0.3) + sqrt(0.2) + sqrt(0.1)).
    roots = [math.sqrt(p) for p in (0.4, 0.3, 0.2, 0.1)]
    measures = sampling_lab.distribution(logits_of([0.4, 0.3, 0.2, 0.1]), temperature=2.0, top_k=1, top_p=1.0)
    assert measures["mass_cut"] == pytest.approx(1 - roots[0] / sum(roots), abs=1e-12)


def test_temperature_two_takes_the_square_root_of_each_probability():
    # softmax(ln p / 2) is sqrt(p) scaled: 0.64 and 0.36 become 0.8 and 0.6 of 1.4.
    measures = sampling_lab.distribution(logits_of([0.64, 0.36]), temperature=2.0, top_k=None, top_p=1.0)
    assert measures["top_probability"] == pytest.approx(0.8 / 1.4, abs=1e-12)
    assert measures["tokens_left"] == 2
    assert measures["mass_cut"] == 0.0


def test_greedy_leaves_one_token_with_entropy_zero():
    measures = sampling_lab.distribution(f64([1.0, 3.0, 2.0]), temperature=0.0, top_k=None, top_p=0.9)
    assert measures == {"kept": [1], "tokens_left": 1, "top_probability": 1.0, "entropy": 0.0, "mass_cut": 0.0}


@pytest.mark.parametrize("top_k", [1, 2, 3, 5])
def test_greedy_after_a_top_k_cut_through_tied_scores_keeps_the_token_it_draws(top_k):
    # Seven equal top scores (a row the review's random cases found): `torch.topk` keeps some of them, in an order PyTorch does not
    # define, and greedy then takes the first of those it kept (`sampling.adjust`). The
    # one token left must be that one, never none (review of phase 6: the first highest
    # score overall, which top-k may have cut, left 0 tokens).
    row = f64([0.0, -1.0, 2.0, 2.0, -2.0, -2.0, 0.0, -2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 0.0, 0.0, -2.0, -1.0, 2.0, -1.0, 2.0])
    for temperature in (0.0, 1e-5):
        kept = sampling_lab.kept_by_cuts(row, temperature, top_k, 0.5)
        drawn = sampling_lab.apply(row, temperature, top_k, 0.5)
        assert kept.nonzero().flatten().tolist() == drawn.nonzero().flatten().tolist()
        assert sampling_lab.distribution(row, temperature, top_k, 0.5)["tokens_left"] == 1


def test_tokens_left_counts_what_the_cuts_kept_not_what_rounds_above_zero():
    # At temperature 0.001 the far-behind tokens' probabilities round to exactly 0, but
    # no cut removed them: three tokens are left.
    measures = sampling_lab.distribution(f64([0.0, -200.0, 5.0]), temperature=0.001, top_k=None, top_p=1.0)
    assert measures["tokens_left"] == 3
    assert measures["top_probability"] == 1.0
    assert measures["entropy"] == 0.0  # only tokens with p > 0 count


def test_kept_ids_are_in_the_documented_order():
    # Kept ids are listed likeliest first, ties by logit then id, as `sampling.candidates`.
    measures = sampling_lab.distribution(f64([1.0, 2.0, 2.0, 0.5]), temperature=1.0, top_k=None, top_p=1.0)
    assert measures["kept"] == [1, 2, 0, 3]


# The seed sweep's measures, on hand-made token lists


def test_distinct_replies_and_distinct_2():
    replies = [[1, 2, 3], [1, 2, 3], [1, 2, 4]]
    assert sampling_lab.distinct_replies(replies) == 2
    # Pairs of neighbours, within each reply: (1,2) (2,3) | (1,2) (2,3) | (1,2) (2,4):
    # 3 different pairs of 6.
    assert sampling_lab.distinct_2(replies) == 0.5
    assert sampling_lab.distinct_2([[5, 6, 7, 8]]) == 1.0


def test_repeated_4_gram_share():
    # Runs of four starting at 0 to 5: 1234, 2341, 3412, 4123, 1234 (again), 2345: 1 of 6.
    assert sampling_lab.repeated_4gram_share([1, 2, 3, 4, 1, 2, 3, 4, 5]) == pytest.approx(1 / 6)
    # Eight 7s: five runs of four, all 7777, four of them seen before.
    assert sampling_lab.repeated_4gram_share([7] * 8) == pytest.approx(4 / 5)
    assert sampling_lab.repeated_4gram_share([1, 2, 3, 4, 5, 6, 7, 8]) == 0.0
    with pytest.raises(ValueError):
        sampling_lab.repeated_4gram_share([1, 2, 3])


def test_mean_surprise_in_bits():
    # A token of probability 1/2 is 1 bit of surprise, one of 1/4 is 2 bits: mean 1.5.
    assert sampling_lab.mean_surprise_bits([math.log(0.5), math.log(0.25)]) == pytest.approx(1.5)


def test_first_difference():
    assert sampling_lab.first_difference([[1, 2, 3], [1, 2, 4], [1, 5, 3]]) == 1
    assert sampling_lab.first_difference([[1, 2], [1, 2]]) is None


def test_the_summary_of_one_setting():
    replies = [
        {"seed": 0, "tokens": [1, 2, 3, 4, 1, 2, 3, 4, 5], "log_probabilities": [math.log(0.5)] * 9},
        {"seed": 1, "tokens": [7] * 9, "log_probabilities": [math.log(0.125)] * 9},
        {"seed": 2, "tokens": [1, 2, 3, 4, 1, 2, 3, 4, 5], "log_probabilities": [math.log(0.25)] * 9},
    ]
    summary = sampling_lab.summarise_setting(replies)
    assert summary["distinct_replies"] == 2
    # Pairs: reply 0 has 1-2 2-3 3-4 4-1 1-2 2-3 3-4 4-5 (5 different); reply 1 only 7-7;
    # reply 2 repeats reply 0's. Different pairs: 12 23 34 41 45 77 = 6 of 24.
    assert summary["distinct_2"] == pytest.approx(6 / 24)
    # Repeated 4-grams: 1/6, then 7777 x 6 with 5 repeats = 5/6, then 1/6.
    assert summary["repeated_4gram_share"] == {"median": pytest.approx(1 / 6), "min": pytest.approx(1 / 6),
                                               "max": pytest.approx(5 / 6), "count": 3}
    assert summary["mean_surprise_bits"]["median"] == pytest.approx(2.0)
    assert summary["first_difference"] == 0


def test_the_summary_leaves_out_what_too_few_values_cannot_show():
    one = sampling_lab.summarise_setting([{"seed": 0, "tokens": [1, 2, 3], "log_probabilities": [0.0, 0.0, 0.0]}])
    assert one["distinct_replies"] is None and one["distinct_2"] is None  # fewer than 2 replies
    assert one["repeated_4gram_share"] is None  # replies shorter than 8 tokens
    assert one["first_difference"] is None


def test_the_summary_of_one_token_replies_has_no_pairs_to_count():
    # Two replies of one token each: distinct replies and the first difference can be
    # read, but there is no pair of neighbours for distinct-2, so it is left out (None)
    # rather than failing the whole summary.
    summary = sampling_lab.summarise_setting([{"seed": 0, "tokens": [1], "log_probabilities": [math.log(0.5)]},
                                              {"seed": 1, "tokens": [2], "log_probabilities": [math.log(0.25)]}])
    assert summary["distinct_replies"] == 2
    assert summary["distinct_2"] is None
    assert summary["first_difference"] == 0
    assert summary["mean_surprise_bits"]["median"] == pytest.approx(1.5)


def test_a_reply_needs_at_least_one_new_token():
    with pytest.raises(ValueError, match="at least one"):
        sampling_lab.write_reply(model_for(), prompt_ids(), max_new_tokens=0, temperature=1.0, top_k=None,
                                 top_p=1.0, seed=0)


# Replies on a random model


def tokeniser() -> CharTokeniser:
    return CharTokeniser.train(TEXT)


def model_for(preset: str = "tiny") -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tokeniser().vocab_size, **PRESETS[preset]))
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)  # as in the cache tests: draws depend on the context
    return model.eval()


def prompt_ids() -> list[int]:
    return tokeniser().encode("the quick brown")


@pytest.mark.parametrize("temperature, top_k", [(0.0, None), (0.9, None), (1.3, 5)])
def test_a_reply_with_top_p_one_is_the_one_sampling_generate_writes(temperature, top_k):
    model = model_for()
    ours = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=20, temperature=temperature, top_k=top_k,
                                    top_p=1.0, seed=4)
    theirs = [step["token"]["id"] for step in generate(model, tokeniser(), prompt_ids(), max_new_tokens=20,
                                                       temperature=temperature, top_k=top_k, seed=4)]
    assert ours["tokens"] == theirs


def test_two_seeds_part_on_this_model():
    # Otherwise the test above could not catch a draw made wrongly.
    model = model_for()
    a = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=20, temperature=1.0, top_k=None, top_p=1.0, seed=0)
    b = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=20, temperature=1.0, top_k=None, top_p=1.0, seed=1)
    assert a["tokens"] != b["tokens"]


def test_a_tiny_top_p_writes_the_greedy_reply_whatever_the_seed():
    model = model_for()
    greedy = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=20, temperature=0.0, top_k=None,
                                      top_p=1.0, seed=0)
    for seed in (0, 1, 2):
        tight = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=20, temperature=1.5, top_k=None,
                                         top_p=1e-9, seed=seed)
        assert tight["tokens"] == greedy["tokens"]


def test_each_tokens_log_probability_is_the_models_own():
    model = model_for()
    reply = sampling_lab.write_reply(model, prompt_ids(), max_new_tokens=5, temperature=0.0, top_k=None,
                                     top_p=1.0, seed=0)
    sequence = prompt_ids()
    for token, log_probability in zip(reply["tokens"], reply["log_probabilities"], strict=True):
        with torch.no_grad():
            logits, _ = model(torch.tensor([sequence]))
        probability = float(torch.softmax(logits[0, -1].double(), dim=-1)[token])
        assert log_probability == pytest.approx(math.log(probability), rel=1e-5)
        sequence.append(token)


def test_write_reply_stays_inside_the_context():
    model = model_for()  # context 64
    with pytest.raises(ValueError, match="context"):
        sampling_lab.write_reply(model, list(range(10)) * 6, max_new_tokens=10, temperature=1.0, top_k=None,
                                 top_p=1.0, seed=0)


def test_the_seed_sweep_records_every_reply_and_summary():
    model = model_for()
    settings = [{"temperature": 0.0, "top_k": None, "top_p": 1.0}, {"temperature": 1.0, "top_k": None, "top_p": 0.9}]
    result = sampling_lab.seed_sweep(model, prompt_ids(), settings=settings, seeds=4, max_new_tokens=10)
    assert result["machine"]["threads"] == torch.get_num_threads()
    assert [entry["settings"] for entry in result["by_setting"]] == settings
    greedy, sampled = result["by_setting"]
    assert [reply["seed"] for reply in greedy["replies"]] == [0, 1, 2, 3]
    assert all(len(reply["tokens"]) == 10 for reply in greedy["replies"])
    # Greedy ignores the seed: one distinct reply, never a difference.
    assert greedy["summary"]["distinct_replies"] == 1
    assert greedy["summary"]["first_difference"] is None
    assert "load_before" in greedy and "load_after" in greedy
    assert sampled["summary"]["distinct_replies"] >= 2
    json.dumps(result)
