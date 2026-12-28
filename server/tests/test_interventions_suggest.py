"""Suggest a corrupted prompt: a bounded search over one-token changes, on random weights."""

import pytest
import torch

from modellab.interventions.pairs import TOLD_APART, judge_pair, tokenise_pair
from modellab.interventions.suggest import CANDIDATES, suggest_corrupted
from modellab.model.gpt import GPT, GPTConfig
from modellab.tokenisers.char import CharTokeniser

CHAR = CharTokeniser.train("abcdefghijklmnopqrstuvwxyz|")
CLEAN = "tixlzwxu|tix"


def model(seed=0, scale=5.0) -> GPT:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        built = GPT(GPTConfig(vocab_size=CHAR.vocab_size, n_layer=2, n_head=2, n_embd=16, block_size=16))
        for parameter in built.parameters():
            parameter.data.mul_(scale)
    return built.requires_grad_(False).eval()


def test_the_search_tries_bounded_one_token_changes_and_offers_the_largest_gap():
    gpt = model()
    ids = CHAR.encode(CLEAN)
    found = suggest_corrupted(gpt, CHAR, ids)
    # Position 0 has no score from the model, so it is not tried; each other position
    # tries the model's highest-scoring tokens there, skipping the token already there.
    assert (len(ids) - 1) * (CANDIDATES - 1) <= found.tried <= (len(ids) - 1) * CANDIDATES
    assert 0 <= found.changed_top <= found.tried
    best = found.best
    assert best is not None and best.gap >= TOLD_APART
    # The search ranks by batched runs; the offered gap is the one-row runs' (as the checks
    # measure it), so the two can differ in the last bits.
    assert abs(best.gap - found.largest_gap) < 1e-3
    assert sum(a != b for a, b in zip(best.ids, ids)) == 1 and len(best.ids) == len(ids)
    assert best.text == CHAR.decode(list(best.ids))

    # The suggested pair passes the checks when checked as a person would check it.
    pair = tokenise_pair(CHAR, context=16, clean=CLEAN, corrupted=best.text)
    with torch.inference_mode():
        clean_logits = gpt(torch.tensor([ids]))[0][0, -1]
        corrupted_logits = gpt(torch.tensor([list(best.ids)]))[0][0, -1]
    judged = judge_pair(pair, clean_logits, corrupted_logits, CHAR)
    assert judged.usable and judged.answers == best.answers
    # Exactly the gap the checks will print, not the batched search's last bits.
    assert judged.gap == best.gap


def test_the_search_is_repeatable_and_leaves_no_hook():
    gpt = model(seed=1)
    ids = CHAR.encode(CLEAN)
    first, second = suggest_corrupted(gpt, CHAR, ids), suggest_corrupted(gpt, CHAR, ids)
    assert (first.tried, first.changed_top, first.best) == (second.tried, second.changed_top, second.best)
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in gpt.modules())


def test_an_untrained_model_gets_no_suggestion_but_the_counts():
    gpt = model(scale=1.0)  # the training start: every score near equal
    found = suggest_corrupted(gpt, CHAR, CHAR.encode(CLEAN))
    assert found.best is None and found.tried > 0
    assert found.largest_gap is None or found.largest_gap < TOLD_APART


def test_the_offered_gap_is_the_checks_own_on_several_models():
    # On this width-16 fixture a batched row differs from a one-row run by up to about
    # 5e-6, so a gap read from the batch would not be the one the checks then print.
    for seed in range(6):
        gpt = model(seed=seed)
        ids = CHAR.encode(CLEAN)
        best = suggest_corrupted(gpt, CHAR, ids).best
        if best is None:
            continue
        with torch.inference_mode():
            clean_logits = gpt(torch.tensor([ids]))[0][0, -1]
            corrupted_logits = gpt(torch.tensor([list(best.ids)]))[0][0, -1]
        pair = tokenise_pair(CHAR, context=16, clean=CLEAN, corrupted=best.text)
        judged = judge_pair(pair, clean_logits, corrupted_logits, CHAR)
        assert judged.usable and judged.answers == best.answers and judged.gap == best.gap, seed


def test_a_prompt_over_the_lessons_position_limit_is_not_searched():
    gpt = GPT(GPTConfig(vocab_size=CHAR.vocab_size, n_layer=1, n_head=1, n_embd=8, block_size=64)).eval()
    with pytest.raises(ValueError, match="at most 32"):
        suggest_corrupted(gpt, CHAR, CHAR.encode("ab" * 17))
