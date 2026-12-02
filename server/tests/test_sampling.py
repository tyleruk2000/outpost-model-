import pytest
import torch

from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.model.sampling import adjust, candidates, generate, sample
from modellab.tokenisers.char import CharTokeniser

TEXT = "the quick brown fox jumps over the lazy dog. THE END!"
BLOCK_SIZE = PRESETS["tiny"]["block_size"]  # 64


def tokeniser() -> CharTokeniser:
    return CharTokeniser.train(TEXT)


def tiny_model(opinionated: bool = False) -> GPT:
    """A tiny untrained GPT with fixed weights.

    Untrained, it guesses every token about equally. With `opinionated`, its token
    embeddings are made larger so its guesses depend strongly on the context, the way
    a trained model's do; that is what makes a forced token change what follows.
    """
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tokeniser().vocab_size, **PRESETS["tiny"]))
    if opinionated:
        with torch.no_grad():
            model.tok_emb.weight.normal_(0.0, 0.05)
    return model


def prompt(length: int = 5) -> list[int]:
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, tokeniser().vocab_size, (length,), generator=generator).tolist()


def token_ids(steps) -> list[int]:
    return [step["token"]["id"] for step in steps]


def run(model=None, ids=None, **settings) -> list[dict]:
    settings.setdefault("max_new_tokens", 20)
    return list(generate(model or tiny_model(), tokeniser(), ids or prompt(), **settings))


def test_cache_and_no_cache_give_identical_tokens():
    model = tiny_model()
    # 5 + 100 tokens crosses the context of 64, so both halves of the window rule run.
    cached = run(model, seed=3, max_new_tokens=100, use_cache=True)
    uncached = run(model, seed=3, max_new_tokens=100, use_cache=False)
    assert len(cached) == 100
    assert token_ids(cached) == token_ids(uncached)


def test_cache_reports_reuse():
    ids = prompt()
    steps = run(ids=ids, max_new_tokens=BLOCK_SIZE, use_cache=True)
    assert steps[0]["cache_used"]
    assert (steps[0]["computed_positions"], steps[0]["reused_positions"]) == (len(ids), 0)
    assert (steps[1]["computed_positions"], steps[1]["reused_positions"]) == (1, len(ids))
    # The step whose input exactly fills the context still uses the cache...
    full = BLOCK_SIZE - len(ids)  # the index of the step that reads BLOCK_SIZE tokens
    assert steps[full]["cache_used"]
    assert (steps[full]["computed_positions"], steps[full]["reused_positions"]) == (1, BLOCK_SIZE - 1)
    # ...and the one after it, one token over, cannot.
    assert not steps[full + 1]["cache_used"]
    assert (steps[full + 1]["computed_positions"], steps[full + 1]["reused_positions"]) == (BLOCK_SIZE, 0)
    # Once the text no longer fits the context, the cache is given up.
    total = len(ids) + BLOCK_SIZE - 1  # tokens fed in at the last step
    assert total > BLOCK_SIZE
    assert not steps[-1]["cache_used"]
    assert (steps[-1]["computed_positions"], steps[-1]["reused_positions"]) == (BLOCK_SIZE, 0)


def test_no_cache_recomputes_everything():
    ids = prompt()
    steps = run(ids=ids, max_new_tokens=3, use_cache=False)
    assert [step["computed_positions"] for step in steps] == [5, 6, 7]
    assert all(step["reused_positions"] == 0 and not step["cache_used"] for step in steps)


def test_same_seed_same_text_different_seed_differs():
    model = tiny_model()
    assert token_ids(run(model, seed=1)) == token_ids(run(model, seed=1))
    assert token_ids(run(model, seed=1)) != token_ids(run(model, seed=2))


def test_default_draw_retains_the_existing_seeded_sampling():
    generator = torch.Generator().manual_seed(0)
    probabilities = torch.tensor([0.6, 0.4], dtype=torch.float64)

    # The existing default draw is about 0.496, inside the first interval.
    assert sample(probabilities, generator) == 0


def test_double_precision_draw_can_hit_an_interval_between_default_grid_points():
    seed = 0
    draw = float(torch.rand((), dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))
    # Centre a 1e-9-wide interval on this real draw, between adjacent float32 values.
    half_width = 5e-10
    low = draw - half_width
    high = draw + half_width
    assert float(torch.tensor(draw, dtype=torch.float32)) > high
    probabilities = torch.tensor([low, high - low, 1 - high], dtype=torch.float64)

    assert sample(probabilities, torch.Generator().manual_seed(seed), draw_dtype=torch.float64) == 1


def test_steps_are_numbered_and_described():
    steps = run(max_new_tokens=3)
    assert [step["index"] for step in steps] == [0, 1, 2]
    step = steps[0]
    assert step["token"]["text"] == tokeniser().token_text(step["token"]["id"])
    assert len(step["candidates"]) == 20
    assert step["ms"] >= 0


@pytest.mark.parametrize("top_k", [None, 5, 27])
def test_recorded_candidate_mass_uses_the_full_native_distributions(top_k):
    distributions = []
    result = run(max_new_tokens=1, temperature=0.7, top_k=top_k, record_draw=True,
                 record_candidate_mass=True, observe_decision=lambda step, ids, logits, probs: distributions.append((logits, probs)))[0]
    logits, adjusted = distributions[0]
    displayed = {candidate["id"] for candidate in result["candidates"]}
    omitted = [i for i in range(len(logits)) if i not in displayed]
    assert len(displayed) == 20 and omitted
    evidence = result["sampling_evidence"]
    base = torch.softmax(logits, dim=-1)
    assert evidence["base_omitted_mass"] == pytest.approx(sum(float(base[i]) for i in omitted), abs=1e-10)
    assert evidence["omitted_mass"] == pytest.approx(sum(float(adjusted[i]) for i in omitted), abs=1e-10)
    assert 0 <= evidence["omitted_mass"] <= 1
    assert evidence["base_omitted_mass"] > 0


def test_temperature_zero_is_greedy():
    logits = torch.tensor([0.5, 2.0, -1.0, 1.9])
    probs = adjust(logits, 0.0, None)
    assert probs.tolist() == [0.0, 1.0, 0.0, 0.0]
    # Greedy generation always picks the most likely candidate, whatever the seed.
    steps = run(temperature=0.0, seed=5)
    assert token_ids(steps) == token_ids(run(temperature=0.0, seed=6))
    assert all(step["token"]["id"] == step["candidates"][0]["id"] for step in steps)


def test_temperature_sharpens_and_flattens():
    logits = torch.tensor([1.0, 2.0, 3.0])
    assert adjust(logits, 0.5, None).max() > adjust(logits, 1.0, None).max()
    assert adjust(logits, 2.0, None).max() < adjust(logits, 1.0, None).max()
    assert torch.allclose(adjust(logits, 1.0, None), torch.softmax(logits, dim=-1))


def test_top_k_zeroes_the_rest():
    logits = torch.tensor([0.1, 3.0, -2.0, 2.5, 1.0, 0.0])
    probs = adjust(logits, 1.0, 3)
    assert int((probs > 0).sum()) == 3
    assert set(torch.nonzero(probs).flatten().tolist()) == {1, 3, 4}
    assert probs.sum().item() == pytest.approx(1.0)


def test_top_k_off_or_too_large_changes_nothing():
    logits = torch.tensor([0.1, 3.0, -2.0])
    plain = adjust(logits, 1.0, None)
    assert torch.equal(adjust(logits, 1.0, 0), plain)
    assert torch.equal(adjust(logits, 1.0, 10), plain)


def test_top_k_tokens_are_the_only_ones_sampled():
    steps = run(top_k=2, max_new_tokens=30)
    for step in steps:
        allowed = {candidate["id"] for candidate in step["candidates"][:2]}
        assert step["token"]["id"] in allowed
        assert all(candidate["prob"] == 0 for candidate in step["candidates"][2:])


def test_candidates_with_equal_probability_are_listed_by_raw_score():
    # After top-k the tail all has probability 0; it lists the next-best tokens
    # by their raw score, and tokens with equal scores lowest id first.
    logits = torch.tensor([1.0, 3.0, 2.0, 2.0, 2.5, 0.5])
    found = candidates(logits, adjust(logits, 1.0, 2), tokeniser(), k=6)
    assert [candidate["id"] for candidate in found] == [1, 4, 2, 3, 0, 5]
    assert [candidate["prob"] == 0 for candidate in found] == [False, False, True, True, True, True]


def test_a_tiny_temperature_is_greedy():
    # Dividing by a temperature this small would overflow to infinity, and softmax of
    # infinities is NaN; below the threshold the answer is the greedy one anyway.
    logits = torch.tensor([0.5, 2.0, -1.0, 1.9])
    for temperature in (1e-40, 1e-5):
        assert adjust(logits, temperature, None).tolist() == [0.0, 1.0, 0.0, 0.0]
    assert not torch.isnan(adjust(logits * 1000, 1e-4, None)).any()


def test_negative_temperature_is_refused():
    with pytest.raises(ValueError):
        adjust(torch.tensor([1.0, 2.0]), -1.0, None)


def test_candidates_are_sorted_with_raw_logits():
    tok = tokeniser()
    logits = torch.tensor([1.0, 3.0, 2.0, 3.0] + [0.0] * (tok.vocab_size - 4))
    probs = adjust(logits, 1.0, None)
    listed = candidates(logits, probs, tok, k=3)
    # Ids 1 and 3 tie on probability, so the lower id comes first.
    assert [candidate["id"] for candidate in listed] == [1, 3, 2]
    assert listed[0] == {
        "id": 1,
        "text": tok.token_text(1),
        "logit": 3.0,
        "prob": pytest.approx(probs[1].item()),
    }


def test_forced_token_is_taken():
    model = tiny_model(opinionated=True)
    plain = run(model, seed=4)
    forced = run(model, seed=4, forced={2: 7})
    assert plain[2]["token"]["id"] != 7
    assert forced[2]["token"]["id"] == 7
    assert token_ids(forced)[:2] == token_ids(plain)[:2]
    # The candidates are still what the model thought; only the choice differs.
    assert forced[2]["candidates"] == plain[2]["candidates"]
    assert token_ids(forced)[3:] != token_ids(plain)[3:]
    # A forced run is as repeatable as any other.
    assert token_ids(run(model, seed=4, forced={2: 7})) == token_ids(forced)


def test_prompt_longer_than_context_is_cropped():
    long_prompt = prompt(200)
    for use_cache in (True, False):
        steps = run(ids=long_prompt, max_new_tokens=5, use_cache=use_cache)
        assert len(steps) == 5
        assert all(step["computed_positions"] == BLOCK_SIZE for step in steps)


def test_empty_prompt_is_refused():
    with pytest.raises(ValueError):
        list(generate(tiny_model(), tokeniser(), [], max_new_tokens=1))
