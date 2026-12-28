"""The inference lesson's cache measurements (`modellab/inference/cache_lab.py`), phase 1.

Every model here is a small random GPT built in the test, on the CPU, so nothing needs
model files. Timings are recorded, never asserted: the machine is shared.
"""

import json
import math

import pytest
import torch
from torch import nn

from modellab.inference import cache_lab
from modellab.inspect.model_prompt_forward import forward_macs
from modellab.kinds.memory import gpt_memory
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser
from prerequisites import needs_mps

TEXT = "the quick brown fox jumps over the lazy dog. THE END!"


def tokeniser() -> CharTokeniser:
    return CharTokeniser.train(TEXT)


def model_for(preset: str, vocab_size: int | None = None, seed: int = 0, **switches) -> GPT:
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=vocab_size or tokeniser().vocab_size, **PRESETS[preset], **switches))
    # Larger token embeddings make a random model's guesses depend on the context, so a
    # draw made wrongly (or a cache gone stale) changes the tokens, as with a trained run.
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)
    return model.eval()


def prompt(length: int, vocab_size: int | None = None, seed: int = 1) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size or tokeniser().vocab_size, (length,), generator=generator).tolist()


# Pure functions, each against a value worked by hand


def test_median_of_odd_and_even_counts():
    assert cache_lab.median([3.0, 1.0, 2.0]) == 2.0
    assert cache_lab.median([4.0, 1.0, 3.0, 2.0]) == 2.5
    with pytest.raises(ValueError):
        cache_lab.median([])


def test_overlapping_ranges_are_no_difference_this_machine_could_measure():
    # Cached 1 to 3 ms, uncached 2.5 to 5 ms: the ranges share 2.5 to 3.
    assert cache_lab.overlap_verdict([1.0, 2.0, 3.0], [2.5, 4.0, 5.0]) == {
        "overlap": True, "ratio": None, "words": "no difference this machine could measure",
    }
    # Ranges that only touch (3 and 3) overlap too: no gap between them was measured.
    assert cache_lab.overlap_verdict([1.0, 3.0], [3.0, 4.0])["overlap"] is True


def test_separate_ranges_give_the_ratio_of_the_medians():
    # Cached 1.0 to 1.2 ms (median 1.1), uncached 2 to 3 ms (median 2.5): 2.5 / 1.1.
    verdict = cache_lab.overlap_verdict([1.0, 1.2, 1.1], [2.0, 3.0, 2.5])
    assert verdict["overlap"] is False
    assert verdict["ratio"] == pytest.approx(2.5 / 1.1)
    assert verdict["words"] is None


def test_the_straight_line_through_points_on_a_line():
    # y = 1 + 2x exactly.
    assert cache_lab.straight_line([(0, 1), (1, 3), (2, 5)]) == pytest.approx({"fixed": 1.0, "per_position": 2.0})


def test_the_straight_line_by_least_squares():
    # Points (1, 2), (2, 3), (4, 7): mean x 7/3, mean y 4.
    # Sxy = (-4/3)(-2) + (-1/3)(-1) + (5/3)(3) = 24/3 = 8; Sxx = (16 + 1 + 25)/9 = 14/3.
    # Slope 8 / (14/3) = 12/7; value at 0: 4 - (12/7)(7/3) = 0.
    fit = cache_lab.straight_line([(1, 2), (2, 3), (4, 7)])
    assert fit["per_position"] == pytest.approx(12 / 7)
    assert fit["fixed"] == pytest.approx(0.0, abs=1e-12)


def test_the_straight_line_needs_two_lengths():
    assert cache_lab.straight_line([(8, 1.0)]) is None
    assert cache_lab.straight_line([(8, 1.0), (8, 2.0)]) is None


def test_multiply_adds_for_tiny_worked_by_hand():
    # Tiny: 2 layers, width C = 64, and here a vocabulary of V = 30.
    config = GPTConfig(vocab_size=30, **PRESETS["tiny"])
    # A prefill of 8 positions against 8 keys:
    #   layers' linear parts: 2 layers x 12 x 64 x 64 x 8 positions = 786,432
    #   scores and mix: 2 layers x 2 x 64 x 8 positions x 8 keys = 16,384
    #   head: 30 x 64 x 8 rows = 15,360
    assert cache_lab.multiply_adds(config, new_positions=8, keys=8) == {
        "linear": 786_432, "attention": 16_384, "head": 15_360, "total": 818_176,
    }
    # The cached second step: 1 new position against 9 keys.
    #   2 x 12 x 4,096 = 98,304; 2 x 2 x 64 x 9 = 2,304; 30 x 64 = 1,920.
    assert cache_lab.multiply_adds(config, new_positions=1, keys=9)["total"] == 98_304 + 2_304 + 1_920
    # Without the MLP a block's linear layers are qkv (3C²) and proj (C²): 4C².
    no_mlp = GPTConfig(vocab_size=30, **PRESETS["tiny"], use_mlp=False)
    assert cache_lab.multiply_adds(no_mlp, new_positions=1, keys=1)["linear"] == 2 * 4 * 64 * 64


@pytest.mark.parametrize("use_mlp", [True, False])
def test_multiply_adds_match_the_linear_layers_the_model_runs(use_mlp):
    model = model_for("tiny", use_mlp=use_mlp)
    counted = {"linear": 0, "head": 0}

    def count(module, inputs, output):
        rows = inputs[0].numel() // module.in_features
        counted["head" if module is model.head else "linear"] += rows * module.in_features * module.out_features

    hooks = [module.register_forward_hook(count) for module in model.modules() if isinstance(module, nn.Linear)]
    try:
        ids = prompt(8)
        cache: list = []
        with torch.no_grad():
            model(torch.tensor([ids]), cache=cache)
            first = dict(counted)
            counted.update(linear=0, head=0)
            model(torch.tensor([[ids[0]]]), cache=cache)
            second = dict(counted)
    finally:
        for hook in hooks:
            hook.remove()
    worked = cache_lab.multiply_adds(model.config, new_positions=8, keys=8)
    assert first == {"linear": worked["linear"], "head": worked["head"]}
    worked = cache_lab.multiply_adds(model.config, new_positions=1, keys=9)
    assert second == {"linear": worked["linear"], "head": worked["head"]}


@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("use_mlp", [True, False])
def test_multiply_adds_agree_with_the_labs_own_estimate(preset, use_mlp):
    # `inspect/model_prompt_forward.forward_macs` is the estimate behind the lab's work
    # limits; the lesson's count must not drift from it.
    config = GPTConfig(vocab_size=97, **PRESETS[preset], use_mlp=use_mlp)
    for new_positions, keys in ((config.block_size, config.block_size), (1, 9), (5, 40), (1, config.block_size)):
        assert cache_lab.multiply_adds(config, new_positions=new_positions, keys=keys)["total"] == forward_macs(
            config, keys, keys - new_positions)


def test_prompt_lengths_are_powers_of_two_from_8_and_the_context_less_2():
    assert cache_lab.prompt_lengths(64) == [8, 16, 32, 62]
    assert cache_lab.prompt_lengths(128) == [8, 16, 32, 64, 126]
    assert cache_lab.prompt_lengths(66) == [8, 16, 32, 64]
    assert cache_lab.prompt_lengths(8) == [6]


def test_worst_gap_finds_the_largest_difference_and_its_step():
    a = [torch.tensor([1.0, -2.0]), torch.tensor([0.5, 4.0])]
    b = [torch.tensor([1.0, -2.25]), torch.tensor([0.5, 3.5])]
    # Step 0 differs by 0.25, step 1 by 0.5; the largest logit at step 1 is 4.
    assert cache_lab.worst_gap(a, b) == {"gap": 0.5, "step": 1, "largest_logit": 4.0}
    assert cache_lab.worst_gap([torch.tensor([2.0])], [torch.tensor([2.0])]) == {
        "gap": 0.0, "step": 0, "largest_logit": 2.0,
    }


def test_first_parting_position():
    assert cache_lab.parted_at([1, 2, 3], [1, 2, 3]) is None
    assert cache_lab.parted_at([1, 2, 3], [1, 5, 3]) == 1


# The cache's bytes


def test_small_cache_bytes_worked_by_hand():
    # Small: 4 layers, width 128, float32. Per token 2 (key and value) x 4 x 128 x 4 bytes.
    config = GPTConfig(vocab_size=30, **PRESETS["small"])
    assert cache_lab.bytes_per_token_formula(config) == 4_096
    assert cache_lab.bytes_per_token_formula(config) * 128 == 524_288


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_cache_bytes_from_the_tensors_equal_the_formula(preset):
    model = model_for(preset)
    config = model.config
    ids = prompt(config.block_size)
    cache: list = []
    with torch.no_grad():
        model(torch.tensor([ids]), cache=cache)
    per_token = gpt_memory(config, model.parameter_count(), 1, "cpu")["inference"]["kv_cache"]["bytes_per_context_token"]
    assert cache_lab.bytes_per_token_formula(config) == per_token
    assert cache_lab.cache_bytes(cache) == per_token * config.block_size
    table = cache_lab.cache_table(cache)
    assert len(table) == config.n_layer
    head_size = config.n_embd // config.n_head
    assert table[0] == {
        "layer": 0, "key_shape": [1, config.n_head, config.block_size, head_size],
        "value_shape": [1, config.n_head, config.block_size, head_size], "dtype": "float32",
        "bytes": 2 * config.block_size * config.n_embd * 4,
    }
    assert sum(row["bytes"] for row in table) == cache_lab.cache_bytes(cache)


def test_weights_bytes_count_the_tied_table_once():
    model = model_for("tiny")
    assert cache_lab.weights_bytes(model) == model.parameter_count() * 4


# One reply, measured


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize(("temperature", "top_k"), [(0.0, None), (0.9, None), (1.3, 5)])
def test_a_reply_writes_the_same_tokens_as_the_lab_sampler(use_cache, temperature, top_k):
    model = model_for("tiny")
    ids = prompt(6)
    reply = cache_lab.run_reply(model, ids, max_new_tokens=40, temperature=temperature, top_k=top_k, seed=3,
                                use_cache=use_cache)
    steps = list(generate(model, tokeniser(), ids, max_new_tokens=40, temperature=temperature, top_k=top_k,
                          seed=3, use_cache=use_cache))
    assert [row["token"] for row in reply.rows] == [step["token"]["id"] for step in steps]
    assert [(row["computed_positions"], row["reused_positions"]) for row in reply.rows] == [
        (step["computed_positions"], step["reused_positions"]) for step in steps
    ]


def test_the_sampled_settings_test_would_see_a_wrong_draw():
    # Greedy agrees whatever the draw does; at temperature 0.9 two seeds part, so the
    # comparison above would fail if the seed or the draw were wired wrongly.
    model = model_for("tiny")
    ids = prompt(6)
    one = cache_lab.run_reply(model, ids, max_new_tokens=40, temperature=0.9, seed=3)
    other = cache_lab.run_reply(model, ids, max_new_tokens=40, temperature=0.9, seed=4)
    assert [row["token"] for row in one.rows] != [row["token"] for row in other.rows]


def test_a_reply_row_holds_times_positions_bytes_and_work():
    model = model_for("tiny")
    reply = cache_lab.run_reply(model, prompt(5), max_new_tokens=3)
    first, second = reply.rows[0], reply.rows[1]
    assert set(first) == {"index", "token", "drawn", "forward_ms", "pick_ms", "computed_positions",
                          "reused_positions", "cache_bytes", "multiply_adds"}
    assert first["forward_ms"] >= 0 and first["pick_ms"] >= 0
    per_token = cache_lab.bytes_per_token_formula(model.config)
    # After the prefill the cache holds the 5 prompt positions; after step 1, 6.
    assert (first["cache_bytes"], second["cache_bytes"]) == (5 * per_token, 6 * per_token)
    assert first["multiply_adds"] == cache_lab.multiply_adds(model.config, new_positions=5, keys=5)["total"]
    assert second["multiply_adds"] == cache_lab.multiply_adds(model.config, new_positions=1, keys=6)["total"]
    uncached = cache_lab.run_reply(model, prompt(5), max_new_tokens=3, use_cache=False)
    assert [row["cache_bytes"] for row in uncached.rows] == [0, 0, 0]
    assert uncached.rows[1]["multiply_adds"] == cache_lab.multiply_adds(model.config, new_positions=6, keys=6)["total"]


@pytest.mark.parametrize("use_cache", [True, False])
def test_a_reply_keeps_only_the_last_positions_logits(use_cache):
    # A view of the last row would keep every step's whole (1, T, V) logits alive: for an
    # uncached Medium reply over the full context with a vocabulary of 8,192, about 1 GB.
    model = model_for("tiny")
    reply = cache_lab.run_reply(model, prompt(10), max_new_tokens=5, use_cache=use_cache)
    V = model.config.vocab_size
    assert [row.untyped_storage().nbytes() for row in reply.logits] == [V * 4] * 5


def test_a_fed_reply_draws_its_own_tokens_but_reads_the_fed_ones():
    model = model_for("tiny")
    ids = prompt(5)
    fed = [0, 1, 2, 3]
    reply = cache_lab.run_reply(model, ids, max_new_tokens=4, temperature=1.0, seed=2, use_cache=False, feed=fed)
    assert [row["token"] for row in reply.rows] == fed
    free = cache_lab.run_reply(model, ids, max_new_tokens=1, temperature=1.0, seed=2, use_cache=False)
    assert reply.rows[0]["drawn"] == free.rows[0]["token"]


def test_a_reply_past_the_context_is_refused():
    model = model_for("tiny")
    with pytest.raises(ValueError, match="context"):
        cache_lab.run_reply(model, prompt(60), max_new_tokens=5)


def test_a_model_without_the_causal_mask_is_refused_with_its_own_reason():
    model = model_for("tiny", use_causal_mask=False)
    for call in (
        lambda: cache_lab.first_and_second(model, prompt(64), repetitions=1),
        lambda: cache_lab.reply_both_ways(model, prompt(5), max_new_tokens=3, repetitions=1),
        lambda: cache_lab.changed_prompt(model, prompt(20), position=4, replacement=0, repetitions=1),
    ):
        with pytest.raises(ValueError, match="cannot use the key-value cache"):
            call()


# Section 2: the first token and the second


def test_first_and_second_against_prompt_length():
    model = model_for("tiny")
    result = cache_lab.first_and_second(model, prompt(64), repetitions=2)
    assert result["lengths"] == [8, 16, 32, 62]
    rows = result["rows"]
    # At every length one warm-up of each way, then two of each way, interleaved:
    # cached, uncached, cached, uncached.
    for start, length in zip(range(0, len(rows), 6), [8, 16, 32, 62], strict=True):
        assert [(row["length"], row["cache"], row["warmup"]) for row in rows[start:start + 6]] == [
            (length, True, True), (length, False, True), (length, True, False), (length, False, False),
            (length, True, False), (length, False, False),
        ]
    assert len(rows) == 4 * (1 + 2) * 2
    for row in rows:
        P = row["length"]
        assert row["positions"] == ([P, 1] if row["cache"] else [P, P + 1])
        assert len(row["forward_ms"]) == 2 and len(row["multiply_adds"]) == 2
        assert "load_before" in row and "load_after" in row
    summary = result["summary"]
    assert [entry["length"] for entry in summary["by_length"]] == [8, 16, 32, 62]
    entry = summary["by_length"][0]
    assert set(entry) == {"length", "first_cached", "second_cached", "first_uncached", "second_uncached",
                          "second_step"}
    assert set(entry["first_cached"]) == {"median", "min", "max", "count"}
    assert entry["first_cached"]["count"] == 2
    assert set(summary["fit"]) == {"fixed", "per_position"}
    json.dumps(result)


def test_the_summary_uses_kept_repetitions_only():
    def row(P, cache, warmup, first, second):
        return {"length": P, "cache": cache, "warmup": warmup, "forward_ms": [first, second]}

    rows = [row(8, True, True, 100.0, 100.0), row(8, False, True, 100.0, 100.0)]
    for P, base in ((8, 1.0), (16, 2.0)):
        for shift in (0.0, 0.2):
            rows += [row(P, True, False, base + shift, 0.5 + shift), row(P, False, False, base + shift, base + 5)]
    summary = cache_lab.summarise_first_and_second(rows)
    eight = summary["by_length"][0]
    assert eight["first_cached"] == pytest.approx({"median": 1.1, "min": 1.0, "max": 1.2, "count": 2})
    # Cached second 0.5 to 0.7 against uncached 6.0 to 6.0: separate, ratio 6 / 0.6.
    assert eight["second_step"]["overlap"] is False
    assert eight["second_step"]["ratio"] == pytest.approx(6.0 / 0.6)
    # Uncached first-step medians 1.1 at 8 and 2.1 at 16: slope 1/8, value at 0 0.1.
    assert summary["fit"] == pytest.approx({"fixed": 0.1, "per_position": 0.125})


def test_first_and_second_needs_a_long_enough_prompt():
    with pytest.raises(ValueError, match="62"):
        cache_lab.first_and_second(model_for("tiny"), prompt(20), repetitions=1)


# Section 3 and 4: one reply both ways, and what the cache holds


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_one_reply_both_ways_agrees(preset):
    model = model_for(preset)
    result = cache_lab.reply_both_ways(model, prompt(10), max_new_tokens=24, temperature=0.9, top_k=None, seed=5,
                                       repetitions=2)
    reps = result["repetitions"]
    assert [(rep["cache"], rep["warmup"]) for rep in reps] == [
        (True, True), (False, True), (True, False), (False, False), (True, False), (False, False),
    ]
    assert all(len(rep["steps"]) == 24 for rep in reps)
    same = result["same"]
    assert same["tokens_equal"] is True and same["parted_at"] is None
    # Bound: the design-time probe's worst gap over a whole context was 1.5e-6 (Medium).
    assert same["worst_gap"]["gap"] < 1e-5
    assert len(same["gap_by_step"]) == 24
    holds = result["cache"]
    assert holds["positions"] == 10 + 24 - 1
    assert holds["bytes"] == holds["bytes_per_token_formula"] * holds["positions"]
    assert holds["bytes_per_token_measured"] == holds["bytes_per_token_formula"]
    assert holds["full_context_bytes"] == holds["bytes_per_token_formula"] * model.config.block_size
    assert holds["weights_bytes"] == cache_lab.weights_bytes(model)
    assert len(holds["layers"]) == model.config.n_layer
    json.dumps(result)


def test_one_reply_both_ways_reports_where_tokens_part():
    # The uncached run is fed the cached run's tokens and draws its own; if a draw
    # differed it is reported. Here the uncached run is given another seed to force it.
    model = model_for("tiny")
    cached = cache_lab.run_reply(model, prompt(5), max_new_tokens=20, temperature=1.0, seed=1)
    uncached = cache_lab.run_reply(model, prompt(5), max_new_tokens=20, temperature=1.0, seed=2, use_cache=False,
                                   feed=[row["token"] for row in cached.rows])
    same = cache_lab.compare_replies(cached, uncached)
    assert same["tokens_equal"] is False
    assert same["parted_at"] == cache_lab.parted_at([r["token"] for r in cached.rows],
                                                    [r["drawn"] for r in uncached.rows])
    # Fed the same tokens, the logits stay comparable at every step.
    assert same["worst_gap"]["gap"] < 1e-5


# Section 5: change one token of the prompt


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_a_changed_token_leaves_earlier_keys_and_values_exactly_equal(preset):
    model = model_for(preset)
    original = prompt(24)
    p = 10
    replacement = (original[p] + 1) % model.config.vocab_size
    changed = original[:p] + [replacement] + original[p + 1:]
    cache_a, cache_b = [], []
    with torch.no_grad():
        model(torch.tensor([original]), cache=cache_a)
        model(torch.tensor([changed]), cache=cache_b)
    for layer, ((k_a, v_a), (k_b, v_b)) in enumerate(zip(cache_a, cache_b)):
        # Before p: exactly equal, bit for bit (masked weights are exactly 0).
        assert torch.equal(k_a[:, :, :p], k_b[:, :, :p]) and torch.equal(v_a[:, :, :p], v_b[:, :, :p])
        if layer == 0:
            # Layer 0's keys and values depend only on their own token and position.
            assert torch.equal(k_a[:, :, p + 1:], k_b[:, :, p + 1:])
            assert torch.equal(v_a[:, :, p + 1:], v_b[:, :, p + 1:])
    difference = cache_lab.cache_difference(cache_a, cache_b)
    for name in ("keys", "values"):
        grid = difference[name]
        assert len(grid) == model.config.n_layer and all(len(row) == 24 for row in grid)
        assert all(value == 0.0 for row in grid for value in row[:p])
        assert grid[0][p] > 1e-6 and all(value == 0.0 for value in grid[0][p + 1:])
        # From layer 1 on, every position from p attended to p in the layer before.
        assert all(value > 1e-6 for row in grid[1:] for value in row[p:])


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_changed_prompt_reuse_against_rebuild(preset):
    model = model_for(preset)
    original = prompt(24)
    p = 10
    replacement = (original[p] + 1) % model.config.vocab_size
    result = cache_lab.changed_prompt(model, original, position=p, replacement=replacement, repetitions=2)
    assert result["changed"][p] == replacement and result["changed"][:p] == original[:p]
    assert result["positions"] == {"rebuild": 24, "reuse": 24 - p}
    assert result["reused_positions"] == p
    reps = result["repetitions"]
    assert [(rep["way"], rep["warmup"]) for rep in reps] == [
        ("rebuild", True), ("reuse", True), ("rebuild", False), ("reuse", False), ("rebuild", False), ("reuse", False),
    ]
    assert all(rep["forward_ms"] >= 0 and "load_before" in rep for rep in reps)
    # (c) against (b): different lengths are computed, so not bitwise; bound 1e-5 (the
    # design-time probe's worst gap over a full Medium context was 1.5e-6).
    assert result["worst_gap"]["gap"] < 1e-5
    assert all(value == 0.0 for row in result["difference"]["keys"] for value in row[:p])
    assert set(result["summary"]) == {"rebuild", "reuse", "comparison"}
    json.dumps(result)


def test_changed_prompt_at_position_0_has_nothing_to_reuse():
    model = model_for("tiny")
    original = prompt(12)
    result = cache_lab.changed_prompt(model, original, position=0, replacement=(original[0] + 1) % 20,
                                      repetitions=1)
    assert result["reused_positions"] == 0
    assert result["positions"] == {"rebuild": 12, "reuse": 12}


def test_changed_prompt_refuses_a_bad_change():
    model = model_for("tiny")
    original = prompt(12)
    with pytest.raises(ValueError):
        cache_lab.changed_prompt(model, original, position=12, replacement=0, repetitions=1)
    with pytest.raises(ValueError):
        cache_lab.changed_prompt(model, original, position=3, replacement=original[3], repetitions=1)
    with pytest.raises(ValueError):
        cache_lab.changed_prompt(model, original, position=3, replacement=model.config.vocab_size, repetitions=1)


# MPS: structure only; timings and gaps there are shown as measured, never asserted.


@needs_mps
def test_a_reply_runs_on_mps():
    model = model_for("tiny").to("mps")
    result = cache_lab.reply_both_ways(model, prompt(5), max_new_tokens=4, repetitions=1)
    assert len(result["repetitions"]) == 4
    assert math.isfinite(result["same"]["worst_gap"]["gap"])
