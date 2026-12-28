"""Patching hooks on small random-weight GPTs: exactness, batching and clean-up."""

from dataclasses import replace

import pytest
import torch

from modellab.interventions.hooks import Activations, Patch, capture, patched_logits
from modellab.interventions.metric import margin, margins, restored_share
from modellab.model.edits import Edits
from modellab.model.gpt import GPT, PRESETS, GPTConfig

CLEAN = [3, 5, 7, 2, 9, 4, 1, 6]
CORRUPTED = [3, 5, 7, 8, 9, 4, 1, 6]  # position 3 changed
CHANGED = 3
A, B = 1, 2  # the two answers: any two tokens will do for exactness

BREAK_IT = {
    "full": {},
    "no_position": {"use_position": False},
    "no_causal_mask": {"use_causal_mask": False},
    "no_residual": {"use_residual": False},
    "no_layer_norm": {"use_layer_norm": False},
    "no_mlp": {"use_mlp": False},
    "untied": {"tie_weights": False},
}


def build(seed=0, **fields) -> GPT:
    settings = {"vocab_size": 23, "n_layer": 2, "n_head": 2, "n_embd": 16, "block_size": 16, **fields}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(GPTConfig(**settings))
        # Larger weights than the training start, so margins and shares are not all
        # near zero; the arithmetic under test does not depend on their size.
        for parameter in model.parameters():
            parameter.data.mul_(5)
    return model.requires_grad_(False).eval()


def no_hooks(model: GPT) -> bool:
    return all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())


def rows_for(kind, layer, positions, head=None):
    return [[Patch(kind, layer, (p,), head)] for p in positions]


def alone(model, ids, source, rows):
    """Each row in a batch of its own. Exactness is asserted on these: a batch of several
    rows can differ from one row in the last bits of a float (measured as epsilon below)."""
    return torch.cat([patched_logits(model, ids, source, [row]) for row in rows])


def sites(model: GPT):
    """Every (kind, layer, head) this model has, with heads patched at every position."""
    c = model.config
    yield from (("resid", layer, None) for layer in range(c.n_layer + 1))
    yield from (("attn", layer, None) for layer in range(c.n_layer))
    if c.use_mlp:
        yield from (("mlp", layer, None) for layer in range(c.n_layer))
    yield from (("head", layer, head) for layer in range(c.n_layer) for head in range(c.n_head))


@pytest.mark.parametrize("shape", BREAK_IT)
def test_capture_reads_the_five_hook_places(shape):
    model = build(**BREAK_IT[shape])
    c = model.config
    acts = capture(model, CLEAN)
    logits, _ = model(torch.tensor([CLEAN]))
    assert torch.equal(acts.logits, logits[0, -1])
    assert len(acts.resid) == c.n_layer + 1 and len(acts.attn) == len(acts.heads) == c.n_layer
    assert len(acts.mlp) == (c.n_layer if c.use_mlp else 0)
    for layer, block in enumerate(model.blocks):
        # The head outputs side by side, through the projection, are the attention output.
        projected = acts.heads[layer] @ block.attn.proj.weight.T + block.attn.proj.bias
        torch.testing.assert_close(projected, acts.attn[layer], rtol=1e-5, atol=1e-4)
        stream = acts.resid[layer] + acts.attn[layer] if c.use_residual else acts.attn[layer]
        if c.use_mlp:
            stream = stream + acts.mlp[layer] if c.use_residual else acts.mlp[layer]
        assert torch.equal(stream, acts.resid[layer + 1])
    assert no_hooks(model)


@pytest.mark.parametrize("shape", [name for name in BREAK_IT if name != "no_causal_mask"])
def test_patching_before_the_change_restores_exactly_zero(shape):
    model = build(**BREAK_IT[shape])
    clean, corrupted = capture(model, CLEAN), capture(model, CORRUPTED)
    base = margin(corrupted.logits, A, B)
    for kind, layer, head in sites(model):
        rows = rows_for(kind, layer, range(CHANGED), head)
        assert margins(alone(model, CORRUPTED, clean, rows), A, B) == [base] * CHANGED, (kind, layer)
        # The reverse patch (corrupted into clean) moves the clean margin by exactly 0 there.
        back = margins(alone(model, CLEAN, corrupted, rows), A, B)
        assert back == [margin(clean.logits, A, B)] * CHANGED, (kind, layer)
    assert no_hooks(model)


@pytest.mark.parametrize("shape", BREAK_IT)
def test_patching_a_run_with_its_own_activations_changes_nothing(shape):
    model = build(**BREAK_IT[shape])
    corrupted = capture(model, CORRUPTED)
    base = margin(corrupted.logits, A, B)
    T = len(CORRUPTED)
    for kind, layer, head in sites(model):
        rows = rows_for(kind, layer, range(T), head) + [[Patch(kind, layer, tuple(range(T)), head)]]
        assert margins(alone(model, CORRUPTED, corrupted, rows), A, B) == [base] * (T + 1), (kind, layer)


@pytest.mark.parametrize("shape", BREAK_IT)
def test_every_position_at_the_embeddings_or_the_last_block_restores_exactly_one(shape):
    model = build(**BREAK_IT[shape])
    clean, corrupted = capture(model, CLEAN), capture(model, CORRUPTED)
    good, bad = margin(clean.logits, A, B), margin(corrupted.logits, A, B)
    everywhere = tuple(range(len(CLEAN)))
    rows = [[Patch("resid", 0, everywhere)], [Patch("resid", model.config.n_layer, everywhere)]]
    patched = margins(alone(model, CORRUPTED, clean, rows), A, B)
    assert [restored_share(value, clean=good, corrupted=bad) for value in patched] == [1.0, 1.0]
    # The last block's output at the last position alone is what the scores are read from.
    last = [[Patch("resid", model.config.n_layer, (len(CLEAN) - 1,))]]
    assert margins(patched_logits(model, CORRUPTED, clean, last), A, B) == [good]
    # With one changed token, the embeddings at that position make the two inputs the same.
    only = [[Patch("resid", 0, (CHANGED,))]]
    assert margins(patched_logits(model, CORRUPTED, clean, only), A, B) == [good]


@pytest.mark.parametrize("shape", BREAK_IT)
def test_every_head_of_a_layer_equals_the_attention_output_exactly(shape):
    model = build(**BREAK_IT[shape])
    clean = capture(model, CLEAN)
    everywhere = tuple(range(len(CLEAN)))
    for layer in range(model.config.n_layer):
        heads = [Patch("head", layer, everywhere, head) for head in range(model.config.n_head)]
        rows = [heads, [Patch("attn", layer, everywhere)]]
        both = alone(model, CORRUPTED, clean, rows)
        assert torch.equal(both[0], both[1]), layer


def test_shares_do_not_add_up():
    # A fixture where they do not, so no later code can assume they do.
    model = build(seed=0)
    clean, corrupted = capture(model, CLEAN), capture(model, CORRUPTED)
    good, bad = margin(clean.logits, A, B), margin(corrupted.logits, A, B)
    everywhere = tuple(range(len(CLEAN)))
    one, two = (Patch("head", 0, everywhere, head) for head in (0, 1))
    alone = margins(patched_logits(model, CORRUPTED, clean, [[one], [two], [one, two]]), A, B)
    first, second, together = (restored_share(value, clean=good, corrupted=bad) for value in alone)
    assert abs(first + second - together) > 0.05, (first, second, together)
    # Positions of one site patched separately do not add to all positions at once either.
    # (Layer 0: in the last layer only the last position reaches the scores, so there they do.)
    separate = margins(patched_logits(model, CORRUPTED, clean, rows_for("attn", 0, everywhere)), A, B)
    whole = margins(patched_logits(model, CORRUPTED, clean, [[Patch("attn", 0, everywhere)]]), A, B)
    added = sum(restored_share(value, clean=good, corrupted=bad) for value in separate)
    assert abs(added - restored_share(whole[0], clean=good, corrupted=bad)) > 0.05


@pytest.mark.parametrize("shape", BREAK_IT)
def test_zeroing_a_head_through_the_hook_matches_edits_zero_ablation_exactly(shape):
    model = build(**BREAK_IT[shape])
    clean = capture(model, CLEAN)
    zeros = replace(clean, heads=tuple(torch.zeros_like(value) for value in clean.heads))
    everywhere = tuple(range(len(CLEAN)))
    for layer in range(model.config.n_layer):
        for head in range(model.config.n_head):
            hooked = patched_logits(model, CLEAN, zeros, [[Patch("head", layer, everywhere, head)]])
            edits = Edits({"components": [{"kind": "head", "layer": layer, "head": head}], "mode": "zero"},
                          model.config)
            with torch.inference_mode():
                edited, _ = model(torch.tensor([CLEAN]), edits=edits)
            assert torch.equal(hooked[0], edited[0, -1]), (layer, head)


def preset_model(name: str) -> GPT:
    return build(seed=11, vocab_size=65, **PRESETS[name])


def measure_epsilon(model: GPT, length: int, every: int) -> float:
    """The largest difference between a batched and a one-at-a-time patched margin,
    over every site kind and layer, for every `every`-th row of each batch."""
    vocab = model.config.vocab_size
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        clean_ids = torch.randint(vocab, (length,)).tolist()
    corrupted_ids = list(clean_ids)
    corrupted_ids[length // 3] = (clean_ids[length // 3] + 1) % vocab
    clean = capture(model, clean_ids)
    c = model.config
    batches = [rows_for(kind, layer, range(length)) for kind, layer, _ in sites(model) if kind != "head"]
    everywhere = tuple(range(length))
    for layer in range(c.n_layer):
        batches.append([[Patch("head", layer, everywhere, head)] for head in range(c.n_head)])
        batches.append([[Patch("head", layer, (p,), head)] for head in range(c.n_head) for p in range(length)])
    epsilon = 0.0
    for rows in batches:
        together = margins(patched_logits(model, corrupted_ids, clean, rows), A, B)
        for index in range(0, len(rows), every):
            alone, = margins(patched_logits(model, corrupted_ids, clean, [rows[index]]), A, B)
            epsilon = max(epsilon, abs(together[index] - alone))
    return epsilon


@pytest.mark.parametrize("preset, every", [("fixture", 1), ("tiny", 1), ("small", 5), ("medium", 17)])
def test_batched_patching_matches_one_at_a_time_within_the_threshold_bound(preset, every):
    # The "told apart" threshold of 1.0 must be at least 1,000 times the largest batching
    # difference, so arithmetic can move a share by at most 0.001 (the page's third
    # decimal). Every row is compared on Tiny; on the larger presets every `every`-th row
    # of each full batch, to keep the test short. Measured values are in the design's
    # phase 1 notes.
    from modellab.interventions.pairs import TOLD_APART

    # "fixture" is this file's width-16 model, the one shape where batching was seen to
    # change the last bits on the owner's Mac (the presets measured 0.0 there).
    model, length = (build(seed=12), 16) if preset == "fixture" else (preset_model(preset), 32)
    epsilon = measure_epsilon(model, length, every)
    assert TOLD_APART >= 1_000 * epsilon, epsilon


class Stop(Exception):
    pass


def test_hooks_are_removed_after_a_normal_run_a_stop_and_an_exception():
    model = build()
    clean = capture(model, CLEAN)
    rows = rows_for("resid", 1, range(len(CLEAN)))
    patched_logits(model, CORRUPTED, clean, rows)
    assert no_hooks(model)

    calls = []

    def check_stop():
        calls.append(1)
        if len(calls) == 2:  # inside the forward pass, before the second block
            raise Stop

    with pytest.raises(Stop):
        patched_logits(model, CORRUPTED, clean, rows, check_stop=check_stop)
    assert len(calls) == 2 and no_hooks(model)
    calls.clear()
    with pytest.raises(Stop):
        capture(model, CLEAN, check_stop=check_stop)
    assert no_hooks(model)

    # A replacement of the wrong size fails inside the hook itself.
    broken = replace(clean, attn=(clean.attn[0][:, :3], clean.attn[1]))
    with pytest.raises(RuntimeError):
        patched_logits(model, CORRUPTED, broken, rows_for("attn", 0, range(2)))
    assert no_hooks(model)


def test_refuses_a_model_that_is_training_or_already_hooked():
    model = build()
    clean = capture(model, CLEAN)
    handle = model.blocks[0].register_forward_hook(lambda *args: None)
    with pytest.raises(ValueError, match="hooks"):
        patched_logits(model, CORRUPTED, clean, rows_for("resid", 1, range(2)))
    handle.remove()
    model.train()
    with pytest.raises(ValueError, match="eval"):
        capture(model, CLEAN)


def test_refuses_sites_the_model_does_not_have():
    model = build(use_mlp=False)
    clean = capture(model, CLEAN)
    for patch in (Patch("mlp", 0, (0,)), Patch("resid", 3, (0,)), Patch("head", 0, (0,), 2),
                  Patch("head", 0, (0,)), Patch("attn", 0, (8,)), Patch("attn", 0, ())):
        with pytest.raises(ValueError):
            patched_logits(model, CORRUPTED, clean, [[patch]])
    assert isinstance(clean, Activations)
