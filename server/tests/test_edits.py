"""Edits: replacing an attention head's or an MLP's output inside a forward pass."""

import pytest
import torch

from modellab.model.edits import NO_EDITS, Edits
from modellab.model.gpt import GPT, PRESETS, Capture, GPTConfig

VOCAB = 50


def model(**changes) -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=VOCAB, **{**PRESETS["tiny"], **changes})).eval()


def random_idx(batch: int = 2, length: int = 10, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, length), generator=generator)


def edits(net: GPT, *components: tuple, mode: str = "zero") -> Edits:
    """Edits for `net` from (kind, layer, head) tuples."""
    ablation = {"components": [{"kind": k, "layer": l, "head": h} for k, l, h in components], "mode": mode}
    return Edits(ablation, net.config)


def run(net: GPT, idx: torch.Tensor, edit: Edits | None = None) -> tuple[torch.Tensor, Capture]:
    capture = Capture()
    with torch.no_grad():
        logits, _ = net(idx, capture=capture, edits=edit)
    return logits, capture


def test_empty_edits_change_nothing():
    net = model()
    plain, _ = run(net, random_idx())
    for mode in ("zero", "mean"):
        edited, _ = run(net, random_idx(), edits(net, mode=mode))
        assert torch.allclose(plain, edited)


def test_zeroing_every_component_of_a_block_equals_skipping_it():
    net = model()
    # Give the attention's output projection a bias that is not zero (a fresh model's
    # biases all start at zero), to show the one thing zeroing every head leaves.
    with torch.no_grad():
        net.blocks[0].attn.proj.bias.normal_()
    every = [("head", 0, head) for head in range(net.config.n_head)] + [("mlp", 0, None)]
    _, capture = run(net, random_idx(), edits(net, *every))
    bias = net.blocks[0].attn.proj.bias.detach()
    # The block adds nothing but the projection's bias, the same for every token.
    assert torch.allclose(capture.resid[1], capture.resid[0] + bias, atol=1e-6)

    # With that bias at zero, the block is skipped exactly: the logits are those of the
    # embeddings going straight to the second block.
    with torch.no_grad():
        net.blocks[0].attn.proj.bias.zero_()
        logits, capture = run(net, random_idx(), edits(net, *every))
        skipped, _, _ = net.blocks[1](capture.resid[0])
        assert torch.allclose(logits, net.unembed(skipped), atol=1e-5)


def test_zeroing_a_blocks_heads_its_bias_and_its_mlp_skips_it_exactly():
    net = model()
    with torch.no_grad():
        net.blocks[0].attn.proj.bias.normal_()
    every = [("head", 0, head) for head in range(net.config.n_head)] + [("mlp", 0, None), ("attn_bias", 0, None)]
    logits, capture = run(net, random_idx(), edits(net, *every))
    assert torch.allclose(capture.resid[1], capture.resid[0], atol=1e-6)
    with torch.no_grad():
        skipped, _, _ = net.blocks[1](capture.resid[0])
    assert torch.allclose(logits, net.unembed(skipped), atol=1e-5)


def test_removing_only_the_attention_bias_takes_it_away_from_the_stream():
    net = model(use_mlp=False)
    with torch.no_grad():
        net.blocks[1].attn.proj.bias.normal_()
    _, plain = run(net, random_idx())
    _, edited = run(net, random_idx(), edits(net, ("attn_bias", 1, None)))
    bias = net.blocks[1].attn.proj.bias.detach()
    assert torch.allclose(plain.resid[2] - edited.resid[2], bias.expand_as(plain.resid[2]), atol=1e-6)


def test_the_mean_of_the_attention_bias_is_the_bias_itself():
    """The bias is the same at every position, so its average over the prompt is
    itself: mean replacement leaves it, as it leaves any constant output."""
    net = model()
    with torch.no_grad():
        net.blocks[0].attn.proj.bias.normal_()
    plain, _ = run(net, random_idx())
    edited, _ = run(net, random_idx(), edits(net, ("attn_bias", 0, None), mode="mean"))
    assert torch.allclose(plain, edited)


def test_one_head_zeroed_changes_the_output_and_others_stay():
    net = model()
    plain, _ = run(net, random_idx())
    one, _ = run(net, random_idx(), edits(net, ("head", 1, 0)))
    other, _ = run(net, random_idx(), edits(net, ("head", 1, 1)))
    assert not torch.allclose(plain, one) and not torch.allclose(one, other)


def test_mean_edit_replaces_with_position_mean():
    net = model()
    edit = edits(net, ("head", 0, 1), ("mlp", 1, None), mode="mean")
    out = torch.randn(2, net.config.n_head, 10, 32)  # (B, H, T, D)
    heads = edit.layer(0).edit_heads(out)
    # Head 1 is its own mean over the 10 positions, the same vector at every position;
    # head 0 is untouched.
    assert torch.allclose(heads[:, 1], out[:, 1].mean(dim=1, keepdim=True).expand(-1, 10, -1))
    assert torch.equal(heads[:, 0], out[:, 0])
    mlp_out = torch.randn(2, 10, 64)  # (B, T, C)
    assert torch.allclose(edit.layer(1).edit_mlp(mlp_out), mlp_out.mean(dim=1, keepdim=True).expand(-1, 10, -1))
    # Each layer edits only what was named in it; a layer with nothing named has no edits.
    assert torch.equal(edit.layer(0).edit_mlp(mlp_out), mlp_out)
    assert torch.equal(edit.layer(1).edit_heads(out), out)
    assert edits(net, ("mlp", 1, None)).layer(0) is NO_EDITS


def test_mean_ablating_a_head_changes_the_stream_differently_from_zeroing_it():
    net = model()
    idx = random_idx()  # T = 10
    _, plain = run(net, idx)
    _, mean = run(net, idx, edits(net, ("head", 0, 1), mode="mean"))
    _, zero = run(net, idx, edits(net, ("head", 0, 1), mode="zero"))
    # The embeddings are untouched; the stream after the edited block is not.
    assert torch.equal(mean.resid[0], plain.resid[0])
    assert not torch.allclose(mean.resid[1], plain.resid[1], atol=1e-6)
    assert not torch.allclose(mean.resid[1], zero.resid[1], atol=1e-6)


def test_mean_of_one_position_is_the_output_itself():
    net = model()
    every = [("head", 0, 0), ("head", 1, 1), ("mlp", 0, None), ("mlp", 1, None)]
    idx = random_idx(length=1)
    plain, _ = run(net, idx)
    mean, _ = run(net, idx, edits(net, *every, mode="mean"))
    zero, _ = run(net, idx, edits(net, *every, mode="zero"))
    assert torch.allclose(plain, mean, atol=1e-6)
    assert not torch.allclose(plain, zero)


def test_edits_with_cache_is_refused():
    net = model()
    with pytest.raises(ValueError, match="cache"):
        net(random_idx(), cache=[], edits=edits(net, ("mlp", 0, None)))


@pytest.mark.parametrize(
    ("ablation", "words"),
    [
        ({"components": [{"kind": "head", "layer": 2, "head": 0}], "mode": "zero"}, "layer 2"),
        ({"components": [{"kind": "head", "layer": -1, "head": 0}], "mode": "zero"}, "layer -1"),
        ({"components": [{"kind": "head", "layer": 0, "head": 2}], "mode": "zero"}, "head 2"),
        ({"components": [{"kind": "head", "layer": 0, "head": None}], "mode": "zero"}, "head"),
        ({"components": [{"kind": "mlp", "layer": 0, "head": 1}], "mode": "zero"}, "head"),
        ({"components": [{"kind": "neuron", "layer": 0, "head": None}], "mode": "zero"}, "neuron"),
        ({"components": [{"kind": "attn_bias", "layer": 0, "head": 0}], "mode": "zero"}, "head 0"),
        ({"components": [{"kind": "attn_bias", "layer": 2}], "mode": "zero"}, "layer 2"),
        ({"components": [], "mode": "average"}, "average"),
        ({"components": [{"kind": "head", "layer": True, "head": 0}], "mode": "zero"}, "whole number"),
        ({"components": [{"kind": "head", "layer": "0", "head": 0}], "mode": "zero"}, "whole number"),
        ({"components": [{"kind": "head", "layer": 0, "head": 1.5}], "mode": "zero"}, "whole number"),
        ({"components": [{"kind": "head", "head": 0}], "mode": "zero"}, "kind and its layer"),
        ({"components": ["head"], "mode": "zero"}, "kind and its layer"),
        ({"components": []}, "components and its mode"),
        ({"components": "head 0", "mode": "zero"}, "must be a list"),
    ],
)
def test_out_of_range_or_unknown_components_are_refused(ablation, words):
    with pytest.raises(ValueError, match=words):
        Edits(ablation, model().config)


def test_an_mlp_edit_is_refused_for_a_model_without_mlps():
    config = model(use_mlp=False).config
    with pytest.raises(ValueError, match="MLP"):
        Edits({"components": [{"kind": "mlp", "layer": 0, "head": None}], "mode": "zero"}, config)


def test_the_shared_no_edits_cannot_be_changed():
    # Every layer without edits shares this one object, so a caller that changed it
    # would switch heads off in every model in the process.
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        NO_EDITS.heads = (0,)
    assert isinstance(NO_EDITS.heads, tuple) and not hasattr(NO_EDITS.heads, "append")
    layer = edits(model(), ("head", 0, 1), ("head", 0, 0), ("head", 0, 1)).layer(0)
    assert layer.heads == (0, 1)
