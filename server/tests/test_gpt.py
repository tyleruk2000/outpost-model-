import math

import pytest
import torch

from modellab.model.gpt import GPT, PRESETS, Capture, GPTConfig

VOCAB = 50


def tiny_model(vocab_size: int = VOCAB) -> GPT:
    """A tiny GPT with fixed weights, in evaluation mode (so dropout is off)."""
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=vocab_size, **PRESETS["tiny"]))
    model.eval()
    return model


def random_idx(batch: int = 3, length: int = 10, seed: int = 1) -> torch.Tensor:
    """A fixed batch of random token ids."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, length), generator=generator)


def test_shapes_and_loss():
    model = tiny_model()
    idx = random_idx()
    # Targets drawn independently of the inputs. (Using the inputs themselves would
    # give a lower loss: with tied weights an untrained model leans towards repeating
    # the token it was given.)
    logits, loss = model(idx, targets=random_idx(seed=2))
    assert logits.shape == (3, 10, VOCAB)
    assert loss is not None and loss.dim() == 0
    # An untrained model spreads its guesses evenly, so its loss is about ln(vocab).
    assert abs(loss.item() - math.log(VOCAB)) < 0.5


def test_no_targets_means_no_loss():
    model = tiny_model()
    _, loss = model(random_idx())
    assert loss is None


def test_causal_mask_holds():
    model = tiny_model()
    idx = random_idx()
    changed = idx.clone()
    changed[:, 7] = (changed[:, 7] + 1) % VOCAB
    with torch.no_grad():
        before, _ = model(idx)
        after, _ = model(changed)
    assert torch.allclose(before[:, :7], after[:, :7], atol=1e-6)
    assert not torch.allclose(before[:, 7:], after[:, 7:], atol=1e-6)


def test_attention_scores_scale_by_width_across_heads_and_cached_keys():
    from modellab.model.gpt import attention_scores

    # Head width is 4. The one new query scores all three key positions.
    q = torch.tensor([[[2., 0., 0., 0.]]])
    k = torch.tensor([[[1., 0., 0., 0.], [3., 0., 0., 0.], [-2., 0., 0., 0.]]])
    expected = torch.tensor([[[1., 3., -2.]]])
    torch.testing.assert_close(attention_scores(q, k), expected)
    # The second head has the opposite query and the same keys.
    heads = torch.stack([q, -q], dim=1)
    torch.testing.assert_close(attention_scores(heads, k.unsqueeze(1)), torch.stack([expected, -expected], dim=1))


def test_attention_rows_sum_to_one():
    model = tiny_model()
    capture = Capture()
    with torch.no_grad():
        model(random_idx(), capture=capture)
    for pattern in capture.attn:
        assert pattern.shape == (3, PRESETS["tiny"]["n_head"], 10, 10)
        assert torch.allclose(pattern.sum(-1), torch.ones(3, 2, 10), atol=1e-6)
        above_diagonal = torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)
        assert (pattern[..., above_diagonal] == 0).all()


def test_capture_counts():
    model = tiny_model()
    capture = Capture()
    with torch.no_grad():
        model(random_idx(), capture=capture)
    n_layer = PRESETS["tiny"]["n_layer"]
    n_embd = PRESETS["tiny"]["n_embd"]
    assert len(capture.attn) == n_layer
    assert len(capture.resid) == n_layer + 1
    assert capture.tok_emb is not None and capture.tok_emb.shape == (3, 10, n_embd)
    assert capture.pos_emb is not None and capture.pos_emb.shape == (10, n_embd)
    for tensor in [capture.tok_emb, capture.pos_emb, *capture.attn, *capture.resid]:
        assert not tensor.requires_grad
        assert tensor.device.type == "cpu"


def test_unembed_of_last_resid_is_the_logits():
    model = tiny_model()
    capture = Capture()
    with torch.no_grad():
        logits, _ = model(random_idx(), capture=capture)
        assert torch.allclose(model.unembed(capture.resid[-1]), logits, atol=1e-5)


def test_cached_forward_matches_full():
    model = tiny_model()
    idx = random_idx()
    with torch.no_grad():
        full, _ = model(idx)
        cache = []
        for position in range(idx.shape[1]):
            step, _ = model(idx[:, position : position + 1], cache=cache)
            # Each step's single new position matches the same position in the full pass.
            assert torch.allclose(step[:, -1], full[:, position], atol=1e-4)
    assert len(cache) == PRESETS["tiny"]["n_layer"]
    keys, values = cache[0]
    head_size = PRESETS["tiny"]["n_embd"] // PRESETS["tiny"]["n_head"]
    assert keys.shape == values.shape == (3, PRESETS["tiny"]["n_head"], 10, head_size)


def test_cached_capture_rows_sum_to_one():
    model = tiny_model()
    idx = random_idx()
    cache = []
    with torch.no_grad():
        model(idx[:, :6], cache=cache)
        capture = Capture()
        model(idx[:, 6:], capture=capture, cache=cache)
    for pattern in capture.attn:
        assert pattern.shape == (3, 2, 4, 10)
        assert torch.allclose(pattern.sum(-1), torch.ones(3, 2, 4), atol=1e-6)


def test_weight_tying():
    model = tiny_model()
    assert model.head.weight is model.tok_emb.weight


def test_preset_sizes():
    expected = {"tiny": (0.09e6, 0.13e6), "small": (0.7e6, 1.0e6), "medium": (5e6, 7e6)}
    for name, (low, high) in expected.items():
        model = GPT(GPTConfig(vocab_size=96, **PRESETS[name]))
        assert low <= model.parameter_count() <= high, name


def test_too_long_raises():
    model = tiny_model()
    block_size = PRESETS["tiny"]["block_size"]
    with pytest.raises(ValueError):
        model(torch.zeros(1, block_size + 1, dtype=torch.long))
    # Counting the cache: a full context leaves no room for one more token.
    cache = []
    with torch.no_grad():
        model(torch.zeros(1, block_size, dtype=torch.long), cache=cache)
        with pytest.raises(ValueError):
            model(torch.zeros(1, 1, dtype=torch.long), cache=cache)
