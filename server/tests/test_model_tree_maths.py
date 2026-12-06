"""The hand-written adapter, merge and quantiser on a small random GPT."""

import numpy as np
import pytest
import torch

from modellab.model import lora, quantise
from modellab.model.gpt import GPT, GPTConfig
from modellab.training.loop import make_optimiser, training_step

CONFIG = GPTConfig(vocab_size=11, n_layer=2, n_head=2, n_embd=16, block_size=8)


def model(seed=0):
    torch.manual_seed(seed)
    return GPT(CONFIG).eval()


def batch(seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, CONFIG.vocab_size, (3, CONFIG.block_size), generator=generator)


def test_a_new_adapter_leaves_the_model_exactly_as_it_was():
    plain = model()
    adapted = model()
    lora.add_adapters(adapted, rank=4, seed=5)
    ids = batch()
    assert torch.equal(plain(ids)[0], adapted(ids)[0])


def test_only_the_adapters_are_trainable_and_their_count_is_rank_times_widths():
    adapted = model()
    adapters = lora.add_adapters(adapted, rank=2, seed=5)
    trainable = [p for p in adapted.parameters() if p.requires_grad]
    c = CONFIG.n_embd
    per_block = 2 * (c + 3 * c) + 2 * (c + c)  # qkv: (3C, C); proj: (C, C)
    assert sum(p.numel() for p in trainable) == lora.trainable_count(adapters) == CONFIG.n_layer * per_block
    assert sorted(adapters) == ["blocks.0.attn.proj", "blocks.0.attn.qkv", "blocks.1.attn.proj", "blocks.1.attn.qkv"]
    names = sorted(lora.adapter_tensors(adapters))
    assert names[0] == "blocks.0.attn.proj.lora_A.weight"


def test_training_moves_only_the_adapters_and_the_merged_model_matches():
    base = model()
    before = {name: tensor.clone() for name, tensor in base.state_dict().items()}
    adapters = lora.add_adapters(base, rank=4, seed=5)
    optimiser = make_optimiser(torch.nn.ModuleList(adapters.values()), 0.01, 0.0)
    base.train()
    ids = batch()
    for _ in range(5):
        training_step(base, optimiser, ids[:, :-1], ids[:, 1:], 0.01, 1.0)
    base.eval()
    for name, adapter in adapters.items():
        assert torch.equal(adapter.base.weight, before[f"{name}.weight"])
        assert adapter.delta().abs().max() > 0
    merged = model(seed=9)
    merged.load_state_dict(lora.merge_adapters(before, adapters))
    held = batch(seed=2)
    with torch.no_grad():
        difference = (merged(held)[0] - base(held)[0]).abs().max().item()
    assert difference < 1e-5


def test_the_rank_must_fit_the_layer():
    with pytest.raises(ValueError):
        lora.LoRALinear(torch.nn.Linear(4, 4), 5, torch.Generator())


def test_average_is_the_mean_of_every_number_and_refuses_different_models():
    first, second = model(1).state_dict(), model(2).state_dict()
    averaged = lora.average_weights(first, second)
    assert torch.allclose(averaged["blocks.0.attn.qkv.weight"],
                          (first["blocks.0.attn.qkv.weight"] + second["blocks.0.attn.qkv.weight"]) / 2)
    with pytest.raises(ValueError):
        lora.average_weights(first, {"other": torch.zeros(1)})


@pytest.mark.parametrize("bits", [8, 4])
def test_quantisation_error_is_within_one_step_and_zero_stays_zero(bits):
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.02, (6, 9)).astype(np.float32)
    weights[2, 3] = 0.0
    weights[5] = 0.0
    stored = quantise.quantise(weights, bits)
    back = quantise.dequantise(stored)
    assert stored.codes.max() <= 2**bits - 1
    assert np.all(np.abs(back - weights) <= stored.scale[:, None] * 0.5 + 1e-7)
    assert back[2, 3] == 0.0 and np.all(back[5] == 0.0)
    packed = quantise.pack(stored)
    assert packed.size == (6 * 9 if bits == 8 else 6 * 5)
    assert np.array_equal(quantise.unpack(packed, bits, stored.shape), stored.codes)
    assert stored.stored_bytes() == (6 * 9 if bits == 8 else 6 * 5) + 6 * 4 + 6


def test_four_bits_lose_more_than_eight():
    rng = np.random.default_rng(1)
    weights = rng.normal(0, 0.02, (32, 32)).astype(np.float32)
    errors = {bits: np.abs(quantise.dequantise(quantise.quantise(weights, bits)) - weights).mean() for bits in (8, 4)}
    assert errors[4] > 8 * errors[8]
