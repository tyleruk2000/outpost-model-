"""The edge bench's variants, in process: files, sizes worked out from the shapes, and the models they rebuild."""

import json
import struct

import numpy as np
import pytest
import torch

from modellab.edge import variants
from modellab.model.gpt import GPT, GPTConfig, PRESETS
from modellab.model_tree import build, files
from prerequisites import needs_quantised_engine

SAFETENSORS = [variant.id for variant in variants.VARIANTS if variant.id != "int8-dynamic"]


def model(vocab=58, preset="tiny", **change) -> GPT:
    torch.manual_seed(1)
    return GPT(GPTConfig(vocab_size=vocab, dropout=0.0, **{**PRESETS[preset], **change})).eval()


def tensor_bytes(raw: bytes) -> int:
    (length,) = struct.unpack("<Q", raw[:8])
    return len(raw) - 8 - length


@pytest.mark.parametrize("variant_id", SAFETENSORS)
@pytest.mark.parametrize("change", [{}, {"tie_weights": False}, {"n_embd": 63, "n_head": 3}])
def test_worked_out_bytes_are_the_bytes_of_numbers_in_the_file(variant_id, change):
    gpt = model(**change)
    raw, note = variants.make_file(gpt, variant_id, {"made_by": "test"})
    assert note is None
    assert tensor_bytes(raw) == variants.worked_out_bytes(gpt.config, variant_id)


def test_the_designs_small_example_is_worked_out_exactly():
    # docs/superpowers/specs/2026-12-26-edge-inference-lesson-design.md, "Worked out before measuring".
    config = GPTConfig(vocab_size=58, **PRESETS["small"])
    expected = {"f32": 3_268_608, "f16": 1_634_304, "bf16": 1_634_304, "int8-storage": 861_858,
                "int4-storage": 456_738, "int8-dynamic": None}
    assert {key: variants.worked_out_bytes(config, key) for key in expected} == expected


@pytest.mark.parametrize("variant_id, dtype", [("f16", torch.float16), ("bf16", torch.bfloat16)])
def test_sixteen_bit_files_read_back_equal_to_the_cast(variant_id, dtype):
    gpt = model()
    raw, _ = variants.make_file(gpt, variant_id, {})
    rebuilt = variants.build_model(raw, variant_id, gpt.config)
    for (name, original), (_, back) in zip(gpt.named_parameters(), rebuilt.named_parameters()):
        assert back.dtype == dtype, name
        assert torch.equal(back, original.detach().to(dtype)), name


def test_the_32_bit_file_rebuilds_the_model_exactly_with_the_tie_kept():
    gpt = model()
    rebuilt = variants.build_model(variants.make_file(gpt, "f32", {})[0], "f32", gpt.config)
    for name, tensor in gpt.state_dict().items():
        assert torch.equal(rebuilt.state_dict()[name], tensor), name
    assert rebuilt.head.weight is rebuilt.tok_emb.weight


@pytest.mark.parametrize("variant_id, bits", [("int8-storage", 8), ("int4-storage", 4)])
def test_the_teaching_quantisers_files_match_the_model_trees_layout(variant_id, bits):
    gpt = model()
    tree_model, stored, _ = build._quantised_model(gpt, bits)
    tensors, metadata = files.read(variants.make_file(gpt, variant_id, {})[0])
    assert metadata["variant"] == variant_id
    assert sorted(tensors) == sorted(stored)
    for name, array in stored.items():
        np.testing.assert_array_equal(tensors[name], array, err_msg=name)
    # And the model rebuilt from the file is the tree's quantised model: 32-bit weights again.
    rebuilt = variants.build_model(variants.make_file(gpt, variant_id, {})[0], variant_id, gpt.config)
    for (name, expected), (_, back) in zip(tree_model.named_parameters(), rebuilt.named_parameters()):
        assert back.dtype == torch.float32 and torch.equal(back, expected), name


def test_a_file_of_another_variant_or_shape_is_refused():
    gpt = model()
    raw, _ = variants.make_file(gpt, "f16", {})
    with pytest.raises(variants.VariantError):
        variants.build_model(raw, "bf16", gpt.config)
    with pytest.raises(variants.VariantError):
        variants.build_model(raw, "f16", model(n_embd=32).config)
    with pytest.raises(variants.VariantError):
        variants.build_model(b"not a file", "f32", gpt.config)
    header = json.dumps({"__metadata__": {"variant": "f32"}}).encode()
    with pytest.raises(variants.VariantError, match="missing"):
        variants.build_model(struct.pack("<Q", len(header)) + header, "f32", gpt.config)


def test_without_an_engine_the_8_bit_compute_variant_says_why(monkeypatch):
    monkeypatch.setattr(variants, "supported_engines", lambda: ["none"])
    assert variants.engine() is None
    assert variants.unavailable_reason("int8-dynamic") == variants.NO_ENGINE
    assert variants.unavailable_reason("f16") is None
    with pytest.raises(variants.VariantError, match="no engine"):
        variants.make_file(model(), "int8-dynamic", {})


@needs_quantised_engine
def test_the_8_bit_compute_file_rebuilds_a_quantised_model_with_pytorchs_note():
    gpt = model()
    chosen = variants.engine()
    raw, note = variants.make_file(gpt, "int8-dynamic", {"made_by": "test"}, chosen_engine=chosen)
    assert note  # PyTorch's own words, kept as they were printed
    rebuilt = variants.build_model(raw, "int8-dynamic", gpt.config, chosen_engine=chosen)
    assert type(rebuilt.blocks[0].attn.qkv).__name__ == "Linear" and hasattr(rebuilt.blocks[0].attn.qkv, "_packed_params")
    inputs = torch.randint(0, 58, (2, 16))
    with torch.no_grad():
        expected = variants.dynamic_model(gpt, chosen)[0](inputs)[0]
        assert torch.equal(rebuilt(inputs)[0], expected)
    assert variants.worked_out_bytes(gpt.config, "int8-dynamic") is None


def test_a_brain_float_file_holding_other_numbers_is_refused_as_unreadable():
    gpt = model()
    tensors = variants.stored_tensors(gpt, "f32")  # 32-bit numbers under the BF16 variant's name
    raw = files.encode(tensors, {"variant": "bf16"})
    with pytest.raises(variants.VariantError, match="another number format"):
        variants.build_model(raw, "bf16", gpt.config)


def test_a_weight_beyond_half_precisions_range_gives_a_non_finite_score_and_is_said_so():
    from modellab.edge import worker

    gpt = model()
    with torch.no_grad():
        gpt.blocks[0].mlp.fc.weight[0, 0] = 70_000.0  # F16's largest number is 65,504
    rebuilt = variants.build_model(variants.make_file(gpt, "f16", {})[0], "f16", gpt.config)
    assert torch.isinf(rebuilt.blocks[0].mlp.fc.weight[0, 0])
    windows = torch.randint(0, 58, (2, 2, gpt.config.block_size + 1))
    with pytest.raises(worker.Failure) as failed:
        worker._measure(gpt, rebuilt, windows, 58)
    assert failed.value.code == "edge_nonfinite"
