import json
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("configuration", [
    {"model_type": "gpt2"},
    {"hidden_size": 768},
    {"num_attention_heads": 4},
    {"auto_map": {"AutoModel": "remote.Foreign"}},
    {"quantization_config": {}},
    {"is_decoder": True},
])
def test_refuses_unsupported_configuration(configuration):
    from reader import AssetError, EXPECTED_CONFIG, checked_config

    with pytest.raises(AssetError, match="configuration"):
        checked_config(EXPECTED_CONFIG | configuration)


def test_padding_mask_controls_mean_and_gradient():
    from reader import masked_mean_unit

    hidden = torch.tensor([[[3., 0.], [0., 4.], [100., -99.]]], requires_grad=True)
    pooled = masked_mean_unit(hidden, torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(pooled.mean, torch.tensor([[1.5, 2.]]))
    torch.testing.assert_close(pooled.norm, torch.tensor([2.5]))
    torch.testing.assert_close(pooled.vector, torch.tensor([[0.6, 0.8]]))
    pooled.vector[:, 0].sum().backward()
    assert hidden.grad[0, :2].abs().sum().item() > 0
    assert hidden.grad[0, 2].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(("text", "kept", "omitted", "ending"), [
    ("a" * 49_999, 49_999, 0, "a"),
    ("a" * 49_998 + "😀z", 50_000, 1, "😀"),
    ("a" * 49_999 + "😀z", 50_000, 2, "\ufffd"),
    ("a" * 50_000 + "😀z", 50_000, 3, "a"),
    ("x\ud800y", 3, 0, "x\ufffdy"),
])
def test_utf16_boundary_records_omitted_units(text, kept, omitted, ending):
    from reader import utf16_prefix

    prefix, kept_units, omitted_units = utf16_prefix(text)
    assert (kept_units, omitted_units) == (kept, omitted)
    assert prefix.endswith(ending)


@pytest.fixture(scope="module")
def real_assets():
    root = os.environ.get("MODELLAB_MINILM_TEST_ASSETS")
    if root is None:
        pytest.skip("Set MODELLAB_MINILM_TEST_ASSETS to the verified pinned local source.")
    return Path(root)


@pytest.fixture(scope="module")
def real_model(real_assets):
    from reader import load_base

    torch.set_num_threads(1)
    return load_base(real_assets)


def test_real_modified_tokeniser_is_rejected(real_assets, tmp_path):
    from assets import AssetError, import_base

    import shutil

    source = tmp_path / "source"
    shutil.copytree(real_assets, source)
    path = source / "tokenizer_config.json"
    original = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(original.replace(b"true", b"null", 1))
    with pytest.raises(AssetError, match="tokenizer_config.json.*pinned"):
        import_base(source, tmp_path)


@pytest.mark.parametrize("text", ["", "  \t\n"])
def test_real_empty_text_still_runs_both_markers(real_model, text):
    result = real_model.embed(text)
    assert result.encoding.ids == (101, 102)
    assert result.encoding.stretches[0].content_count == 0
    assert result.stretches[0].attention_mask == (1, 1)
    assert result.stretches[0].token_type_ids == (0, 0)
    assert result.final.vector.shape == (384,)
    torch.testing.assert_close(torch.linalg.vector_norm(result.final.vector), torch.tensor(1.0))
    assert torch.isfinite(result.final.vector).all()


@pytest.mark.parametrize(("content", "counts"), [(253, (253,)), (254, (254,)), (255, (254, 1)), (509, (254, 254, 1))])
def test_real_tokenisation_stretches_have_actual_ids_and_markers(real_model, content, counts):
    encoded = real_model.tokenise("river " * content)
    assert encoded.ids == (101,) + (2314,) * content + (102,)
    assert tuple(s.content_count for s in encoded.stretches) == counts
    assert all(s.ids == (101,) + (2314,) * s.content_count + (102,) for s in encoded.stretches)


def test_real_padding_matches_standalone_vector_and_leaves_token_types_zero(real_model):
    from reader import make_batch, forward_pool

    stretch = real_model.tokenise("river").stretches[0]
    longer = real_model.tokenise("river and sea").stretches[0]
    standalone = forward_pool(real_model.model, make_batch((stretch,)))[0]
    batch = make_batch((stretch, longer))
    together = forward_pool(real_model.model, batch)[0]
    assert batch.attention_mask[0].tolist() == [1, 1, 1, 0, 0]
    assert batch.token_type_ids[0].tolist() == [0, 0, 0, 0, 0]
    torch.testing.assert_close(together.vector[0], standalone.vector[0], atol=2e-7, rtol=1e-5)


def test_real_attention_and_hidden_trace_uses_selected_layer_head_position_coordinate(real_model):
    from reader import TraceSelection

    selection = TraceSelection(stretch=1, layer=5, head=11, position=1, coordinate=383)
    result = real_model.embed("river " * 255, trace=selection)
    trace = result.trace
    assert real_model.architecture.layers == 6
    assert real_model.architecture.heads == 12
    assert real_model.architecture.width == 384
    assert real_model.architecture.parameters == 22_713_216
    assert trace.selection == selection
    assert trace.head_shape == (3, 3)
    assert trace.hidden_shape == (7, 3, 384)
    assert len(trace.attention_row) == 3
    assert sum(trace.attention_row) == pytest.approx(1)
    assert len(trace.hidden_coordinates) == 7
    assert trace.token_embedding == real_model.model.embeddings.word_embeddings.weight[2314, 383].item()
    assert trace.position_embedding == real_model.model.embeddings.position_embeddings.weight[1, 383].item()
    assert trace.type_embedding == real_model.model.embeddings.token_type_embeddings.weight[0, 383].item()
    expected = 254 * result.stretches[0].pool.vector + result.stretches[1].pool.vector
    torch.testing.assert_close(result.final.mean, expected / 255)
    torch.testing.assert_close(result.final.vector, expected / torch.linalg.vector_norm(expected))
    with pytest.raises(ValueError, match="trace.*position"):
        real_model.embed("river", trace=TraceSelection(position=3))


def test_real_known_id_cases(real_model):
    assert real_model.tokenise("Hello, café!").ids == (101, 7592, 1010, 7668, 999, 102)
    assert real_model.tokenise("x [SEP] 🧪").ids == (101, 1060, 102, 100, 102)
    limited = real_model.tokenise(" " * 49_999 + "😀Z")
    assert (limited.retained_utf16_units, limited.omitted_utf16_units) == (50_000, 2)
    assert limited.ids == (101, 102)


def test_pinned_javascript_tokeniser_matches_vocab_and_records_unicode_differences(real_model, real_assets):
    import hashlib
    import subprocess

    module = os.environ.get("MODELLAB_MINILM_TEST_JS_TOKENISER")
    reference = os.environ.get("MODELLAB_MINILM_TEST_XENOVA")
    if not module or not reference:
        pytest.skip("Set both JS tokeniser and Xenova reference paths for the offline parity controls.")
    from assets import XENOVA_TOKENISER, read_verified

    read_verified(Path(reference), XENOVA_TOKENISER)
    controls = {
        "empty": "",
        "whitespace": "  \t\n",
        "punctuation": "A,B—c…d? [MASK] #10",
        "accented": "Hello, café! naïve Ångström",
        "decomposed": "cafe\u0301",
        "unknown": "x [SEP] 🧪",
        "literal special": "[PAD] [UNK] [CLS] [SEP] [MASK]",
        "supplementary CJK": "𠀀z",
        "Greek final sigma": "ΟΣ",
        "controls": "plain\ufeff\u200d\x00\ufffdtext",
        "private use": "a\ue000b",
        "isolated surrogate": "a\ud800b",
        "surrogate in a marker": "[CL\ud800S]",
        "mixed spacing": "one\u00a0two\u2003three\u2028four",
        "real boundary 253": "river " * 253,
        "real boundary 254": "river " * 254,
        "real boundary 255": "river " * 255,
        "three stretches": "river " * 509,
        "long unknown word": "a" * 50000,
        "limit before pair": " " * 50_000 + "😀Z",
        "limit through pair": " " * 49_999 + "😀Z",
        "limit after pair": " " * 49_998 + "😀Z",
    }
    run = subprocess.run(
        ["node", str(Path(__file__).with_name("tokeniser_reference.mjs")), module, reference],
        input=json.dumps(list(controls.values())), capture_output=True, check=True, text=True, timeout=30,
    )
    observed = json.loads(run.stdout)
    vocab = (real_assets / "vocab.txt").read_text(encoding="utf-8").splitlines()
    assert observed["vocabSha256"] == hashlib.sha256("\n".join(vocab).encode()).hexdigest()
    differences = {}
    for (label, text), row in zip(controls.items(), observed["rows"], strict=True):
        actual = real_model.tokenise(text)
        if list(actual.ids) != row["ids"] or actual.omitted_utf16_units != row["omitted"]:
            differences[label] = (actual.ids[:20], tuple(row["ids"][:20]), actual.omitted_utf16_units, row["omitted"])
    assert differences == {
        "supplementary CJK": ((101, 100, 1062, 102), (101, 100, 102), 0, 0),
        "Greek final sigma": ((101, 1169, 29733, 102), (101, 1169, 19579, 102), 0, 0),
    }


def test_real_reports_token_pieces(real_model):
    assert real_model.tokenise("Hello, café!").pieces == ("[CLS]", "hello", ",", "cafe", "!", "[SEP]")


@pytest.mark.parametrize("change", ["missing", "extra", "shape", "dtype", "buffer"])
def test_weight_layout_rejects_wrong_tensor(change):
    from reader import AssetError, checked_weights

    expected = {"weight": torch.empty((2, 3), device="meta")}
    weights = {"weight": torch.ones(2, 3), "embeddings.position_ids": torch.arange(4).reshape(1, 4)}
    if change == "missing":
        del weights["weight"]
    elif change == "extra":
        weights["unplanned.weight"] = weights["weight"]
    elif change == "shape":
        weights["weight"] = torch.ones(3, 2)
    elif change == "dtype":
        weights["weight"] = torch.ones(2, 3, dtype=torch.float16)
    elif change == "buffer":
        weights["embeddings.position_ids"][0, 1] = 0
    with pytest.raises(AssetError, match="tensors|shape|dtype"):
        checked_weights(weights, expected, 4)


def test_real_fp32_vector_and_trace_survive_ambient_cpu_autocast(real_model):
    from reader import TraceSelection

    text = "Cold water freezes near zero degrees."
    selection = TraceSelection(stretch=0, layer=5, head=11, position=2, coordinate=383)
    normal = real_model.embed(text, trace=selection)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ambient = real_model.embed(text, trace=selection)
        assert torch.is_autocast_enabled("cpu")

    assert ambient.policy == normal.policy
    assert (
        (ambient.final.vector - normal.final.vector).abs().max().item(),
        max(abs(a - b) for a, b in zip(ambient.trace.attention_row, normal.trace.attention_row, strict=True)),
        max(abs(a - b) for a, b in zip(ambient.trace.hidden_coordinates, normal.trace.hidden_coordinates, strict=True)),
    ) == (0.0, 0.0, 0.0)


def test_real_fp32_pooled_forward_preserves_a_differentiable_update_inside_autocast(real_model):
    from reader import forward_pool, make_batch

    batch = make_batch(real_model.tokenise("Cold water freezes near zero degrees.").stretches)
    weight = real_model.model.encoder.layer[-1].output.dense.bias
    before = weight.detach().clone()
    optimiser = torch.optim.SGD([weight], lr=0.01)
    pooled, _ = forward_pool(real_model.model, batch)
    expected = torch.autograd.grad(pooled.vector[0, 0], weight)[0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pooled, _ = forward_pool(real_model.model, batch)
    actual = torch.autograd.grad(pooled.vector[0, 0], weight)[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.dtype == torch.float32
    assert torch.isfinite(actual).all() and actual.abs().sum() > 0

    try:
        weight.grad = actual
        optimiser.step()
        assert not torch.equal(weight, before)
    finally:
        optimiser.zero_grad(set_to_none=True)
        with torch.no_grad():
            weight.copy_(before)


class ChunkedStdin:
    def __init__(self, payload: bytes):
        import io

        self.buffer = self
        self.stream = io.BytesIO(payload)

    def read(self, size=-1):
        assert 0 < size <= 65_536, "inspect must use bounded stdin reads"
        # Force a two-byte é and a four-byte emoji across separate reads.
        return self.stream.read(min(size, 4 if self.stream.tell() == 0 else 3))


def test_cli_stdin_preserves_multibyte_text_and_split_surrogate_counts(real_assets, monkeypatch, capsys):
    import sys

    from minilm import main

    prefix = "café" + " " * 49_995
    source = prefix + "😀Z𠀀"
    stream = ChunkedStdin(source.encode("utf-8"))
    monkeypatch.setattr(sys, "stdin", stream)
    monkeypatch.setattr(sys, "argv", ["minilm.py", "inspect", str(real_assets)])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)["embedding"]["encoding"]
    assert result["ids"] == [101, 7668, 102]
    assert result["pieces"] == ["[CLS]", "cafe", "[SEP]"]
    assert result["retained_utf16_units"] == 50_000
    assert result["omitted_utf16_units"] == 4
    assert stream.stream.tell() == len(source.encode("utf-8"))


@pytest.mark.parametrize("tail", [b"\xf0\x9f", b"\xed\xa0\x80"])
def test_cli_stdin_rejects_invalid_utf8_even_after_the_prefix(real_assets, monkeypatch, capsys, tail):
    import sys

    from minilm import main

    monkeypatch.setattr(sys, "stdin", ChunkedStdin(b" " * 50_000 + tail))
    monkeypatch.setattr(sys, "argv", ["minilm.py", "inspect", str(real_assets)])
    assert main() == 1
    response = capsys.readouterr()
    assert not response.out
    assert response.err == "Inspect expects valid UTF-8 input on stdin.\n"
