"""Numerical checks for the scratch encoder's real token-to-vector calculation."""

import pytest
import torch

from modellab.errors import LabError


def test_encoder_attention_reads_future_content_and_masks_both_pad_axes():
    from modellab.model.encoder import EncoderConfig, EncoderTokeniser, ScratchEncoder

    tokeniser = EncoderTokeniser.fit("ab")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id)).eval()
    ids = torch.tensor([[1, 2, 3], [3, 3, 3]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    output = model(ids, mask, trace=True)
    observation = output.trace
    assert observation is not None
    assert observation.attention.shape == (2, 2, 3, 3)
    assert (observation.attention[0, :, 0, 1] > 0).all()
    assert observation.attention[0, :, 2, :].count_nonzero() == 0
    assert observation.attention[0, :, :, 2].count_nonzero() == 0
    assert observation.attention[1].count_nonzero() == 0
    assert observation.hidden[0, 2].count_nonzero() == 0
    assert observation.hidden[1].count_nonzero() == 0
    assert observation.count.tolist() == [2, 0]
    assert not observation.attention.requires_grad
    changed = ids.clone()
    changed[0, 1] = 1
    changed_output = model(changed, mask, trace=True)
    assert not torch.allclose(observation.hidden[0, 0], changed_output.trace.hidden[0, 0])
    assert output.valid.tolist() == [True, False]
    assert output.norm[1].item() == 0.0
    assert output.vectors[1].count_nonzero() == 0
    torch.testing.assert_close(output.vectors[0].norm(), torch.tensor(1.0))


def test_padding_comparison_and_mixed_batch_keep_unknown_and_whitespace_content():
    from modellab.model.encoder import (
        EncoderConfig, EncoderTokeniser, ScratchEncoder, encode_rows, measure_padding, pack_encodings,
    )

    tokeniser = EncoderTokeniser.fit(" a")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id)).eval()
    comparison = measure_padding(model, tokeniser, " ☃a", pad_to=17)
    assert comparison.within_tolerance
    assert comparison.max_abs_difference <= comparison.tolerance
    assert comparison.padded.trace.mask.tolist() == [[True, True, True] + [False] * 14]
    assert comparison.padded.trace.ids[0, :3].tolist() == [1, 0, 2]
    assert comparison.padded.trace.count.tolist() == [3]
    rows = [tokeniser.encode(" ☃a"), tokeniser.encode("aaaaa"), tokeniser.encode("")]
    mixed = encode_rows(model, rows)
    torch.testing.assert_close(mixed.vectors[0], comparison.unpadded.vectors[0], atol=1e-6, rtol=0)
    assert mixed.valid.tolist() == [True, True, False]
    assert mixed.reason(2) == "empty"
    ids, mask = pack_encodings(rows, tokeniser.pad_id)
    selected = model(ids, mask, trace=True, head=1, position=0).trace
    assert selected.head_indices == (1,)
    assert selected.query_positions == (0,)
    assert selected.attention.shape == (3, 1, 1, 5)
    full = model(ids, mask, trace=True).trace
    torch.testing.assert_close(selected.attention, full.attention[:, 1:2, :1, :], atol=0, rtol=0)


def test_measured_zero_and_tiny_norms_have_no_rankable_vector():
    from modellab.model.encoder import EncoderConfig, EncoderTokeniser, ScratchEncoder, encode_rows

    tokeniser = EncoderTokeniser.fit("a")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id)).eval()
    with torch.no_grad():
        model.final_norm.weight.zero_()
        model.final_norm.bias.fill_(1e-14)
    output = encode_rows(model, [tokeniser.encode("a"), tokeniser.encode("")])
    assert output.valid.tolist() == [False, False]
    assert output.reason(0) == "near_zero_norm"
    assert output.norm[0].item() == pytest.approx(32 ** 0.5 * 1e-14, abs=1e-20)
    assert output.vectors.count_nonzero() == 0
    with torch.no_grad():
        model.final_norm.bias.zero_()
    assert encode_rows(model, [tokeniser.encode("a")]).norm[0].item() == 0.0
    with torch.no_grad():
        model.final_norm.bias[0] = float("inf")
    with pytest.raises(LabError, match="non-finite") as error:
        encode_rows(model, [tokeniser.encode("a")])
    assert error.value.code == "embedding_unreadable"


def test_character_prefix_reserved_ids_and_verified_table_round_trip():
    from modellab.model.encoder import EncoderTokeniser

    tokeniser = EncoderTokeniser.fit("a�bba")
    encoded = tokeniser.encode("a" * 63 + "☃�b")
    assert encoded.ids == (1,) * 63 + (0,)
    assert encoded.unknown_positions == (63,)
    assert encoded.original_count == 66
    assert encoded.omitted_count == 2
    assert tokeniser.encode("\ufffd").ids == (3,)
    assert tokeniser.token_text(tokeniser.pad_id) == "[PAD]"
    payload = tokeniser.to_json()
    assert EncoderTokeniser.from_json(payload).to_json() == payload
    for field, value in (
        ("pad_id", 3), ("unknown_id", False), ("chars", ["b", "a", "\ufffd"]),
        ("chars", ["a", "a", "\ufffd"]), ("chars", ["a", "b", "\ud800"]), ("sha256", "a" * 64),
    ):
        with pytest.raises(LabError):
            EncoderTokeniser.from_json({**payload, field: value})
    with pytest.raises(LabError, match="8,190"):
        EncoderTokeniser.fit("".join(chr(i) for i in range(1, 8192)))


def test_padding_ids_and_mask_must_describe_the_same_right_padded_input():
    from modellab.model.encoder import EncoderConfig, ScratchEncoder

    model = ScratchEncoder(EncoderConfig(4, 3))
    for ids, mask in (
        ([[1, 3]], [[True, True]]),
        ([[1, 2]], [[True, False]]),
        ([[3, 1]], [[False, True]]),
        ([[1, 4]], [[True, True]]),
    ):
        with pytest.raises(LabError):
            model(torch.tensor(ids), torch.tensor(mask))


def test_ranking_uses_full_unit_vectors_negative_scores_and_exact_id_ties():
    from modellab.model.encoder import rank_cosines

    q = torch.zeros(32)
    q[-2:] = torch.tensor([0.6, 0.8])
    strong, weak, negative = (torch.zeros(32) for _ in range(3))
    strong[-1] = 1.0
    weak[-2] = 1.0
    negative[-1] = -1.0
    candidates = {"z": strong, "absent": None, "b": weak, "a": strong, "negative": negative}
    scores = rank_cosines(q, candidates)
    assert [row.passage_id for row in scores] == ["a", "z", "b", "negative", "absent"]
    assert [row.rank for row in scores] == [1, 2, 3, 4, None]
    assert [row.cosine for row in scores[:4]] == pytest.approx([0.8, 0.8, 0.6, -0.8])
    assert scores[-1].cosine is None
    assert all(row.rank is None and row.cosine is None for row in rank_cosines(None, candidates))
