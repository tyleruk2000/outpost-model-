"""Complete frequency claims preserve native BPE bytes and bound their framing."""
from base64 import b64decode
from dataclasses import replace

import pytest
from test_model_token_frequency_jobs import IDENTITY

from modellab.errors import LabError
from modellab.inspect.model_token_frequency_counts import MAX_IDS, FrequencyCounts
from modellab.inspect.model_token_frequency_labels import MAX_RESULT_BYTES, frequency_result
from modellab.inspect.model_token_frequency_types import VerifiedFrequencyInput
from modellab.ngram.limits import MAX_EXPANDED_BYTES, MAX_PIECE_BYTES, MAX_VOCAB
from modellab.tokenisers.bpe import BPETokeniser


def pack(tokeniser, counts):
    total = sum(counts)
    view = VerifiedFrequencyInput(replace(IDENTITY, tokens=total), tokeniser, lambda: ())
    return frequency_result(view, FrequencyCounts(observed_ids=total, counts=tuple(counts)), lambda: None)


def test_claim_returns_exact_native_bytes_for_every_id_including_mixed_partial_pieces():
    frozen = BPETokeniser([(97, 195, 10), (256, 169, 4)])
    assert frozen.encode("aé") == [257]
    counts = [0] * 258
    counts[257], counts[256], counts[10] = 1, 2, 1
    result = pack(frozen, counts)
    assert result.vocabulary.type == "bpe" and result.vocabulary.unknown_id is None
    assert result.counts == tuple(counts) and result.observed_ids == 4
    assert tuple(map(b64decode, result.vocabulary.pieces)) == tuple(
        frozen._token_bytes(id_) for id_ in range(frozen.vocab_size)
    )
    assert b64decode(result.vocabulary.pieces[256]) == b"a\xc3"
    assert b64decode(result.vocabulary.pieces[257]) == "aé".encode()
    assert b64decode(result.vocabulary.pieces[195]) == b"\xc3" and result.counts[195] == 0


def test_maximum_admitted_bpe_expansion_and_count_framing_fit_the_claim_budget():
    frozen = BPETokeniser([])
    # Stress the packing boundary independently from the checked merge reader.
    # 127-byte rows incur the maximum base64 padding; the last rows spend the
    # remaining expansion budget. Keep the claim's exact ID and count maxima.
    first_type = b"a" * 127
    second_type = b"b" * 130
    first_rows, excess = divmod(130 * MAX_VOCAB - MAX_EXPANDED_BYTES, 3)
    pieces = [first_type] * first_rows + [second_type] * (MAX_VOCAB - first_rows - 1)
    pieces.append(b"c" * (130 - excess))
    frozen._vocab = pieces
    frozen.vocab_size = len(pieces)
    assert len(pieces) == MAX_VOCAB and sum(map(len, pieces)) == MAX_EXPANDED_BYTES
    counts = [MAX_IDS - MAX_VOCAB + 1] + [1] * (MAX_VOCAB - 1)
    result = pack(frozen, counts)
    assert tuple(map(b64decode, result.vocabulary.pieces)) == tuple(pieces)
    assert result.observed_ids == MAX_IDS and len(result.model_dump_json().encode()) < MAX_RESULT_BYTES

    # Even pessimistic field widths allow the largest admission; the cap also
    # rejects pieces once either expansion bound is exceeded.
    max_base64_bytes = (4 * MAX_EXPANDED_BYTES + 8 * MAX_VOCAB + 2) // 3
    assert max_base64_bytes + (3 + 8 + 1) * MAX_VOCAB + 4096 < MAX_RESULT_BYTES
    for replacement in (pieces[-1] + b"a", b"a" * (MAX_PIECE_BYTES + 1)):
        pieces[-1] = replacement
        with pytest.raises(LabError) as failure:
            pack(frozen, counts)
        assert failure.value.code == "token_frequency_output_limit"
