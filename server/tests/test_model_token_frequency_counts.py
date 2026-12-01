"""The exact token frequency count measures every admitted ID, including zero counts."""
from collections import Counter

import numpy as np
import pytest

from modellab.errors import LabError
from modellab.inspect.model_token_frequency_counts import count_verified_ids


def test_counts_multiple_native_integer_chunks_and_retains_all_vocabulary_ids():
    chunks = [np.array([1, 1, 0], dtype="<u2"), np.array([7, 2, 7, 0], dtype="<u4")]
    ticks = []
    result = count_verified_ids(iter(chunks), vocab_size=8, expected_tokens=7,
                                progress=lambda done, total: ticks.append((done, total)))
    assert result.observed_ids == 7
    assert result.counts == (2, 2, 1, 0, 0, 0, 0, 2)
    assert ticks == [(3, 7), (7, 7)]


def test_empty_split_retains_its_vocabulary_without_inventing_a_denominator():
    empty = count_verified_ids(iter(()), vocab_size=4, expected_tokens=0)
    assert empty.observed_ids == 0
    assert empty.counts == (0, 0, 0, 0)


@pytest.mark.parametrize("chunk", [
    np.array([8], dtype="<u2"),
    np.array([-1], dtype=np.int32),
    np.array([2**64 - 1], dtype=np.uint64),
    np.array([1.0]),
    np.array([True]),
    np.array([[1]]),
])
def test_rejects_malformed_or_out_of_vocabulary_ids_before_counting(chunk):
    with pytest.raises(LabError) as error:
        count_verified_ids(iter([chunk]), vocab_size=8, expected_tokens=1)
    assert error.value.code == "input_evidence_mismatch"


@pytest.mark.parametrize("recorded", [1, 3])
def test_requires_the_exact_recorded_stream_length(recorded):
    with pytest.raises(LabError) as error:
        count_verified_ids(iter([np.array([2, 2])]), vocab_size=8, expected_tokens=recorded)
    assert error.value.code == "input_evidence_mismatch"


def test_cancellation_never_returns_a_partial_result_or_touches_the_next_chunk():
    stopped = False
    pulled = []

    def chunks():
        for value in [2, 3]:
            pulled.append(value)
            yield np.array([value])

    def check_stop():
        if stopped:
            raise LabError("token_frequency_cancelled", "Cancelled", status=409)

    def progress(done, _total):
        nonlocal stopped
        stopped = done == 1

    with pytest.raises(LabError) as error:
        count_verified_ids(chunks(), vocab_size=4, expected_tokens=2, check_stop=check_stop, progress=progress)
    assert error.value.code == "token_frequency_cancelled"
    assert pulled == [2]


def test_exhausts_chunk_verification_before_returning_a_finished_result():
    def corrupt():
        yield np.array([2])
        raise LabError("input_evidence_mismatch", "Final shard checksum failed.", status=409)

    with pytest.raises(LabError, match="Final shard checksum"):
        count_verified_ids(corrupt(), vocab_size=4, expected_tokens=1)


def test_large_native_count_vector_matches_independent_counter():
    # Multiple descriptor-sized chunks, including two distinct native integer encodings.
    one = np.resize(np.array([0, 63, 256, 8191], dtype="<u2"), 256 * 1024)
    two = np.resize(np.array([0, 63, 256, 4000], dtype="<u4"), 256 * 1024)
    distinct = Counter(one.tolist() + two.tolist())
    result = count_verified_ids(iter([one, two]), vocab_size=8192, expected_tokens=len(one) + len(two))
    assert len(result.counts) == 8192
    assert result.observed_ids == sum(distinct.values())
    assert all(result.counts[id_] == distinct[id_] for id_ in range(8192))


@pytest.mark.parametrize(("vocab", "tokens"), [(0, 0), (8193, 0), (8192, 8 * 1024**2 + 1)])
def test_rejects_work_over_the_known_limits_before_iterating(vocab, tokens):
    def unreadable():
        pytest.fail("No chunks should be read within this request.")
        yield

    with pytest.raises(LabError) as error:
        count_verified_ids(unreadable(), vocab_size=vocab, expected_tokens=tokens)
    assert error.value.status == 413
