"""Pack exact bounded labels from the protected frozen vocabulary."""
from base64 import b64encode

from modellab.datasets.input_evidence import mismatch
from modellab.errors import LabError
from modellab.inspect.model_token_frequency_counts import FrequencyCounts
from modellab.inspect.model_token_frequency_types import (
    FrequencyInputEvidence, FrequencyResult, FrozenFrequencyVocabulary, VerifiedFrequencyInput,
)
from modellab.ngram.limits import MAX_EXPANDED_BYTES, MAX_PIECE_BYTES, MAX_VOCAB
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.word import WordTokeniser

MAX_RESULT_BYTES = 3 * 1024**2 // 2


def _too_large():
    return LabError("token_frequency_output_limit", "The complete frozen vocabulary exceeds this view's output limit.",
                    "Choose a saved model with fewer or shorter vocabulary pieces.", status=413)


def frequency_result(view: VerifiedFrequencyInput, counts: FrequencyCounts, check_stop) -> FrequencyResult:
    """Build the claim from current verified labels after checking its full scope."""
    identity, tok = view.identity, view.tokeniser
    if not 0 < tok.vocab_size <= MAX_VOCAB:
        raise _too_large()
    if len(counts.counts) != tok.vocab_size or counts.observed_ids != identity.tokens:
        raise mismatch("The counts differ from the observed frozen vocabulary or split length.")

    if isinstance(tok, BPETokeniser):
        # Each base64 piece uses at most 4/3 of its bytes plus 8/3 padding.
        # With 1 MiB total and 8,192 pieces, even adding 8 count digits and
        # framing per ID leaves the response within 1.5 MiB.
        kind = "bpe"
        pieces = []
        total = 0
        for id_ in range(tok.vocab_size):
            check_stop()
            raw = tok._token_bytes(id_)
            total += len(raw)
            if len(raw) > MAX_PIECE_BYTES or total > MAX_EXPANDED_BYTES:
                raise _too_large()
            pieces.append(b64encode(raw).decode("ascii"))
    elif isinstance(tok, (CharTokeniser, WordTokeniser)):
        kind = tok.type
        pieces = [tok.token_text(id_) for id_ in range(tok.vocab_size)]
    else:
        raise mismatch("The frozen tokeniser type is unavailable for this count.")
    check_stop()
    result = FrequencyResult(
        source=identity.source, split=identity.split, observed_ids=counts.observed_ids,
        input=FrequencyInputEvidence(dataset_id=identity.dataset_id, dataset_fingerprint=identity.dataset_fingerprint,
                                     text_sha256=identity.text_sha256, ids_sha256=identity.ids_sha256),
        vocabulary=FrozenFrequencyVocabulary(id=identity.tokeniser_id, type=kind, sha256=identity.tokeniser_sha256,
                                             unknown_id=tok.unknown_id, pieces=tuple(pieces)),
        counts=counts.counts,
    )
    if len(result.model_dump_json().encode("utf-8")) > MAX_RESULT_BYTES:
        raise _too_large()
    return result
