"""Golden digests for every record kind whose canonical JSON or file hash moved to
`modellab.canonical` (lab-hhq.8). The owner's lab holds digests these functions wrote;
each value here was taken from the code before the move, so a change to any byte of a
canonical form fails here first. Do not update a value to make a test pass."""
import hashlib
import math

import pytest

from modellab import deletion
from modellab.datasets import records
from modellab.embeddings import corpus
from modellab.fine_tuning import native
from modellab.fleet import received, remote_runs
from modellab.knowledge import prompts, types
from modellab.model import encoder
from modellab.ngram import store as ngram_store
from modellab.tokenisers import fitting_input
from modellab.tuning import chat_export, chat_export_jobs

# Unsorted keys, non-ASCII text, characters JSON could escape, a float, a large integer.
VALUE = {"zeta": [3, 1.5, True, None], "alpha": {"b": "Ünïcødé ☃ <&>", "a": -2}, "émoji": "🙂", "n": 10**20}
# The same without a float, for the forms that are only ever given integers and text.
PLAIN = {"zeta": [3, "x"], "alpha": {"b": "Ünïcødé ☃ <&>", "a": -2}, "émoji": "🙂"}

UTF8 = "e6132d390dbaebf4b991a3a18d410fdcc7040c08c6e9ad25b07c142f7799791d"
ASCII = "383f6e6674af3f6c3bcd67214af5388938b875afb85405fd7dd6ac3faaba5c7d"
FILE = "7f776209633682108ce4ff20a6107ab3249a085dee071f5cf336197cae81011d"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("canonical", [corpus.canonical, types.canonical_bytes],
                         ids=["embeddings-corpus", "knowledge-types"])
def test_utf8_canonical_bytes_are_unchanged(canonical):
    assert _sha(canonical(VALUE)) == UTF8


@pytest.mark.parametrize("digest", [types.content_digest, prompts.digest], ids=["knowledge-types", "knowledge-prompts"])
def test_utf8_digests_are_unchanged(digest):
    assert digest(VALUE) == UTF8


def test_embedding_corpus_record_digest_is_unchanged():
    assert corpus.digest("chunk", text="Ünï", start=0, end=3) == \
        "eb2cd323d7c0b32501d57e3404ddb88601f2f64453efb437eff29d560e181819"


def test_fleet_received_body_digest_is_unchanged():
    assert received.body_digest({"lr": 0.001, "név": "é"}, VALUE) == \
        "cbf8a891c96b43492b129e5f83e369990cf6067845aa80781eb5da113f57615f"


def test_deletion_listing_canonical_form_is_unchanged():
    listing = [("a/é", 32768, 5, 12, 1700000000000000000)]
    assert _sha(deletion._canonical(listing)) == "4c235fbae84eb5578969e6f61b1cf3d0c56a21f26afb19039a3e5dd8fcdd4b8c"


def test_encoder_tokeniser_table_hash_is_unchanged():
    record = {"version": 1, "chars": ["a", "é", "☃"], "pad_id": 0, "unknown_id": 1}
    assert encoder._table_hash(record) == "08db0fd146ecb2188be01952942572d0208a4bca4ff7336f6e5b3306990a6bab"


@pytest.mark.parametrize("canonical", [ngram_store._json, remote_runs._dump], ids=["ngram-store", "fleet-remote-runs"])
def test_ascii_canonical_bytes_are_unchanged(canonical):
    assert _sha(canonical(VALUE)) == ASCII
    assert canonical(VALUE).isascii()


def test_native_tuning_receipt_is_unchanged():
    assert native._receipt(VALUE) == ASCII


def test_tokeniser_fitting_input_ascii_form_is_unchanged():
    raw = fitting_input._canonical(PLAIN)
    assert raw.isascii()
    assert _sha(raw) == fitting_input._digest(PLAIN) == \
        "c26c87e9ffc3a3cff567ae199073f50a608f09bd6112860dd4ec1c590fccaaaa"


def test_tokeniser_fitting_input_still_hashes_a_number_json_cannot_hold():
    # A dataset imported from an export keeps the export's source fields as they were
    # read (Python's JSON reader accepts NaN and Infinity), and a fit hashes those fields
    # into its origin identity. The old form wrote them as NaN and Infinity rather than
    # refusing them; a fit or a check of such a dataset must not start failing.
    summary = {"type": "hub", "label": "Ünï", "revision": math.nan, "config": math.inf, "split": -math.inf}
    assert fitting_input._canonical(summary) == \
        b'{"config":Infinity,"label":"\\u00dcn\\u00ef","revision":NaN,"split":-Infinity,"type":"hub"}'
    assert fitting_input._digest(summary) == "c5257acb68d13c85a4fcc4933b4a3a0c7639188da7d649ab5ac9e7423427c515"


@pytest.mark.parametrize("canonical", [corpus.canonical, types.canonical_bytes, prompts.digest, native._receipt,
                                       ngram_store._json, remote_runs._dump],
                         ids=["embeddings-corpus", "knowledge-types", "knowledge-prompts", "native-receipt",
                              "ngram-store", "fleet-remote-runs"])
def test_strict_forms_refuse_a_number_json_cannot_hold(canonical):
    with pytest.raises(ValueError):
        canonical({"loss": math.nan})


@pytest.mark.parametrize("sha256", [records.file_sha256, chat_export._sha256, chat_export_jobs._sha256],
                         ids=["datasets-records", "chat-export", "chat-export-jobs"])
def test_file_sha256_is_unchanged(tmp_path, sha256):
    path = tmp_path / "f.bin"
    path.write_bytes("Ünïcødé\n".encode() * 1000)
    assert sha256(path) == FILE
