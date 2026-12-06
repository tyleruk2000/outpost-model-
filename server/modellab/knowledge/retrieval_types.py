"""Strict search requests and immutable receipts shared across lab stages."""

from typing import Annotated, Literal

from pydantic import AfterValidator, Field

from modellab.training.embedding import MAX_UPDATES

from .dense import DenseEvidence, Encoding
from .lexical import BM25Evidence, BM25Term
from modellab.text_limits import utf8_length

from .limits import MAX_CHUNKS, MAX_QUESTION_BYTES, MAX_QUESTION_CHARS, MAX_TOP_K
from .minilm_types import MiniLMEvidence, MiniLMEncoding, MiniLMIdentity, MiniLMSelection, SearchTimings
from .projection import Projection, ProjectionSpace
from .types import Count, Digest, Evidence, EvidenceId, Frozen

RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
EncoderStep = Annotated[int, Field(ge=0, le=MAX_UPDATES)]
TopK = Annotated[int, Field(ge=1, le=MAX_TOP_K)]
NonNegative = Annotated[float, Field(ge=0)]
CandidateReason = Literal["no_matching_terms", "invalid_query", "invalid_chunk"]
NoMatch = Literal["empty_query", "no_matching_terms", "invalid_query", "no_valid_chunks"]


def _question_bytes(value: str) -> str:
    try:
        n_bytes = utf8_length(value)
    except UnicodeError:
        raise ValueError("Enter a valid Unicode question.") from None
    if n_bytes > MAX_QUESTION_BYTES or "\0" in value:
        raise ValueError("The question exceeds its UTF-8 limit or contains a NUL character.")
    return value


Question = Annotated[str, Field(max_length=MAX_QUESTION_CHARS), AfterValidator(_question_bytes)]


class BM25Selection(Frozen):
    kind: Literal["bm25"]


class EncoderSelection(Frozen):
    kind: Literal["scratch_encoder"]
    run_id: RunId
    step: EncoderStep
    expected_revision: Digest


class SearchInput(Frozen):
    snapshot_id: EvidenceId
    question: Question
    retrieval: Annotated[BM25Selection | EncoderSelection | MiniLMSelection, Field(discriminator="kind")]
    top_k: TopK = 3
    confirm_private: bool = False


class BM25Identity(BM25Selection):
    normalisation_version: str
    k1: NonNegative
    b: Annotated[float, Field(ge=0, le=1)]
    average_chunk_length: NonNegative


class EncoderIdentity(Frozen):
    kind: Literal["scratch_encoder"]
    run_id: RunId
    step: EncoderStep
    revision: Digest
    tokeniser_sha256: Digest
    bundle_id: Annotated[str, Field(pattern=r"^pair_[0-9a-f]{64}$")]
    context: Literal[64]
    dimensions: Literal[32]
    private: bool


class Candidate(Frozen):
    chunk_id: EvidenceId
    rank: Annotated[int, Field(ge=1, le=MAX_CHUNKS)] | None
    score: float | None
    reason: CandidateReason | None
    bm25: BM25Evidence | None = None
    dense: DenseEvidence | None = None
    minilm: MiniLMEvidence | None = Field(default=None, exclude_if=lambda value: value is None)


class SearchReceipt(Evidence):
    collection = "searches"
    snapshot_id: EvidenceId
    snapshot_digest: Digest
    question: Question
    retrieval: Annotated[BM25Identity | EncoderIdentity | MiniLMIdentity, Field(discriminator="kind")]
    top_k: TopK
    candidate_count: Annotated[int, Field(ge=0, le=MAX_CHUNKS)]
    candidates: Annotated[tuple[Candidate, ...], Field(max_length=MAX_CHUNKS)]
    selected_chunk_ids: Annotated[tuple[EvidenceId, ...], Field(max_length=MAX_TOP_K)]
    query_terms: tuple[BM25Term, ...] = ()
    encoded_query: Encoding | None = None
    # A missing optional view must leave historical receipt bytes and digests intact.
    projection: Projection | None = Field(default=None, exclude_if=lambda value: value is None)
    minilm_query: MiniLMEncoding | None = Field(default=None, exclude_if=lambda value: value is None)
    projection_space: ProjectionSpace | None = Field(default=None, exclude_if=lambda value: value is None)
    timings: SearchTimings | None = Field(default=None, exclude_if=lambda value: value is None)
    no_match_reason: NoMatch | None
    elapsed_ms: NonNegative

    def summary_fields(self) -> dict:
        return {"snapshot_id": self.snapshot_id, "retrieval_kind": self.retrieval.kind,
                "candidate_count": self.candidate_count, "selected_count": len(self.selected_chunk_ids)}
