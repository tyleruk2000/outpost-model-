"""Versioned evidence for the pinned base MiniLM vector space."""

from typing import Annotated, Literal

from pydantic import Field

from .minilm_protocol import DIMENSIONS, MAX_IDS, MAX_PASSAGES, MAX_STRETCHES, POLICY
from .types import Count, Digest, EvidenceId, Frozen

NonNegative = Annotated[float, Field(ge=0)]
Coordinates = Annotated[tuple[float, ...], Field(min_length=DIMENSIONS, max_length=DIMENSIONS)]
Id = Annotated[int, Field(ge=0, lt=30522)]


class MiniLMSelection(Frozen):
    kind: Literal["base_minilm"]


class MiniLMIdentity(MiniLMSelection):
    evidence_version: Literal[1]
    repository: Literal["sentence-transformers/all-MiniLM-L6-v2"]
    revision: Literal["1110a243fdf4706b3f48f1d95db1a4f5529b4d41"]
    licence: Literal["Apache-2.0"]
    policy: Literal[POLICY]
    asset_sha256: Annotated[dict[str, Digest], Field(min_length=11, max_length=11)]
    tokeniser_sha256: Digest
    dimensions: Literal[384]


class MiniLMStretch(Frozen):
    content_start: Count
    content_end: Count
    input_ids: Annotated[tuple[Id, ...], Field(min_length=2, max_length=MAX_IDS)]
    attention_mask: Annotated[tuple[Literal[0, 1], ...], Field(min_length=2, max_length=MAX_IDS)]
    mean: Coordinates
    pooled_norm: NonNegative


class MiniLMEncoding(Frozen):
    pieces: Annotated[tuple[str, ...], Field(min_length=2, max_length=MAX_STRETCHES * (MAX_IDS - 2) + 2)]
    token_ids: Annotated[tuple[Id, ...], Field(min_length=2, max_length=MAX_STRETCHES * (MAX_IDS - 2) + 2)]
    content_count: Count
    retained_utf16_units: Count
    omitted_utf16_units: Count
    stretches: Annotated[tuple[MiniLMStretch, ...], Field(min_length=1, max_length=MAX_STRETCHES)]
    pooled_norm: NonNegative
    coordinates: Coordinates
    invalid_reason: Literal["empty", "near_zero_norm"] | None


class MiniLMEvidence(Frozen):
    encoding: MiniLMEncoding
    dot_product: float | None
    query_norm: NonNegative
    chunk_norm: NonNegative


class SearchTimings(Frozen):
    source_load_ms: NonNegative | None = None
    asset_verification_ms: NonNegative | None = None
    encoder_input_ms: NonNegative | None = None
    model_load_ms: NonNegative | None = None
    encoding_question_ms: NonNegative | None = None
    encoding_passages_ms: NonNegative | None = None
    scoring_ms: NonNegative | None = None
    projection_ms: NonNegative | None = None


class MiniLMRow(Frozen):
    chunk_id: EvidenceId
    encoding: MiniLMEncoding


class MiniLMResult(Frozen):
    identity: MiniLMIdentity
    query: MiniLMEncoding
    passages: Annotated[tuple[MiniLMRow, ...], Field(max_length=MAX_PASSAGES)]
    timings: SearchTimings
