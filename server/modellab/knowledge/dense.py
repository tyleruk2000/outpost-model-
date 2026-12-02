"""Run the lab's scratch encoder and retain its measured search evidence."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Annotated, Literal

import torch
from pydantic import Field

from modellab.model.encoder import (
    CONTEXT, MAX_ENCODER_ROWS, MAX_VOCAB_SIZE, WIDTH, EncodedText, EncoderOutput, EncoderTokeniser,
    ScratchEncoder, encode_rows, rank_cosines,
)

from .lexical import TextChunk
from .types import Count, Frozen

Coordinates = Annotated[tuple[float, ...], Field(min_length=WIDTH, max_length=WIDTH)]
Position = Annotated[int, Field(ge=0, lt=CONTEXT)]
TokenId = Annotated[int, Field(ge=0, lt=MAX_VOCAB_SIZE)]
InvalidEncoding = Literal["empty", "near_zero_norm"]


class Encoding(Frozen):
    encoded_prefix: Annotated[str, Field(max_length=CONTEXT)]
    token_ids: Annotated[tuple[TokenId, ...], Field(max_length=CONTEXT)]
    unknown_positions: Annotated[tuple[Position, ...], Field(max_length=CONTEXT)]
    original_count: Count
    omitted_count: Count
    pooled_norm: Annotated[float, Field(ge=0)]
    coordinates: Coordinates
    invalid_reason: InvalidEncoding | None


class DenseEvidence(Frozen):
    encoding: Encoding
    dot_product: float | None
    coordinate_products: Coordinates | None
    query_norm: Annotated[float, Field(ge=0)]
    chunk_norm: Annotated[float, Field(ge=0)]


@dataclass(frozen=True)
class DenseScore:
    chunk_id: str
    score: float | None
    rank: int | None
    reason: Literal["invalid_query", "invalid_chunk"] | None
    dense: DenseEvidence


def _encoding(text: str, row: EncodedText, output: EncoderOutput, position: int) -> Encoding:
    return Encoding(
        encoded_prefix=text[:len(row.ids)], token_ids=row.ids, unknown_positions=row.unknown_positions,
        original_count=row.original_count, omitted_count=row.omitted_count, pooled_norm=float(output.norm[position]),
        coordinates=tuple(output.vectors[position].tolist()),
        invalid_reason=output.reason(position) if text.strip() else "empty",
    )


@torch.no_grad()
def rank_dense(
    model: ScratchEncoder,
    tokeniser: EncoderTokeniser,
    chunks: Sequence[TextChunk],
    question: str,
    check_stop: Callable[[], None],
    progress: Callable[[str, int, int], None],
    *, timings: dict[str, float | None] | None = None,
) -> tuple[Encoding, tuple[DenseScore, ...]]:
    """Encode the literal prefixes in batches, then rank in the full native vector space."""
    model.eval()
    check_stop()
    started = perf_counter_ns()
    query_row = tokeniser.encode(question)
    output = encode_rows(model, [query_row])
    query = _encoding(question, query_row, output, 0)
    query_vector = output.vectors[0] if query.invalid_reason is None else None
    query_norm = float(torch.linalg.vector_norm(output.vectors[0]))
    if timings is not None:
        timings["encoding_question_ms"] = (perf_counter_ns() - started) / 1_000_000
    progress("encoding_question", 1, 1)
    started = perf_counter_ns()

    encodings: dict[str, Encoding] = {}
    vectors: dict[str, torch.Tensor | None] = {}
    norms: dict[str, float] = {}
    for start in range(0, len(chunks), MAX_ENCODER_ROWS):
        check_stop()
        batch = chunks[start:start + MAX_ENCODER_ROWS]
        encoded = [tokeniser.encode(chunk.text) for chunk in batch]
        output = encode_rows(model, encoded)
        batch_norms = torch.linalg.vector_norm(output.vectors, dim=-1).tolist()
        for position, (chunk, row) in enumerate(zip(batch, encoded, strict=True)):
            evidence = _encoding(chunk.text, row, output, position)
            encodings[chunk.id] = evidence
            vectors[chunk.id] = output.vectors[position] if evidence.invalid_reason is None else None
            norms[chunk.id] = batch_norms[position]
        progress("encoding_chunks", start + len(batch), len(chunks))

    check_stop()
    if timings is not None:
        timings["encoding_passages_ms"] = (perf_counter_ns() - started) / 1_000_000
    started = perf_counter_ns()
    ranked = rank_cosines(query_vector, vectors)
    rows = []
    for row in ranked:
        check_stop()
        chunk_vector = vectors[row.passage_id]
        # rank_cosines uses the native dot product on the already normalised vectors.
        products = (tuple((query_vector * chunk_vector).tolist())
                    if query_vector is not None and chunk_vector is not None else None)
        reason = "invalid_chunk" if row.reason == "invalid_passage" else row.reason
        evidence = DenseEvidence(encoding=encodings[row.passage_id], dot_product=row.cosine,
                                 coordinate_products=products, query_norm=query_norm, chunk_norm=norms[row.passage_id])
        rows.append(DenseScore(row.passage_id, row.cosine, row.rank, reason, evidence))
    if timings is not None:
        timings["scoring_ms"] = (perf_counter_ns() - started) / 1_000_000
    return query, tuple(rows)
