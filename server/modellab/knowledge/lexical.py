"""Build the lexical corpus and record the actual BM25 arithmetic."""

import math
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from modellab.errors import LabError

K1 = 1.2
B = 0.75
NORMALISATION_VERSION = f"nfkc-casefold-words-v1/unicode-{unicodedata.unidata_version}"


class TextChunk(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def text(self) -> str: ...


class _LexicalEvidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class LexicalCorpus(_LexicalEvidence):
    """Statistics for the exact ordered chunks in one snapshot."""

    normalisation_version: str
    chunk_count: int
    total_terms: int
    average_chunk_length: float
    chunk_lengths: tuple[int, ...]
    document_frequencies: tuple[tuple[str, int], ...]


class BM25Term(_LexicalEvidence):
    term: str
    query_count: int
    document_frequency: int
    idf: float


class BM25Evidence(_LexicalEvidence):
    chunk_length: int
    length_correction: float | None
    # Each pair records a query-term index and the count in this chunk.
    # The aligned score array records only matching terms, whose sum is the score.
    term_counts: tuple[tuple[int, int], ...]
    term_scores: tuple[float, ...]


@dataclass(frozen=True)
class LexicalScore:
    chunk_id: str
    score: float
    rank: int | None
    reason: Literal["no_matching_terms"] | None
    bm25: BM25Evidence


def _words(text: str) -> Iterator[str]:
    """Normalise Unicode, then read letters and numbers with attached marks."""
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    start = None
    for position, character in enumerate(folded):
        category = unicodedata.category(character)[0]
        if category in "LN":
            if start is None:
                start = position
        elif category != "M" and start is not None:
            yield folded[start:position]
            start = None
    if start is not None:
        yield folded[start:]


def index(chunks: Sequence[TextChunk], *, check_stop: Callable[[], None] = lambda: None) -> LexicalCorpus:
    """Count normalised words before sealing the snapshot."""
    lengths = []
    frequencies: Counter[str] = Counter()
    for chunk in chunks:
        check_stop()
        counts = Counter(_words(chunk.text))
        lengths.append(counts.total())
        frequencies.update(counts.keys())
    total = sum(lengths)
    return LexicalCorpus(
        normalisation_version=NORMALISATION_VERSION,
        chunk_count=len(lengths),
        total_terms=total,
        average_chunk_length=total / len(lengths) if lengths else 0.0,
        chunk_lengths=tuple(lengths),
        document_frequencies=tuple(sorted(frequencies.items())),
    )


def rank_bm25(
    corpus: LexicalCorpus,
    chunks: Sequence[TextChunk],
    question: str,
    check_stop: Callable[[], None],
    progress: Callable[[str, int, int], None],
) -> tuple[tuple[BM25Term, ...], tuple[LexicalScore, ...]]:
    """Rank every positive score, with unranked zero rows after the matches."""
    if corpus.normalisation_version != NORMALISATION_VERSION:
        raise LabError("knowledge_lexical_version", "This snapshot uses a different word normalisation version.",
                       "Prepare the dataset again to search with this version of the lab.", status=409)

    frequencies = dict(corpus.document_frequencies)
    query_counts = Counter(_words(question))
    # Score each distinct query term once. Record its original query count separately.
    terms = tuple(_query_term(term, count, frequencies.get(term, 0), corpus.chunk_count)
                  for term, count in query_counts.items())
    query_indices = {term.term: position for position, term in enumerate(terms) if term.document_frequency}
    rows = []
    for position, (chunk, length) in enumerate(zip(chunks, corpus.chunk_lengths, strict=True), 1):
        check_stop()
        correction = (K1 * (1 - B + B * length / corpus.average_chunk_length)
                      if corpus.average_chunk_length else None)
        term_counts = ()
        scores = ()
        if query_indices and correction is not None:
            counts = Counter(_words(chunk.text))
            term_counts = tuple(sorted((query_indices[term], count) for term, count in counts.items()
                                       if term in query_indices))
            # Positive IDF times term-frequency saturation and the chunk length correction.
            scores = tuple(terms[term_index].idf * count * (K1 + 1) / (count + correction)
                           for term_index, count in term_counts)
        rows.append(LexicalScore(chunk.id, math.fsum(scores), None,
                                 None if scores else "no_matching_terms",
                                 BM25Evidence(chunk_length=length, length_correction=correction,
                                              term_counts=term_counts, term_scores=scores)))
        progress("scoring_words", position, len(chunks))

    rows.sort(key=lambda row: (-row.score, row.chunk_id))
    ranked = tuple(replace(row, rank=position) if row.score > 0 else row
                   for position, row in enumerate(rows, 1))
    return terms, ranked


def _query_term(term: str, count: int, frequency: int, chunk_count: int) -> BM25Term:
    # A rare term scores more. The added 1 keeps the inverse document frequency positive.
    idf = math.log1p((chunk_count - frequency + 0.5) / (frequency + 0.5))
    return BM25Term(term=term, query_count=count, document_frequency=frequency, idf=idf)
