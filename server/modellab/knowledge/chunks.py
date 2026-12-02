"""Chunk exact Unicode code-point spans, with no skipped or normalised text."""

import re
from collections.abc import Callable

from modellab.errors import LabError

from .limits import MAX_CHUNKS
from .types import Chunk, ChunkRecipe, Record, content_digest, text_digest

_PARAGRAPH = re.compile(r"(?:\r?\n){2,}")


def _cut(text: str, start: int, recipe: ChunkRecipe):
    end = start + recipe.size
    if end >= len(text):
        return len(text), "record_end"
    # Preserve at least three quarters of the target window. With overlap
    # at most half the size, the next chunk always advances.
    lower = end - recipe.size // 4
    paragraph = None
    for match in _PARAGRAPH.finditer(text, max(lower - 4, start), end):
        if match.end() >= lower:
            paragraph = match.end()
    if paragraph is not None:
        return paragraph, "paragraph"
    for edge in range(end, lower - 1, -1):
        if text[edge - 1].isspace():
            return edge, "whitespace"
    return end, "hard_limit"


def chunk_records(records: tuple[Record, ...], recipe: ChunkRecipe, check_stop: Callable[[], None]) -> tuple[Chunk, ...]:
    chunks = []
    for record in records:
        start = 0
        while start < len(record.text):
            check_stop()
            if len(chunks) == MAX_CHUNKS:
                raise LabError("knowledge_chunk_limit", "These settings produce more than 512 chunks.",
                               "Choose a larger chunk size, less overlap or a smaller dataset.", 413)
            end, boundary = _cut(record.text, start, recipe)
            piece = record.text[start:end]
            chunks.append(Chunk(
                id=content_digest([record.id, start, end])[:32],
                record_id=record.id, split=record.split, start=start, end=end, text=piece,
                characters=len(piece), utf8_bytes=len(piece.encode("utf-8")), boundary=boundary, digest=text_digest(piece),
            ))
            if end == len(record.text):
                break
            start = end - recipe.overlap
    return tuple(chunks)
