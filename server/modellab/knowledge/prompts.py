"""Visible source segments and citation-marker checks, independent of generation."""
import hashlib
import json
import re

INSTRUCTIONS = "Use references if present. Say when unknown. Cite [n].\n"


def digest(value: dict) -> str:
    """Bind a preview to its exact JSON fields, including the model and settings."""
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def assemble_text(question: str, chunks: list[dict], *, instructions: str = INSTRUCTIONS) -> tuple[str, list[dict]]:
    """Create a short native prompt and contiguous character-range descriptions.

    These are text ranges, not independently tokenised segments. BPE pieces may
    cross a segment boundary; the complete string is encoded once by the model.
    """
    text = ""
    segments = []

    def add(kind, value, chunk_id=None):
        nonlocal text
        start = len(text)
        text += value
        segments.append({"kind": kind, "start": start, "end": len(text), "chunk_id": chunk_id})

    add("instructions", instructions)
    for number, chunk in enumerate(chunks, 1):
        add("passage", f"[{number}] {chunk['text']}\n", chunk["id"])
    add("question", f"Q: {question}\n")
    add("answer_prefix", "A:")
    return text, segments


def marker_check(output: str, chunk_ids: list[str]) -> dict:
    """Check only whether a numeric marker names a supplied passage, not truth."""
    markers = sorted({int(value) for value in re.findall(r"\[(\d{1,6})\]", output)})
    return {
        "valid": [{"marker": number, "chunk_id": chunk_ids[number - 1]}
                  for number in markers if 1 <= number <= len(chunk_ids)],
        "unknown": [number for number in markers if not 1 <= number <= len(chunk_ids)],
        "meaning": "Markers link to supplied text; they do not prove that it supports the answer.",
    }
