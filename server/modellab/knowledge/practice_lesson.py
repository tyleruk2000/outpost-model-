"""A fixed public fixture for investigating actual retrieval changes."""
from hashlib import sha256
import json
from math import isfinite, log2
from pathlib import Path
import re
from time import perf_counter

from modellab.errors import LabError

from . import lexical
from .chunks import chunk_records
from .retrieval import search_snapshot
from .retrieval_types import BM25Selection, MiniLMSelection, SearchInput
from .types import (
    ChunkRecipe, DatasetIdentity, Record, Snapshot, SnapshotTotals, SourceLabel, SplitIdentity,
    content_digest, text_digest,
)

_FIXTURE = Path(__file__).with_name("practice")
INPUT_SHA = "fef5127d4bdd18ee4361df4b1f722e83f536e71f9af0485e29caab062c561286"
RUBRIC_SHA = "b9fd92ea114ff506dee89161648104610056149982616c19659dce6ced9a8b5e"
_SUBJECT = re.compile(r"\b[A-Z]{2}-[0-9]{1,3}\b", re.IGNORECASE)


def _open_fixture(member, expected):
    try:
        with (_FIXTURE / member).open("rb") as file:
            raw = file.read(16 * 1024)
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Changed practice data")
        return json.loads(raw)
    except (OSError, ValueError):
        raise LabError("practice_fixture_changed", "The fixed practice inputs could not be verified.",
                       "Restore the original teaching files before repeating the comparison.", 409) from None


def fixture_inputs():
    """Read exactly the predeclared source notes and questions for this lesson."""
    return _open_fixture("inputs.json", INPUT_SHA)


def fixture_rubric(fixture):
    """Read and bind the frozen evaluation labels, separately from ranking inputs."""
    rubric = _open_fixture("rubric.json", RUBRIC_SHA)
    case_ids = {case["id"] for case in fixture["cases"]}
    note_ids = {note["id"] for note in fixture["notes"]}
    if rubric["fixture_id"] != fixture["fixture_id"] or {row["id"] for row in rubric["cases"]} != case_ids:
        raise ValueError("The fixed rubric covers another fixture.")
    for row in rubric["cases"]:
        grades = row["grades"]
        support = {identity for identity, grade in grades.items() if grade == 2}
        if (set(grades) - note_ids or row["complete"] and set(grades) != note_ids
                or support != set(row["supporting_ids"])
                or any(type(grade) is not int or not 0 <= grade <= 2 for grade in grades.values())
                or (row["answer_status"] == "known_answer") != bool(support)):
            raise ValueError("The fixed relevance grades are inconsistent.")
    return rubric


def build_snapshot(fixture):
    """Create the real chunk and word-index evidence from fixed authored text."""
    notes = fixture["notes"]
    identities = [note["id"] for note in notes]
    if len(identities) != len(set(identities)):
        raise ValueError("Repeated source note in practice.")
    for row in notes:
        if row["start"] != 0 or row["end"] != len(row["text"]) or text_digest(row["text"]) != row["sha256"]:
            raise ValueError("Practice source text or offsets changed.")
    records = tuple(Record(
        id=content_digest([fixture["fixture_id"], row["id"], row["sha256"]])[:32], split="val",
        origin="prepared_document", document_index=i, document=row["title"], source_index=i,
        document_start=0, text=row["text"], characters=len(row["text"]), utf8_bytes=len(row["text"].encode()),
        digest=row["sha256"],
    ) for i, row in enumerate(notes))
    recipe = ChunkRecipe(size=fixture["chunk_size"], overlap=fixture["chunk_overlap"])
    chunks = chunk_records(records, recipe, lambda: None)
    if len(chunks) != len(records) or any(row.start != 0 or row.end != note["end"] or row.digest != note["sha256"]
                                           for row, note in zip(chunks, notes, strict=True)):
        raise ValueError("The frozen source span must resolve to exactly one chunk per authored note.")
    joined = "".join(row.text for row in records)
    dataset = DatasetIdentity(id=INPUT_SHA[:12], name="Authored Juniper relay practice",
                              format_version=1, fingerprint=INPUT_SHA, metadata_sha256=INPUT_SHA,
                              sources=tuple(SourceLabel(kind="authored", label=record.document) for record in records),
                              splits=(SplitIdentity(split="train", text_sha256=text_digest(""), characters=0,
                                                    utf8_bytes=0, separator_characters=0),
                                      SplitIdentity(split="val", text_sha256=text_digest(joined),
                                                    characters=len(joined), utf8_bytes=len(joined.encode()),
                                                    separator_characters=0)))
    return Snapshot.seal(dataset=dataset, recipe=recipe, records=records, chunks=chunks,
                         lexical=lexical.index(chunks), private=False,
                         totals=SnapshotTotals(records=len(records), chunks=len(chunks), characters=len(joined),
                                               utf8_bytes=len(joined.encode()), separator_characters=0, empty_records=0))


def resolve_query(question, history):
    """Add an unambiguous earlier identifier without replacing the question's words."""
    explicit = sorted({token.upper() for token in _SUBJECT.findall(question)})
    result = {"original": question, "resolved": question, "status": "unchanged", "subject": None, "history_index": None}
    if explicit:
        return {**result, "status": "explicit_subject", "subject": explicit[0] if len(explicit) == 1 else None}
    for index in reversed(range(len(history))):
        previous = history[index]
        if previous["role"] != "user":
            continue
        subjects = sorted({token.upper() for token in _SUBJECT.findall(previous["content"])})
        if len(subjects) > 1:
            return {**result, "status": "needs_subject", "resolved": None, "history_index": index}
        if subjects:
            subject, = subjects
            return {**result, "status": "resolved", "resolved": f"{question} {subject}",
                    "subject": subject, "history_index": index}
    return result


def reciprocal_fusion(inventory, branches, *, k):
    """Combine ranked members by reciprocal rank and retain each branch contribution."""
    identities = set(inventory)
    if len(identities) != len(inventory) or k <= 0 or not branches:
        raise ValueError("Invalid fusion inventory or recipe.")
    for branch in branches.values():
        if set(branch) != identities:
            raise ValueError("Ranked branches have different passage inventory.")
        measured = [row for row in branch.values() if row["rank"] is not None]
        ranks = [row["rank"] for row in measured]
        if (any(type(rank) is not int or rank <= 0 for rank in ranks)
                or sorted(ranks) != list(range(1, len(ranks) + 1))
                or any(row["score"] is None or not isfinite(row["score"]) for row in measured)):
            raise ValueError("The branch ranking is invalid.")
    fused = []
    for identity in inventory:
        ranks = {name: mapping[identity]["rank"] for name, mapping in branches.items()}
        parts = {name: 1 / (k + rank) if rank is not None else 0.0 for name, rank in ranks.items()}
        fused.append({"id": identity, "branch_ranks": ranks, "contributions": parts, "score": sum(parts.values())})
    fused.sort(key=lambda row: (-row["score"], row["id"]))
    return [{**row, "rank": position if row["score"] > 0 else None} for position, row in enumerate(fused, 1)]


def _pairs(text):
    tokens = tuple(lexical._words(text))
    return {a + " " + b for a, b in zip(tokens, tokens[1:])}


def rerank_shortlist(ranking, passages, question, *, depth):
    """Reorder only the frozen shortlist by observed adjacent word pairs."""
    question_pairs = _pairs(question)
    shortlist = [row for row in ranking if row["rank"] is not None][:depth]
    rescored = []
    for row in shortlist:
        pairs = sorted(question_pairs & _pairs(passages[row["id"]]))
        rescored.append({"id": row["id"], "before_rank": row["rank"], "before_score": row["score"],
                         "score": len(pairs), "matched_pairs": pairs})
    rescored.sort(key=lambda row: (-row["score"], row["before_rank"]))
    return [{**row, "rank": position} for position, row in enumerate(rescored, 1)]


def _dcg(grades):
    return sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(grades))


def assess_ranking(rank_ids, rubric, *, top_k):
    """Keep a known hit, exhaustive recall, known gain and no-answer checks separate."""
    grades = rubric["grades"]
    status = rubric["answer_status"]
    relevant = {identity for identity, grade in grades.items() if grade >= 2}
    top = rank_ids[:top_k]
    hits = len(relevant.intersection(top))
    ideal = _dcg(sorted(grades.values(), reverse=True)[:top_k]) if status == "known_answer" else 0
    return {
        "hit_at_5": bool(hits) if status == "known_answer" and relevant else None,
        "recall_at_5": hits / len(relevant) if status == "known_answer" and rubric["complete"] and relevant else None,
        "known_ndcg_at_5": _dcg([grades.get(identity, 0) for identity in top]) / ideal if ideal else None,
        "mrr": (next((1 / i for i, identity in enumerate(rank_ids, 1) if identity in relevant), 0)
                if rubric["complete"] and relevant and status == "known_answer" else None),
        "no_answer_result": bool(top) if status == "declared_no_answer" else None,
        "judged_in_top_5": sum(identity in grades for identity in top),
        "known_support_count": len(relevant), "returned_in_top_5": len(top),
    }


def _case(fixture, case_id):
    for row in fixture["cases"]:
        if row["id"] == case_id:
            return row
    raise LabError("practice_case_missing", "That fixed practice question is unavailable.", status=404)


def _branch(data_dir, snapshot, query, method, depth, check_stop):
    body = SearchInput(snapshot_id=snapshot.id, question=query, retrieval=method, top_k=depth)
    try:
        receipt = search_snapshot(data_dir, snapshot, body, check_stop, lambda *_: None)
    except LabError as error:
        if method.kind != "base_minilm":
            raise
        return {"state": "unavailable", "error": {"code": error.code, "message": error.message}}
    return {
        "state": "complete", "identity": receipt.retrieval.model_dump(mode="json"), "elapsed_ms": receipt.elapsed_ms,
        "timings": receipt.timings.model_dump(mode="json", exclude_none=True),
        "no_match_reason": receipt.no_match_reason, "receipt_digest": receipt.digest,
        "candidates": {row.chunk_id: {"rank": row.rank, "score": row.score, "reason": row.reason}
                       for row in receipt.candidates},
    }


def _run_query(data_dir, fixture, snapshot, query, check_stop):
    branch = {
        name: _branch(data_dir, snapshot, query, method, fixture["top_k"], check_stop)
        for name, method in (("bm25", BM25Selection(kind="bm25")), ("minilm", MiniLMSelection(kind="base_minilm")))
    }
    if any(value["state"] != "complete" for value in branch.values()):
        return {"query": query, "branches": branch, "fusion": None, "rerank": None}
    started = perf_counter()
    fusion = reciprocal_fusion(tuple(row.id for row in snapshot.chunks),
                               {name: value["candidates"] for name, value in branch.items()}, k=fixture["rrf_k"])
    fused_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    reranked = rerank_shortlist(fusion, {row.id: row.text for row in snapshot.chunks}, query, depth=fixture["top_k"])
    return {"query": query, "branches": branch, "fusion": {"rows": fusion, "elapsed_ms": fused_ms},
            "rerank": {"rows": reranked, "elapsed_ms": (perf_counter() - started) * 1000}}


def inventory_for(snapshot, fixture):
    """Project the frozen snapshot with the stable authored note names."""
    return [{"id": chunk.id, "note_id": note["id"], "title": note["title"], "text": chunk.text,
             "start": chunk.start, "end": chunk.end, "digest": chunk.digest}
            for chunk, note in zip(snapshot.chunks, fixture["notes"], strict=True)]


def search_case(data_dir, case_id, *, check_stop=lambda: None):
    """Run the fixed word and vector branches, then measure their observed ranks."""
    fixture = fixture_inputs()
    case = _case(fixture, case_id)
    snapshot = build_snapshot(fixture)
    started = perf_counter()
    rewrite = resolve_query(case["question"], case["history"])
    rewrite["elapsed_ms"] = (perf_counter() - started) * 1000
    original = resolved = None
    if rewrite["resolved"] is not None:
        original = _run_query(data_dir, fixture, snapshot, rewrite["original"], check_stop)
        check_stop()
        if rewrite["resolved"] != rewrite["original"]:
            resolved = _run_query(data_dir, fixture, snapshot, rewrite["resolved"], check_stop)
    check_stop()
    inventory = inventory_for(snapshot, fixture)
    selected = resolved or original
    choice = selected["rerank"] if selected else None
    return {
        "version": 1, "input_sha256": INPUT_SHA, "fixture_id": fixture["fixture_id"],
        "case": case, "snapshot_digest": snapshot.digest, "inventory": inventory, "rewrite": rewrite,
        "original": original, "resolved": resolved,
        "context_ids": [row["id"] for row in choice["rows"][:fixture["context_passages"]]] if choice else [],
        "context_status": "needs_subject" if selected is None else "unavailable" if choice is None else "ranked",
    }


def grades_for(search):
    """Reveal the frozen independent rubric and score matching observed candidates."""
    fixture = fixture_inputs()
    grade = next(row for row in fixture_rubric(fixture)["cases"] if row["id"] == search["case"]["id"])
    graded = {row["id"]: grade["grades"][row["note_id"]] for row in search["inventory"] if row["note_id"] in grade["grades"]}
    mapped = {**grade, "grades": graded,
              "supporting_ids": [row["id"] for row in search["inventory"] if row["note_id"] in grade["supporting_ids"]]}
    metrics = {}
    for side in ("original", "resolved"):
        row = search[side]
        if row is None:
            continue
        lists = {name: [identity for identity, packet in sorted(arm["candidates"].items(),
                                                               key=lambda item: item[1]["rank"] or 999)
                        if packet["rank"] is not None]
                 for name, arm in row["branches"].items() if arm["state"] == "complete"}
        for name in ("fusion", "rerank"):
            if row[name] is not None:
                lists[name] = [candidate["id"] for candidate in row[name]["rows"] if candidate["rank"] is not None]
        if "rerank" in lists:
            # Positions beyond the closed shortlist keep the fused order. This
            # makes the measured full-ranking MRR comparable in both arms.
            tail = lists["fusion"][len(lists["rerank"]):]
            lists["rerank"] += tail
        metrics[side] = {name: assess_ranking(ids, mapped, top_k=fixture["top_k"]) for name, ids in lists.items()}
    return {"rubric_sha256": RUBRIC_SHA, "rubric": mapped, "metrics": metrics}
