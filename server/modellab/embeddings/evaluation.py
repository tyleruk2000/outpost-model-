"""Scoring fixed, split-scoped inventories with the saved scratch weights."""

from dataclasses import dataclass

import torch
from torch import Tensor

from modellab.embeddings.corpus import PairBundle, Query, canonical, inventory_digest, inventory_passage_ids
from modellab.model.encoder import (
    CONTEXT, MAX_ENCODER_ROWS, EncodedText, EncoderTokeniser, PassageScore, ScratchEncoder, encode_rows, rank_cosines,
)

MEASURED_SPLITS = ("train", "validation")


def evaluation_recipe(tokeniser_sha256: str) -> dict:
    return {"version": 1, "metric": "cosine", "top_k": 3, "inventory": "split_intersection",
            "tie_break": "passage_id", "tokeniser_sha256": tokeniser_sha256,
            "context": CONTEXT, "batch_rows": MAX_ENCODER_ROWS}


def query_inventory(bundle: PairBundle, query: Query) -> tuple[str, ...]:
    declared = set(inventory_passage_ids(bundle.passages, query.inventory, query.split))
    return tuple(passage_id for passage_id in inventory_passage_ids(bundle.passages, "split", query.split)
                 if passage_id in declared)


@dataclass(frozen=True)
class ScoredText:
    encoding: EncodedText
    vector: Tensor | None
    reason: str | None


@dataclass(frozen=True)
class QueryRanks:
    query: Query
    inventory: tuple[str, ...]
    grades: dict[str, int]
    scores: list[PassageScore]
    scored_query: ScoredText

    @property
    def known_answer_count(self) -> int:
        return sum(grade >= 2 for grade in self.grades.values())

    @property
    def first_known_answer_rank(self) -> int | None:
        return next((result.rank for result in self.scores if result.rank is not None
                     and self.grades.get(result.passage_id, -1) >= 2), None)


@dataclass(frozen=True)
class Rankings:
    queries: list[QueryRanks]
    passages: dict[str, ScoredText]

    def encoding_counts(self) -> dict:
        """Return the actual prefix, unknown-piece and invalid-vector counts."""
        questions = [record.scored_query for record in self.queries]
        passages = list(self.passages.values())
        return {
            **_encoding_counts([question.encoding for question in questions], [p.encoding for p in passages]),
            "invalid_passages": sum(p.reason is not None for p in passages),
            "invalid_queries": sum(q.reason is not None for q in questions),
        }


def _encoding_counts(questions: list[EncodedText], passages: list[EncodedText]) -> dict:
    return {
        "unique_passages": len(passages), "queries": len(questions),
        "omitted_passage_pieces": sum(p.omitted_count for p in passages),
        "omitted_query_pieces": sum(q.omitted_count for q in questions),
        "unknown_passage_pieces": sum(len(p.unknown_positions) for p in passages),
        "unknown_query_pieces": sum(len(q.unknown_positions) for q in questions),
    }


def _query_inputs(bundle: PairBundle, queries: tuple[Query, ...]) -> tuple[dict, dict]:
    inventories = {query.id: query_inventory(bundle, query) for query in queries}
    allowed = {query_id: set(ids) for query_id, ids in inventories.items()}
    labels = {query.id: {} for query in queries}
    for record in bundle.judgements:
        if record.passage_id in allowed.get(record.query_id, ()):
            labels[record.query_id][record.passage_id] = record.grade
    return inventories, labels


def _score_text(model, tokeniser, texts):
    encodings = [tokeniser.encode(text) for text in texts]
    output = encode_rows(model, encodings)
    return [ScoredText(encoding, output.vectors[i] if output.valid[i] else None, output.reason(i))
            for i, encoding in enumerate(encodings)]


@torch.no_grad()
def score_queries(model: ScratchEncoder, tokeniser: EncoderTokeniser, bundle: PairBundle,
                  queries: tuple[Query, ...]) -> Rankings:
    """Encode each distinct candidate once, then order every valid cosine for each question."""
    inventories, labels = _query_inputs(bundle, queries)
    passage_ids = sorted({passage_id for ids in inventories.values() for passage_id in ids})
    passage_texts = {passage.id: passage.text for passage in bundle.passages}
    passages = {}
    results = []
    mode = model.training
    model.eval()
    try:
        for offset in range(0, len(passage_ids), MAX_ENCODER_ROWS):
            chunk = passage_ids[offset:offset + MAX_ENCODER_ROWS]
            scored = _score_text(model, tokeniser, [passage_texts[passage_id] for passage_id in chunk])
            passages.update(zip(chunk, scored, strict=True))
        for query in queries:
            inventory = inventories[query.id]
            scored_query, = _score_text(model, tokeniser, [query.text])
            grades = labels[query.id]
            scores = rank_cosines(scored_query.vector, {key: passages[key].vector for key in inventory})
            results.append(QueryRanks(query, inventory, grades, scores, scored_query))
    finally:
        model.train(mode)
    return Rankings(results, passages)


def evaluate_checkpoint(model: ScratchEncoder, tokeniser: EncoderTokeniser, bundle: PairBundle,
                        step: int) -> dict:
    """Measure the exact checkpoint weights on train and validation only."""
    splits = {}
    for split in MEASURED_SPLITS:
        if not any(family.split == split for family in bundle.families):
            continue
        queries = tuple(query for query in bundle.queries if query.split == split)
        ranking = score_queries(model, tokeniser, bundle, queries)
        known = [result for result in ranking.queries if result.known_answer_count
                 and result.query.answer_status != "declared_no_answer"]
        total = len(known)
        matched = sum(result.first_known_answer_rank is not None and result.first_known_answer_rank <= 3
                      for result in known)
        splits[split] = {
            "inventory_sha256": inventory_digest(inventory_passage_ids(bundle.passages, "split", split)),
            "examined_queries": len(queries), "known_answer_queries": total,
            "judged_pairs": sum(len(result.grades) for result in ranking.queries),
            "candidate_pairs": sum(len(result.inventory) for result in ranking.queries),
            "success_at_3": {"numerator": matched, "denominator": total, "rate": matched / total if total else None},
            "encoding": ranking.encoding_counts(),
            "queries": [{"query_id": result.query.id, "query_version": result.query.version,
                         "inventory_sha256": inventory_digest(result.inventory),
                         "inventory_count": len(result.inventory), "judged_count": len(result.grades),
                         "first_known_answer_rank": result.first_known_answer_rank}
                        for result in ranking.queries],
        }
    return {"version": 1, "step": step, "recipe": evaluation_recipe(tokeniser.sha256), "splits": splits}


def _valid_count(value, maximum: int) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _valid_split(record, bundle: PairBundle, tokeniser: EncoderTokeniser, split: str) -> bool:
    split_fields = {"inventory_sha256", "examined_queries", "known_answer_queries", "judged_pairs",
                    "candidate_pairs", "success_at_3", "encoding", "queries"}
    questions = tuple(query for query in bundle.queries if query.split == split)
    if (type(record) is not dict or record.keys() != split_fields
            or type(record["queries"]) is not list or len(record["queries"]) != len(questions)):
        return False

    inventories, labels = _query_inputs(bundle, questions)
    known = hits = judged_pairs = candidate_pairs = 0
    for query, measured in zip(questions, record["queries"], strict=True):
        fields = {"query_id": query.id, "query_version": query.version,
                  "inventory_sha256": inventory_digest(inventories[query.id]),
                  "inventory_count": len(inventories[query.id]), "judged_count": len(labels[query.id])}
        if type(measured) is not dict or measured.keys() != fields.keys() | {"first_known_answer_rank"}:
            return False
        if canonical({name: measured[name] for name in fields}) != canonical(fields):
            return False
        rank = measured["first_known_answer_rank"]
        eligible = query.answer_status != "declared_no_answer" and any(grade >= 2 for grade in labels[query.id].values())
        if rank is not None and (not eligible or not _valid_count(rank, fields["inventory_count"]) or rank == 0):
            return False
        known += eligible
        hits += rank is not None and rank <= 3
        judged_pairs += fields["judged_count"]
        candidate_pairs += fields["inventory_count"]

    aggregates = {"inventory_sha256": inventory_digest(inventory_passage_ids(bundle.passages, "split", split)),
                  "examined_queries": len(questions), "known_answer_queries": known,
                  "judged_pairs": judged_pairs, "candidate_pairs": candidate_pairs,
                  "success_at_3": {"numerator": hits, "denominator": known, "rate": hits / known if known else None}}
    if canonical({name: record[name] for name in aggregates}) != canonical(aggregates):
        return False

    selected = {passage_id for inventory in inventories.values() for passage_id in inventory}
    counts = _encoding_counts([tokeniser.encode(query.text) for query in questions],
                              [tokeniser.encode(p.text) for p in bundle.passages if p.id in selected])
    encoding = record["encoding"]
    return (type(encoding) is dict and encoding.keys() == counts.keys() | {"invalid_queries", "invalid_passages"}
            and canonical({name: encoding[name] for name in counts}) == canonical(counts)
            and _valid_count(encoding["invalid_queries"], len(questions))
            and _valid_count(encoding["invalid_passages"], len(selected)))


def valid_evaluation(record, bundle: PairBundle, tokeniser: EncoderTokeniser, step: int) -> bool:
    """Check a recorded measurement's shape and counts against the actual frozen labels."""
    if (type(record) is not dict or record.keys() != {"version", "recipe", "step", "splits"}
            or type(record["version"]) is not int or record["version"] != 1
            or type(record["step"]) is not int or record["step"] != step
            or canonical(record["recipe"]) != canonical(evaluation_recipe(tokeniser.sha256))
            or type(record["splits"]) is not dict):
        return False
    expected_splits = {split for split in MEASURED_SPLITS if any(family.split == split for family in bundle.families)}
    return (record["splits"].keys() == expected_splits
            and all(_valid_split(record["splits"][split], bundle, tokeniser, split) for split in expected_splits))
