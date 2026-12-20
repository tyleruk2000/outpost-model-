"""Measure and compare fixed MiniLM passage inventories in CPU FP32."""

from dataclasses import dataclass

import torch

from archive import require, same_json
from inputs import (
    MAX_GRADES,
    MAX_PASSAGES,
    MAX_QUESTIONS,
    MEASURED_SPLITS,
    QUERY_ID,
    SHA,
    TOKENISER_FILES,
    _canonical,
    _id,
    _int,
    _keys,
    _sha,
)
from reader import POLICY


@dataclass(frozen=True)
class EvaluationResult:
    compact: dict
    rankings: dict


def _unit(vector):
    return (
        isinstance(vector, torch.Tensor)
        and vector.device.type == "cpu"
        and vector.dtype == torch.float32
        and vector.shape == (384,)
        and torch.isclose(
            torch.linalg.vector_norm(vector), torch.tensor(1.0, device="cpu"), atol=1e-4, rtol=1e-4
        ).item()
    )


@torch.no_grad()
def rank_inventory(query, candidates, grades):
    valid_query = _unit(query)
    ranked, omitted = [], []
    with torch.autocast("cpu", enabled=False):
        for pid, vector in candidates.items():
            valid = valid_query and _unit(vector)
            score = torch.dot(query, vector).item() if valid else None
            row = {
                "id": pid,
                "grade": grades.get(pid),
                "score": score,
                "rank": None,
                "reason": None if valid else ("invalid_passage" if valid_query else "invalid_query"),
            }
            (ranked if valid else omitted).append(row)
    ranked.sort(key=lambda row: (-row["score"], row["id"]))
    for index, row in enumerate(ranked, 1):
        row["rank"] = index
    return ranked + sorted(omitted, key=lambda row: row["id"])


def _recipe(tokeniser_sha256):
    return {
        "version": 1,
        "metric": "cosine",
        "width": 384,
        "top_k": 3,
        "tie_break": "passage_id",
        "inventory": "split_intersection",
        "tokeniser_sha256": tokeniser_sha256,
        "reader_policy": POLICY,
        "max_stretch_tokens": 256,
        "max_utf16_units": 50_000,
    }


def _counts(encoding):
    return (len(encoding.stretches), encoding.omitted_utf16_units, encoding.ids[1:-1].count(100))


def _compact(encoder, inputs, step, ranks, counts, invalid):
    splits = {}
    for split in MEASURED_SPLITS:
        source = inputs.splits[split]
        if not source.families:
            continue
        questions = [query for query in inputs.evaluation_queries if query.split == split]
        known = hits = judged = candidates = 0
        rows = []
        inventory = set()
        for q in questions:
            rank = ranks[q.id]
            covered = q.answer_status != "declared_no_answer" and any(grade >= 2 for grade in q.grades.values())
            require(
                rank is None or (covered and type(rank) is int and 1 <= rank <= len(q.inventory_ids)),
                "first known-answer rank",
            )
            known += covered
            hits += rank is not None and rank <= 3
            judged += len(q.grades)
            candidates += len(q.inventory_ids)
            inventory.update(q.inventory_ids)
            rows.append(
                {
                    "query_id": q.id,
                    "query_version": q.version,
                    "inventory_sha256": source.inventory_sha256,
                    "inventory_count": len(q.inventory_ids),
                    "judged_count": len(q.grades),
                    "first_known_answer_rank": rank,
                }
            )
        encoding = {"unique_passages": len(inventory), "queries": len(questions)}
        for label, ids in (("passage", inventory), ("query", [q.id for q in questions])):
            for index, field in enumerate(("stretches", "omitted_utf16_units", "unknown_pieces")):
                encoding[f"{label}_{field}"] = sum(counts[label, id_][index] for id_ in ids)
        for label, limit in (("invalid_passages", len(inventory)), ("invalid_queries", len(questions))):
            value = invalid[split][label]
            require(type(value) is int and 0 <= value <= limit, "invalid-vector count")
            encoding[label] = value
        splits[split] = {
            "inventory_sha256": source.inventory_sha256,
            "examined_queries": len(questions),
            "known_answer_queries": known,
            "judged_pairs": judged,
            "candidate_pairs": candidates,
            "success_at_3": {"numerator": hits, "denominator": known, "rate": hits / known if known else None},
            "encoding": encoding,
            "queries": rows,
        }
    hashes = {name: encoder.receipt.sha256[name] for name in TOKENISER_FILES}
    return {"version": 1, "step": step, "recipe": _recipe(_sha(_canonical(hashes))), "splits": splits}


def _split_record(split):
    """Check sizes and totals available in the small observation alone."""
    _keys(
        split,
        "inventory_sha256 examined_queries known_answer_queries judged_pairs candidate_pairs "
        "success_at_3 encoding queries",
        "evaluation split fields",
    )
    inventory = _id(split["inventory_sha256"], SHA, "inventory digest")
    count = _int(split["examined_queries"], MAX_QUESTIONS, "examined questions")
    known = _int(split["known_answer_queries"], count, "known-answer questions")
    rows = split["queries"]
    require(type(rows) is list and len(rows) == count, "evaluation question count")
    encoding = split["encoding"]
    _keys(
        encoding,
        "unique_passages queries passage_stretches passage_omitted_utf16_units passage_unknown_pieces "
        "query_stretches query_omitted_utf16_units query_unknown_pieces invalid_passages invalid_queries",
        "evaluation encoding fields",
    )
    passages = _int(encoding["unique_passages"], MAX_PASSAGES if count else 0, "evaluation inventory size")
    same_json(encoding["queries"], count, "evaluation encoding question count")
    for label, total, invalid in (("passage", passages, "invalid_passages"), ("query", count, "invalid_queries")):
        _int(encoding[invalid], total, "invalid-vector count")
        # Each encoded input retains at most 50,000 UTF-16 units. Every
        # projected input fits that limit; exact token counts depend on its bytes.
        _int(encoding[label + "_stretches"], 50_000 * total, "stretch count", total)
        same_json(encoding[label + "_omitted_utf16_units"], 0, "projected omission count")
        _int(encoding[label + "_unknown_pieces"], 50_000 * total, "unknown-token count")
    ids = []
    judged = hits = ranked_known = 0
    for row in rows:
        _keys(
            row,
            "query_id query_version inventory_sha256 inventory_count judged_count first_known_answer_rank",
            "evaluation question fields",
        )
        ids.append(_id(row["query_id"], QUERY_ID, "evaluation question ID"))
        _int(row["query_version"], 2**31 - 1, "evaluation question version", 1)
        same_json([row["inventory_sha256"], row["inventory_count"]], [inventory, passages], "question inventory")
        n = _int(row["judged_count"], passages, "judged count")
        judged += n
        rank = row["first_known_answer_rank"]
        if rank is not None:
            _int(rank, passages, "known-answer rank", 1)
            require(n > 0, "known-answer judgement")
            ranked_known += 1
            hits += rank <= 3
    require(ids == sorted(set(ids)) and ranked_known <= known <= judged, "evaluation coverage")
    same_json([split["judged_pairs"], split["candidate_pairs"]], [judged, count * passages], "evaluation pair totals")
    same_json(
        split["success_at_3"],
        {"numerator": hits, "denominator": known, "rate": hits / known if known else None},
        "evaluation success at three",
    )
    return ids, passages, judged


def validate_observation_record(observation, step, tokeniser_sha256):
    _keys(observation, "version recipe step splits", "evaluation fields")
    same_json(
        [observation["version"], observation["step"], observation["recipe"]],
        [1, step, _recipe(tokeniser_sha256)],
        "evaluation recipe and step",
    )
    splits = observation["splits"]
    require(type(splits) is dict and "train" in splits and splits.keys() <= set(MEASURED_SPLITS), "evaluation splits")
    ids = set()
    passages = judgements = 0
    for split in splits.values():
        rows, n, judged = _split_record(split)
        require(ids.isdisjoint(rows), "unique evaluation questions")
        ids.update(rows)
        passages += n
        judgements += judged
    require(len(ids) <= MAX_QUESTIONS and passages <= MAX_PASSAGES and judgements <= MAX_GRADES, "evaluation totals")


def validate_observation(encoder, inputs, step, observation):
    """Check all identities, grades, counts and encoding evidence without reranking."""
    ranks = {}
    invalid = {}
    try:
        for split, record in observation["splits"].items():
            invalid[split] = record["encoding"]
            ranks.update((row["query_id"], row["first_known_answer_rank"]) for row in record["queries"])
        counts = {
            (name, row.id): _counts(encoder.tokenise(row.text))
            for name, rows in (("query", inputs.evaluation_queries), ("passage", inputs.evaluation_passages))
            for row in rows
        }
        same_json(observation, _compact(encoder, inputs, step, ranks, counts, invalid), "saved evaluation")
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError("Invalid MiniLM saved evaluation.") from error


@torch.no_grad()
def evaluate_adaptation(encoder, inputs, *, step):
    require(type(step) is int and 0 <= step <= 120, "evaluation step")
    passages, counts, first, rankings = {}, {}, {}, {}
    modes = [(module, module.training) for module in encoder.model.modules()]
    invalid = {split: {"invalid_queries": 0, "invalid_passages": 0} for split in MEASURED_SPLITS}
    inventories = {split: set() for split in MEASURED_SPLITS}
    try:
        encoder.model.eval()
        for passage in inputs.evaluation_passages:
            emb = encoder.embed(passage.text)
            passages[passage.id] = emb.final.vector
            counts["passage", passage.id] = _counts(emb.encoding)
        for q in inputs.evaluation_queries:
            emb = encoder.embed(q.text)
            counts["query", q.id] = _counts(emb.encoding)
            invalid[q.split]["invalid_queries"] += not _unit(emb.final.vector)
            inventories[q.split].update(q.inventory_ids)
            rows = rank_inventory(emb.final.vector, {p: passages[p] for p in q.inventory_ids}, q.grades)
            first[q.id] = next(
                (
                    row["rank"]
                    for row in rows
                    if q.answer_status != "declared_no_answer" and row["grade"] in (2, 3) and row["rank"] is not None
                ),
                None,
            )
            rankings[q.id] = {
                "split": q.split,
                "query_version": q.version,
                "answer_status": q.answer_status,
                "rows": rows,
            }
    finally:
        for module, training in modes:
            module.training = training
    for split, ids in inventories.items():
        invalid[split]["invalid_passages"] = sum(not _unit(passages[pid]) for pid in ids)
    return EvaluationResult(_compact(encoder, inputs, step, first, counts, invalid), rankings)


def compare_evaluations(before, after):
    """Compare only questions with known answers in the identical frozen inventory."""
    same_json(before.compact["recipe"], after.compact["recipe"], "comparison recipe")
    require(before.rankings.keys() == after.rankings.keys(), "comparison questions")
    result = {}
    for split, entry in before.compact["splits"].items():
        totals = {"wins": 0, "ties": 0, "losses": 0}
        previous = entry["queries"]
        current = after.compact["splits"][split]["queries"]
        for a, b in zip(previous, current, strict=True):
            key = "first_known_answer_rank"
            same_json(
                {k: v for k, v in a.items() if k != key},
                {k: v for k, v in b.items() if k != key},
                "comparison inventory",
            )
            qid = a["query_id"]
            left, right = before.rankings[qid], after.rankings[qid]
            evidence = lambda r: (r["answer_status"], sorted((x["id"], x["grade"]) for x in r["rows"]))
            same_json(evidence(left), evidence(right), "comparison grades")
            if left["answer_status"] == "declared_no_answer" or not any(x["grade"] in (2, 3) for x in left["rows"]):
                continue
            # An unranked known answer is worse than the last finite rank.
            old, new = (row[key] or (row["inventory_count"] + 1) for row in (a, b))
            totals["wins" if new < old else "losses" if new > old else "ties"] += 1
        result[split] = totals
    return result
