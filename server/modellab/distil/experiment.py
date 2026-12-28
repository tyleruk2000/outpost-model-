"""Phase 3's experiment: choose every setting on the development split, freeze it, then read the test once.

Three steps, kept apart so the order can be checked:

1. **Development** (`development`): each candidate setting, declared before any was run
   (`CANDIDATES`), trains the GPT student's hard arm with each of `SEEDS`; its curve holds
   the development split's right answers (70 authored queries) and the teacher-written
   held-back lines' at every check. `choose` applies the rule stated beside `CANDIDATES`.
   Nothing here can read the test split: these functions take the development items and
   the training rows as arguments, and a test reads this module's source for `.test`.
2. **Freeze** (`frozen_configuration`): the chosen setting, the seeds, the arms, the
   training rows' SHA-256, the teacher and its labelling request, written to a file and
   committed before step 3.
3. **The one test read** (`final`): `evaluate.TestReads.open` gives the test items only
   for the frozen configuration, and records the read; a second read with another
   configuration is refused unless the change is recorded with its reason.

The word-count student has no setting to choose. The teacher's answers on the test split
come from one labelling pass made at step 3 (`teacher_pass`), the only time the test
split was sent to it.
"""

import hashlib
import json
import os
import statistics
import time
from types import SimpleNamespace

import torch

from . import counts, evaluate, rule, task, teacher, train

SEEDS = (0, 1, 2)
SOFT_SEEDS = (0,)  # decision 6: the teacher was uncertain on 2.1% of kept lines, so one seed
# Declared on 28 December 2026 before any of them was trained, after one timing run of the
# design's default (Tiny, 2,000 updates, seed 0: 16 of 70 development queries right at the
# end, 18 to 21 at the checks between, while the loss fell to 0.001: it learnt the training
# lines by heart). The rule: the highest median over `SEEDS` of the development right
# answers at the last update; a tie goes to the candidate earlier in this list.
CANDIDATES = (
    {"name": "tiny-2000", "preset": "tiny", "steps": 2000},
    {"name": "tiny-500", "preset": "tiny", "steps": 500},
    {"name": "tiny-2000-dropout-0.2", "preset": "tiny", "steps": 2000, "dropout": 0.2},
    {"name": "small-1000-dropout-0.2", "preset": "small", "steps": 1000, "dropout": 0.2},
)


def readings_of(labels: list[dict]) -> dict:
    """The compacted labelling record (`labels.jsonl`) as the labelling calls `topics.clean` takes."""
    calls = {}
    for row in labels:
        if row["ended"] != "ok":
            continue
        reading = row["reading"]
        calls[row["text"]] = SimpleNamespace(
            label=row["label"],
            reading=None if reading is None else teacher.Reading(
                raw={}, listed=1 - reading["unlisted"], unlisted=reading["unlisted"], unmatched=reading["unmatched"],
                distribution=reading["distribution"], top=reading["top"], top_p=reading["top_p"],
                entropy=reading["entropy"], readable=reading["readable"]))
    return calls


def rows_sha256(rows: list[dict]) -> str:
    raw = json.dumps([[row["text"], row["label"], row["split"], row["distribution"]] for row in rows],
                     sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def candidate_settings(candidate: dict) -> dict:
    extra = {key: value for key, value in candidate.items() if key not in ("name", "preset")}
    return train.settings(candidate["preset"], **extra)


def _right(model, items) -> int:
    answers = train.predict(model, [item.query for item in items])
    return sum(answer.label == item.label for answer, item in zip(answers, items))


def _right_rows(model, rows) -> int:
    answers = train.predict(model, [row["text"] for row in rows])
    return sum(answer.label == row["label"] for answer, row in zip(answers, rows))


def development(rows: list[dict], dev_items, candidate: dict, seeds=SEEDS) -> dict:
    """One candidate's hard students on the training rows, scored on development at every check."""
    training = [row for row in rows if row["split"] == "train"]
    held = [row for row in rows if row["split"] == "held"]
    chosen = candidate_settings(candidate)
    load_before = _load()
    runs = []
    for seed in seeds:
        trained = train.train(training, "hard", seed, chosen,
                              check=lambda model: {"dev_right": _right(model, dev_items),
                                                   "held_right": _right_rows(model, held)})
        runs.append(trained.record())
    return {"candidate": candidate, "settings": chosen, "dev_n": len(dev_items), "held_n": len(held),
            "runs": runs, "final_dev_right": [run["curve"][-1]["dev_right"] for run in runs],
            "median_dev_right": statistics.median(run["curve"][-1]["dev_right"] for run in runs),
            "load_before": load_before, "load_after": _load(), "threads": torch.get_num_threads()}


def choose(results: list[dict]) -> dict:
    """The rule declared beside `CANDIDATES`: highest median development right; ties to the earlier."""
    order = [candidate["name"] for candidate in CANDIDATES]
    ranked = sorted(results, key=lambda result: (-result["median_dev_right"], order.index(result["candidate"]["name"])))
    return ranked[0]["candidate"]


def frozen_configuration(candidate: dict, rows: list[dict], teacher_description: dict) -> dict:
    """Everything the final scores depend on. Its SHA-256 is what `TestReads` records."""
    return {
        "lesson": "distillation phase 3 (lab-asr.4)",
        "student": {"candidate": candidate, "settings": candidate_settings(candidate)},
        "seeds": list(SEEDS), "soft_seeds": list(SOFT_SEEDS), "arms": list(train.ARMS),
        "word_counts": list(counts.ARMS),
        "training_rows_sha256": rows_sha256(rows),
        "training_rows": sum(row["split"] == "train" for row in rows),
        "held_rows": sum(row["split"] == "held" for row in rows),
        "teacher": {key: teacher_description.get(key) for key in ("model", "version", "digest")},
        "labelling_request": task.labelling_request(teacher_description.get("model") or "", "{query}"),
        "authored_sha256": hashlib.sha256(task.AUTHORED_PATH.read_bytes()).hexdigest(),
        "outside_sha256": hashlib.sha256(task.OUTSIDE_PATH.read_bytes()).hexdigest(),
    }


def _load() -> dict | None:
    try:
        return {"load_1m": round(os.getloadavg()[0], 2), "cores": os.cpu_count()}
    except OSError:
        return None


# ---- the teacher's labelling pass on the test split and the outside strings ----


def teacher_pass(labeller, model: str, queries: list[str], journal=None) -> dict:
    """One labelling call per query; each call's compacted record appended to `journal` (a list or a Journal).

    Returns query -> `teacher.Call`."""
    calls = {}
    for query in queries:
        call = labeller.label(model, query)
        calls[query] = call
        if journal is not None:
            entry = compact(call)
            (journal.append if hasattr(journal, "append") else journal)(entry)
    return calls


def compact(call) -> dict:
    """A labelling call as the phase 2 record keeps one: the label, the reading at the label's token, the hashes."""
    reading = call.reading
    return {
        "text": call.query, "ended": "ok", "label": call.label, "content": call.content,
        "request_sha256": call.request_sha256, "reply_sha256": teacher.sha256(call.reply_bytes),
        "reply_bytes": len(call.reply_bytes), "position": call.position,
        "reading": None if reading is None else {
            "distribution": reading.distribution, "unmatched": reading.unmatched, "unlisted": reading.unlisted,
            "top": reading.top, "top_p": reading.top_p, "entropy": reading.entropy, "readable": reading.readable},
        "lab_ms": call.lab_ms, "metrics": call.metrics,
    }


# ---- the final scores ----


def student_answers(model, items) -> tuple[dict, dict]:
    answers = train.predict(model, [item.query for item in items])
    return ({item.id: answer.label for item, answer in zip(items, answers)},
            {item.id: answer for item, answer in zip(items, answers)})


def time_per_query(predict_one, queries: list[str], warm: int = 5) -> dict:
    """Each query once, one at a time, after `warm` warm-up queries; milliseconds, with the load before and after."""
    load_before = _load()
    for query in queries[:warm]:
        predict_one(query)
    times = []
    for query in queries:
        started = time.perf_counter()
        predict_one(query)
        times.append((time.perf_counter() - started) * 1000)
    return {"ms": evaluate.spread(times), "threads": torch.get_num_threads(), "load_before": load_before,
            "load_after": _load(), "warm_up": warm}


def score_all(name: str, items, answers: dict, *, teacher_answers: dict | None, held=None) -> dict:
    out = {"name": name, "test": evaluate.accuracy(items, answers)}
    if teacher_answers is not None:
        out["minus_teacher"] = evaluate.paired(items, answers, teacher_answers)
        out["agreement_with_teacher"] = evaluate.agreement(items, answers, teacher_answers)
        out["copied"] = evaluate.copied(items, teacher_answers, answers)
    if held is not None:
        out["teacher_written"] = held
    return out


def rule_answers(items) -> dict:
    return {item.id: rule.classify(item.query) for item in items}
