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
from dataclasses import asdict
from types import SimpleNamespace

import torch

from modellab.evaluation import stats
from modellab.knowledge.ollama_transport import DISTIL_GENERAL, local_only_required

from . import counts, evaluate, generate, rule, task, teacher, train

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
    """The SHA-256 of each row's text, label, split and distribution, in order, as canonical JSON."""
    raw = json.dumps([[row["text"], row["label"], row["split"], row["distribution"]] for row in rows],
                     sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def candidate_settings(candidate: dict) -> dict:
    """The training settings for a candidate: its preset with its other keys (but `name`) as overrides."""
    extra = {key: value for key, value in candidate.items() if key not in ("name", "preset")}
    return train.settings(candidate["preset"], **extra)


def right(model, items) -> int:
    """How many of the authored `items` the student labels right (held to the labels)."""
    answers = train.predict(model, [item.query for item in items])
    return sum(answer.label == item.label for answer, item in zip(answers, items))


def right_rows(model, rows) -> int:
    """How many of the set's `rows` the student gives the teacher's label."""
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
                              check=lambda model: {"dev_right": right(model, dev_items),
                                                   "held_right": right_rows(model, held)})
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


def frozen_configuration(candidate: dict, rows: list[dict], teacher_description: dict, *,
                         threads: int | None = None) -> dict:
    """Everything the final scores depend on. Its SHA-256 is what `TestReads` records.

    `threads` is the CPU thread count the students are trained with: another count adds
    the same numbers in another order, so the same seed gives a slightly different student."""
    return {
        "lesson": "distillation phase 3 (lab-asr.4)",
        "threads": threads,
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
    """The student's label for each item, and its full `Answer`, both keyed by item id."""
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
    """One answer set's test accuracy, with its difference from, agreement with and copied mistakes of the teacher
    when `teacher_answers` is given, and `held` kept as `teacher_written`."""
    out = {"name": name, "test": evaluate.accuracy(items, answers)}
    if teacher_answers is not None:
        out["minus_teacher"] = evaluate.paired(items, answers, teacher_answers)
        out["agreement_with_teacher"] = evaluate.agreement(items, answers, teacher_answers)
        out["copied"] = evaluate.copied(items, teacher_answers, answers)
    if held is not None:
        out["teacher_written"] = held
    return out


def rule_answers(items) -> dict:
    """The keyword rule's label for each item, keyed by item id."""
    return {item.id: rule.classify(item.query) for item in items}


# ---- the teacher's free replies to the general requests (section 8) ----

GENERAL_TOKENS = 64


def general_request(model: str, query: str) -> dict:
    """A general request sent as it is: one user message, thinking off, temperature 0, at most 64 tokens."""
    return {"model": model, "messages": [{"role": "user", "content": query}], "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": GENERAL_TOKENS}}


class GeneralTeacher:
    """The teacher's free reply to a general request, through the lab's guarded local transport.

    Sent under `DISTIL_GENERAL` (a 64-token reply); phase 3's one read sent them under
    `DISTIL_LABEL`, and all 20 fitted."""

    def __init__(self, transport=None):
        self.transport = transport

    def reply(self, model: str, query: str) -> dict:
        """Send the request (refused unless Ollama is attested local-only); the reply, its hashes and times."""
        local_only_required()
        body = generate.encode(general_request(model, query))
        sent = generate.send(body, DISTIL_GENERAL, self.transport)
        content = generate.reply_content({"ended": sent.ended, "reply": sent.reply.decode("utf-8", "replace")})
        return {"text": query, "ended": sent.ended, "content": content, "request_sha256": generate.sha256(body),
                "reply_sha256": generate.sha256(sent.reply), "reply_bytes": len(sent.reply),
                "lab_ms": sent.lab_ms, "metrics": generate.metrics(sent.reply)}


# ---- the one test read ----


def _teacher_times(calls) -> dict:
    ollama_ms = [((call.metrics.get("prompt_eval_duration") or 0) + (call.metrics.get("eval_duration") or 0)) / 1e6
                 for call in calls if call.metrics.get("eval_duration") is not None]
    loading = [(call.metrics.get("load_duration") or 0) / 1e6 for call in calls
               if call.metrics.get("load_duration") is not None]
    return {"ollama_prompt_and_generation_ms": evaluate.spread(ollama_ms),
            "lab_clock_ms": evaluate.spread([call.lab_ms for call in calls]),
            "load_ms": evaluate.spread(loading), "label": "reported by Ollama; the lab's clock measured by the lab"}


def _top(call) -> tuple[str, float | None] | None:
    if call.label is None:
        return None
    return call.label, call.reading.top_p if call.reading is not None else None


def _student_outside(model, strings) -> dict:
    answers = train.predict(model, [item["query"] for item in strings])
    return {item["id"]: (answer.label, answer.probabilities[answer.label]) for item, answer in zip(strings, answers)}


def _counts_outside(fitted, strings) -> dict:
    found = {}
    for item in strings:
        label, probabilities = fitted.classify(item["query"])
        found[item["id"]] = (label, probabilities[label])
    return found


def _held(said: dict, held: list[dict]) -> dict:
    right = sum(said[row["text"]] == row["label"] for row in held)
    return {**asdict(stats.rate(right, len(held), unit="cases")), "graded": "against the teacher's labels"}


def final(rows: list[dict], configuration: dict, reads: "evaluate.TestReads", labeller, *, dev_items,
          outside_items: list[dict], general=None, change: str | None = None, journal=None,
          trained: dict | None = None, max_seconds: float = train.MAX_SECONDS) -> dict:
    """Train the frozen students, then open the test split once through `reads` and score everything.

    `labeller.label(model, query)` gives a `teacher.Call`; `general.reply(model, query)` the
    teacher's free reply to a general request (left out when None). `trained` maps (arm,
    seed) to a `train.Trained` made before with the frozen settings (on a busy machine the
    students can be trained in separate processes); each must have ended complete. Every
    answer is kept per item, so each figure can be recomputed from the record."""
    chosen = configuration["student"]["settings"]
    training = [row for row in rows if row["split"] == "train"]
    held = [row for row in rows if row["split"] == "held"]
    if rows_sha256(rows) != configuration["training_rows_sha256"]:
        raise ValueError("the training rows are not the frozen ones")
    load_start = _load()
    # Every student is trained before the test split is opened, so none can depend on it.
    students = {}
    for arm, seeds in (("hard", configuration["seeds"]), ("soft", configuration["soft_seeds"])):
        for seed in seeds:
            given = (trained or {}).get((arm, seed))
            if given is not None and (given.settings != chosen or given.arm != arm or given.seed != seed):
                raise ValueError(f"the {arm} student of seed {seed} was not trained with the frozen settings")
            students[(arm, seed)] = given or train.train(training, arm, seed, chosen, max_seconds=max_seconds)
            if students[(arm, seed)].ended != "complete":
                raise RuntimeError(f"the {arm} student of seed {seed} ended {students[(arm, seed)].ended}: "
                                   "the test split was not opened")
    untrained = train.make_model(chosen, configuration["seeds"][0]).eval()
    word_counts = {arm: counts.fit(training, arm) for arm in configuration["word_counts"]}

    items = reads.open(configuration, change=change)
    model_name = configuration["teacher"]["model"]
    calls = teacher_pass(labeller, model_name, [item.query for item in items], journal)
    teacher_answers = {item.id: calls[item.query].label for item in items}
    labelled_outside = [item for item in outside_items if item["kind"] != "general"]
    outside_calls = teacher_pass(labeller, model_name, [item["query"] for item in labelled_outside], journal)
    general_items = [item for item in outside_items if item["kind"] == "general"]
    general_replies = [general.reply(model_name, item["query"]) for item in general_items] if general else []

    record = {"configuration_sha256": evaluate.configuration_sha256(configuration), "test_n": len(items),
              "dev_n": len(dev_items), "held_n": len(held), "models": {}, "answers": {}, "dev": {}}
    record["models"]["teacher"] = {
        **score_all("teacher", items, teacher_answers, teacher_answers=None),
        "teacher_written": {"graded": "against the teacher's labels: right on every line by construction"}}
    record["answers"]["teacher"] = teacher_answers

    def add(name, answers, dev_answers, held_score):
        record["models"][name] = score_all(name, items, answers, teacher_answers=teacher_answers, held=held_score)
        record["answers"][name] = answers
        record["dev"][name] = evaluate.accuracy(dev_items, dev_answers)["overall"]

    add("rule", rule_answers(items), rule_answers(dev_items),
        _held({row["text"]: rule.classify(row["text"]) for row in held}, held))
    for arm, fitted in word_counts.items():
        add(f"word-counts-{arm}", {item.id: fitted.classify(item.query)[0] for item in items},
            {item.id: fitted.classify(item.query)[0] for item in dev_items},
            _held({row["text"]: fitted.classify(row["text"])[0] for row in held}, held))
    free = {}
    every = {**{(arm, seed): trained.model for (arm, seed), trained in students.items()}, ("untrained", 0): untrained}
    for (arm, seed), model in every.items():
        name = "gpt-untrained" if arm == "untrained" else f"gpt-{arm}-seed-{seed}"
        answers, full = student_answers(model, items)
        dev_answers, _ = student_answers(model, dev_items)
        held_answers = train.predict(model, [row["text"] for row in held])
        add(name, answers, dev_answers, _held({row["text"]: a.label for row, a in zip(held, held_answers)}, held))
        free[name] = sum(not answer.free_is_label for answer in full.values())
    record["free_answer_not_a_label"] = free

    hard_scores = {seed: record["models"][f"gpt-hard-seed-{seed}"]["test"] for seed in configuration["seeds"]}
    middle = evaluate.median_seed(hard_scores)
    record["gpt_hard_seeds"] = evaluate.over_seeds(hard_scores)
    answers = record["answers"]
    record["comparisons"] = {
        "teacher_minus_rule": evaluate.paired(items, teacher_answers, answers["rule"]),
        "word_counts_hard_minus_rule": evaluate.paired(items, answers["word-counts-hard"], answers["rule"]),
        "gpt_hard_minus_word_counts_hard": {
            str(seed): evaluate.paired(items, answers[f"gpt-hard-seed-{seed}"], answers["word-counts-hard"])
            for seed in configuration["seeds"]},
        "gpt_hard_minus_rule": {
            str(seed): evaluate.paired(items, answers[f"gpt-hard-seed-{seed}"], answers["rule"])
            for seed in configuration["seeds"]},
        "word_counts_soft_minus_hard": evaluate.paired(items, answers["word-counts-soft"], answers["word-counts-hard"]),
        "soft_against_hard": evaluate.soft_against_hard(
            items, {seed: answers[f"gpt-soft-seed-{seed}"] for seed in configuration["soft_seeds"]},
            {seed: answers[f"gpt-hard-seed-{seed}"] for seed in configuration["seeds"]}),
        "median_hard_seed": middle,
    }

    # Outside the task (section 8).
    groups = {kind: [item for item in labelled_outside if item["kind"] == kind] for kind in ("nonsense", "not in library")}
    lost = {"teacher": {kind: evaluate.outside(strings, {item["id"]: _top(outside_calls[item["query"]])
                                                        for item in strings}) for kind, strings in groups.items()}}
    for (arm, seed), trained in students.items():
        lost[f"gpt-{arm}-seed-{seed}"] = {kind: evaluate.outside(strings, _student_outside(trained.model, strings))
                                          for kind, strings in groups.items()}
    for arm, fitted in word_counts.items():
        lost[f"word-counts-{arm}"] = {kind: evaluate.outside(strings, _counts_outside(fitted, strings))
                                      for kind, strings in groups.items()}
    passed = [task.check_general(item, reply["content"] or "") for item, reply in zip(general_items, general_replies)]
    lost["general"] = {
        "teacher": None if not general_replies else {
            **asdict(stats.rate(sum(passed), len(passed), unit="cases")),
            "replies": [{"id": item["id"], "query": item["query"], "content": reply["content"], "passed": ok}
                        for item, reply, ok in zip(general_items, general_replies, passed)]},
        "students": "gives a label only (by design)"}
    lost["answers"] = {"teacher": {item["id"]: outside_calls[item["query"]].label for item in labelled_outside}}
    for (arm, seed), trained in students.items():
        said = train.predict(trained.model, [item["query"] for item in labelled_outside])
        lost["answers"][f"gpt-{arm}-seed-{seed}"] = {item["id"]: a.label for item, a in zip(labelled_outside, said)}
    record["lost"] = lost

    # The trade (section 9): sizes, and time per query on the test queries, one at a time.
    queries = [item.query for item in items]
    middle_model = students[("hard", middle)].model
    record["trade"] = {
        "gpt": {"parameters": train.parameters(middle_model), "bytes_as_32_bit": train.parameters(middle_model) * 4,
                "time": time_per_query(lambda query: train.predict(middle_model, [query]), queries),
                "processor": "this machine's CPU, in one Python process"},
        "word_counts": {**word_counts["hard"].size(),
                        "time": time_per_query(lambda query: word_counts["hard"].classify(query), queries)},
        "teacher": {"time": _teacher_times([calls[query] for query in queries])},
    }
    record["students"] = {f"gpt-{arm}-seed-{seed}": {k: v for k, v in trained.record().items() if k != "settings"}
                          for (arm, seed), trained in students.items()}
    record["word_count_heaviest"] = {arm: fitted.heaviest() for arm, fitted in word_counts.items()}
    readings = [calls[query].reading for query in queries]
    record["teacher_certainty"] = {
        "readable": sum(1 for reading in readings if reading is not None and reading.readable),
        "uncertain_below_0.9": sum(1 for reading in readings if reading is not None and reading.top_p is not None
                                   and reading.top_p < 0.9),
        "unreadable_answers": sum(1 for item in items if teacher_answers[item.id] is None)}
    record["conditions"] = {"load_start": load_start, "load_end": _load(), "threads": torch.get_num_threads()}
    return record
