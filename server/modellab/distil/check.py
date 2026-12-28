"""The teacher check: the teacher and the keyword rule on the authored development split.

The phase 1 gate of the distillation lesson, and later the page's section 2. The teacher
labels each of the 70 development queries once (temperature 0, the fixed labelling
prompt); the keyword rule labels the same queries; the two are compared query by query
with the lab's shared paired method (`modellab.evaluation.stats.paired`, the teacher as
a and the rule as b). The teacher's answer is its hard label (`Call.label`, read from the
parsed reply); **a reply with no label counts as wrong** in the accuracy and in the
paired comparison, and is counted apart as unreadable. **The gate passes only when the
verdict is "a-more"**: the paired interval for teacher minus rule lies above zero and the
exact paired test's p is below 0.05. The test split is never sent.

Also recorded, from the same replies, as the design asks before generation is built:
the teacher's mean label entropy and the share of queries whose top label had less than
0.9, read at the token where the label's value starts and over the replies with a label
whose distribution there is readable (fewer than one in ten makes the soft-target arm
an advanced note, decision 6); the
unmatched mass and the five worst queries by it; whether that distribution's top label
is the hard label; the tokens the teacher wrote at that position for each label and whether any token started two labels; five queries labelled again at
temperature 1 to see whether the returned log-probabilities change with temperature; the
time per call (Ollama's figures and the lab's clock); and the machine's load.
"""

import os
import platform
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from modellab.distil import rule
from modellab.distil.task import LABELS, QUESTION, Item, labelling_prompt, load_authored
from modellab.distil.teacher import Call, Teacher, label_of, token_text
from modellab.evaluation import stats

VERSION = 1
TEACHER = "qwen3:1.7b"
UNCERTAIN_BELOW = 0.9
SOFT_ARM_SHARE = 0.1  # fewer uncertain queries than this share: the soft arm is an advanced note
TEMPERATURE_QUERIES = 5
WORST = 5


@dataclass(frozen=True)
class Result:
    """The check's summary record, the teacher's calls on each item and its repeat calls at temperature 1."""

    record: dict
    calls: list[Call]
    temperature_calls: list[Call]


def _load() -> list[float] | None:
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:
        return None


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def _ms(nanoseconds) -> float | None:
    return None if nanoseconds is None else nanoseconds / 1e6


def _answer_text(call: Call) -> str | None:
    """The text of the token where the label's value starts (`Call.position`), as the teacher wrote it."""
    return token_text(call.answer) if call.answer is not None else None


def run(teacher: Teacher, model: str = TEACHER, *, items: tuple[Item, ...] | None = None) -> Result:
    """Make the calls and summarise them. `items` defaults to the authored development split."""
    items = load_authored().dev if items is None else items
    load_before = _load()
    started = datetime.now(UTC).isoformat(timespec="seconds")
    before = teacher.describe(model)
    calls = [teacher.label(model, item.query) for item in items]
    repeats = [teacher.label(model, item.query, temperature=1) for item in items[:TEMPERATURE_QUERIES]]
    after = teacher.describe(model)
    record = summarise(items, calls, repeats)
    record.update(model=model, question=QUESTION, prompt_example=labelling_prompt(items[0].query) if items else None,
                  started_at=started, finished_at=datetime.now(UTC).isoformat(timespec="seconds"))
    record["conditions"] = {
        "load_before": load_before, "load_after": _load(), "cpu_count": os.cpu_count(),
        "platform": sys.platform, "machine": platform.machine(),
        "teacher_before": before, "teacher_after": after,
    }
    return Result(record=record, calls=calls, temperature_calls=repeats)


def summarise(items, calls: list[Call], repeats: list[Call]) -> dict:
    """The record from the calls: pure, so a test can check every figure from scripted replies."""
    rows = []
    for item, call in zip(items, calls, strict=True):
        reading = call.reading
        predicted = call.label
        readable = predicted is not None
        said = _answer_text(call)
        guess = rule.classify(item.query)
        rows.append({
            "id": item.id, "query": item.query, "label": item.label, "tags": list(item.tags),
            "teacher": predicted, "teacher_right": predicted == item.label,
            "rule": guess, "rule_right": guess == item.label,
            "content": call.content, "first_token": said,
            "first_token_label": label_of(said)[0] if said is not None else None,
            "top_p": reading.top_p if reading else None, "entropy": reading.entropy if reading else None,
            "unmatched": reading.unmatched if reading else 1.0, "unlisted": reading.unlisted if reading else None,
            "readable": readable, "position": call.position,
            "reading_top": reading.top if reading else None,
            "reading_readable": reading is not None and reading.readable,
            "distribution": reading.distribution if reading else None,
            "lab_ms": call.lab_ms, "metrics": call.metrics, "request_sha256": call.request_sha256,
        })
    n = len(rows)
    teacher_right = [row["teacher_right"] for row in rows]
    rule_right = [row["rule_right"] for row in rows]
    paired = stats.paired(teacher_right, rule_right, unit="cases")

    per_label = {}
    for label in LABELS:
        mine = [row for row in rows if row["label"] == label]
        per_label[label] = {"teacher": asdict(stats.rate(sum(r["teacher_right"] for r in mine), len(mine))),
                            "rule": asdict(stats.rate(sum(r["rule_right"] for r in mine), len(mine)))}

    def confusion(key):
        table = {label: {} for label in LABELS}
        for row in rows:
            predicted = row[key] or "unreadable"
            table[row["label"]][predicted] = table[row["label"]].get(predicted, 0) + 1
        return table

    # The teacher's certainty is read only where there is a label and the distribution at its
    # position is readable: an unreadable one may hold a little mass on one label, which
    # renormalised would look certain.
    labelled = [row for row in rows if row["readable"]]
    readable = [row for row in labelled if row["reading_readable"]]
    uncertain = sum(1 for row in readable if row["top_p"] < UNCERTAIN_BELOW)
    first_labels: dict[str, set] = {}
    for row in rows:
        if row["first_token"] is not None:
            first_labels.setdefault(row["first_token"], set()).add(row["first_token_label"])
    by_label: dict[str, list] = {label: [] for label in LABELS}
    for row in rows:
        if row["first_token_label"] is not None and row["first_token"] not in by_label[row["first_token_label"]]:
            by_label[row["first_token_label"]].append(row["first_token"])
    ambiguous = sorted({text for call in calls if call.reading for text in call.reading.ambiguous})
    worst = sorted(zip(rows, calls), key=lambda pair: -pair[0]["unmatched"])[:WORST]

    compared = []
    for call, repeat in zip(calls, repeats):
        cold = {t["text"]: t["logprob"] for t in (call.reading.tokens if call.reading else [])}
        warm = {t["text"]: t["logprob"] for t in (repeat.reading.tokens if repeat.reading else [])}
        shared = cold.keys() & warm.keys()
        compared.append({
            "query": call.query, "same_tokens": cold.keys() == warm.keys(),
            "max_logprob_difference": max((abs(cold[t] - warm[t]) for t in shared), default=None),
            "first_token_t0": _answer_text(call), "first_token_t1": _answer_text(repeat),
            "top_t0": call.reading.top if call.reading else None,
            "top_t1": repeat.reading.top if repeat.reading else None,
        })
    differences = [c["max_logprob_difference"] for c in compared if c["max_logprob_difference"] is not None]

    return {
        "version": VERSION, "split": "dev", "n": n, "rows": rows,
        "teacher": asdict(stats.rate(sum(teacher_right), n)), "rule": asdict(stats.rate(sum(rule_right), n)),
        "paired": asdict(paired),
        "gate": {"passed": paired.verdict == "a-more", "verdict": paired.verdict,
                 "rule": "passes only when stats.paired(teacher, rule) gives a-more: the interval for teacher "
                         "minus rule is above zero and the exact paired test's p is below 0.05"},
        "per_label": per_label, "confusion": {"teacher": confusion("teacher"), "rule": confusion("rule")},
        "readout": {
            "unreadable": n - len(labelled), "readable": len(labelled),
            "answer_position": "the token where the label's value starts in the JSON reply",
            "distribution_readable": len(readable),
            "distribution_top_is_label": sum(1 for row in readable if row["reading_top"] == row["teacher"]),
            "mean_entropy": statistics.fmean(r["entropy"] for r in readable) if readable else None,
            "uncertain": uncertain, "uncertain_share": uncertain / len(readable) if readable else None,
            "uncertain_below": UNCERTAIN_BELOW,
            "certainty_basis": "replies with a label whose distribution at the answer position is readable",
            "soft_arm": ("advanced note" if readable and uncertain / len(readable) < SOFT_ARM_SHARE
                         else "full arm" if readable else None),
            "mean_unmatched": statistics.fmean(r["unmatched"] for r in rows) if rows else None,
            "max_unmatched": max((r["unmatched"] for r in rows), default=None),
            "mean_unlisted": statistics.fmean(r["unlisted"] for r in rows if r["unlisted"] is not None)
            if any(r["unlisted"] is not None for r in rows) else None,
            "worst_unmatched": [{"id": row["id"], "query": row["query"], "unmatched": row["unmatched"],
                                 "tokens": (call.reading.tokens[:8] if call.reading else [])}
                                for row, call in worst],
            "first_tokens": by_label,
            "first_tokens_unique": all(len(labels) == 1 for labels in first_labels.values()),
            "first_token_on_no_label": sorted(text for text, labels in first_labels.items() if labels == {None}),
            "ambiguous_tokens": ambiguous,
            "said_other_than_top": sum(1 for row in labelled if row["first_token_label"] != row["teacher"]),
        },
        "temperature": {
            "queries": len(compared), "same_tokens": sum(c["same_tokens"] for c in compared),
            "max_logprob_difference": max(differences) if differences else None, "rows": compared,
        },
        "timing": {
            "lab_ms": _spread([call.lab_ms for call in calls]),
            "ollama_ms": _spread([(call.metrics["prompt_eval_duration"] + call.metrics["eval_duration"]) / 1e6
                                  for call in calls if call.metrics.get("prompt_eval_duration") is not None
                                  and call.metrics.get("eval_duration") is not None]),
            "load_ms": _spread([_ms(call.metrics["load_duration"]) for call in calls
                                if call.metrics.get("load_duration") is not None]),
            "basis": "ollama_ms is prompt_eval_duration + eval_duration as Ollama reports them; load_ms is "
                     "load_duration, shown apart; lab_ms is the lab's own clock from sending to the last byte",
        },
    }
