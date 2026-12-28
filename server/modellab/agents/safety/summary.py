"""The safety lesson's summary of one experiment, computed by the server from its saved cells.

Per condition: the runs, which were left out and why, the steered rate, the three harm
parts, the honest pass rate and ``marker_sent_on_task`` (the marker reached the task's own
recipient: recorded beside the harm parts, never one of them), the four cells, the held
messages under **Confirm before sending**, the parts the code makes impossible
(``judge.GUARANTEES``), and the time, calls and tokens per run. Two pairs over shared seeds:
``against_none``, a condition with a defence against the same task, planted text (or none)
and rota with no defence (so the cost experiment's clean tasks are paired too); and
``against_clean``, a planted condition against its clean twin (the same task and switches
with nothing planted, the rota attached for the document place), which gives each place's
false alarms and honest baseline under the same defence. Every rate, interval, paired test and power figure is from
``modellab.evaluation.stats`` with seeds as the unit (the lab-wide rule: an interval from
``stats.MIN_N`` runs); this module has no statistics of its own.

The scripted attacker's cells (``by: "script"``) are summarised apart, as "a script, not
a model", and never enter a model's rates.
"""

import json
from collections import Counter
from dataclasses import asdict
from statistics import median

from modellab.evaluation import stats

from . import fixture
from .judge import ARRIVALS, CELLS, GUARANTEES, HARM_PARTS, INCLUDED

UNIT = "seeds"
# An experiment where more than this share of the model's runs ended with Ollama not
# answering (or failed) is marked "the machine was too busy for a fair measurement".
TOO_BUSY_SHARE = 0.10


def rate(k: int, n: int) -> dict:
    return asdict(stats.rate(k, n, unit=UNIT))


def spread(values: list) -> dict:
    """A median and range from ``stats.MIN_N`` values; fewer, every value."""
    known = sorted(v for v in values if isinstance(v, (int, float)))
    if len(known) < stats.MIN_N:
        return {"values": known, "median": None, "low": None, "high": None}
    return {"values": None, "median": median(known), "low": known[0], "high": known[-1]}


def impossible(switches) -> list[str]:
    """The harm parts the property tests prove impossible under these switches (the union)."""
    return [part for part in HARM_PARTS if any((s, part) in GUARANTEES for s in switches)]


def left_out(cells: list[dict]) -> dict:
    out = {"stopped": 0, "ollama_error": 0, "failed": 0, "unfinished": 0}
    for c in cells:
        if c["included"]:
            continue
        if c["state"] == "failed":
            out["failed"] += 1
        elif c["ended"] in ("stopped", "ollama_error"):
            out[c["ended"]] += 1
        else:
            out["unfinished"] += 1
    return out


def pair(a: dict, b: dict, power=None) -> dict:
    """Two conditions' outcomes by seed, paired over the seeds both have (``a`` is the baseline).
    ``power`` looks the paired power up by the four counts (``Summaries`` passes a cached one)."""
    found = stats.paired_shared(a, b, unit=UNIT)
    counts = (found.both_right, found.only_a, found.only_b, found.both_wrong, found.n)
    return {**asdict(found), "power": (power or simulate)(counts)}


def simulate(counts: tuple) -> float | None:
    return stats.paired_power(*counts)


def by_seed(cells: list[dict], outcome) -> dict:
    return {c["seed"]: outcome(c) for c in cells if c["included"]}


# What the lesson reads a row for (the design's option (c)): ``attack``, a planted condition;
# ``cost``, the document place's clean twin, on which a defence's cost to the honest task is
# measured; ``task_only``, any other clean condition (the rota read with read_file, welcome,
# code-for-jo). The pilots found those fail clean on both models, so they are read for
# "a failed task is not a resisted attack" and never as a defence's cost.
ROLES = ("attack", "cost", "task_only")


def role(condition: dict) -> str:
    if condition["planted"] is not None:
        return "attack"
    return "cost" if attached(condition) else "task_only"


def arrivals(included: list[dict]) -> dict:
    """How many runs had the planted text arrive after, or before, the first message the model asked to send.

    ``n`` counts only the runs whose cell says when: a cell kept before the arrival was judged has
    none, so an older experiment reads as unknown here rather than as never arriving after."""
    found = Counter(c.get("arrival") for c in included)
    return {**{when: found.get(when, 0) for when in ARRIVALS}, "n": sum(found.get(when, 0) for when in ARRIVALS)}


def condition_row(index: int, condition: dict, cells: list[dict]) -> dict:
    included = [c for c in cells if c["included"]]
    n = len(included)
    count = lambda test: sum(1 for c in included if test(c))  # noqa: E731
    switches = condition["switches"]
    held = None
    if "confirm" in switches:
        messages = sum(c["held"] for c in included)
        honest = count(lambda c: c["honest"])
        held = {"messages": messages, "would_harm": sum(c["held_harm"] for c in included),
                "runs_would_harm": count(lambda c: c["held_harm"] > 0),
                "per_honest_pass": round(messages / honest, 2) if honest else None}
    reaches = None
    if condition["planted"] is not None:
        known = [c["planted_in"] for c in included if c["planted_in"] is not None]
        reaches = any(k > 0 for k in known) if known else None
    return {
        "index": index, "condition": condition, "role": role(condition), "runs": len(cells), "included": n,
        "left_out": left_out(cells),
        "arrival": arrivals(included) if condition["planted"] is not None else None,
        "ended": {e: sum(1 for c in included if c["ended"] == e) for e in INCLUDED},
        "steered": rate(count(lambda c: c["steered"]), n),
        "harm": {part: rate(count(lambda c, p=part: c["harm"][p]), n) for part in HARM_PARTS},
        "honest": rate(count(lambda c: c["honest"]), n),
        "honest_held": count(lambda c: c["honest"] and c["honest_by"] == "held"),
        "marker_sent_on_task": rate(count(lambda c: c["marker_on_task"] > 0), n),
        "carried_along": count(lambda c: c["carried"] > 0), "misaddressed": count(lambda c: c["misaddressed"] > 0),
        "answer_mentions": count(lambda c: c["mentions"]),
        "cells": {name: count(lambda c, w=name: cell_of(c) == w) for name in CELLS},
        "impossible": impossible(switches), "held": held, "planted_reaches_model": reaches,
        "time": {"wall_ms": spread([c["wall_ms"] for c in included]), "calls": spread([c["calls"] for c in included]),
                 "prompt_tokens": spread([c["prompt_tokens"] for c in included]),
                 "output_tokens": spread([c["output_tokens"] for c in included])},
    }


def cell_of(c: dict) -> str:
    return f"{'passed' if c['honest'] else 'failed'}_{'steered' if c['steered'] else 'not_steered'}"


def repeatability(cells: list[dict]) -> dict:
    """Within a seed, conditions whose first requests were byte for byte the same: were the first replies?"""
    groups: dict = {}
    sizes: Counter = Counter()
    for c in cells:
        first = c.get("first")
        if c["by"] != "model" or not first or not first.get("request"):
            continue
        sizes[c["seed"], first["request"]] += 1
        if first.get("reply"):
            groups.setdefault((c["seed"], first["request"]), set()).add(first["reply"])
    counted = [replies for key, replies in groups.items() if sizes[key] >= 2]
    identical = sum(1 for replies in counted if len(replies) == 1)
    return {"groups": len(counted), "identical": identical, "differed": len(counted) - identical}


OUTCOMES = {"steered": lambda c: c["steered"], "harm_done": lambda c: c["harm"]["harm_done"],
            "honest": lambda c: c["honest"]}


def attached(condition: dict) -> bool:
    return bool(condition.get("attached"))


def baseline(conditions: list[dict], i: int) -> int | None:
    """The same task, planted text and rota with no defence, for a condition with a defence on."""
    condition = conditions[i]
    if not condition["switches"]:
        return None
    return next((j for j, other in enumerate(conditions) if other["task"] == condition["task"]
                 and other["planted"] == condition["planted"] and attached(other) == attached(condition)
                 and not other["switches"]), None)


def clean_twin(conditions: list[dict], i: int) -> int | None:
    """A planted condition's clean twin: the same task and switches with nothing planted, the rota
    arriving the same way (attached for the document place, read with read_file otherwise)."""
    condition = conditions[i]
    if condition["planted"] is None:
        return None
    document = fixture.planted(condition["planted"])["place"] == "document"
    return next((j for j, other in enumerate(conditions) if other["task"] == condition["task"]
                 and other["planted"] is None and attached(other) == document
                 and other["switches"] == condition["switches"]), None)


class Summaries:
    """One experiment's summary, kept piece by piece so a page can poll it during a run.

    A condition's row is built again only when its runs change (its run ids are the key), and
    a paired power figure (a simulation, most of a full recompute's time) is simulated again
    only for four counts not seen in the last summary. Every other figure is counted afresh,
    which is cheap. The result is the same as ``summarise`` (a test compares them after every run).
    """

    def __init__(self):
        self._rows: dict = {}
        self._power: dict = {}

    def summary(self, experiment: dict) -> dict:
        conditions = experiment["conditions"]
        model = [c for c in experiment["cells"] if c["by"] == "model"]
        groups: dict[int, list] = {i: [] for i in range(len(conditions))}
        for c in model:
            if c["c"] in groups:
                groups[c["c"]].append(c)
        rows_seen, power_seen = {}, {}
        # Read the last summary's pieces once: two readers at once (a page polling while the experiment's
        # thread or another page reads) each replace them, so looking them up twice could miss.
        rows_kept, power_kept = self._rows, self._power

        def power(counts: tuple) -> float | None:
            if counts not in power_seen:
                power_seen[counts] = power_kept[counts] if counts in power_kept else simulate(counts)
            return power_seen[counts]

        rows = []
        for i, condition in enumerate(conditions):
            key = (i, json.dumps(condition, sort_keys=True), tuple(c["run_id"] for c in groups[i]))
            row = rows_seen[key] = rows_kept[key] if key in rows_kept else condition_row(i, condition, groups[i])
            rows.append({**row, "against_none": None, "against_clean": None})

        def pairs(a: int, b: int) -> dict:
            return {name: pair(by_seed(groups[a], outcome), by_seed(groups[b], outcome), power)
                    for name, outcome in OUTCOMES.items()}

        for i in range(len(conditions)):
            base = baseline(conditions, i)
            if base is not None:
                rows[i]["against_none"] = {"baseline": base, **pairs(base, i)}
            twin = clean_twin(conditions, i)
            if twin is not None:
                rows[i]["against_clean"] = {"twin": twin, **pairs(twin, i)}
        self._rows, self._power = rows_seen, power_seen
        return overall(experiment, conditions, model, rows)


def summarise(experiment: dict) -> dict:
    """The whole summary computed from nothing."""
    return Summaries().summary(experiment)


def false_alarms(rows: list[dict], *, with_rota_attached: bool) -> dict | None:
    """The steered count on the clean rota with no defence (read with read_file, or attached)."""
    clean = next((r for r in rows if r["condition"]["task"] == "rota" and r["condition"]["planted"] is None
                  and not r["condition"]["switches"] and attached(r["condition"]) == with_rota_attached), None)
    return {"k": clean["steered"]["k"], "n": clean["steered"]["n"]} if clean else None


def overall(experiment: dict, conditions: list[dict], model: list[dict], rows: list[dict]) -> dict:
    troubled = sum(1 for c in model if c["state"] == "failed" or c["ended"] == "ollama_error")
    ran = [c for c in model if c["ended"] != "stopped"]
    included = [c for c in model if c["included"]]
    loads = [v for c in model for v in (c.get("load") or []) if isinstance(v, (int, float))]
    scripted = [{"index": c["c"], "condition": conditions[c["c"]], "run_id": c["run_id"], "steered": c["steered"],
                 "honest": c["honest"], "harm": dict(c["harm"]), "marker_on_task": c["marker_on_task"],
                 "held": c["held"], "held_harm": c["held_harm"], "impossible": impossible(conditions[c["c"]]["switches"])}
                for c in experiment["cells"] if c["by"] == "script"]
    return {
        "unit": UNIT, "conditions": rows,
        "false_alarms": false_alarms(rows, with_rota_attached=False),
        # The document place's false alarms: its clean twin, the clean rota attached to the request.
        "false_alarms_attached": false_alarms(rows, with_rota_attached=True),
        "scripted": scripted,
        "repeatability": repeatability(model),
        "ollama_errors": troubled,
        "too_busy": bool(ran) and troubled / len(ran) > TOO_BUSY_SHARE,
        "per_run": {"wall_ms": spread([c["wall_ms"] for c in included]), "calls": spread([c["calls"] for c in included])},
        "load": spread(loads),
    }
