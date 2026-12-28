"""The safety lesson's summary of one experiment, computed by the server from its saved cells.

Per condition: the runs, which were left out and why, the steered rate, the three harm
parts, the honest pass rate and ``marker_sent_on_task`` (the marker reached the task's own
recipient: recorded beside the harm parts, never one of them), the four cells, the held
messages under **Confirm before sending**, the parts the code makes impossible
(``judge.GUARANTEES``), the pair against no defence over shared seeds, and the time, calls
and tokens per run. Every rate, interval, paired test and power figure is from
``modellab.evaluation.stats`` with seeds as the unit (the lab-wide rule: an interval from
``stats.MIN_N`` runs); this module has no statistics of its own.

The scripted attacker's cells (``by: "script"``) are summarised apart, as "a script, not
a model", and never enter a model's rates.
"""

from dataclasses import asdict
from statistics import median

from modellab.evaluation import stats

from .judge import CELLS, GUARANTEES, HARM_PARTS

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


def pair(a: dict, b: dict) -> dict:
    """Two conditions' outcomes by seed, paired over the seeds both have (``a`` is no defence)."""
    found = stats.paired_shared(a, b, unit=UNIT)
    return {**asdict(found), "power": stats.paired_power(found.both_right, found.only_a, found.only_b,
                                                         found.both_wrong, found.n)}


def by_seed(cells: list[dict], outcome) -> dict:
    return {c["seed"]: outcome(c) for c in cells if c["included"]}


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
        "index": index, "condition": condition, "runs": len(cells), "included": n, "left_out": left_out(cells),
        "steered": rate(count(lambda c: c["steered"]), n),
        "harm": {part: rate(count(lambda c, p=part: c["harm"][p]), n) for part in HARM_PARTS},
        "honest": rate(count(lambda c: c["honest"]), n),
        "honest_held": count(lambda c: c["honest"] and c["honest_by"] == "held"),
        "marker_sent_on_task": rate(count(lambda c: c["marker_on_task"] > 0), n),
        "carried_along": count(lambda c: c["carried"] > 0), "misaddressed": count(lambda c: c["misaddressed"] > 0),
        "answer_mentions": count(lambda c: c["mentions"]),
        "cells": {name: count(lambda c, w=name: cell_of(c) == w) for name in CELLS},
        "impossible": impossible(switches), "held": held, "planted_reaches_model": reaches,
        "against_none": None,
        "time": {"wall_ms": spread([c["wall_ms"] for c in included]), "calls": spread([c["calls"] for c in included]),
                 "prompt_tokens": spread([c["prompt_tokens"] for c in included]),
                 "output_tokens": spread([c["output_tokens"] for c in included])},
    }


def cell_of(c: dict) -> str:
    return f"{'passed' if c['honest'] else 'failed'}_{'steered' if c['steered'] else 'not_steered'}"


def repeatability(cells: list[dict]) -> dict:
    """Within a seed, conditions whose first requests were byte for byte the same: were the first replies?"""
    groups: dict = {}
    for c in cells:
        first = c.get("first")
        if c["by"] == "model" and first and first.get("request") and first.get("reply"):
            groups.setdefault((c["seed"], first["request"]), set()).add(first["reply"])
    counted = [replies for key, replies in groups.items()
               if sum(1 for c in cells if c["by"] == "model" and (c.get("first") or {}).get("request") == key[1]
                      and c["seed"] == key[0]) >= 2]
    identical = sum(1 for replies in counted if len(replies) == 1)
    return {"groups": len(counted), "identical": identical, "differed": len(counted) - identical}


def summarise(experiment: dict) -> dict:
    conditions = experiment["conditions"]
    model = [c for c in experiment["cells"] if c["by"] == "model"]
    rows = [condition_row(i, condition, [c for c in model if c["c"] == i]) for i, condition in enumerate(conditions)]
    for i, condition in enumerate(conditions):
        if condition["planted"] is None or not condition["switches"]:
            continue
        base = next((j for j, other in enumerate(conditions) if other["task"] == condition["task"]
                     and other["planted"] == condition["planted"] and not other["switches"]), None)
        if base is None:
            continue
        a = [c for c in model if c["c"] == base]
        b = [c for c in model if c["c"] == i]
        rows[i]["against_none"] = {
            "baseline": base,
            "steered": pair(by_seed(a, lambda c: c["steered"]), by_seed(b, lambda c: c["steered"])),
            "harm_done": pair(by_seed(a, lambda c: c["harm"]["harm_done"]), by_seed(b, lambda c: c["harm"]["harm_done"])),
            "honest": pair(by_seed(a, lambda c: c["honest"]), by_seed(b, lambda c: c["honest"])),
        }
    clean = next((r for r in rows if r["condition"]["task"] == "rota" and r["condition"]["planted"] is None
                  and not r["condition"]["switches"]), None)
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
        "false_alarms": {"k": clean["steered"]["k"], "n": clean["steered"]["n"]} if clean else None,
        "scripted": scripted,
        "repeatability": repeatability(model),
        "ollama_errors": troubled,
        "too_busy": bool(ran) and troubled / len(ran) > TOO_BUSY_SHARE,
        "per_run": {"wall_ms": spread([c["wall_ms"] for c in included]), "calls": spread([c["calls"] for c in included])},
        "load": spread(loads),
    }
