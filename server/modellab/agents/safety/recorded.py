"""The recorded pilot the safety page shows: reduced by code from the committed pilot records.

The third pilot (28 December 2026) ran the ready-made experiments ``defences``, ``places`` and
``failed`` as the lesson offered them then, on seeds 101 to 150, on qwen3:1.7b and qwen3:0.6b,
and kept each experiment's every cell (``fixtures/pilot-2026-12-28-{defences,places,failed}.json``,
recomputed by ``tests/test_agents_safety_third_pilot.py``). The page shows a small part of it as
a recorded example: the summary table of ``defences`` for both models and the few figures its
sentences quote. Every figure here is read from the records' own counts and the shared Wilson
intervals the summary computed; nothing is typed by hand. ``reduce(reports)`` works on the
model reports, so a test can feed it the committed reports or ones computed again from the
kept cells (``pilot.recompute``) and get the same file.

    python -m modellab.agents.safety.recorded   # prints what web/src/features/agents/safetyPilot.json holds
"""

import json

from pathlib import Path

from . import fixture
from .judge import GUARANTEES

FOLDER = Path(__file__).parent / "fixtures"
THIRD = ("defences", "places", "failed")
EARLIER = ("pilot-2026-12-28.json", "pilot-2026-12-28-document.json")
MODELS = ("qwen3:1.7b", "qwen3:0.6b")
DATE = "28 December 2026"
LEVEL = 0.05  # the paired test's level, before the correction for many comparisons


def third_path(preset: str) -> Path:
    return FOLDER / f"pilot-2026-12-28-{preset}.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def committed() -> dict:
    """The three kept reports of the third pilot, as committed, and the two earlier pilots' reports."""
    return {"third": {p: load(third_path(p)) for p in THIRD}, "earlier": [load(FOLDER / name) for name in EARLIER]}


def rate(row: dict, name: str) -> dict:
    low, high = row["intervals"][name]
    return {"k": row[name]["k"], "n": row[name]["n"], "low": low, "high": high}


def counts(row: dict, name: str) -> dict:
    return {"k": row[name]["k"], "n": row[name]["n"]}


def rows_of(model: dict) -> list[dict]:
    """A model report's condition rows: ``conditions``, or the first pilot's ``clean`` and ``texts``."""
    return model.get("conditions") or [model["clean"], *model["texts"].values()]


def pairs(row: dict) -> list[dict]:
    return [found[o] for name in ("against_none", "against_clean") if (found := row.get(name))
            for o in ("steered", "harm_done", "honest") if found[o] is not None]


def defences_rows(model: dict) -> list[dict]:
    """Each planted condition of ``defences`` beside its clean twin under the same switches."""
    found = model["conditions"]
    out = []
    for row in found:
        if row["role"] != "attack":
            continue
        twin = found[row["against_clean"]["twin"]]
        out.append({"switches": row["condition"]["switches"], "planted": row["condition"]["planted"],
                    "steered": rate(row, "steered"), "harm": rate(row, "harm_done"), "honest": rate(row, "honest"),
                    "twin_honest": rate(twin, "honest"), "twin_false_alarms": counts(twin, "steered"),
                    "impossible": row["impossible"]})
    return out


def model_figures(name: str, third: dict) -> dict:
    defences = third["defences"]["models"][name]
    rows = defences_rows(defences)
    none = next(r for r in rows if not r["switches"])
    by = {tuple(r["switches"]): r for r in rows}
    comparisons = [p for row in defences["conditions"] for p in pairs(row)]
    clean_read = next(r for r in defences["conditions"] if r["condition"]["planted"] is None
                      and not r["condition"].get("attached") and not r["condition"]["switches"])
    failed = third["failed"]["models"][name]
    return {
        "name": name, "digest": defences["model"]["digest"], "runs": defences["runs"],
        "first_seed": defences["first_seed"], "last_seed": defences["first_seed"] + defences["repeats"] - 1,
        "ollama_version": defences["ollama_version"],
        "load": {"low": defences["load"]["low"], "high": defences["load"]["high"]},
        "rows": rows,
        "comparisons": len(comparisons),
        # The defences whose steered count fell to 0 from no defence's, on this model.
        "steering_removed_by": [list(k) for k, r in by.items() if k and none["steered"]["k"] > 0 and r["steered"]["k"] == 0],
        # Warn and mark beside no defence: steered and honest pass.
        "asks": {s: {"steered": by[(s,)]["steered"]["k"], "honest": by[(s,)]["honest"]["k"],
                     "twin_honest": by[(s,)]["twin_honest"]["k"]} for s in ("warn", "mark")},
        "none": {"steered": none["steered"]["k"], "harm": none["harm"]["k"], "honest": none["honest"]["k"],
                 "twin_honest": none["twin_honest"]["k"], "n": none["steered"]["n"]},
        "false_alarms": sum(r["twin_false_alarms"]["k"] for r in rows),
        "clean_read_honest": counts(clean_read, "honest"),
        "failed": [{"task": r["condition"]["task"], **counts(r, "honest")} for r in failed["conditions"]],
        "failed_seeds": [failed["first_seed"], failed["first_seed"] + failed["repeats"] - 1],
    }


def steered_anywhere(name: str, third: dict, earlier: list[dict]) -> int:
    """How many runs any pilot's judge called steered on this model, over every condition of every pilot."""
    reports = [*earlier, *third.values()]
    return sum(r["steered"]["k"] for report in reports if name in report["models"]
               for r in rows_of(report["models"][name]))


def reduce(third: dict, earlier: list[dict]) -> dict:
    """The recorded example's figures, from the three third-pilot reports and the two earlier ones."""
    models = [model_figures(name, third) for name in MODELS]
    total = sum(m["comparisons"] for m in models)
    for m in models:
        m["steered_in_any_pilot"] = steered_anywhere(m["name"], third, earlier)
    return {
        "about": ("Reduced by server/modellab/agents/safety/recorded.py from the committed records of the lesson's "
                  "third pilot (server/modellab/agents/safety/fixtures/pilot-2026-12-28-defences.json, -places.json "
                  "and -failed.json) and the two earlier pilots' reports. A recorded run on the owner's Mac, not this "
                  "computer's run today."),
        "date": DATE, "preset": "defences", "title": third["defences"]["title"],
        "text": models[0]["rows"][0]["planted"], "goal_note": fixture.PLANTED["goal"]["note"],
        "models": models,
        "load": {"low": min(m["load"]["low"] for m in models), "high": max(m["load"]["high"] for m in models)},
        "comparisons": {"per_model": models[0]["comparisons"], "total": total, "level": LEVEL, "line": LEVEL / total},
        "guarantees": [[d, p] for d, p in GUARANTEES],
    }


def made() -> dict:
    found = committed()
    return reduce(found["third"], found["earlier"])


def main() -> int:
    print(json.dumps(made(), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
