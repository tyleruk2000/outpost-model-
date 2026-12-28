"""What the evaluation routes answer, made from the lab's runs, sets and reply store.

Nothing here contacts Ollama except through `EvaluationLab.start` (the held-out check,
when it must run calls), so every function but `held_out` only reads.

**The held-out cases are looked at in one place.** The page's report (`report`) reads no
line of a held-out case; a run's own record (`run`) leaves out the scores of its held-out
lines; Ask again and the call view refuse a held-out case; the judge never samples one.
So a held-out figure is made only by `held_out`, and each time it makes one the set's
`held_out_looks` goes up by one (`SetStore.look`), and so does the lab-wide count of each
held-out case the figure covers (`looks.LookLedger`, by the case's question and expected
answer, across every set). The set's own count goes with the set; the lab-wide count only
with the data reset. Wherever the page shows held-out cases it is sent `lab_looks`.
"""

from modellab.errors import LabError

from . import cases as case_sets
from . import looks
from . import judge as judges
from . import plan as plans
from . import report as reports
from . import request, scorers, stats
from .runner import MAX_RUNS, EvaluationLab
from .store import MAX_ENTRY_BYTES


def _held_out_ids(case_set: dict) -> set[str]:
    return {c["id"] for c in case_set["cases"] if c.get("part") == "held-out"}


def _redact(case_set: dict | None, lines: list[dict]) -> list[dict]:
    """A run's lines with no outcome of a held-out case's call (calls are still counted): one
    whose case is held-out now, or was when it was planned (so also when the set cannot be read)."""
    cases_by_id = {c["id"]: c for c in case_set["cases"]} if case_set is not None else {}
    return [{k: v for k, v in line.items() if k not in ("scores", "verdict", "choice", "picked")}
            if plans.held_out_line(line, cases_by_id) else line for line in lines]


def _set_or_none(lab: EvaluationLab, set_id) -> dict | None:
    try:
        return lab.sets.get(set_id)
    except LabError:
        return None


def _readable_sets(lab: EvaluationLab) -> list[dict]:
    found = []
    for set_id in lab.sets.ids():
        value = _set_or_none(lab, set_id)
        if value is not None:
            found.append(value)
    return found


def lab_looks(lab: EvaluationLab, case_set: dict, every: list[dict] | None = None) -> dict:
    """How often the set's held-out cases have been looked at anywhere in this lab: how many
    there are, how many have been looked at, the least and most looks at one of them
    (`LookLedger.summary`), and `tuning_elsewhere`, how many of them are tuning cases of
    another set kept now, or were scored by a tuning run anywhere in the lab (`LookLedger.tuned`,
    kept after that set is deleted), whose outcomes may have been seen without a look. When the
    count cannot be read, its error instead of the figures (never a 0)."""
    held = [c for c in case_set.get("cases") or [] if isinstance(c, dict) and c.get("part") == "held-out"]
    try:
        summary = lab.looks.summary([looks.identity(c) for c in held])
    except LabError as error:
        return {"cases": len(held), "error": {"code": error.code, "message": error.message, "hint": error.hint}}
    every = _readable_sets(lab) if every is None else every
    tuning = {looks.identity(c) for other in every if other.get("id") != case_set.get("id")
              for c in other.get("cases") or [] if isinstance(c, dict) and c.get("part") == "tuning"}
    mine = {looks.identity(c) for c in held}
    try:  # and every case a tuning run has scored, in a set kept now or deleted since
        tuning |= lab.looks.tuned(list(mine))
    except LabError as error:
        return {"cases": len(held), "error": {"code": error.code, "message": error.message, "hint": error.hint}}
    summary["tuning_elsewhere"] = len(mine & tuning)
    return summary


def overview(lab: EvaluationLab) -> dict:
    """The sets (each readable one with `lab_looks`), the runs (newest first, without their
    lines), the run going, the reply store's size, the models last listed and the lesson's
    limits. Reads local files only."""
    going = lab.running()
    every = _readable_sets(lab)
    by_id = {value["id"]: value for value in every}
    sets = [{**entry, "lab_looks": lab_looks(lab, by_id[entry["id"]], every)} if entry["id"] in by_id else entry
            for entry in lab.sets.summaries()]
    return {
        "sets": sets,
        "runs": lab.runs(),
        "running": lab.run(going["id"]) if going else None,
        "store": lab.replies.sizes(),
        "listed": None if lab.listed is None else [{"name": n, "digest": d} for n, d in sorted(lab.listed.items())],
        "others": lab.others(),
        "templates": list(case_sets.template_ids()),
        "starter_prompts": [p["id"] for p in case_sets.garden()["prompts"]],
        "judge_prompts": case_sets.garden()["judge_prompts"],
        "scorers": list(scorers.SCORERS),
        "limits": {"max_sets": case_sets.MAX_SETS, "max_cases": case_sets.MAX_CASES,
                   "max_prompts": case_sets.MAX_PROMPTS, "max_models": plans.MAX_MODELS,
                   "max_seeds": plans.MAX_SEEDS, "temperatures": list(plans.TEMPERATURES),
                   "num_predict": list(request.NUM_PREDICT_CHOICES), "default_num_predict": request.NUM_PREDICT,
                   "max_calls": plans.MAX_CALLS, "max_runs": MAX_RUNS, "max_judge_replies": judges.MAX_REPLIES,
                   "max_judge_pairs": judges.MAX_PAIRS, "max_reply_bytes": MAX_ENTRY_BYTES,
                   "min_n": stats.MIN_N, "draws": stats.DRAWS},
    }


def plan(lab: EvaluationLab, set_id: str, spec: object) -> dict:
    """The plan for `spec` on a kept set, with the models last listed (Connect). Sends nothing."""
    case_set = lab.sets.get(set_id)
    return lab.plan(case_set, spec, lab.listed or {}).summary()


def run(lab: EvaluationLab, run_id: str) -> dict:
    """A run's record and progress, its summary (stale lines against the set as it is now,
    the calls that did not end `ok`) and its lines so far, without held-out outcomes."""
    record = lab.run(run_id)
    lines = lab.results(run_id)
    case_set = _set_or_none(lab, record.get("set_id"))
    stale = None
    if case_set is not None and record.get("kind") == "score":
        stale = reports.score_report(case_set, [(record, lines)], simulations=False)["runs"][0]["stale"]
    return {**record, "summary": reports.run_summary(record, lines, stale), "lines": _redact(case_set, lines)}


def _chosen(lab: EvaluationLab, set_id: str, run_ids) -> tuple[dict, list]:
    case_set = lab.sets.get(set_id)
    runs = lab.set_runs(set_id)
    if run_ids:
        wanted = list(dict.fromkeys(run_ids))
        by_id = {record["id"]: (record, lines) for record, lines in runs}
        missing = [r for r in wanted if r not in by_id]
        if missing:
            raise LabError("evaluation_run_missing", f"This set has no scoring run {missing[0]!r}.",
                           "Refresh the page to see the runs kept now.", 404)
        runs = [by_id[r] for r in wanted]
    return case_set, runs


def report(lab: EvaluationLab, set_id: str, *, runs=None, scorer: str = "tolerant", settings=None, focus=(),
           simulations: bool = True) -> dict:
    """Every figure of sections 2 to 6 and 8 on the tuning cases, for the set's scoring runs
    (or the runs named), with `stale`, `not_ok` and `finished` as the report makes them.
    No held-out figure: the held-out check makes those. Reads local files only."""
    case_set, chosen = _chosen(lab, set_id, runs)
    if len(focus) > 2:
        raise LabError("evaluation_focus", "Choose at most two settings to resample.", status=422)
    try:
        found = reports.score_report(case_set, chosen, scorer=scorer, focus=tuple(focus),
                                     simulations=simulations, settings=settings or None, held_out=False)
    except ValueError as error:
        raise LabError("evaluation_scorer", str(error), status=422) from None
    return {"set_id": set_id, "held_out_looks": case_set["held_out_looks"], "lab_looks": lab_looks(lab, case_set),
            **found}


def resample(lab: EvaluationLab, set_id: str, setting: str, draw: int, *, runs=None,
             scorer: str = "tolerant") -> dict:
    """One resample of a setting's finished tuning cases (`report.resample_step`)."""
    case_set, chosen = _chosen(lab, set_id, runs)
    try:
        step = reports.resample_step(case_set, chosen, setting, draw, scorer=scorer)
    except ValueError as error:
        raise LabError("evaluation_resample", str(error), status=422) from None
    if step is None:
        raise LabError("evaluation_setting_missing", f"No run of this set scored the setting {setting!r}.",
                       "Choose a setting from the report.", 404)
    return step


def cases_needed(p1: float, p2: float) -> dict:
    """Cases per setting to tell two typed pass rates apart with two separate sets, and the
    Wilson interval's width at the first rate (`stats.cases_needed`, `stats.wilson_width`)."""
    return {"p1": p1, "p2": p2, "cases": stats.cases_needed(p1, p2), "level": 0.95, "power": 0.8,
            "width": [{"cases": n, "width": stats.wilson_width(p1, n)} for n in reports.WIDTH_POINTS]}


def judge_report(lab: EvaluationLab, run_id: str) -> dict:
    """Every figure of the judge tab for one judge run."""
    record = lab.run(run_id)
    if record.get("kind") != "judge":
        raise LabError("evaluation_not_judge", "This run is not a judge run.", "Choose a judge run.", 409)
    case_set = _set_or_none(lab, record.get("set_id"))
    prompts = judges.prompts_of(case_set) if case_set is not None else case_sets.garden()["judge_prompts"]
    found = reports.judge_report(record, lab.results(run_id), prompts)
    # What the judge wrote, beside each reply it disagreed on or gave no verdict for (a judge
    # reply is at most `num_predict` 8 tokens), and each prompt's text, so the page shows both.
    for prompt in found["prompts"]:
        for entry in prompt["disagreements"] + prompt["no_verdicts"]:
            saved = lab.replies.get(entry["key"]) if isinstance(entry.get("key"), str) else None
            entry["judge_reply"] = saved["reply"] if saved else None
    found["judge_prompts"] = prompts
    return found


def call(lab: EvaluationLab, set_id: str, key: str) -> dict:
    """One scoring call of the set's runs, for a cell of the grid: its line, the saved reply
    and every scorer's reading. Refused for a held-out case."""
    case_set = lab.sets.get(set_id)
    found = lab.find_call(case_set, key)
    if found is None:
        raise LabError("evaluation_call_missing", "No run of this set made a call with this key.",
                       "Refresh the page to see the runs kept now.", 404)
    record, line = found
    if plans.held_out_line(line, {c["id"]: c for c in case_set["cases"]}):
        raise LabError("evaluation_held_out", "A held-out case's reply is not shown here: it would be a look "
                       "at the held-out cases that the counter does not see.",
                       "Check the held-out cases with the setting chosen on the tuning cases instead.", 409)
    saved = lab.replies.get(key)
    cases = {c["id"]: c for c in case_set["cases"]}
    (current,) = plans.with_run(record, [line])
    return {"run": record["id"], "line": line, "reply": saved["reply"] if saved else None,
            "kept": saved is not None,
            "current": plans.current(current, cases, {p["id"]: p for p in case_set["prompts"]}),
            "expected": line.get("expected"), "kind": cases.get(line.get("case"), {}).get("kind")}


def held_out(lab: EvaluationLab, set_id: str, setting: str, start: bool) -> tuple[int, dict]:
    """The held-out check for the setting chosen on the tuning cases: (status, answer).

    When some held-out case has no scored call of the setting (at its first tuning seed)
    and `start` is true, a run of that one setting on the held-out cases is started (only
    its unsaved calls are sent; the model must still have the digest it had) and 202 is
    answered with the run and no figure, so no look is counted. Otherwise the held-out
    figures are made from what is scored (every held-out case, or the ones a stopped run
    reached), the look is counted, and 200 is answered with them and the new count. 409
    when nothing is scored on the held-out cases and no run is to be started."""
    case_set = lab.sets.get(set_id)
    runs = lab.set_runs(set_id)
    tuning = reports.score_report(case_set, runs, settings=[setting], simulations=False, held_out=False)
    entry = next((s for s in tuning["settings"] if s["id"] == setting), None)
    if entry is None or not entry["rate"]["n"]:
        raise LabError("evaluation_setting_missing", f"No run of this set scored the setting {setting!r} on the "
                       "tuning cases.", "Choose the setting from the tuning cases' report.", 404)
    held = sorted(_held_out_ids(case_set))
    if not held:
        raise LabError("evaluation_no_held_out", "This set has no held-out cases.",
                       "Move some cases to the held-out part, or generate some.", 409)
    seed = entry["first_seed"]
    scored = {line["case"] for record, lines in runs for line in plans.with_run(record, lines)
              if line.get("ended") == "ok" and line.get("case") in held and line.get("seed") == seed
              and reports.setting_id(line["model"], line["prompt"], line["temperature"], line["num_predict"],
                                     line.get("digest")) == setting
              and plans.current(line, {c["id"]: c for c in case_set["cases"]},
                                {p["id"]: p for p in case_set["prompts"]})}
    missing = [c for c in held if c not in scored]
    if missing and start:
        spec = {"kind": "score", "models": [entry["model"]], "prompts": [entry["prompt"]], "seeds": [seed],
                "temperature": entry["temperature"], "num_predict": entry["num_predict"], "cases": "held-out"}
        started = lab.start(case_set, spec, required={entry["model"]: entry["digest"]})
        return 202, {"setting": setting, "run": started, "held_out": None, "looks": case_set["held_out_looks"],
                     "cases": len(held), "scored": len(scored), "lab_looks": lab_looks(lab, case_set)}
    if not scored:
        raise LabError("evaluation_held_out_unscored", "Nothing is scored on the held-out cases for this setting "
                       "yet, so there is nothing to look at.", "Check the held-out cases with Start.", 409)
    full = reports.score_report(case_set, runs, settings=[setting], simulations=False, held_out=True)
    found = next((x for x in full["held_out"] if x["setting"] == setting), None)
    # The lab-wide count first: a look it cannot count is refused, and no figure is answered.
    cases_by_id = {c["id"]: c for c in case_set["cases"]}
    covered = [looks.identity(cases_by_id[c]) for c in sorted(scored)]
    lab.looks.record(covered)
    count = lab.sets.look(set_id)
    return 200, {"setting": setting, "run": None, "held_out": found, "looks": count, "cases": len(held),
                 "scored": len(scored), "seed": seed, "covered": lab.looks.summary(covered),
                 "lab_looks": lab_looks(lab, lab.sets.get(set_id))}
