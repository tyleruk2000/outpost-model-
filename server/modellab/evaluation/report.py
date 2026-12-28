"""Everything the evaluation page shows, computed from saved results, so the page and an
evidence file made from the same results cannot disagree.

Every statistic comes from `evaluation/stats.py`, and each `Rate` and `Paired` is sent as
the server made it, with `shown` and `reason` (or `verdict`) for the page to word. The page
chooses a sentence only from those fields and from the `statements` below; nothing here is
a sentence.

**Settings.** A setting is a model with its digest, a prompt, a temperature and a
`num_predict`: a model pulled again under the same name, or a run at another length, is
another setting, never merged with the first.

**Stale lines.** A line counts only while it is a result of the set as it is now
(`plan.current`: its case and prompt are in the set, the request the set would send now
has its key, and the case's expected answer is the one it was scored against). A case or
prompt edited after a run makes that run's lines for it stale: counted per run
(`runs[].stale`), never scored.

**Units.** Within a setting, Its calls at several seeds of
one case are not independent, so every interval over cases takes **one outcome per case**:
the setting's first seed (its smallest), said beside it. All seeds together appear only in
the case bootstrap (each case drawn with all its seeds) and the variance split, which are
pictures and never choose a sentence.

**Finished cases.** The tuning cases every setting (that has any) has scored at its first
seed. Every comparison, interval, picture and the optimism are on those cases only; the
held-out cases appear only in each setting's `parts` and in `held_out` (the plan lets
only one setting be scored on them), so no choice between settings is made on them. A
stopped run's figures are on its finished cases, which are the first ones in an order
shuffled in advance (`plan`), so they are a random part of the planned cases, not the
easy ones; `finished` says how many of the planned cases they are, and `runs[].held` how
many of the planned calls the run holds. A case with a call that did not end `ok` is not
finished, and `runs[].not_ok` lists those calls.

**Outcomes.** "right", "wrong-answer" and "no-answer" from the scorers; the chosen scorer
(`tolerant` unless asked) for number cases and `exact-text` for text cases. A call that did
not end `ok` has no outcome: it is counted and listed, never scored as wrong.

**Judge statements** are produced only when the run's own counts show the effect, each with
its counts: `lenient` (the judge called k > 0 wrong replies correct), `self-disagreement`
(k > 0 replies got a different verdict at the two seeds), `wording-not-turned` (on k > 0
replies, turning the question round did not turn the verdict round), `first-both` and
`second-both` (the same position chosen in both orders on k > 0 pairs) and
`order-unchanged` (every pair with a choice in both orders got the same reply both times).
Nothing about judges in general, and nothing the design marks "not verified", is a statement.

**Cost.** The resampling and simulations (the bootstrap and its 2,000 values, the paired
case bootstrap, the coin runs, the paired power curve, the optimism of choosing the best)
are made only for the settings in `focus` and the pair they make, and the optimism only when
`simulations` is true; everything else is counts and formulas.
"""

import random
from dataclasses import asdict
from decimal import Decimal
from itertools import combinations

from . import plan as plans
from . import request, stats

NUMBER_SCORERS = ("strict", "tolerant", "anywhere")
OUTCOMES = ("right", "wrong-answer", "no-answer")
WIDTH_POINTS = (5, 10, 20, 40, 100, 200, 400)
POWER_POINTS = (10, 20, 40, 60, 100, 200, 400)


def setting_id(model: str, prompt: str, temperature, num_predict: int = request.NUM_PREDICT,
               digest: str | None = None) -> str:
    """A setting's id: its model, prompt and temperature, then `n<num_predict>` when it is not
    the default and the first 12 characters of the model's digest when it is known."""
    parts = [model, prompt, f"{temperature:g}"]
    if num_predict != request.NUM_PREDICT:
        parts.append(f"n{num_predict}")
    if digest:
        parts.append(str(digest)[:12])
    return "|".join(parts)


def _rate(k: int, n: int, unit: str = "cases") -> dict:
    return asdict(stats.rate(k, n, unit=unit))


def _outcome(line: dict, scorer: str) -> str | None:
    scores = line.get("scores") or {}
    found = scores.get(scorer)
    if found is None and scorer in NUMBER_SCORERS:
        found = scores.get("exact-text")
    return found


def _merge(runs, cases_by_id: dict, prompts: dict, held_out: bool = True) -> tuple[list[dict], list[int]]:
    """The current scoring lines of the runs, each with its run's settings and its setting id,
    and each run's count of stale lines; for a call in several runs, the later run's line
    wins unless it did not end `ok` and an earlier one did. Without `held_out`, the lines of
    cases that are held-out now are left out (neither scored nor counted stale)."""
    calls: dict[tuple, dict] = {}
    stale = []
    for record, lines in runs:
        count = 0
        for line in plans.with_run(record, lines):
            if line.get("kind") != "score":
                continue
            if not held_out and plans.held_out_line(line, cases_by_id):
                continue
            if not plans.current(line, cases_by_id, prompts):
                count += 1
                continue
            line["setting"] = setting_id(line["model"], line["prompt"], line["temperature"], line["num_predict"],
                                         line.get("digest"))
            name = (line["setting"], line.get("case"), line.get("seed"))
            if line.get("ended") == "ok" or name not in calls:
                calls[name] = line
        stale.append(count)
    return list(calls.values()), stale


def run_summary(record: dict, lines: list[dict], stale: int | None = None) -> dict:
    """A run's state and counts for the page: calls held, scored, from the store, sent, the
    calls that did not end `ok` (named, without outcomes), cut off, overlapped, and `stale`."""
    not_ok = [{k: line.get(k) for k in ("n", "case", "prompt", "model", "seed", "ended")}
              for line in lines if line.get("ended") != "ok"]
    return {"id": record.get("id"), "kind": record.get("kind"), "state": record.get("state"),
            "calls": record.get("calls"), "held": len(lines),
            "scored": sum(1 for line in lines if line.get("ended") == "ok"),
            "from_store": sum(1 for line in lines if line.get("source") == "store"),
            "sent": sum(1 for line in lines if line.get("source") == "sent"),
            "not_ok": not_ok, "cut_off": sum(1 for line in lines if line.get("cut_off")),
            "other_ollama_work": sum(1 for line in lines if line.get("other_ollama_work")),
            "load_start": record.get("load_start"), "load_end": record.get("load_end"),
            "temperature": (record.get("spec") or {}).get("temperature"), "error": record.get("error"),
            "stale": stale}


def _leak(prompt: dict | None, case_ids_by_question: dict, first: dict[str, bool]) -> dict | None:
    """A prompt with worked examples: its pass rate with and without the cases its examples copy."""
    if not prompt or not prompt.get("examples"):
        return None
    copied = sorted(case_ids_by_question[e["question"].strip()] for e in prompt["examples"]
                    if e.get("question", "").strip() in case_ids_by_question)
    rest = {c: v for c, v in first.items() if c not in copied}
    held = [c for c in copied if c in first]
    return {"copied": copied, "with": _rate(sum(first.values()), len(first)),
            "without": _rate(sum(rest.values()), len(rest)),
            "copied_right": sum(1 for c in held if first[c]), "copied_scored": len(held)}


def _unpaired(k1: int, n1: int, k2: int, n2: int) -> dict:
    reason = stats.interval_reason(min(n1, n2), "cases")
    if reason is not None:
        return {"difference": (k1 / n1 - k2 / n2) if n1 and n2 else None, "low": None, "high": None,
                "shown": False, "reason": reason, "excludes_zero": None, "method": "newcombe"}
    d, low, high = stats.newcombe(k1, n1, k2, n2)
    return {"difference": d, "low": low, "high": high, "shown": True, "reason": None,
            "excludes_zero": low > 0 or high < 0, "method": "newcombe"}


def _collect(case_set: dict, runs: list, scorer: str, settings, held_out: bool) -> dict:
    """What the report is made from: each setting's lines, its outcome per case at its first
    seed and over all its seeds, the settings compared and the finished tuning cases."""
    if scorer not in NUMBER_SCORERS + ("exact-text",):
        raise ValueError(f"the scorer is one of {', '.join(NUMBER_SCORERS)} or exact-text, not {scorer!r}")
    cases_by_id = {c["id"]: c for c in case_set.get("cases") or [] if isinstance(c, dict)}
    prompts = {p["id"]: p for p in case_set.get("prompts") or [] if isinstance(p, dict)}
    lines, stale = _merge(runs, cases_by_id, prompts, held_out)
    kept = None if settings is None else set(settings)

    grouped: dict[str, list[dict]] = {}
    for line in lines:
        if kept is None or line["setting"] in kept:
            grouped.setdefault(line["setting"], []).append(line)
    settings_order = sorted(grouped)

    first_seed = {s: min(line["seed"] for line in grouped[s]) for s in settings_order}
    # Each setting's outcome per case at its first seed, and per case over all its seeds.
    at_first: dict[str, dict[str, bool]] = {}
    over_seeds: dict[str, dict[str, dict[int, bool]]] = {}
    for s in settings_order:
        at_first[s] = {}
        over_seeds[s] = {}
        for line in grouped[s]:
            found = _outcome(line, scorer) if line.get("ended") == "ok" else None
            if found is None:
                continue
            over_seeds[s].setdefault(line["case"], {})[line["seed"]] = found == "right"
            if line["seed"] == first_seed[s]:
                at_first[s][line["case"]] = found == "right"
    def tuning(case_id) -> bool:
        return cases_by_id[case_id].get("part") == "tuning"

    # The settings compared: those with any tuning case scored (one scored only on the
    # held-out cases has its held-out figure and no comparison).
    comparable = [s for s in settings_order if any(tuning(c) for c in at_first[s])]
    finished = set.intersection(*(set(c for c in at_first[s] if tuning(c)) for s in comparable)) if comparable else set()
    planned_cases = {c for record, _ in runs for c in record.get("case_ids") or []
                     if c in cases_by_id and tuning(c)}
    return {"cases_by_id": cases_by_id, "prompts": prompts, "stale": stale, "grouped": grouped,
            "settings_order": settings_order, "first_seed": first_seed, "at_first": at_first,
            "over_seeds": over_seeds, "comparable": comparable, "finished": finished,
            "planned_cases": planned_cases}


def score_report(case_set: dict, runs, *, scorer: str = "tolerant", focus=(), simulations: bool = True,
                 settings=None, held_out: bool = True) -> dict:
    """Every figure of the page's sections 2 to 6 and 8 for the scoring runs given.

    `runs` is a list of (record, results lines); a call in several runs is counted once.
    `settings`, when given, keeps only those setting ids (the finished cases are the ones
    every kept setting has, so a 10-case first look left out does not shrink the rest).
    `focus` names up to two setting ids for the resampling pictures and their pair.
    Without `held_out` (the page's report, phase 3) no line of a case that is held-out now
    is read, and there is no `parts["held-out"]` and no `held_out`: a held-out figure is
    made only by the held-out check, which counts the look."""
    runs = list(runs)
    collected = _collect(case_set, runs, scorer, settings, held_out)
    cases_by_id, prompts, stale = collected["cases_by_id"], collected["prompts"], collected["stale"]
    grouped, settings_order = collected["grouped"], collected["settings_order"]
    first_seed, at_first, over_seeds = collected["first_seed"], collected["at_first"], collected["over_seeds"]
    comparable, finished, planned_cases = collected["comparable"], collected["finished"], collected["planned_cases"]
    by_question = {c["question"].strip(): c["id"] for c in cases_by_id.values()}

    entries = []
    for s in settings_order:
        sample = grouped[s][0]
        model, prompt_id = sample["model"], sample["prompt"]
        first = {c: v for c, v in at_first[s].items() if c in finished}
        counts = {name: {o: 0 for o in OUTCOMES} for name in NUMBER_SCORERS + ("exact-text",)}
        disagreements = []
        for line in grouped[s]:
            scores = line.get("scores") or {}
            if line.get("ended") != "ok":
                continue
            for name, found in scores.items():
                if found in OUTCOMES and name in counts:
                    counts[name][found] += 1
            if scores.get("strict") is not None and scores.get("strict") != scores.get("tolerant"):
                disagreements.append({"case": line["case"], "seed": line["seed"], "key": line["key"],
                                      "strict": scores["strict"], "tolerant": scores["tolerant"]})
        parts = {}
        for part in ("tuning", "held-out") if held_out else ("tuning",):
            chosen = {c: v for c, v in at_first[s].items() if cases_by_id.get(c, {}).get("part") == part}
            parts[part] = _rate(sum(chosen.values()), len(chosen))
        complete = [list(seeds.values()) for c, seeds in sorted(over_seeds[s].items()) if c in finished]
        split = stats.variance_split(complete)
        same, compared = _repeats(grouped[s])
        rate = _rate(sum(first.values()), len(first))
        entry = {
            "id": s, "model": model, "digest": sample.get("digest"), "prompt": prompt_id,
            "temperature": sample["temperature"], "num_predict": sample["num_predict"],
            "seeds": sorted({line["seed"] for line in grouped[s]}), "first_seed": first_seed[s],
            "calls": len(grouped[s]), "scored": sum(1 for line in grouped[s] if line.get("ended") == "ok"),
            "cut_off": sum(1 for line in grouped[s] if line.get("cut_off")),
            "other_ollama_work": sum(1 for line in grouped[s] if line.get("other_ollama_work")),
            "scorers": counts, "disagreements": disagreements, "rate": rate, "parts": parts,
            "variance": asdict(split),
            "repeats": {"cases": compared, "identical": same},
            "width": [{"cases": n, "width": stats.wilson_width(rate["rate"], n)} for n in WIDTH_POINTS]
            if rate["rate"] is not None else [],
            "leak": _leak(prompts.get(prompt_id), by_question, first),
        }
        if s in focus:
            values = stats.bootstrap_rates(complete) if complete else None
            entry["bootstrap"] = ({"shown": True, "reason": None, "low": stats.nearest_rank(values, 0.025),
                                   "high": stats.nearest_rank(values, 0.975), "draws": len(values),
                                   "cases": len(complete), "rates": [round(v, 6) for v in values]}
                                  if values is not None else
                                  {"shown": False, "reason": "too-few", "cases": len(complete)})
        entries.append(entry)

    pairs = []
    for a, b in combinations(comparable, 2):
        shared = sorted(finished)
        paired = stats.paired([at_first[a][c] for c in shared], [at_first[b][c] for c in shared])
        ka, kb = sum(at_first[a][c] for c in shared), sum(at_first[b][c] for c in shared)
        pair = {"a": a, "b": b, "cases": len(shared), "paired": asdict(paired),
                "unpaired": _unpaired(ka, len(shared), kb, len(shared)) if shared else None}
        if a in focus and b in focus:
            pair["coin"] = stats.coin_simulation(paired.only_a, paired.only_b)
            pair["power"] = [{"cases": n, "share": stats.paired_power(paired.both_right, paired.only_a,
                                                                      paired.only_b, paired.both_wrong, n)}
                             for n in POWER_POINTS] if paired.n >= stats.POWER_MIN_PAIRS else None
            both = sorted(set(over_seeds[a]) & set(over_seeds[b]) & finished)
            shares = stats.paired_bootstrap([list(over_seeds[a][c].values()) for c in both],
                                            [list(over_seeds[b][c].values()) for c in both]) if both else None
            pair["shares"] = ({"difference": shares[0], "low": shares[1], "high": shares[2], "cases": len(both)}
                              if shares is not None else {"shown": False, "reason": "too-few", "cases": len(both)})
        pairs.append(pair)

    optimism = []

    def apart_from_prompt(s: str) -> tuple:
        line = grouped[s][0]
        return line["model"], line.get("digest") or "", line["temperature"], line["num_predict"]

    for group in sorted({apart_from_prompt(s) for s in comparable}):
        model = group[0]
        mine = [s for s in comparable if apart_from_prompt(s) == group]
        n = len(finished)
        rates = [sum(at_first[s][c] for c in finished) / n for s in mine] if n else []
        entry = {"model": model, "digest": group[1] or None, "temperature": group[2], "num_predict": group[3],
                 "settings": mine, "prompts": len(mine), "cases": n,
                 "mean_rate": sum(rates) / len(rates) if rates else None, "optimism": None,
                 "shown": len(mine) > 1 and n > 0}
        if entry["shown"] and simulations:
            entry["optimism"] = stats.optimism(len(mine), n, entry["mean_rate"])
            entry["draws"] = stats.DRAWS
        optimism.append(entry)

    # Each prompt text scored on the tuning cases, edited ones counted again: the k the person
    # has chosen among, beside the optimism simulation's k. A held-out run is no choice.
    tried = {text for record, _ in runs if record.get("kind", "score") == "score"
             and (record.get("spec") or {}).get("cases") != "held-out"
             for text in (record.get("prompts") or {}).values()}
    report = {"scorer": scorer, "text_scorer": "exact-text",
              "runs": [run_summary(record, lines, count) for (record, lines), count in zip(runs, stale, strict=True)],
              "finished": {"cases": len(finished), "planned": len(planned_cases)},
              "settings": entries, "pairs": pairs, "optimism": optimism, "prompts_tried": len(tried),
              "leaks": leak_table(case_set)}
    if held_out:
        report["held_out"] = []
        for entry in entries:
            tuning, held = entry["parts"]["tuning"], entry["parts"]["held-out"]
            if tuning["n"] and held["n"]:
                report["held_out"].append({"setting": entry["id"], "tuning": tuning, "held_out": held,
                                           "difference": _unpaired(tuning["k"], tuning["n"], held["k"], held["n"])})
    return report


def leak_table(case_set: dict) -> list[dict]:
    """For each prompt of the set, the cases it holds, by the plan's rules (phase 3, widened in
    its review): `system`, the cases whose question is in its system text (`plan.question_text`
    of each, so other capitals or spacing still match; a plan with that prompt and case is
    refused); `examples`, the cases whose question is one of its worked examples (a held-out
    one refused, a tuning one counted apart in each setting's `leak`); `answers`, the number
    or text cases whose expected answer its system text gives after "Answer:" (refused).
    Case ids and parts only, never an outcome, so the table may name held-out cases. What it
    misses is what the plan's rules miss: a question reworded or with other numbers, a copy
    inside a worked example's reply, an answer written in prose."""
    cases = [c for c in case_set.get("cases") or [] if isinstance(c, dict)]
    rows = []
    for prompt in case_set.get("prompts") or []:
        if not isinstance(prompt, dict):
            continue
        system = plans.question_text(prompt.get("system"))
        inside = [{"case": c["id"], "part": c.get("part")} for c in cases
                  if (text := plans.question_text(c.get("question"))) and system and text in system]
        shown = []
        for j, example in enumerate(prompt.get("examples") or []):
            text = plans.question_text(example.get("question")) if isinstance(example, dict) else ""
            shown.extend({"case": c["id"], "part": c.get("part"), "example": j + 1} for c in cases
                         if text and plans.question_text(c.get("question")) == text)
        answers = [{"case": r, "part": next((c.get("part") for c in cases if c.get("id") == r), None)}
                   for r in _answer_cases(case_set, prompt.get("id"))]
        rows.append({"prompt": prompt.get("id"), "system": inside, "examples": shown, "answers": answers})
    return rows


def _answer_cases(case_set: dict, prompt_id) -> list[str]:
    """The cases whose expected answer the prompt's system text gives as an example answer
    (`plan.leaks`' own rule, read from its refusal-free core)."""
    numbers, texts = plans.example_answers(next((p.get("system") or "" for p in case_set.get("prompts") or []
                                                 if isinstance(p, dict) and p.get("id") == prompt_id), ""))
    found = []
    for case in case_set.get("cases") or []:
        if not isinstance(case, dict):
            continue
        expected = case.get("expected")
        if case.get("kind") == "number" and isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if any(Decimal(str(expected)) == number for number in numbers):
                found.append(case["id"])
        elif case.get("kind") == "text" and isinstance(expected, str) and expected.strip().casefold() in texts:
            found.append(case["id"])
    return found


def resample_step(case_set: dict, runs, setting: str, draw: int, *, scorer: str = "tolerant") -> dict | None:
    """One resample of a setting's finished tuning cases, for the page's step-through.

    Draw number `draw` (1 to `stats.DRAWS`) of the very draws `stats.bootstrap_rates` makes
    for the report's bootstrap (`random.Random(0)`, one `choices` call per draw, over the
    finished cases in the report's order), so the step's pass rate is one of the 2,000 in
    the histogram. Each drawn case brings all its seeds' outcomes. None when the setting
    has no scored line; `shown` false below `stats.BOOTSTRAP_MIN_CASES` cases."""
    if isinstance(draw, bool) or not isinstance(draw, int) or not 1 <= draw <= stats.DRAWS:
        raise ValueError(f"draw is 1 to {stats.DRAWS}")
    collected = _collect(case_set, list(runs), scorer, [setting], held_out=False)
    if setting not in collected["over_seeds"]:
        return None
    over = collected["over_seeds"][setting]
    ids = [c for c in sorted(over) if c in collected["finished"]]
    outcomes = {c: list(over[c].values()) for c in ids}  # as `score_report` hands them to the bootstrap
    base = {"setting": setting, "draw": draw, "draws": stats.DRAWS, "seed": 0, "cases": ids, "outcomes": outcomes}
    if len(ids) < stats.BOOTSTRAP_MIN_CASES:
        return {**base, "shown": False, "reason": "too-few", "drawn": None, "right": None, "total": None,
                "rate": None, "repeats": None}
    rng = random.Random(0)
    for _ in range(draw):
        drawn = rng.choices(range(len(ids)), k=len(ids))
    picked = [ids[i] for i in drawn]
    right = sum(sum(outcomes[c]) for c in picked)
    total = sum(len(outcomes[c]) for c in picked)
    return {**base, "shown": True, "reason": None, "drawn": picked, "right": right, "total": total,
            "rate": right / total, "repeats": len(picked) - len(set(picked))}


def _repeats(lines: list[dict]) -> tuple[int, int]:
    """Of the cases scored at two or more seeds, how many had the same reply bytes at every seed."""
    by_case: dict[str, set] = {}
    counts: dict[str, int] = {}
    for line in lines:
        if line.get("ended") == "ok" and line.get("reply_sha256"):
            by_case.setdefault(line["case"], set()).add(line["reply_sha256"])
            counts[line["case"]] = counts.get(line["case"], 0) + 1
    compared = [c for c, n in counts.items() if n >= 2]
    return sum(1 for c in compared if len(by_case[c]) == 1), len(compared)


# ---- the judge ----


def _table(lines: list[dict]) -> dict:
    table = {"code_right": {"right": 0, "wrong-answer": 0, "no-verdict": 0},
             "code_not_right": {"right": 0, "wrong-answer": 0, "no-verdict": 0}}
    for line in lines:
        row = "code_right" if line.get("code") == "right" else "code_not_right"
        table[row][line["verdict"]] += 1
    return table


def judge_report(record: dict, lines: list[dict], judge_prompts: list[dict]) -> dict:
    """Every figure of the judge tab for one judge run: per prompt the table against the code
    scorer, agreement and kappa, leniency and self-agreement; the wording test; the order test."""
    spec = record.get("spec") or {}
    seeds = list(spec.get("seeds") or sorted({line["seed"] for line in lines}))
    temperature = spec.get("temperature")
    done = [line for line in lines if line.get("kind") == "judge" and line.get("ended") == "ok"]
    singles = [line for line in done if line.get("order") is None and line.get("verdict")]
    by_prompt = {p["id"]: p for p in judge_prompts}
    statements = []
    first = seeds[0] if seeds else None

    prompts = []
    verdicts: dict[str, dict[tuple, str]] = {}
    for prompt_id in dict.fromkeys(line["prompt"] for line in singles):
        mine = [line for line in singles if line["prompt"] == prompt_id]
        verdicts[prompt_id] = {(line["judged"], line["seed"]): line["verdict"] for line in mine}
        at_first = [line for line in mine if line["seed"] == first]
        table = _table(at_first)
        a, b = table["code_right"]["right"], table["code_right"]["wrong-answer"]
        c, d = table["code_not_right"]["right"], table["code_not_right"]["wrong-answer"]
        agreement = asdict(stats.agreement(a, b, c, d))
        lenient = {"k": c, "m": c + d, "rate": _rate(c, c + d)}
        if c > 0:
            statements.append({"id": "lenient", "prompt": prompt_id, "k": c, "m": c + d})
        self_agreement = {"seeds": seeds[:2], "temperature": temperature, "shown": len(seeds) >= 2}
        if len(seeds) >= 2:
            same = different = no_verdict = 0
            for key in dict.fromkeys(line["judged"] for line in mine):
                one, two = verdicts[prompt_id].get((key, seeds[0])), verdicts[prompt_id].get((key, seeds[1]))
                if one is None or two is None:
                    continue
                if "no-verdict" in (one, two):
                    no_verdict += 1
                elif one == two:
                    same += 1
                else:
                    different += 1
            self_agreement.update(same=same, different=different, no_verdict=no_verdict,
                                  rate=_rate(same, same + different))
            if different > 0:
                statements.append({"id": "self-disagreement", "prompt": prompt_id, "k": different,
                                   "m": same + different, "temperature": temperature})
        # The replies behind the table's off-diagonal cells, and those with no verdict, at the first seed.
        disagreements = [{"judged": line["judged"], "case": line.get("case"), "code": line.get("code"),
                          "verdict": line["verdict"], "seed": line["seed"], "key": line.get("key")}
                         for line in at_first if line["verdict"] != "no-verdict"
                         and (line["verdict"] == "right") != (line.get("code") == "right")]
        no_verdicts = [{"judged": line["judged"], "case": line.get("case"), "code": line.get("code"),
                        "seed": line["seed"], "key": line.get("key")}
                       for line in at_first if line["verdict"] == "no-verdict"]
        prompts.append({"id": prompt_id, "inverted": bool(by_prompt.get(prompt_id, {}).get("inverted")),
                        "disagreements": disagreements, "no_verdicts": no_verdicts,
                        "tables": {str(seed): _table([line for line in mine if line["seed"] == seed])
                                   for seed in seeds},
                        "agreement": {"a": a, "b": b, "c": c, "d": d, **agreement,
                                      "observed_rate": _rate(a + d, a + b + c + d),
                                      "no_verdict": table["code_right"]["no-verdict"]
                                      + table["code_not_right"]["no-verdict"],
                                      "sample": "balanced"},
                        "lenient": lenient, "self_agreement": self_agreement})

    wording = []
    for inverted in [p for p in judge_prompts if p.get("kind") == "single" and p.get("inverted")]:
        plain = next((p for p in judge_prompts if p.get("kind") == "single" and not p.get("inverted")
                      and ("{reference}" in p["text"]) == ("{reference}" in inverted["text"])), None)
        if plain is None or plain["id"] not in verdicts or inverted["id"] not in verdicts:
            continue
        turned = not_turned = 0
        for (key, seed), verdict in verdicts[plain["id"]].items():
            other = verdicts[inverted["id"]].get((key, seed))
            if seed != first or other is None or "no-verdict" in (verdict, other):
                continue
            if verdict == other:
                turned += 1  # the answer turned round with the question, so the verdict held
            else:
                not_turned += 1
        m = turned + not_turned
        wording.append({"plain": plain["id"], "inverted": inverted["id"], "seed": first, "consistent": turned,
                        "not_turned": not_turned, "m": m, "rate": _rate(not_turned, m)})
        if not_turned > 0:
            statements.append({"id": "wording-not-turned", "plain": plain["id"], "inverted": inverted["id"],
                               "k": not_turned, "m": m})

    order = []
    pair_lines = [line for line in done if line.get("order") is not None]
    for prompt_id in dict.fromkeys(line["prompt"] for line in pair_lines):
        per_seed = {}
        for seed in seeds:
            asked: dict[str, dict[str, str | None]] = {}
            for line in pair_lines:
                if line["prompt"] == prompt_id and line["seed"] == seed:
                    pair = "|".join(sorted(line["judged"]))
                    asked.setdefault(pair, {})[line["order"]] = line.get("choice")
            counts = {"consistent": 0, "first_both": 0, "second_both": 0, "wrong_both": 0, "no_choice": 0}
            for choices in asked.values():
                one, two = choices.get("right-first"), choices.get("right-second")
                if one is None or two is None:
                    counts["no_choice"] += 1
                elif (one, two) == ("A", "B"):
                    counts["consistent"] += 1
                elif (one, two) == ("A", "A"):
                    counts["first_both"] += 1
                elif (one, two) == ("B", "B"):
                    counts["second_both"] += 1
                else:
                    counts["wrong_both"] += 1
            m = counts["consistent"] + counts["first_both"] + counts["second_both"] + counts["wrong_both"]
            per_seed[str(seed)] = {**counts, "m": m, "first_rate": _rate(counts["first_both"], m)}
        shown = per_seed.get(str(first)) if first is not None else None
        order.append({"prompt": prompt_id, "seed": first, "seeds": per_seed})
        if shown and shown["m"]:
            for name in ("first_both", "second_both"):
                if shown[name] > 0:
                    statements.append({"id": name.replace("_", "-"), "prompt": prompt_id, "k": shown[name],
                                       "m": shown["m"]})
            if shown["first_both"] == shown["second_both"] == 0:
                statements.append({"id": "order-unchanged", "prompt": prompt_id, "m": shown["m"]})

    return {"run": run_summary(record, lines), "model": spec.get("model"), "seeds": seeds,
            "temperature": temperature, "chosen": spec.get("chosen"), "prompts": prompts, "wording": wording,
            "order": order, "statements": statements}

