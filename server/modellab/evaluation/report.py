"""Everything the evaluation page shows, computed from saved results, so the page and an
evidence file made from the same results cannot disagree.

Every statistic comes from `evaluation/stats.py`, and each `Rate` and `Paired` is sent as
the server made it, with `shown` and `reason` (or `verdict`) for the page to word. The page
chooses a sentence only from those fields and from the `statements` below; nothing here is
a sentence.

**Units.** A setting is a model, a prompt and a temperature. Its calls at several seeds of
one case are not independent, so every interval over cases takes **one outcome per case**:
the setting's first seed (its smallest), said beside it. All seeds together appear only in
the case bootstrap (each case drawn with all its seeds) and the variance split, which are
pictures and never choose a sentence.

**Finished cases.** The cases every setting has scored at its first seed. A stopped run's
figures are on those cases only, and `runs[].held` says how many of the planned calls the
run holds.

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

from dataclasses import asdict
from itertools import combinations

from . import stats

NUMBER_SCORERS = ("strict", "tolerant", "anywhere")
OUTCOMES = ("right", "wrong-answer", "no-answer")
WIDTH_POINTS = (5, 10, 20, 40, 100, 200, 400)
POWER_POINTS = (10, 20, 40, 60, 100, 200, 400)


def setting_id(model: str, prompt: str, temperature) -> str:
    """A setting's id: its model, prompt and temperature."""
    return f"{model}|{prompt}|{temperature:g}"


def _rate(k: int, n: int, unit: str = "cases") -> dict:
    return asdict(stats.rate(k, n, unit=unit))


def _outcome(line: dict, scorer: str) -> str | None:
    scores = line.get("scores") or {}
    found = scores.get(scorer)
    if found is None and scorer in NUMBER_SCORERS:
        found = scores.get("exact-text")
    return found


def _merge(runs) -> list[dict]:
    """The scoring lines of the runs, each with its run's temperature; for a call in several
    runs, the later run's line wins unless it did not end `ok` and an earlier one did."""
    calls: dict[tuple, dict] = {}
    for record, lines in runs:
        temperature = (record.get("spec") or {}).get("temperature")
        for line in lines:
            if line.get("kind") != "score":
                continue
            line = {**line, "temperature": temperature}
            name = (line.get("model"), line.get("prompt"), temperature, line.get("case"), line.get("seed"))
            if line.get("ended") == "ok" or name not in calls:
                calls[name] = line
    return list(calls.values())


def _run_summary(record: dict, lines: list[dict]) -> dict:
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
            "temperature": (record.get("spec") or {}).get("temperature"), "error": record.get("error")}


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


def score_report(case_set: dict, runs, *, scorer: str = "tolerant", focus=(), simulations: bool = True) -> dict:
    """Every figure of the page's sections 2 to 6 and 8 for the scoring runs given.

    `runs` is a list of (record, results lines); a call in several runs is counted once.
    `focus` names up to two setting ids for the resampling pictures and their pair."""
    if scorer not in NUMBER_SCORERS + ("exact-text",):
        raise ValueError(f"the scorer is one of {', '.join(NUMBER_SCORERS)} or exact-text, not {scorer!r}")
    runs = list(runs)
    lines = _merge(runs)
    cases_by_id = {c["id"]: c for c in case_set.get("cases") or [] if isinstance(c, dict)}
    prompts = {p["id"]: p for p in case_set.get("prompts") or [] if isinstance(p, dict)}
    by_question = {c["question"].strip(): c["id"] for c in cases_by_id.values()}

    grouped: dict[str, list[dict]] = {}
    for line in lines:
        grouped.setdefault(setting_id(line["model"], line["prompt"], line["temperature"] or 0), []).append(line)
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
    finished = set.intersection(*(set(at_first[s]) for s in settings_order)) if settings_order else set()
    planned_cases = {c for record, _ in runs for c in record.get("case_ids") or []}

    settings = []
    for s in settings_order:
        model, prompt_id, _ = s.split("|")
        sample = grouped[s][0]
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
        for part in ("tuning", "held-out"):
            chosen = {c: v for c, v in at_first[s].items() if cases_by_id.get(c, {}).get("part") == part}
            parts[part] = _rate(sum(chosen.values()), len(chosen))
        complete = [list(seeds.values()) for c, seeds in sorted(over_seeds[s].items())]
        split = stats.variance_split(complete)
        same, compared = _repeats(grouped[s])
        rate = _rate(sum(first.values()), len(first))
        entry = {
            "id": s, "model": model, "prompt": prompt_id, "temperature": sample["temperature"],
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
        settings.append(entry)

    pairs = []
    for a, b in combinations(settings_order, 2):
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
            both = sorted(set(over_seeds[a]) & set(over_seeds[b]))
            shares = stats.paired_bootstrap([list(over_seeds[a][c].values()) for c in both],
                                            [list(over_seeds[b][c].values()) for c in both]) if both else None
            pair["shares"] = ({"difference": shares[0], "low": shares[1], "high": shares[2], "cases": len(both)}
                              if shares is not None else {"shown": False, "reason": "too-few", "cases": len(both)})
        pairs.append(pair)

    optimism = []
    for model in sorted({s.split("|")[0] for s in settings_order}):
        mine = [s for s in settings_order if s.split("|")[0] == model]
        n = len(finished)
        rates = [sum(at_first[s][c] for c in finished) / n for s in mine] if n else []
        entry = {"model": model, "prompts": len(mine), "cases": n,
                 "mean_rate": sum(rates) / len(rates) if rates else None, "optimism": None,
                 "shown": len(mine) > 1 and n > 0}
        if entry["shown"] and simulations:
            entry["optimism"] = stats.optimism(len(mine), n, entry["mean_rate"])
            entry["draws"] = stats.DRAWS
        optimism.append(entry)

    held_out = []
    for entry in settings:
        tuning, held = entry["parts"]["tuning"], entry["parts"]["held-out"]
        if tuning["n"] and held["n"]:
            held_out.append({"setting": entry["id"], "tuning": tuning, "held_out": held,
                             "difference": _unpaired(tuning["k"], tuning["n"], held["k"], held["n"])})

    return {"scorer": scorer, "text_scorer": "exact-text",
            "runs": [_run_summary(record, lines) for record, lines in runs],
            "finished": {"cases": len(finished), "planned": len(planned_cases)},
            "settings": settings, "pairs": pairs, "optimism": optimism, "held_out": held_out}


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
        prompts.append({"id": prompt_id, "inverted": bool(by_prompt.get(prompt_id, {}).get("inverted")),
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

    return {"run": _run_summary(record, lines), "model": spec.get("model"), "seeds": seeds,
            "temperature": temperature, "chosen": spec.get("chosen"), "prompts": prompts, "wording": wording,
            "order": order, "statements": statements}

