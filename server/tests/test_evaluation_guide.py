"""The evaluation guide's figures (lab-asr.1), tied to the lab's code and to what was measured.

`docs/concepts/evaluation.md` quotes the design's one measurement (the scorer table the Score
step shows, `SPIKE` in `web/src/features/evaluation/evaluationWords.ts`), the shipped set and
the lab's bounds, and figures the statistics module computes. Every number in its prose (code
blocks, code spans, link targets and model names left out) must be one of those: a whole
number exactly, a decimal within half a unit of its last written place of a value the code
computes or the known-values file holds (the known values carry their own `tolerance`, added
to that bound, since they are given to four places). And the sentences that carry the figures
are rebuilt here from the code, so a figure changed in one fails even where the new number
occurs elsewhere.

No sentence may claim a measured pass rate of the lesson's prompts or a measured judge
leniency: neither has been recorded with a real model.
"""

import json
import math
import re
from fractions import Fraction
from pathlib import Path

from modellab.evaluation import cases, judge, plan, report, runner, stats

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "evaluation.md"
WORDS = REPO / "web" / "src" / "features" / "evaluation" / "evaluationWords.ts"
KNOWN = REPO / "server" / "modellab" / "evaluation" / "known_values.json"
GARDEN = REPO / "server" / "modellab" / "evaluation" / "fixtures" / "garden.json"
MODELS = ("qwen3:0.6b", "qwen3:1.7b")


def _spike() -> dict:
    """The spike as the page shows it, read from `evaluationWords.ts`."""
    source = WORDS.read_text(encoding="utf-8")
    block = source[source.index("export const SPIKE = {"):source.index("} as const;")]
    rows = [dict(model=m, prompt=p, strict=int(a), tolerant=int(b), anywhere=int(c), calls=int(n)) for m, p, a, b, c, n in
            re.findall(r'model: "([^"]+)", prompt: "([^"]+)", strict: (\d+), tolerant: (\d+), anywhere: (\d+), calls: (\d+)',
                       block)]
    assert len(rows) == 4
    return {"when": re.search(r'when: "([^"]+)"', block).group(1), "rows": rows}


def _known() -> dict:
    return json.loads(KNOWN.read_text(encoding="utf-8"))


def _garden() -> dict:
    return json.loads(GARDEN.read_text(encoding="utf-8"))


def _prose(text: str) -> str:
    """The guide without fenced blocks, code spans, link targets and model names."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    for name in MODELS:
        text = text.replace(name, " ")
    return text.replace("SHA-256", "SHA").replace("2×2", " ")


def _flat() -> str:
    return " ".join(GUIDE.read_text(encoding="utf-8").split())


def _walk(value, out: list[float]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk(item, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out.append(float(value))


def _computed() -> list[float]:
    """Decimals the guide may quote, as the lab's code computes them."""
    values: list[float] = []
    for k, n in ((21, 40), (5, 5), (3, 5)):
        values += [*stats.wilson(k, n), k / n, 100 * k / n]
    for only_a, only_b, n in ((4, 0, 40), (9, 0, 40), (5, 0, 5)):
        found = stats.paired_counts(n - only_a - only_b, only_a, only_b, 0)
        values += [found.difference, found.low, found.high, found.p_exact]
    values.append(stats.mcnemar_exact(16, 0))
    values += [stats.wilson_width(0.5, n) for n in (20, 100, 400)]
    values += [0.5, 0.6, 0.7, 0.8, 0.1, 0.9, 0.05, 0.95, plan.TEMPERATURES[2]]
    return values


def _allowed_whole() -> set[int]:
    garden, spike = _garden(), _spike()
    shipped = garden["shipped"]
    whole = {shipped["tuning"]["count"], shipped["held_out"]["count"], shipped["tuning"]["seed"], shipped["held_out"]["seed"],
             len(garden["prompts"]), len(garden["judge_prompts"]),
             plan.MAX_CALLS, plan.MAX_MODELS, plan.MAX_SEEDS, cases.MAX_CASES, cases.MAX_PROMPTS,
             runner.CALL_SECONDS, runner.FAILURES_IN_A_ROW, judge.MAX_REPLIES, judge.MAX_PAIRS, *judge.SEEDS,
             stats.MIN_N, stats.DRAWS, stats.RUNS, stats.BOOTSTRAP_MIN_CASES, stats.SPLIT_MIN_CASES,
             stats.cases_needed(0.5, 0.6), stats.cases_needed(0.5, 0.7), *report.WIDTH_POINTS,
             95, 100, 28, 2026, 16, 21, 40,  # a 95% interval, "95 in 100"; the spike's date; 16 disagreements; 21 of 40
             len(spike["rows"]) // 2,  # two prompts, two models, two seeds
             }
    whole |= {value for row in spike["rows"] for value in (row["strict"], row["tolerant"], row["anywhere"], row["calls"])}
    whole |= {spike["rows"][0]["calls"] // 2}  # the spike's 20 problems: 40 replies a row at two seeds
    whole |= {3, 4, 5, 9, 10, 15, 20}  # the worked tables' counts, the leaky prompt's three cases, step numbers
    whole |= {1, 2}
    whole |= {58}  # "Answer: 58", the scorer rules' own example (SCORER_RULES in evaluationWords.ts)
    return whole


def _places(number: str) -> int:
    return len(number.split(".")[1]) if "." in number else 0


def test_every_number_in_the_guide_is_measured_shipped_or_computed_by_the_code():
    text = _prose(GUIDE.read_text(encoding="utf-8"))
    known = _known()
    tolerance = known["tolerance"]
    decimals: list[float] = []
    _walk({key: value for key, value in known.items() if key not in ("about", "v")}, decimals)
    computed = _computed()
    whole = _allowed_whole()
    stray = []
    for number in sorted(set(re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text))):
        number = number.rstrip(",")
        if "." not in number:
            if int(number.replace(",", "")) not in whole:
                stray.append(number)
            continue
        value, bound = float(number), 0.5 * 10 ** -_places(number)
        # A rounded figure is within half a unit of its last place of the value it rounds; a
        # known value is itself given to four places, so its file's tolerance is added.
        if not (any(abs(value - c) <= bound + 1e-12 for c in computed)
                or any(abs(value - k) <= bound + tolerance for k in decimals)):
            stray.append(number)
    assert stray == [], stray


def test_the_guide_leads_with_the_one_measurement_and_says_what_was_not_measured():
    text, spike = _flat(), _spike()
    lead = text.index("## What was measured, and what was not")
    assert lead < text.index("## The idea")
    assert f"on {spike['when']}, on the owner's Mac while it was very busy" in text
    for row in spike["rows"]:
        calls = row["calls"]
        assert (f"| {row['model']} | {row['prompt']} | {row['strict']} of {calls} | {row['tolerant']} of {calls} | "
                f"{row['anywhere']} of {calls} |") in text, row
    short = next(r for r in spike["rows"] if r["model"] == "qwen3:1.7b" and r["prompt"] == "short")
    assert (f"The same {short['calls']} replies of qwen3:1.7b with the short prompt pass {short['strict']}, "
            f"{short['tolerant']} or {short['anywhere']} times") in text
    assert "have not been recorded yet, so this guide gives no pass rate of the lesson's prompts" in text
    body = text[:text.index("## Common misunderstandings")].lower()
    for claim in (r"the judges? (was|were|is|are) lenient", r"called \d+ of \d+ wrong", r"\bsignificant(ly)? better\b"):
        assert not re.search(claim, body), claim


def _two(value: float) -> str:
    return f"{value:.2f}".replace("-", "−")


def _close(written: str, value: float, places: int) -> bool:
    """Whether a figure written to `places` decimals rounds `value` (within half a unit of that place)."""
    return abs(float(written.replace("−", "-")) - value) <= 0.5 * 10 ** -places + 1e-12


def test_the_intervals_in_prose_are_the_codes():
    text = _flat()
    low, high = stats.wilson(21, 40)
    found = re.search(r"for 21 of 40 it is (\d\.\d\d) to (\d\.\d\d)", text)
    assert found and _close(found[1], low, 2) and _close(found[2], high, 2)
    for k in (5, 3):
        low, high = stats.wilson(k, 5)
        found = re.search(rf"{k} of 5 gives (\d\.\d\d) to (\d\.\d\d)", text)
        assert found and _close(found[1], low, 2) and _close(found[2], high, 2), k
    coverage = {(row["n"], row["low"]): row["least"] for row in _known()["wilson_least_coverage"]}
    found = re.search(r"least share over every pass rate is (\d\.\d+) at 5 cases and (\d\.\d+) at 20 and 40; for pass "
                      r"rates between 0\.1 and 0\.9 it is (\d\.\d+) at 5 cases, (\d\.\d+) at 20 and (\d\.\d+) at 40", text)
    assert found
    tolerance = _known()["tolerance"]
    for written, key in zip(found.groups(), ((5, 0.0), (20, 0.0), (5, 0.1), (20, 0.1), (40, 0.1)), strict=False):
        assert abs(float(written) - coverage[key]) <= 0.0005 + tolerance, key
    assert abs(float(found[2]) - coverage[(40, 0.0)]) <= 0.0005 + tolerance
    # A fresh exact sum agrees with the known values at the places written (the module's own function).
    assert abs(stats.wilson_least_coverage(20) - coverage[(20, 0.0)]) <= tolerance


def test_the_paired_figures_in_prose_are_the_codes():
    text = _flat()
    exact = stats.mcnemar_exact(16, 0)
    assert exact == float(2 * Fraction(1, 2 ** 16))
    found = re.search(r"For 16 disagreements all one way it is (0\.0+\d)", text)
    assert found and _close(found[1], exact, _places(found[1]))
    for only_a, n, words in ((4, 40, "so it cannot tell"), (9, 40, "so A was right more often"), (5, 5, "the edge")):
        result = stats.paired_counts(n - only_a, only_a, 0, 0)
        if only_a == 4:
            pattern = (r"4 against 0 disagreements gives a difference of (\d\.\d\d), interval (−?\d\.\d\d) to (\d\.\d\d) and "
                       r"p (\d\.\d+), so it cannot tell")
            found = re.search(pattern, text)
            assert found and _close(found[1], result.difference, 2)
            assert _close(found[2], result.low, 2) and _close(found[3], result.high, 2)
            assert _close(found[4], result.p_exact, _places(found[4])) and result.verdict == "cannot-tell"
        elif only_a == 9:
            found = re.search(r"9 against 0 gives (\d\.\d\d) to (\d\.\d\d) and p (\d\.\d+), so A was right more often", text)
            assert found and _close(found[1], result.low, 2) and _close(found[2], result.high, 2)
            assert _close(found[3], result.p_exact, _places(found[3])) and result.verdict == "a-more"
        else:
            found = re.search(r"5 against 0 gives (\d\.\d\d) to (\d\.\d\d) with p (\d\.\d+): the edge", text)
            assert found and _close(found[1], result.low, 2) and _close(found[2], result.high, 2)
            assert _close(found[3], result.p_exact, _places(found[3])) and result.verdict == "edge"
        assert words in text


def test_how_many_cases_in_prose_is_the_codes():
    text = _flat()
    found = re.search(r"its width is (\d\.\d\d) at 20 cases, (\d\.\d\d) at 100 and (\d\.\d\d) at 400", text)
    assert found
    for written, n in zip(found.groups(), (20, 100, 400), strict=True):
        assert _close(written, stats.wilson_width(0.5, n), 2), n
    assert f"needs {stats.cases_needed(0.5, 0.6)} cases per setting; 0.5 from 0.7 needs {stats.cases_needed(0.5, 0.7)}" in text
    assert f"{stats.RUNS:,} draws at each size" in text and f"{stats.DRAWS:,} times (seeded)" in text


def test_the_set_the_bounds_and_the_first_look_in_prose_are_the_codes():
    text, garden = _flat(), _garden()
    shipped = garden["shipped"]
    assert (f"It has {shipped['tuning']['count']} **tuning cases** (generator seed {shipped['tuning']['seed']})") in text
    assert f"and {shipped['held_out']['count']} **held-out cases** (generator seed {shipped['held_out']['seed']})" in text
    assert (f"A run is at most {plan.MAX_CALLS:,} calls, sent one at a time: at most {plan.MAX_MODELS} models, "
            f"{cases.MAX_PROMPTS} prompts, {plan.MAX_SEEDS} seeds and {cases.MAX_CASES} cases") in text
    assert f"a time limit of {runner.CALL_SECONDS} seconds; {runner.FAILURES_IN_A_ROW} sent calls in a row" in text
    assert f"At most {judge.MAX_REPLIES} replies and {judge.MAX_PAIRS} pairs are judged in a run" in text
    assert f"seeds {judge.SEEDS[0]} and {judge.SEEDS[1]}" in text
    assert f"Fewer than {stats.MIN_N} cases or seeds: the counts only" in text
    assert f"It is not drawn below {stats.BOOTSTRAP_MIN_CASES} cases" in text
    assert f"at least {stats.SPLIT_MIN_CASES} complete cases" in text
    assert "the first 10 tuning cases with prompt `template`, seed 1, one model, 10 calls" in text
    assert any(p["id"] == "template" for p in garden["prompts"])
    leaky = next(p for p in garden["prompts"] if p["id"] == "leaky")
    assert len(leaky["examples_from_tuning"]) == 3 and "carries three tuning cases as worked examples" in text
    assert math.isclose(21 / 40 * 100, 52.5) and "21 of 40, so it is right 52.5% of the time" in text
