"""The evaluation lesson's report (`evaluation/report.py`): every figure from `stats.py`.

Phase 2 of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: one outcome per
case in every interval (no figure counts the calls of one case as independent); the
finished cases of a stopped run; `shown` and `reason` carried through; the judge's tables,
agreement, self-agreement, wording and order counts, and a statement only when the run's
own counts show the effect.
"""

import hashlib
import time
from dataclasses import asdict

import httpx
import pytest

from fakes.ollama import FakeOllama
from modellab.evaluation import report, stats
from modellab.evaluation.cases import garden, shipped_set
from modellab.evaluation.runner import EvaluationLab

SET = shipped_set("2026-12-28T00:00:00Z")
TUNING = [c["id"] for c in SET["cases"] if c["part"] == "tuning"]
HELD = [c["id"] for c in SET["cases"] if c["part"] == "held-out"]
JUDGE_PROMPTS = garden()["judge_prompts"]


def line(model, prompt, case, seed, tolerant, *, strict=None, ended="ok", source="sent", sha=None, n=0):
    scores = {"strict": strict or tolerant, "tolerant": tolerant, "anywhere": "right", "exact-text": None}
    found = {"n": n, "kind": "score", "case": case, "prompt": prompt, "model": model, "seed": seed,
             "key": hashlib.sha256(f"{model}{prompt}{case}{seed}".encode()).hexdigest(), "source": source,
             "ended": ended, "reply_sha256": sha or hashlib.sha256(f"{case}{seed}{prompt}".encode()).hexdigest(),
             "cut_off": False, "other_ollama_work": []}
    if ended == "ok":
        found["scores"] = scores
    return found


def run(lines, *, calls=None, cases=None, temperature=0.7, state="complete", kind="score"):
    record = {"id": "r-20261228-000000000-abcdef", "kind": kind, "state": state,
              "calls": calls if calls is not None else len(lines), "spec": {"temperature": temperature},
              "case_ids": cases if cases is not None else sorted({x["case"] for x in lines}),
              "load_start": {"load_1m": 2.0, "cores": 12}, "load_end": {"load_1m": 3.0, "cores": 12}}
    return record, lines


def outcome(right: bool) -> str:
    return "right" if right else "wrong-answer"


def two_settings(a_right, b_right, cases=TUNING, seeds=(1,)):
    lines = []
    for seed in seeds:
        for i, case in enumerate(cases):
            lines.append(line("m", "a", case, seed, outcome(a_right(i, seed))))
            lines.append(line("m", "b", case, seed, outcome(b_right(i, seed))))
    return lines


def test_the_paired_comparison_is_the_known_value_and_its_verdict():
    # 40 cases: both right on 10, only A on 9, only B on none, both wrong on 21.
    lines = two_settings(lambda i, s: i < 19, lambda i, s: i < 10)
    found = report.score_report(SET, [run(lines)])
    (pair,) = found["pairs"]
    assert pair["a"] == "m|a|0.7" and pair["b"] == "m|b|0.7" and pair["cases"] == 40
    assert pair["paired"] == asdict(stats.paired_counts(10, 9, 0, 21))
    assert pair["paired"]["verdict"] == "a-more"
    assert pair["paired"]["low"] == pytest.approx(0.0737, abs=5e-5)
    assert pair["paired"]["high"] == pytest.approx(0.3548, abs=5e-5)
    assert pair["unpaired"]["method"] == "newcombe" and pair["unpaired"]["shown"] is True
    rates = {s["id"]: s["rate"] for s in found["settings"]}
    assert rates["m|a|0.7"] == asdict(stats.rate(19, 40)) and rates["m|b|0.7"]["k"] == 10
    assert "coin" not in pair and "bootstrap" not in found["settings"][0]  # not in focus


def test_no_figure_counts_the_calls_of_one_case_as_independent():
    lines = two_settings(lambda i, s: (i + s) % 3 == 0, lambda i, s: i % 2 == 0, seeds=(1, 2, 3))
    found = report.score_report(SET, [run(lines)], focus=("m|a|0.7", "m|b|0.7"))
    for setting in found["settings"]:
        assert setting["calls"] == 120 and setting["seeds"] == [1, 2, 3] and setting["first_seed"] == 1
        assert setting["rate"]["n"] == 40 and setting["rate"]["unit"] == "cases"  # cases, not 120 calls
        assert setting["parts"]["tuning"]["n"] == 40
        assert setting["bootstrap"]["cases"] == 40  # cases resampled, each with all its seeds
        assert setting["variance"]["cases"] == 40 and setting["variance"]["seeds"] == 3
    assert found["pairs"][0]["paired"]["n"] == 40
    assert found["pairs"][0]["shares"]["cases"] == 40


def test_a_stopped_run_reports_its_finished_cases_and_how_much_of_the_plan_it_holds():
    lines = two_settings(lambda i, s: True, lambda i, s: i % 2 == 0)
    lines = lines[:61]  # stopped after 61 of 80 calls: 30 cases finished, the 31st half done
    lines.append(line("m", "b", TUNING[30], 1, None, ended="timed_out"))
    found = report.score_report(SET, [run(lines, calls=80, cases=TUNING, state="stopped")])
    assert found["finished"] == {"cases": 30, "planned": 40}
    (summary,) = found["runs"]
    assert summary["calls"] == 80 and summary["held"] == 62 and summary["scored"] == 61
    assert summary["state"] == "stopped" and summary["not_ok"] == [
        {"n": 0, "case": TUNING[30], "prompt": "b", "model": "m", "seed": 1, "ended": "timed_out"}]
    rates = {s["id"]: s["rate"] for s in found["settings"]}
    assert rates["m|a|0.7"]["n"] == 30 and rates["m|b|0.7"]["n"] == 30  # the finished cases only
    assert found["pairs"][0]["cases"] == 30


def test_the_rule_for_no_interval_is_carried_through():
    lines = two_settings(lambda i, s: True, lambda i, s: False, cases=TUNING[:4])
    found = report.score_report(SET, [run(lines)])
    rate = found["settings"][0]["rate"]
    assert rate["shown"] is False and rate["reason"] == "too-few" and rate["low"] is None
    pair = found["pairs"][0]
    assert pair["paired"]["verdict"] == "too-few" and pair["paired"]["p_exact"] is None
    assert pair["unpaired"]["shown"] is False and pair["unpaired"]["reason"] == "too-few"
    nothing = report.score_report(SET, [run([line("m", "a", TUNING[0], 1, None, ended="timed_out")])])
    assert nothing["settings"][0]["rate"]["reason"] == "nothing-scored"
    assert nothing["finished"]["cases"] == 0


def test_the_scorer_table_counts_every_scorer_and_lists_where_strict_and_tolerant_disagree():
    lines = [line("m", "template", case, 1, "right", strict="no-answer") for case in TUNING[:3]]
    lines += [line("m", "template", case, 1, "wrong-answer") for case in TUNING[3:5]]
    (setting,) = report.score_report(SET, [run(lines)])["settings"]
    assert setting["scorers"]["strict"] == {"right": 0, "wrong-answer": 2, "no-answer": 3}
    assert setting["scorers"]["tolerant"] == {"right": 3, "wrong-answer": 2, "no-answer": 0}
    assert setting["scorers"]["anywhere"]["right"] == 5
    assert [d["case"] for d in setting["disagreements"]] == TUNING[:3]
    strict = report.score_report(SET, [run(lines)], scorer="strict")["settings"][0]["rate"]
    assert strict["k"] == 0 and strict["n"] == 5
    with pytest.raises(ValueError):
        report.score_report(SET, [run(lines)], scorer="judge")


def test_the_variance_split_is_the_known_value():
    shares = [[1, 1], [0, 0], [1, 0], [1, 1], [0, 1]]
    lines = [line("m", "a", TUNING[i], seed, outcome(bool(shares[i][j])))
             for i in range(5) for j, seed in enumerate((1, 2))]
    split = report.score_report(SET, [run(lines)])["settings"][0]["variance"]
    assert split["between"] == pytest.approx(0.14) and split["within"] == pytest.approx(0.10)
    assert split["run_to_run"] == pytest.approx(0.20) and split["case_to_case"] == pytest.approx(0.04)
    assert split["shown"] is False and split["reason"] == "too-few"  # 5 complete cases: counts only


def test_focus_draws_the_resampling_pictures_deterministically():
    lines = two_settings(lambda i, s: i % 3 != 0, lambda i, s: i % 2 == 0, seeds=(1, 2))
    focus = ("m|a|0.7", "m|b|0.7")
    one = report.score_report(SET, [run(lines)], focus=focus)
    two = report.score_report(SET, [run(lines)], focus=focus)
    assert one == two
    boot = one["settings"][0]["bootstrap"]
    assert boot["draws"] == 2000 and len(boot["rates"]) == 2000 and boot["rates"] == sorted(boot["rates"])
    cases = [[(i % 3 != 0)] * 2 for i in range(40)]
    assert (boot["low"], boot["high"]) == stats.bootstrap_rate(cases)
    pair = one["pairs"][0]
    p = pair["paired"]
    assert pair["coin"] == stats.coin_simulation(p["only_a"], p["only_b"])
    assert [x["cases"] for x in pair["power"]] == list(report.POWER_POINTS)
    assert pair["power"][2]["share"] == stats.paired_power(p["both_right"], p["only_a"], p["only_b"],
                                                           p["both_wrong"], 40)
    few = report.score_report(SET, [run(two_settings(lambda i, s: True, lambda i, s: True, cases=TUNING[:6]))],
                              focus=focus)
    assert few["settings"][0]["bootstrap"] == {"shown": False, "reason": "too-few", "cases": 6}
    assert few["pairs"][0]["power"] is None


def test_the_leak_table_shows_the_leaky_prompt_with_and_without_the_cases_it_copies():
    lines = [line("m", "leaky", case, 1, outcome(i < 3 or i % 2 == 0)) for i, case in enumerate(TUNING)]
    (setting,) = report.score_report(SET, [run(lines)])["settings"]
    leak = setting["leak"]
    assert leak["copied"] == ["t001", "t002", "t003"]
    assert leak["copied_right"] == 3 and leak["copied_scored"] == 3
    assert leak["with"]["n"] == 40 and leak["without"]["n"] == 37
    assert leak["with"]["k"] == leak["without"]["k"] + 3
    plain = report.score_report(SET, [run([line("m", "steps", TUNING[0], 1, "right")])])["settings"][0]
    assert plain["leak"] is None


def test_the_held_out_check_gets_its_unpaired_interval():
    lines = [line("m", "steps", case, 1, outcome(i % 4 != 0)) for i, case in enumerate(TUNING)]
    lines += [line("m", "steps", case, 1, outcome(i % 2 == 0)) for i, case in enumerate(HELD)]
    (check,) = report.score_report(SET, [run(lines)])["held_out"]
    assert check["tuning"]["k"] == 30 and check["tuning"]["n"] == 40
    assert check["held_out"]["k"] == 50 and check["held_out"]["n"] == 100
    d, low, high = stats.newcombe(30, 40, 50, 100)
    assert check["difference"] == {"difference": d, "low": low, "high": high, "shown": True, "reason": None,
                                   "excludes_zero": low > 0 or high < 0, "method": "newcombe"}


def test_the_optimism_of_choosing_the_best_is_simulated_for_the_runs_own_k_and_n():
    lines = [line("m", p, case, 1, outcome((i + j) % 2 == 0))
             for j, p in enumerate(("template", "steps", "example-line")) for i, case in enumerate(TUNING)]
    (entry,) = report.score_report(SET, [run(lines)])["optimism"]
    assert entry["prompts"] == 3 and entry["cases"] == 40 and entry["shown"] is True
    assert entry["optimism"] == stats.optimism(3, 40, entry["mean_rate"]) and entry["draws"] == 2000
    quick = report.score_report(SET, [run(lines)], simulations=False)["optimism"][0]
    assert quick["optimism"] is None and quick["shown"] is True
    one = report.score_report(SET, [run(lines[:40])])["optimism"][0]
    assert one["shown"] is False and one["optimism"] is None


def test_repeats_count_cases_whose_reply_bytes_were_the_same_at_every_seed():
    lines = [line("m", "a", TUNING[0], 1, "right", sha="x"), line("m", "a", TUNING[0], 2, "right", sha="x"),
             line("m", "a", TUNING[1], 1, "right", sha="y"), line("m", "a", TUNING[1], 2, "right", sha="z")]
    (setting,) = report.score_report(SET, [run(lines, temperature=0)])["settings"]
    assert setting["repeats"] == {"cases": 2, "identical": 1}
    assert setting["temperature"] == 0 and setting["id"] == "m|a|0"


def test_a_call_in_two_runs_is_counted_once():
    first = two_settings(lambda i, s: True, lambda i, s: False)[:20]
    resumed = two_settings(lambda i, s: True, lambda i, s: False)
    found = report.score_report(SET, [run(first, state="stopped"), run(resumed)])
    assert all(s["calls"] == 40 for s in found["settings"])


def test_the_report_from_a_real_run_against_the_fake(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")

    def script(body):
        content = body["messages"][-1]["content"]
        expected = next(c["expected"] for c in SET["cases"] if c["question"] == content)
        return {"message": {"role": "assistant", "content": f"Answer: <{expected}>"}, "done": True,
                "done_reason": "stop", "eval_count": 5}

    lab = EvaluationLab(tmp_path.resolve(), transport=httpx.MockTransport(FakeOllama(script=script)))
    record = lab.start(SET, {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template"],
                             "seeds": [1], "temperature": 0.7, "cases": "tuning", "first": 8})
    lab.wait(30)
    found = report.score_report(SET, [(lab.run(record["id"]), lab.results(record["id"]))])
    (setting,) = found["settings"]
    assert setting["scorers"]["strict"]["no-answer"] == 8 and setting["scorers"]["tolerant"]["right"] == 8
    assert setting["rate"]["k"] == 8 and setting["rate"]["n"] == 8 and setting["rate"]["shown"] is True
    assert found["runs"][0]["sent"] == 8


# ---- the judge ----


def jline(prompt, judged, seed, code, verdict=None, *, order=None, choice=None):
    found = {"kind": "judge", "case": "t001", "prompt": prompt, "model": "j", "seed": seed, "ended": "ok",
             "judged": judged, "code": code, "order": order, "source": "sent"}
    if order is None:
        found["verdict"] = verdict
    else:
        found["choice"] = choice
    return found


def judge_record(seeds=(1, 2)):
    return {"id": "r-20261228-000000001-abcdef", "kind": "judge", "state": "complete", "calls": 0,
            "spec": {"seeds": list(seeds), "temperature": 0.7, "model": "j"}}


def spike_lines():
    """The spike's 1.7b with-reference table: code right 20 YES; code not right 12 YES, 6 NO, 2 none.
    At seed 2 four verdicts change. wrong-wording: YES (read "wrong") to all 40."""
    lines = []
    for i in range(40):
        code = "right" if i < 20 else "wrong-answer"
        first = "right" if i < 32 else "wrong-answer" if i < 38 else "no-verdict"
        second = first if i not in (0, 1, 20, 21) else ("wrong-answer" if first == "right" else "right")
        lines.append(jline("with-reference", f"k{i}", 1, code, first))
        lines.append(jline("with-reference", f"k{i}", 2, code, second))
        lines.append(jline("wrong-wording", f"k{i}", 1, code, "wrong-answer"))
    return lines


def test_the_judge_tables_agreement_and_kappa_are_the_known_values():
    found = report.judge_report(judge_record(), spike_lines(), JUDGE_PROMPTS)
    prompt = next(p for p in found["prompts"] if p["id"] == "with-reference")
    assert prompt["tables"]["1"] == {"code_right": {"right": 20, "wrong-answer": 0, "no-verdict": 0},
                                     "code_not_right": {"right": 12, "wrong-answer": 6, "no-verdict": 2}}
    agreement = prompt["agreement"]
    assert (agreement["a"], agreement["b"], agreement["c"], agreement["d"]) == (20, 0, 12, 6)
    assert agreement["observed"] == pytest.approx(0.684, abs=5e-4)
    assert agreement["kappa"] == pytest.approx(0.345, abs=5e-4)
    assert agreement["no_verdict"] == 2 and agreement["sample"] == "balanced"
    assert agreement["observed_rate"] == asdict(stats.rate(26, 38))
    assert prompt["lenient"] == {"k": 12, "m": 18, "rate": asdict(stats.rate(12, 18))}


def test_each_judge_statement_appears_because_the_runs_counts_show_it():
    found = report.judge_report(judge_record(), spike_lines(), JUDGE_PROMPTS)
    by_id = {s["id"]: s for s in found["statements"]}
    assert by_id["lenient"] == {"id": "lenient", "prompt": "with-reference", "k": 12, "m": 18}
    assert by_id["self-disagreement"]["k"] == 4 and by_id["self-disagreement"]["temperature"] == 0.7
    prompt = next(p for p in found["prompts"] if p["id"] == "with-reference")
    assert prompt["self_agreement"]["same"] + prompt["self_agreement"]["different"] == 38
    (wording,) = found["wording"]
    assert (wording["plain"], wording["inverted"]) == ("with-reference", "wrong-wording")
    # with-reference said right on 32 and wrong on 6; "wrong?" was YES on all, so 32 did not turn round.
    assert wording["not_turned"] == 32 and wording["consistent"] == 6 and wording["m"] == 38
    assert by_id["wording-not-turned"]["k"] == 32
    # The wrong-wording prompt is lenient in no reply and calls every right reply wrong: no lenient statement.
    assert [s["prompt"] for s in found["statements"] if s["id"] == "lenient"] == ["with-reference"]


def test_a_judge_that_agrees_with_the_code_and_itself_gets_no_statement():
    lines = []
    for i in range(20):
        code = "right" if i < 10 else "wrong-answer"
        for seed in (1, 2):
            lines.append(jline("with-reference", f"k{i}", seed, code, code))
            lines.append(jline("wrong-wording", f"k{i}", seed, code, code))
    for p in range(5):
        for seed in (1, 2):
            lines.append(jline("pair", [f"r{p}", f"w{p}"], seed, None, order="right-first", choice="A"))
            lines.append(jline("pair", [f"w{p}", f"r{p}"], seed, None, order="right-second", choice="B"))
    found = report.judge_report(judge_record(), lines, JUDGE_PROMPTS)
    assert [s["id"] for s in found["statements"]] == ["order-unchanged"]
    assert found["order"][0]["seeds"]["1"]["consistent"] == 5
    assert found["prompts"][0]["agreement"]["kappa"] == pytest.approx(1.0)


def test_the_order_counts_and_the_position_statement():
    lines = []
    for p in range(6):
        first = "A"
        second = "A" if p < 4 else "B" if p == 4 else None  # 4 first both times, 1 consistent, 1 no choice
        lines.append(jline("pair", [f"r{p}", f"w{p}"], 1, None, order="right-first", choice=first))
        lines.append(jline("pair", [f"w{p}", f"r{p}"], 1, None, order="right-second", choice=second))
    found = report.judge_report(judge_record(seeds=(1,)), lines, JUDGE_PROMPTS)
    counts = found["order"][0]["seeds"]["1"]
    assert counts == {"consistent": 1, "first_both": 4, "second_both": 0, "wrong_both": 0, "no_choice": 1, "m": 5,
                      "first_rate": asdict(stats.rate(4, 5))}
    assert found["statements"] == [{"id": "first-both", "prompt": "pair", "k": 4, "m": 5}]


def test_self_agreement_is_not_shown_with_one_judge_seed():
    lines = [jline("with-reference", "k1", 1, "right", "right")]
    found = report.judge_report(judge_record(seeds=(1,)), lines, JUDGE_PROMPTS)
    assert found["prompts"][0]["self_agreement"] == {"seeds": [1], "temperature": 0.7, "shown": False}


def test_the_report_on_the_largest_set_is_quick_enough():
    """The design's bound: 200 cases × 6 prompts × 5 seeds, the resampling for two settings."""
    cases = [{"id": f"c{i:03d}", "question": f"q{i}", "expected": i, "kind": "number", "part": "tuning",
              "source": "written", "edited": False} for i in range(200)]
    big = {**SET, "cases": cases}
    prompts = [f"p{j}" for j in range(6)]
    lines = [line("m", p, c["id"], seed, outcome((i * (j + 1) + seed) % 3 != 0))
             for j, p in enumerate(prompts) for i, c in enumerate(cases) for seed in range(1, 6)]
    began = time.perf_counter()
    found = report.score_report(big, [run(lines)], focus=("m|p0|0.7", "m|p1|0.7"))
    took = time.perf_counter() - began
    assert len(found["settings"]) == 6 and len(found["pairs"]) == 15
    assert found["settings"][0]["rate"]["n"] == 200
    # Measured 0.66, 0.76 and 0.89 s on the owner's Mac at a load average of about 50 on 12 cores
    # (28 December 2026). The design asks for under 1 s; the bound here is ten times that, so a
    # far busier machine does not fail the gate, while a report made quadratic would.
    assert took < 10
