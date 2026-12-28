"""The evaluation lesson's plan (`evaluation/plan.py`): every call named before anything runs.

Phase 2 of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: at most 2,000
calls; the order (seed by seed, cases in a fixed shuffled order, every setting of a case
together) makes every finished case complete; how many calls the store already answers;
the estimate; the bounds and the leak rule refuse with the field named.
"""

import random

import pytest

from modellab.evaluation import plan as plans
from modellab.evaluation.cases import shipped_set
from modellab.evaluation.store import ReplyStore

DIGESTS = {"qwen3:0.6b": "a" * 64, "qwen3:1.7b": "b" * 64}


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def _set():
    return shipped_set("2026-12-28T00:00:00Z")


def _spec(**changes):
    spec = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template", "example-line", "steps", "leaky"],
            "seeds": [1, 2], "temperature": 0.7, "cases": "tuning"}
    spec.update(changes)
    return spec


def _plan(data, **changes):
    return plans.make(_set(), _spec(**changes), DIGESTS, ReplyStore(data))


def _fields(plan):
    return [refusal.field for refusal in plan.refusals]


def test_the_default_plan_is_320_calls_named_before_anything_runs(data):
    plan = _plan(data)
    assert plan.refusals == () and len(plan.calls) == 320
    assert plan.saved == 0 and plan.to_send == 320
    assert [c.n for c in plan.calls] == list(range(1, 321))
    assert len({c.key for c in plan.calls}) == 320
    summary = plan.summary()
    assert summary["calls"] == 320 and summary["saved"] == 0 and summary["to_send"] == 320
    assert summary["estimate"]["seconds"] is None and summary["estimate"]["known"] is False
    assert "body" not in summary["first_calls"][0]


def test_the_order_is_seed_by_seed_then_cases_shuffled_with_every_setting_together(data):
    case_set = _set()
    plan = plans.make(case_set, _spec(models=["qwen3:0.6b", "qwen3:1.7b"], prompts=["template", "steps"]),
                      DIGESTS, ReplyStore(data))
    tuning = [c["id"] for c in case_set["cases"] if c["part"] == "tuning"]
    order = list(tuning)
    random.Random(0).shuffle(order)
    settings = [(m, p) for m in ("qwen3:0.6b", "qwen3:1.7b") for p in ("template", "steps")]
    expected = [(seed, case, m, p) for seed in (1, 2) for case in order for m, p in settings]
    assert [(c.seed, c.case, c.model, c.prompt) for c in plan.calls] == expected
    # So after any number of calls, every case finished at a seed has every setting.
    for done in range(len(plan.calls) + 1):
        seen: dict[tuple, set] = {}
        for c in plan.calls[:done]:
            seen.setdefault((c.seed, c.case), set()).add((c.model, c.prompt))
        incomplete = [k for k, v in seen.items() if v != set(settings)]
        assert len(incomplete) <= 1  # only the case in progress


def test_the_order_is_fixed_whatever_the_store_holds(data):
    first = _plan(data)
    replies = ReplyStore(data)
    for call in first.calls[:7]:
        replies.put(call.key, {"message": {"content": "Answer: 1"}}, wall_ms=1.0, model=call.model,
                    digest=call.digest)
    again = plans.make(_set(), _spec(), DIGESTS, replies)
    assert [c.key for c in again.calls] == [c.key for c in first.calls]
    assert again.saved == 7 and again.to_send == 313
    assert [c.saved for c in again.calls[:8]] == [True] * 7 + [False]


def test_case_choices(data):
    assert len(_plan(data, cases="held-out", prompts=["steps"], seeds=[1]).calls) == 100
    assert len(_plan(data, cases="both", prompts=["steps"], seeds=[1]).calls) == 140
    assert [c.case for c in _plan(data, cases=["t002", "t001"], prompts=["steps"], seeds=[1]).calls] in (
        [["t001", "t002"], ["t002", "t001"]])
    # "Score 10 cases": the first 10 tuning cases, in the set's order, then shuffled.
    ten = _plan(data, cases="tuning", first=10, prompts=["template"], seeds=[1])
    assert sorted(c.case for c in ten.calls) == [f"t{i:03d}" for i in range(1, 11)]


@pytest.mark.parametrize("changes, field", [
    ({"models": []}, "models"),
    ({"models": ["qwen3:0.6b", "qwen3:1.7b", "x"]}, "models"),
    ({"models": ["qwen3:0.6b", "qwen3:0.6b"]}, "models"),
    ({"models": ["llama:404"]}, "models[0]"),
    ({"prompts": []}, "prompts"),
    ({"prompts": ["nope"]}, "prompts[0]"),
    ({"prompts": ["steps", "steps"]}, "prompts"),
    ({"seeds": []}, "seeds"),
    ({"seeds": [1, 2, 3, 4, 5, 6]}, "seeds"),
    ({"seeds": [1, 1]}, "seeds"),
    ({"seeds": [-1]}, "seeds[0]"),
    ({"seeds": [True]}, "seeds[0]"),
    ({"temperature": 0.5}, "temperature"),
    ({"num_predict": 100}, "num_predict"),
    ({"cases": "all"}, "cases"),
    ({"cases": ["zzz"]}, "cases[0]"),
    ({"cases": []}, "cases"),
    ({"first": 0}, "first"),
    ({"kind": "train"}, "kind"),
])
def test_the_bounds_refuse_naming_the_field(data, changes, field):
    plan = _plan(data, **changes)
    assert field in _fields(plan) and plan.calls == ()


def test_a_plan_over_2000_calls_is_refused_with_its_size(data):
    case_set = _set()
    plan = plans.make(case_set, _spec(models=["qwen3:0.6b", "qwen3:1.7b"], cases="both", seeds=[1, 2, 3, 4]),
                      DIGESTS, ReplyStore(data))
    assert "calls" in _fields(plan)
    message = next(r.message for r in plan.refusals if r.field == "calls")
    assert "4,480" in message and "2,000" in message
    assert plan.summary()["calls"] == 4480  # the size is still stated


def test_a_set_the_check_refuses_is_not_planned(data):
    case_set = _set()
    case_set["cases"][3]["expected"] = "forty"
    plan = plans.make(case_set, _spec(), DIGESTS, ReplyStore(data))
    assert "cases[3].expected" in _fields(plan) and plan.calls == ()


def test_the_leak_rule_holds_for_any_set_it_loads(data):
    """A case whose answer a prompt's system text gives as an example answer (42 in "End with a
    line like 'Answer: 42'") would be right for a model that copies the example line: the
    plan refuses it, one refusal per prompt naming the prompt and every such case."""
    assert plans.leaks(_set()) == []  # the shipped set has none (the generator draws again)
    case_set = _set()
    case_set["cases"][4]["expected"] = 42
    case_set["cases"][4]["edited"] = True
    case_set["cases"][9]["expected"] = 42.0
    found = plans.leaks(case_set)
    assert [r.field for r in found] == ["prompts[1].system", "prompts[2].system", "prompts[3].system"]
    assert all("t005" in r.message and "t010" in r.message and "Answer: 42" in r.message for r in found)
    assert "example-line" in found[0].message and "steps" in found[1].message and "leaky" in found[2].message
    plan = plans.make(case_set, _spec(), DIGESTS, ReplyStore(data))
    assert "prompts[1].system" in _fields(plan)
    # A prompt not in the plan does not refuse it.
    assert plans.make(case_set, _spec(prompts=["template"]), DIGESTS, ReplyStore(data)).refusals == ()
    # Nor does a case not in the plan.
    assert plans.make(case_set, _spec(cases="held-out", seeds=[1], prompts=["steps"]), DIGESTS,
                      ReplyStore(data)).refusals == ()


@pytest.mark.parametrize("system, leaks", [
    ("Solve it. Answer in 1 line.", False),  # a number that is not an example answer
    ("Use 3 steps, then end with a line like 'Answer: 42'.", False),  # 3 is not given as an answer
    ("End with a line like 'Answer: 3'.", True),
    ("End with a line like '**Answer:** <3>'.", True),
    ("End with a line 'Answer: <number> 3'.", False),  # the tolerant line needs the number straight after
    ("End with a line like 'Answer: **3**'.", True),
    ("End with a line like 'Answer: <3>'.", True),
    ("End with a line like 'Answer: 3.0'.", True),  # equal as the scorers compare (Decimal)
    ("End with a line like 'Answer: 30'.", False),
    ("Answer: <number>, never Answer: 3", True),  # any example answer, not only the last
])
def test_the_leak_rule_reads_example_answers_as_the_scorers_read_them(system, leaks):
    """Narrowed in phase 3: only an "Answer: N" the tolerant scorer would read counts, so a
    prompt saying "answer in 1 line" no longer refuses every case whose answer is 1."""
    case_set = _set()
    case_set["prompts"][0]["system"] = system
    case_set["cases"][0]["expected"] = 3
    case_set["cases"][1]["expected"] = 1
    found = plans.leaks(case_set, {"template"}, {"t001", "t002"})
    assert bool(found) is leaks
    assert all("t001" in r.message and "t002" not in r.message for r in found)


def test_a_text_case_leaks_when_a_prompt_gives_its_answer_as_an_example(data):
    case_set = _set()
    case_set["cases"][0].update(kind="text", expected="B", question="Which greenhouse? Answer with its letter.")
    case_set["prompts"][0]["system"] = "End with a line like 'Answer: b'."
    assert [r.field for r in plans.leaks(case_set, {"template"})] == ["prompts[0].system"]
    case_set["prompts"][0]["system"] = "Be brief."
    assert plans.leaks(case_set, {"template"}) == []


def test_a_case_copied_into_a_prompts_system_text_is_refused(data):
    """A few-shot example written into the system text that is a planned case's question
    (as written, or with other capitals and spacing) is a leak the report cannot see: the
    plan refuses it, naming the prompt and the case."""
    case_set = _set()
    question = case_set["cases"][4]["question"]
    case_set["prompts"][0]["system"] = (f"Solve the problem.\n\nExample:\n{'  '.join(question.upper().split())}\n"
                                        "Working: ...\nEnd with a line 'Answer: <number>'.")
    found = plans.leaks(case_set, {"template"})
    assert [r.field for r in found] == ["prompts[0].system"]
    assert "template" in found[0].message and "t005" in found[0].message and "question" in found[0].message
    assert "prompts[0].system" in _fields(plans.make(case_set, _spec(prompts=["template"]), DIGESTS,
                                                     ReplyStore(data)))
    # A case not in the plan does not refuse it.
    assert plans.leaks(case_set, {"template"}, {"t001"}) == []


def test_a_worked_example_of_a_held_out_case_is_refused_and_one_of_a_tuning_case_is_the_lesson(data):
    """`leaky`'s worked examples copy tuning cases 1 to 3: the report counts them apart
    (`leak`), which is the lesson. A worked example that is a held-out case's question
    would put the held-out case in the prompt, so the plan refuses it."""
    case_set = _set()
    assert plans.leaks(case_set, {"leaky"}) == []  # tuning cases copied: reported, not refused
    held = next(c for c in case_set["cases"] if c["part"] == "held-out")
    leaky = next(p for p in case_set["prompts"] if p["id"] == "leaky")
    leaky["examples"][0]["question"] = " " + held["question"].lower() + " "
    found = plans.leaks(case_set, {"leaky"})
    assert [r.field for r in found] == ["prompts[3].examples[0].question"]
    assert held["id"] in found[0].message and "held-out" in found[0].message
    plan = plans.make(case_set, _spec(cases="held-out", seeds=[1], prompts=["leaky"]), DIGESTS, ReplyStore(data))
    assert "prompts[3].examples[0].question" in _fields(plan)


def test_a_tuning_call_answered_by_a_held_out_reply_is_refused(data):
    """A tuning case that asks what a held-out case asked, with the same setting, has the
    same key: its saved held-out reply would be scored and shown on the tuning cases,
    uncounted. The plan refuses it, naming the case."""
    case_set = _set()
    plan = plans.make(case_set, _spec(prompts=["steps"], seeds=[1], first=3), DIGESTS, ReplyStore(data))
    keys = {plan.calls[0].key}
    refused = plans.make(case_set, _spec(prompts=["steps"], seeds=[1], first=3), DIGESTS, ReplyStore(data),
                         held_out_keys=keys)
    assert _fields(refused) == ["cases"] and plan.calls[0].case in refused.refusals[0].message
    assert "held-out" in refused.refusals[0].message
    # The calls of a held-out case itself are not refused by its own replies.
    held = plans.make(case_set, _spec(prompts=["steps"], seeds=[1], cases="held-out"), DIGESTS, ReplyStore(data))
    again = plans.make(case_set, _spec(prompts=["steps"], seeds=[1], cases="held-out"), DIGESTS, ReplyStore(data),
                       held_out_keys={c.key for c in held.calls})
    assert again.refusals == ()
    assert all(c.meta["part"] == "held-out" for c in held.calls) and plan.calls[0].meta["part"] == "tuning"


def test_a_model_listed_without_a_digest_is_refused(data):
    """Its keys would hold a null digest, so a model pulled again under the same name would
    be answered from the first one's saved replies: the plan refuses it and says why."""
    plan = plans.make(_set(), _spec(models=["qwen3:0.6b", "qwen3:1.7b"]), {"qwen3:0.6b": "a" * 64,
                                                                          "qwen3:1.7b": None}, ReplyStore(data))
    assert _fields(plan) == ["models[1]"] and plan.calls == ()
    assert "qwen3:1.7b" in plan.refusals[0].message and "digest" in plan.refusals[0].message


def test_a_plan_the_store_has_no_room_for_is_refused(data, monkeypatch):
    from modellab.evaluation import store
    monkeypatch.setattr(store, "MAX_REPLIES", 100)
    plan = _plan(data)
    assert "store" in _fields(plan)


def test_the_estimate_is_the_median_of_the_models_last_calls_of_the_kind(data):
    seen = []

    def timings(model, kind):
        seen.append((model, kind))
        return [1000.0, 3000.0, 2000.0] if model == "qwen3:0.6b" else []

    plan = plans.make(_set(), _spec(), DIGESTS, ReplyStore(data), timings=timings)
    assert seen == [("qwen3:0.6b", "score")]
    assert plan.summary()["estimate"] == {"seconds": 640.0, "known": True,
                                          "models": {"qwen3:0.6b": {"median_ms": 2000.0, "calls": 3, "to_send": 320}}}
    both = plans.make(_set(), _spec(models=["qwen3:0.6b", "qwen3:1.7b"], prompts=["steps"], seeds=[1]),
                      DIGESTS, ReplyStore(data), timings=timings)
    assert both.summary()["estimate"]["known"] is False and both.summary()["estimate"]["seconds"] is None


def test_planning_contacts_nothing(data, monkeypatch):
    import httpx

    def refuse(*_args, **_kwargs):
        raise AssertionError("planning tried to send")

    monkeypatch.setattr(httpx.Client, "send", refuse)
    assert len(_plan(data).calls) == 320


def test_the_held_out_cases_are_planned_for_one_setting_only(data):
    """The design: only the one prompt chosen on the tuning cases is ever run on the held-out
    cases, so a plan that would score several settings there (and so let a choice be made
    on them) is refused, however the held-out cases were chosen (review, 28 December 2026)."""
    for cases in ("held-out", "both", ["t001", "h001"], ["h001", "h002"]):
        plan = _plan(data, cases=cases, seeds=[1])  # four prompts
        assert "cases" in _fields(plan) and plan.calls == (), cases
        two_models = _plan(data, cases=cases, seeds=[1], prompts=["steps"], models=["qwen3:0.6b", "qwen3:1.7b"])
        assert "cases" in _fields(two_models), cases
        assert _plan(data, cases=cases, seeds=[1, 2], prompts=["steps"]).refusals == (), cases
    assert _plan(data, cases="tuning").refusals == ()  # the tuning cases take every setting


def test_seeds_are_run_smallest_first_whatever_order_they_were_chosen_in(data):
    """The report takes each setting's smallest seed as its one outcome per case, and the run
    finishes a seed before it starts the next, so a stopped run's figures need that seed first."""
    plan = _plan(data, seeds=[2, 1], prompts=["steps"])
    assert [c.seed for c in plan.calls] == [1] * 40 + [2] * 40
