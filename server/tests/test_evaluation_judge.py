"""The evaluation lesson's judge plans (`evaluation/judge.py`), run on the same runner.

Phase 2 of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: the replies
chosen are balanced (half right, half not by the tolerant scorer) with a seed; each is asked
under every single-reply prompt at every judge seed; pairs (one right, one wrong reply of
one case) are asked in both orders with Ollama's `format` forcing a choice; the judge's
reply is read by the lesson's verdict readers; a set's own judge prompts are checked.
"""

import json

import httpx
import pytest

from fakes.ollama import DIGEST, FakeOllama
from modellab.errors import LabError
from modellab.evaluation import cases, judge, request
from modellab.evaluation.cases import garden, shipped_set
from modellab.evaluation.runner import EvaluationLab

SET = shipped_set("2026-12-28T00:00:00Z")
EXPECTED = {c["question"]: c["expected"] for c in SET["cases"]}
ORDER = [c["question"] for c in SET["cases"]]
SCORE = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template", "steps"], "seeds": [1],
         "temperature": 0.7, "cases": "tuning", "first": 10}


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")


def reply(content):
    return {"message": {"role": "assistant", "content": content}, "done": True, "done_reason": "stop",
            "eval_count": 3}


def model_and_judge(body):
    """Scoring: on each case one prompt right and the other 2 too many. Judging: always YES, always A."""
    if "format" in body:
        return reply(json.dumps({"choice": "A"}))
    if body["messages"][0]["role"] == "user":  # a judge call
        return reply("YES")
    question = body["messages"][-1]["content"]
    template = "<number>" in body["messages"][0]["content"]
    expected = EXPECTED[question] + (ORDER.index(question) + template) % 2 * 2
    return reply(f"Working.\nAnswer: {expected}")


@pytest.fixture
def scored(data):
    fake = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b"], script=model_and_judge)
    lab = EvaluationLab(data, transport=httpx.MockTransport(fake))
    record = lab.start(SET, SCORE)
    lab.wait(30)
    assert lab.run(record["id"])["state"] == "complete"
    return lab, fake, record["id"]


def _judge_spec(source, **changes):
    spec = {"kind": "judge", "source_run": source, "model": "qwen3:1.7b"}
    spec.update(changes)
    return spec


DIGESTS = {"qwen3:0.6b": DIGEST, "qwen3:1.7b": DIGEST}


def test_the_judge_plan_is_balanced_and_asks_every_prompt_at_every_seed(scored):
    lab, _, source = scored
    plan = lab.plan(SET, _judge_spec(source), DIGESTS)
    assert plan.refusals == ()
    chosen = plan.spec["chosen"]
    # 20 replies: 10 right and 10 wrong by the tolerant scorer, so 10 of each are chosen.
    assert chosen == {"right": 10, "not_right": 10, "pairs": 10, "not_in_store": 0, "stale": 0}
    single = [c for c in plan.calls if c.meta["order"] is None]
    pairs = [c for c in plan.calls if c.meta["order"] is not None]
    assert len(single) == 20 * 3 * 2 and len(pairs) == 10 * 2 * 2
    assert {c.prompt for c in single} == {"with-reference", "no-reference", "wrong-wording"}
    assert [c.seed for c in plan.calls] == sorted(c.seed for c in plan.calls)  # seed by seed
    codes = [c.meta["code"] for c in single if c.seed == 1 and c.prompt == "with-reference"]
    assert codes.count("right") == 10 and len(codes) == 20
    assert all(c.body["format"] == request.PAIR_SCHEMA for c in pairs)
    assert all("format" not in c.body for c in single)
    assert all(c.body["options"] == {"num_ctx": 4096, "num_predict": 8, "seed": c.seed, "temperature": 0.7}
               for c in plan.calls)
    # Each pair is asked in both orders, the right reply first and then second.
    orders = {}
    for c in pairs:
        orders.setdefault((c.case, c.seed), []).append((c.meta["order"], tuple(c.meta["judged"])))
    for asked in orders.values():
        (first, a), (second, b) = asked
        assert (first, second) == ("right-first", "right-second") and a == b[::-1]
    # The prompt text holds the reply judged and, for with-reference, the reference answer.
    call = next(c for c in single if c.prompt == "with-reference")
    text = call.body["messages"][0]["content"]
    case = next(c for c in SET["cases"] if c["id"] == call.case)
    assert f"Reference answer: {case['expected']}" in text
    assert lab.replies.get(call.meta["judged"])["reply"] in text


def test_the_sample_is_fixed_by_its_seed(scored):
    lab, _, source = scored
    one = lab.plan(SET, _judge_spec(source, replies=6), DIGESTS)
    two = lab.plan(SET, _judge_spec(source, replies=6), DIGESTS)
    three = lab.plan(SET, _judge_spec(source, replies=6, sample_seed=4), DIGESTS)
    assert [c.key for c in one.calls] == [c.key for c in two.calls]
    assert {c.meta["judged"] for c in one.calls if c.meta["order"] is None} != \
        {c.meta["judged"] for c in three.calls if c.meta["order"] is None}
    assert one.spec["chosen"]["right"] == 3 == one.spec["chosen"]["not_right"]


def test_a_reply_whose_case_or_answer_changed_since_the_run_is_not_judged(scored):
    """The judge is measured against the code scorer's outcome: a case whose answer was
    corrected after the run would be judged against a stale outcome (review, 28 December 2026)."""
    lab, _, source = scored
    edited = {**SET, "cases": [dict(c) for c in SET["cases"]]}
    tuning = [c for c in edited["cases"] if c["part"] == "tuning"]
    for case in tuning[:3]:
        case["expected"] += 1  # an answer corrected
    tuning[3]["question"] += " In litres."  # a question changed
    chosen = lab.plan(edited, _judge_spec(source), DIGESTS).spec["chosen"]
    assert chosen["stale"] == 4 * 2  # both prompts' replies to each of the four cases
    judged = {c.case for c in lab.plan(edited, _judge_spec(source), DIGESTS).calls}
    assert not judged & {c["id"] for c in tuning[:4]}


@pytest.mark.parametrize("changes, field", [
    ({"source_run": "r-20261228-000000000-abcdef"}, "source_run"),
    ({"model": "llama:404"}, "model"),
    ({"prompts": ["nope"]}, "prompts"),
    ({"replies": 61}, "replies"),
    ({"pairs": 16}, "pairs"),
    ({"seeds": []}, "seeds"),
    ({"temperature": 2}, "temperature"),
])
def test_the_judge_plan_refuses_naming_the_field(scored, changes, field):
    lab, _, source = scored
    plan = lab.plan(SET, _judge_spec(source, **changes), DIGESTS)
    assert field in [r.field for r in plan.refusals] and plan.calls == ()


def test_a_judge_model_listed_without_a_digest_is_refused(scored):
    lab, _, source = scored
    plan = lab.plan(SET, _judge_spec(source), {**DIGESTS, "qwen3:1.7b": None})
    assert [r.field for r in plan.refusals] == ["model"] and "digest" in plan.refusals[0].message


def test_the_held_out_cases_replies_are_never_judged(scored):
    """A judge's verdicts on held-out replies would be a look at them that no counter sees."""
    lab, _, source = scored
    moved = json.loads(json.dumps(SET))
    judged = {c.case for c in lab.plan(moved, _judge_spec(source), DIGESTS).calls}
    for case in moved["cases"]:
        if case["id"] in judged:
            case["part"] = "held-out"
    plan = lab.plan(moved, _judge_spec(source), DIGESTS)
    assert plan.calls == () or not {c.case for c in plan.calls} & judged


def test_a_judge_run_reads_each_verdict_and_choice(scored):
    lab, fake, source = scored
    record = lab.start(SET, _judge_spec(source, replies=4, pairs=2, seeds=[1]))
    lab.wait(30)
    assert lab.run(record["id"])["state"] == "complete"
    lines = lab.results(record["id"])
    singles = [line for line in lines if line["order"] is None]
    pairs = [line for line in lines if line["order"] is not None]
    assert len(singles) == 4 * 3 and len(pairs) == 2 * 2
    # The judge said YES to everything: "right" for the two plain prompts, "wrong" for the inverted one.
    assert {line["verdict"] for line in singles if line["prompt"] != "wrong-wording"} == {"right"}
    assert {line["verdict"] for line in singles if line["prompt"] == "wrong-wording"} == {"wrong-answer"}
    # It chose A every time: the right reply when it was first, the wrong one when it was second.
    assert {(line["order"], line["choice"], line["picked"]) for line in pairs} == {
        ("right-first", "A", "right"), ("right-second", "A", "wrong")}
    assert lab.run(record["id"])["kind"] == "judge"
    sent = len(fake.chats)
    again = lab.start(SET, _judge_spec(source, replies=4, pairs=2, seeds=[1]))
    lab.wait(30)
    assert len(fake.chats) == sent and lab.run(again["id"])["progress"]["from_store"] == 16


def test_a_judge_run_can_be_stopped_and_resumed(scored):
    lab, fake, source = scored
    spec = _judge_spec(source, replies=4, pairs=0, seeds=[1])
    plan = lab.plan(SET, spec, DIGESTS)
    # Save the first five judge calls as a stopped run would have.
    for call in plan.calls[:5]:
        lab.replies.put(call.key, reply("NO"), wall_ms=1.0, model=call.model, digest=call.digest)
    before = len(fake.chats)
    record = lab.start(SET, spec)
    lab.wait(30)
    assert len(fake.chats) - before == len(plan.calls) - 5
    assert [line["verdict"] for line in lab.results(record["id"])[:2]] == ["wrong-answer", "wrong-answer"]


def test_the_shipped_judge_prompts_pass_the_check():
    assert judge.check_prompts(garden()["judge_prompts"]) == []
    assert judge.prompts_of(SET) == garden()["judge_prompts"]


@pytest.mark.parametrize("change, field", [
    (lambda p: p.update(kind="vote"), "judge_prompts[0].kind"),
    (lambda p: p.update(text="Is {reply} right?"), "judge_prompts[0].text"),  # no {question}
    (lambda p: p.update(text="{question} {reply} {secret}"), "judge_prompts[0].text"),
    (lambda p: p.update(text="{question} {reply} {"), "judge_prompts[0].text"),
    (lambda p: p.update(inverted="yes"), "judge_prompts[0].inverted"),
    (lambda p: p.update(id="Bad Id"), "judge_prompts[0].id"),
    # A width or a conversion would let one prompt grow without bound or show a value's repr.
    (lambda p: p.update(text="{question} {reply:>99999999}"), "judge_prompts[0].text"),
    (lambda p: p.update(text="{question!r} {reply}"), "judge_prompts[0].text"),
    (lambda p: p.update(text="{question} {reply[0]}"), "judge_prompts[0].text"),
])
def test_a_sets_own_judge_prompts_are_checked(change, field):
    prompts = json.loads(json.dumps(garden()["judge_prompts"]))
    change(prompts[0])
    assert field in [r.field for r in judge.check_prompts(prompts)]
    assert [r.field for r in judge.check_prompts([])] == ["judge_prompts"]
    assert "judge_prompts[3].inverted" in [
        r.field for r in judge.check_prompts([*prompts[:3], {**garden()["judge_prompts"][3], "inverted": True}])]


def test_a_judge_plan_with_refused_prompts_cannot_start(scored):
    lab, fake, source = scored
    own = json.loads(json.dumps(SET))
    own["judge_prompts"] = [{"id": "x", "kind": "single", "inverted": False, "text": "no fields"}]
    with pytest.raises(LabError) as caught:
        lab.start(own, _judge_spec(source))
    assert caught.value.code == "evaluation_plan_refused"


def test_the_sets_check_checks_its_own_judge_prompts():
    """`cases.check` is the one check a set passes on load, write and edit, so a set's own
    judge prompts are checked there too (review, 28 December 2026), not only by a judge plan."""
    own = json.loads(json.dumps(SET))
    assert cases.check(own).ok
    own["judge_prompts"] = [{"id": "x", "kind": "single", "inverted": False, "text": "no fields"}]
    checked = cases.check(own)
    assert not checked.ok and "judge_prompts[0].text" in [r.field for r in checked.refusals]
    own["judge_prompts"] = garden()["judge_prompts"]
    assert cases.check(own).ok
