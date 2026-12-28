"""The teacher check on the development split, and the phase 1 gate (lab-asr.4).

Against the scripted fake daemon: the check sends the development split and nothing from
the test split, scores the teacher and the keyword rule on the same queries, compares them
with the shared paired method (`modellab.evaluation.stats.paired`, teacher as a, rule as b),
and records the read-out figures the design asks for. One opt-in test runs it against the
real local Ollama.
"""

import json
import math
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from fakes.ollama import FakeOllama
from modellab.distil import check, rule, task, teacher
from modellab.evaluation import stats
from prerequisites import REAL_OLLAMA_VARIABLE, local_ollama_model_reason

AUTHORED = task.load_authored()
GOLD = {item.query: item.label for item in AUTHORED.items}
SHOW = {"capabilities": ["completion", "thinking"], "details": {"parameter_size": "2.0B",
                                                              "quantization_level": "Q4_K_M"},
        "model_info": {"general.parameter_count": 2031739904}}
EVIDENCE = Path(__file__).parent / "fixtures" / "distil" / "teacher_check_dev.json"


def alt(token, p):
    return {"token": token, "logprob": math.log(p), "bytes": list(token.encode())}


def at(alternatives):
    return {**alternatives[0], "top_logprobs": alternatives}


def answer(label, p=0.999, runner_up="other", value=None):
    """A reply held to the format; `value` replaces the alternatives at the answer position."""
    value = value or [alt(label, p), alt(runner_up if runner_up != label else "water", 1 - p)]
    positions = [at([alt(piece, 1.0)]) for piece in ('{"', "label", '":', ' "')] + [at(value), at([alt('"}', 1.0)])]
    return {"model": "qwen3:1.7b", "message": {"role": "assistant", "content": f'{{"label": "{label}"}}'},
            "done": True, "total_duration": 80_000_000, "load_duration": 5_000_000, "prompt_eval_count": 60,
            "prompt_eval_duration": 40_000_000, "eval_count": 6, "eval_duration": 20_000_000,
            "logprobs": positions}


def query_of(body):
    return body["messages"][0]["content"].split("Query: ", 1)[1]


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)


def run(script):
    fake = FakeOllama(models=["qwen3:1.7b"], show=SHOW, script=script)
    return fake, check.run(teacher.Teacher(httpx.MockTransport(fake)), "qwen3:1.7b")


def test_the_check_sends_the_development_split_only_and_the_temperature_repeats(local):
    fake, result = run(lambda body: answer(GOLD[query_of(body)]))
    sent = [query_of(body) for body in fake.chats]
    dev = [item.query for item in AUTHORED.dev]
    assert sent[:70] == dev
    assert sent[70:] == dev[:5]  # five dev queries again at temperature 1
    assert [body["options"]["temperature"] for body in fake.chats] == [0] * 70 + [1] * 5
    assert not set(sent) & {item.query for item in AUTHORED.test}
    assert fake.requests[:4] == ["/api/version", "/api/show", "/api/tags", "/api/ps"]
    assert fake.requests[-4:] == ["/api/version", "/api/show", "/api/tags", "/api/ps"]
    assert len(result.calls) == 70 and len(result.temperature_calls) == 5


def test_a_teacher_right_on_every_query_beats_the_rule_through_the_shared_paired_method(local):
    _, result = run(lambda body: answer(GOLD[query_of(body)]))
    record = result.record
    rule_right = [rule.classify(item.query) == item.label for item in AUTHORED.dev]
    assert record["teacher"] == asdict(stats.rate(70, 70))
    assert record["rule"] == asdict(stats.rate(sum(rule_right), 70))
    assert record["paired"] == asdict(stats.paired([True] * 70, rule_right))
    assert record["paired"]["verdict"] == "a-more"
    assert record["gate"]["passed"] is True
    assert record["split"] == "dev" and record["n"] == 70
    assert record["question"] == task.QUESTION and record["prompt_example"].endswith(f"Query: {AUTHORED.dev[0].query}")


def test_a_teacher_that_answers_as_the_rule_does_fails_the_gate(local):
    _, result = run(lambda body: answer(rule.classify(query_of(body))))
    record = result.record
    assert record["paired"]["only_a"] == record["paired"]["only_b"] == 0
    assert record["paired"]["verdict"] == "cannot-tell"
    assert record["gate"]["passed"] is False


def test_a_reply_with_no_label_counts_as_wrong_and_is_counted_apart(local):
    first = AUTHORED.dev[0].query

    def script(body):
        if query_of(body) == first:  # cut off before the object closed
            return {**answer("water"), "message": {"role": "assistant", "content": '{"label": "wat'}}
        return answer(GOLD[query_of(body)])
    _, result = run(script)
    record = result.record
    assert record["teacher"]["k"] == 69 and record["readout"]["unreadable"] == 1
    row = next(r for r in record["rows"] if r["query"] == first)
    assert row["teacher"] is None and row["teacher_right"] is False and row["unmatched"] == pytest.approx(1.0)


def test_entropy_and_the_uncertain_share_are_over_readable_distributions_only(local):
    # A distribution at the answer position can put most of its mass on no label ("The" 0.9,
    # "water" 0.05) even when the reply's label parses: renormalised, that looks certain, so
    # it must not count towards the teacher's certainty. The label itself still scores.
    unread = {item.query for item in AUTHORED.dev[:35]}

    def script(body):
        q = query_of(body)
        if q in unread:
            return answer(GOLD[q], value=[alt("The", 0.9), alt(GOLD[q], 0.05)])
        return answer(GOLD[q], p=0.6)
    _, result = run(script)
    record = result.record
    readout = record["readout"]
    assert record["teacher"]["k"] == 70 and readout["unreadable"] == 0
    assert readout["distribution_readable"] == 35 and readout["distribution_top_is_label"] == 35
    assert readout["uncertain"] == 35 and readout["uncertain_share"] == pytest.approx(1.0)
    assert readout["mean_entropy"] == pytest.approx(-(0.6 * math.log(0.6) + 0.4 * math.log(0.4)))


def test_the_readout_figures_entropy_uncertain_share_and_the_soft_arm(local):
    uncertain = {item.query for item in AUTHORED.dev[:7]}  # exactly one in ten

    def script(body):
        q = query_of(body)
        return answer(GOLD[q], p=0.6 if q in uncertain else 0.999)
    _, result = run(script)
    readout = result.record["readout"]
    assert readout["uncertain"] == 7 and readout["uncertain_share"] == pytest.approx(0.1)
    assert readout["soft_arm"] == "full arm"  # not fewer than one in ten
    expected = (7 * -(0.6 * math.log(0.6) + 0.4 * math.log(0.4))
                + 63 * -(0.999 * math.log(0.999) + 0.001 * math.log(0.001))) / 70
    assert readout["mean_entropy"] == pytest.approx(expected)
    assert len(readout["worst_unmatched"]) == 5
    assert readout["first_tokens_unique"] is True and readout["ambiguous_tokens"] == []

    _, certain = run(lambda body: answer(GOLD[query_of(body)]))
    assert certain.record["readout"]["uncertain"] == 0
    assert certain.record["readout"]["soft_arm"] == "advanced note"


def test_per_label_counts_and_the_confusion_matrix(local):
    def script(body):
        gold = GOLD[query_of(body)]
        return answer("other" if gold == "contact" else gold)
    _, result = run(script)
    record = result.record
    assert record["per_label"]["contact"]["teacher"]["k"] == 0
    assert record["per_label"]["water"]["teacher"] == asdict(stats.rate(10, 10))
    assert record["confusion"]["teacher"]["contact"] == {"other": 10}
    assert sum(sum(row.values()) for row in record["confusion"]["rule"].values()) == 70


def test_the_temperature_comparison_and_the_timings(local):
    def script(body):
        gold = GOLD[query_of(body)]
        return answer(gold, p=0.99 if body["options"]["temperature"] == 0 else 0.9)
    _, result = run(script)
    temperature = result.record["temperature"]
    assert temperature["queries"] == 5 and temperature["same_tokens"] == 5
    # The runner-up moves most: 0.01 at temperature 0 against 0.1 at temperature 1.
    assert temperature["max_logprob_difference"] == pytest.approx(math.log(0.1) - math.log(0.01))
    timing = result.record["timing"]
    assert timing["lab_ms"]["median"] >= 0
    assert timing["ollama_ms"]["median"] == pytest.approx(60.0)  # prompt 40 ms + generation 20 ms
    assert timing["load_ms"]["max"] == pytest.approx(5.0)
    conditions = result.record["conditions"]
    assert conditions["teacher_before"]["parameter_count"] == 2031739904
    assert set(conditions) >= {"load_before", "load_after", "cpu_count", "platform", "machine"}


def test_the_record_is_json(local):
    _, result = run(lambda body: answer(GOLD[query_of(body)]))
    json.dumps(result.record)


def test_the_recorded_gate_evidence_recomputes_from_its_rows():
    if not EVIDENCE.exists():
        pytest.skip("recorded during the phase 1 teacher gate on the owner's Mac")
    record = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    rows = record["rows"]
    assert [row["id"] for row in rows] == [item.id for item in AUTHORED.dev]
    assert all(row["rule"] == rule.classify(row["query"]) for row in rows)
    paired = stats.paired([row["teacher_right"] for row in rows], [row["rule_right"] for row in rows])
    assert record["paired"] == json.loads(json.dumps(asdict(paired)))
    assert record["gate"]["passed"] == (paired.verdict == "a-more")


@pytest.mark.skipif(__import__("os").environ.get(REAL_OLLAMA_VARIABLE) != "1",
                    reason="real Ollama test; opt in with MODELLAB_TEST_REAL_OLLAMA=1")
def test_the_real_teacher_check_on_the_development_split(monkeypatch):
    """Opt-in: the whole check against the local qwen3:1.7b (75 short calls). Asserts the shape only."""
    reason = local_ollama_model_reason(check.TEACHER)
    if reason is not None:
        pytest.skip(reason)
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    result = check.run(teacher.Teacher(), check.TEACHER)
    record = result.record
    assert record["n"] == 70 and record["readout"]["first_tokens_unique"] is True
    assert record["paired"]["n"] == 70 and record["gate"]["passed"] in (True, False)
