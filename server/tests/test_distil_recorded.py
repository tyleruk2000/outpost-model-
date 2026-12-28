"""The real set recorded in phase 2 (lab-asr.4), compacted, and the real replies kept for the fake.

`fixtures/distil/recorded_set/` holds one set made with the default plan by the real local
`qwen3:1.7b`: each generation reply's text and each labelling reply's reading at the
label's token, with the SHA-256 of every original reply, and `summary.json` with the
funnel's counts as the job wrote them. These tests run the funnel again on the compacted
record and get the same counts, check that every request was the plan's, and that no line
sent to the teacher was a query of the authored test split.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from fakes.ollama import FakeOllama
from modellab.distil import funnel, generate, task, teacher, topics

HERE = Path(__file__).parent / "fixtures" / "distil"
RECORD = HERE / "recorded_set"
REPLIES = HERE / "generation_replies.json"


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def recorded():
    summary = json.loads((RECORD / "summary.json").read_text(encoding="utf-8"))
    return summary, read_lines(RECORD / "generation.jsonl"), read_lines(RECORD / "labels.jsonl")


def calls_of(labels):
    calls = {}
    for row in labels:
        if row["ended"] != "ok":
            continue
        reading = row["reading"]
        calls[row["text"]] = SimpleNamespace(
            label=row["label"],
            reading=None if reading is None else teacher.Reading(
                raw={}, listed=1 - reading["unlisted"], unlisted=reading["unlisted"], unmatched=reading["unmatched"],
                distribution=reading["distribution"], top=reading["top"], top_p=reading["top_p"],
                entropy=reading["entropy"], readable=reading["readable"]))
    return calls


def test_the_funnel_run_again_on_the_record_gives_the_recorded_counts(recorded):
    summary, generation, labels = recorded
    planned = topics.planned_calls(summary["settings"])
    record, rows = topics.clean(summary["settings"], planned, generation, [], {}, calls=calls_of(labels))
    again = [{"id": s["id"], "entered": s["entered"], "left": s["left"],
              "removed": {r["reason"]: r["count"] for r in s["removed"]}} for s in record["stages"]]
    assert again == summary["stages"]
    assert record["leakage"] == summary["leakage"] and record["counts"] == summary["counts"]
    assert len(rows) == summary["rows"]


def test_the_protect_step_at_the_old_threshold_gives_the_counts_the_job_wrote(recorded):
    # The job wrote its funnel with the protect step's three-grams at 0.7; the review lowered
    # it to 0.6 on the development split. Both are reproduced from the record, with no call.
    summary, generation, _ = recorded
    as_made = summary["as_made"]
    assert as_made["protect_three_gram_threshold"] == 0.7 and summary["protect_three_gram_threshold"] == 0.6
    assert funnel.PROTECT_THRESHOLD == summary["protect_three_gram_threshold"]
    ok = {entry["call"]: entry for entry in generation if entry["ended"] == "ok"}
    replies = [(call.number, call.meta["label"], generate.reply_content(ok[call.number]))
               for call in topics.planned_calls(summary["settings"]) if call.number in ok]
    parsed = funnel.parse(replies, alphabet=task.ALPHABET.replace(task.SEPARATOR, ""),
                          min_characters=task.MIN_CHARACTERS, max_characters=task.MAX_CHARACTERS)
    lines, _ = funnel.near_duplicates(funnel.exact_duplicates(parsed.kept)[0])
    assert len(lines) == next(s for s in summary["stages"] if s["id"] == "near")["left"]
    for threshold, record in ((0.7, as_made), (0.6, summary)):
        _, step, _ = funnel.protect(lines, topics.protected(), three_gram_threshold=threshold,
                                    stop_words=topics.rule.STOP_WORDS)
        written = next(s for s in record["stages"] if s["id"] == "protect")
        assert step.left == written["left"]
        assert {r["reason"]: r["count"] for r in step.removed} == written["removed"]


def test_every_request_was_the_plans_and_no_test_query_was_sent(recorded):
    summary, generation, labels = recorded
    settings = summary["settings"]
    planned = {call.number: call for call in topics.planned_calls(settings)}
    for entry in generation:
        body = generate.encode(topics.generation_body(settings, planned[entry["call"]]))
        assert generate.sha256(body) == entry["request_sha256"], entry["call"]
    test_queries = {item.query for item in task.load_authored().test}
    for row in labels:
        assert row["text"] not in test_queries
        if row["ended"] == "ok":
            body = teacher.encode(task.labelling_request(settings["model"], row["text"]))
            assert teacher.sha256(body) == row["request_sha256"], row["text"]
    # Every line sent was one the protect step let through at the threshold the job used
    # (0.7): none is close to a protected query by that measure. Five of them are removed
    # at 0.6, after the teacher labelled them, so none is trained on.
    protected = topics.protected()
    lowered = []
    for row in labels:
        _, step, _ = funnel.protect([funnel.Line(row["text"], None)], protected,
                                    three_gram_threshold=summary["as_made"]["protect_three_gram_threshold"],
                                    stop_words=topics.rule.STOP_WORDS)
        assert step.left == 1, row["text"]
        _, step, _ = funnel.protect([funnel.Line(row["text"], None)], protected, stop_words=topics.rule.STOP_WORDS)
        lowered += [row["text"]] if step.left == 0 else []
    assert len(lowered) == summary["leakage"]["removed"] - summary["as_made"]["leakage"]["removed"] == 5


def test_the_teacher_and_the_conditions_are_recorded(recorded):
    summary, _, _ = recorded
    assert summary["teacher"]["model"] == "qwen3:1.7b" and summary["teacher"]["digest"]
    assert summary["state"] == "complete"
    assert summary["timing"]["load_1m"]["n"] > 0


# ---- the real replies kept for the fake ----


@pytest.fixture(scope="module")
def replies():
    return json.loads(REPLIES.read_text(encoding="utf-8"))


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)


def test_real_generation_replies_parse_into_lines(replies):
    generated = [entry for entry in replies["replies"] if entry["kind"] == "generate"]
    assert len(generated) == len(task.LABELS)
    for entry in generated:
        assert generate.sha256(entry["request"].encode("utf-8")) == entry["request_sha256"]
        content = generate.reply_content({"ended": "ok", "reply": entry["reply"]})
        parsed = funnel.parse([(entry["call"], None, content)])
        assert parsed.step.entered >= 1 and all(task.fits(line.text) for line in parsed.kept)


def test_the_fake_answers_a_generation_call_with_a_real_reply(replies, local):
    entry = next(entry for entry in replies["replies"] if entry["kind"] == "generate")
    ollama = FakeOllama(script=lambda body: httpx.Response(200, content=entry["reply"].encode("utf-8"),
                                                           headers={"Content-Type": "application/json"}))
    sent = generate.send(entry["request"].encode("utf-8"), generate.ollama.DISTIL_GENERATE,
                         httpx.MockTransport(ollama))
    assert sent.ended == "ok" and sent.reply == entry["reply"].encode("utf-8")
    assert ollama.sent[0][3] == entry["request"].encode("utf-8")


def test_real_labelling_replies_of_generated_lines_read_as_recorded(replies):
    labelled = [entry for entry in replies["replies"] if entry["kind"] == "label"]
    assert len(labelled) >= 2
    for entry in labelled:
        call = teacher.read_reply(entry["text"], 0, entry["request"].encode("utf-8"), entry["reply"].encode("utf-8"),
                                  200, 0.0)
        assert call.label == entry["expected"]["label"] and call.reading.top == entry["expected"]["top"]
        assert call.reading.top_p == pytest.approx(entry["expected"]["top_p"], abs=1e-12)
