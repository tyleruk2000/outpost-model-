"""The record of distillation phase 3 (lab-asr.4): the choice on development, the frozen settings, the one test read.

`fixtures/distil/students/` holds `development.json` (every candidate's curves on the
development split), `frozen.json` (the configuration fixed before the test was read),
`test_reads.json` (each time the test split was opened), `teacher_test.jsonl` (the
teacher's labelling calls on the test split and the outside strings, compacted as phase 2
compacted its labels) and `final.json` (every answer per item and every score). These
tests recompute what can be recomputed without training: the choice from the
development figures, the training rows' hash, the keyword rule's and the word counter's
answers exactly, the teacher's answers from its replies, and every score from the answers.
"""

import json
from pathlib import Path

import pytest

from modellab.distil import counts, evaluate, experiment, rule, task, teacher, topics

HERE = Path(__file__).parent / "fixtures" / "distil"
RECORD = HERE / "recorded_set"
STUDENTS = HERE / "students"


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load(name):
    return json.loads((STUDENTS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows():
    summary = json.loads((RECORD / "summary.json").read_text(encoding="utf-8"))
    _, rows = topics.clean(summary["settings"], topics.planned_calls(summary["settings"]),
                           read_lines(RECORD / "generation.jsonl"), [], {},
                           calls=experiment.readings_of(read_lines(RECORD / "labels.jsonl")))
    return rows


@pytest.fixture(scope="module")
def final():
    return load("final.json")


def test_the_choice_follows_the_declared_rule_on_development_only():
    development = load("development.json")
    results = [{"candidate": c["candidate"], "median_dev_right": c["median_dev_right"]} for c in development["candidates"]]
    assert [c["candidate"] for c in development["candidates"]] == list(experiment.CANDIDATES)
    assert experiment.choose(results)["name"] == development["chosen"]
    for candidate in development["candidates"]:
        assert candidate["dev_n"] == 70
        finals = [run["curve"][-1]["dev_right"] for run in candidate["runs"]]
        assert finals == candidate["final_dev_right"] and sorted(finals)[1] == candidate["median_dev_right"]


def test_the_frozen_configuration_is_the_one_the_test_was_read_with(rows):
    frozen = load("frozen.json")
    development = load("development.json")
    assert frozen["student"]["candidate"]["name"] == development["chosen"]
    assert frozen["training_rows_sha256"] == experiment.rows_sha256(rows)
    assert frozen["training_rows"] == 1067 and frozen["held_rows"] == 117
    reads = load("test_reads.json")["reads"]
    assert len(reads) == 1, "the test split was opened more than once"
    assert reads[0]["configuration_sha256"] == evaluate.configuration_sha256(frozen)
    assert load("final.json")["configuration_sha256"] == reads[0]["configuration_sha256"]


def test_the_teachers_answers_come_from_its_recorded_calls(final):
    frozen = load("frozen.json")
    calls = {entry["text"]: entry for entry in read_lines(STUDENTS / "teacher_test.jsonl")}
    authored = task.load_authored()
    outside = [item for item in task.load_outside() if item["kind"] != "general"]
    assert len(calls) == len(authored.test) + len(outside)
    for item in authored.test:
        entry = calls[item.query]
        body = teacher.encode(task.labelling_request(frozen["teacher"]["model"], item.query))
        assert entry["request_sha256"] == teacher.sha256(body)
        assert final["answers"]["teacher"][item.id] == entry["label"]
        if entry["label"] is not None:
            assert teacher.hard_label(entry["content"]) == entry["label"]
    # No development query and no training line is among the test queries sent.
    assert not {item.query for item in authored.test} & {item.query for item in authored.dev}


def test_the_rule_and_the_word_counter_are_recomputed_exactly(rows, final):
    test = task.load_authored().test
    training = [row for row in rows if row["split"] == "train"]
    assert final["answers"]["rule"] == {item.id: rule.classify(item.query) for item in test}
    for arm in counts.ARMS:
        fitted = counts.fit(training, arm)
        assert final["answers"][f"word-counts-{arm}"] == {item.id: fitted.classify(item.query)[0] for item in test}


def test_every_score_is_recomputed_from_the_answers(final):
    test = task.load_authored().test
    answers = final["answers"]
    for name, scored in final["models"].items():
        assert evaluate.accuracy(test, answers[name]) == scored["test"], name
        if name != "teacher":
            assert evaluate.paired(test, answers[name], answers["teacher"]) == scored["minus_teacher"], name
            assert evaluate.copied(test, answers["teacher"], answers[name]) == scored["copied"], name
            assert evaluate.agreement(test, answers[name], answers["teacher"]) == scored["agreement_with_teacher"]
    comparisons = final["comparisons"]
    assert comparisons["teacher_minus_rule"] == evaluate.paired(test, answers["teacher"], answers["rule"])
    for seed, result in comparisons["gpt_hard_minus_word_counts_hard"].items():
        assert result == evaluate.paired(test, answers[f"gpt-hard-seed-{seed}"], answers["word-counts-hard"])


def test_the_record_says_what_it_rests_on(final):
    assert final["test_n"] == 210 and final["dev_n"] == 70 and final["held_n"] == 117
    assert final["trade"]["gpt"]["parameters"] * 4 == final["trade"]["gpt"]["bytes_as_32_bit"]
    assert final["conditions"]["load_start"]["load_1m"] > 0
    assert final["comparisons"]["soft_against_hard"]["note"] == "one seed; another may differ"
    assert final["lost"]["general"]["students"] == "gives a label only (by design)"
