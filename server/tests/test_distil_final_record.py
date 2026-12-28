"""The record of distillation phase 3 (lab-asr.4): the choice on development, the frozen settings, the one test read.

`fixtures/distil/students/` holds `development.json` (every candidate's curves on the
development split), `frozen.json` (the configuration fixed before the test was read),
`test_reads.json` (each time the test split was opened), `teacher_test.jsonl` (the
teacher's labelling calls on the test split and the outside strings, compacted as phase 2
compacted its labels), `teacher_test_replies.jsonl.gz` (each of those calls' raw reply,
kept because the read cannot be repeated) and `final.json` (every answer per item and
every score). These
tests recompute what can be recomputed without training: the choice from the
development figures, the training rows' hash, the keyword rule's and the word counter's
answers exactly, the teacher's answers from its replies, and every score from the answers.
"""

import gzip
import json
import math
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


def same_call(made, kept) -> bool:
    """Every field exactly, except the reading's floats, which agree within 1e-12 relative or 1e-14 absolute.

    The reading is made with Python's `math.exp` and `math.log`, which call the platform's C
    library: the Mac's and Linux's agree to within one unit in the last place, not always to
    it. Of the 31,860 `exp` calls on these replies, 54 on the Mac are one unit off the
    correctly rounded value (checked against 60-digit decimals), so GitHub's Linux run gave
    "other" 6.864018027123883e-09 for "barbecue for hot meals during an outage" where the
    Mac gave ...884. A reading sums at most 20 alternatives, divides once and sums seven
    `p log p` terms, so each platform is within about 30 units of 2**-53 (3.3e-15) of the
    exact value relative, and the two within 7e-15 of each other. `unmatched` and `unlisted`
    are one minus a sum near 1, so only their absolute error is that small (a correctly
    rounded `exp` and `log` move "nnnn mmmm"'s `unmatched` by 1.1e-16, a relative 1.3e-9).
    So 1e-12 relative, over a hundred times the bound, or 1e-14 absolute."""
    if isinstance(made, float) or isinstance(kept, float):
        return (isinstance(made, (int, float)) and isinstance(kept, (int, float))
                and math.isclose(made, kept, rel_tol=1e-12, abs_tol=1e-14))
    if isinstance(made, dict):
        return isinstance(kept, dict) and made.keys() == kept.keys() and all(same_call(made[k], kept[k]) for k in made)
    if isinstance(made, list):
        return isinstance(kept, list) and len(made) == len(kept) and all(same_call(a, b) for a, b in zip(made, kept))
    return made == kept


def test_same_call_holds_everything_but_the_readings_last_bits():
    kept = {"label": "power", "lab_ms": 333.807, "reading": {"top": "power", "other": 6.864018027123883e-09}}
    assert same_call({**kept, "reading": {"top": "power", "other": 6.864018027123884e-09}}, kept)
    assert not same_call({**kept, "reading": {"top": "power", "other": 6.9e-09}}, kept)
    assert not same_call({**kept, "reading": {"top": "food", "other": 6.864018027123883e-09}}, kept)
    assert not same_call({**kept, "lab_ms": 333.808}, kept)
    assert not same_call({**kept, "label": "food"}, kept)


def test_the_teachers_calls_are_recomputed_from_its_raw_replies():
    """The test read cannot be repeated, so the teacher's raw replies are kept: each compacted call is remade from one."""
    frozen = load("frozen.json")
    compacted = read_lines(STUDENTS / "teacher_test.jsonl")
    with gzip.open(STUDENTS / "teacher_test_replies.jsonl.gz", "rt", encoding="utf-8") as handle:
        raw = [json.loads(line) for line in handle if line.strip()]
    assert [entry["text"] for entry in raw] == [entry["text"] for entry in compacted]
    for entry, kept in zip(raw, compacted):
        body = teacher.encode(task.labelling_request(frozen["teacher"]["model"], entry["text"]))
        call = teacher.read_reply(entry["text"], 0, body, entry["reply"].encode("utf-8"), 200, kept["lab_ms"])
        assert same_call(experiment.compact(call), kept), (entry["text"], experiment.compact(call), kept)


def test_the_headline_figures_and_every_comparison_are_recomputed(final):
    """Every figure the design quotes, from the per-item answers and the authored labels alone."""
    test = task.load_authored().test
    answers = final["answers"]

    def right(name):
        return sum(answers[name][item.id] == item.label for item in test)

    assert {name: right(name) for name in answers} == {
        "teacher": 175, "rule": 93, "word-counts-hard": 126, "word-counts-soft": 127, "gpt-hard-seed-0": 61,
        "gpt-hard-seed-1": 66, "gpt-hard-seed-2": 74, "gpt-soft-seed-0": 69, "gpt-untrained": 32}
    comparisons = final["comparisons"]
    assert comparisons["word_counts_hard_minus_rule"] == evaluate.paired(test, answers["word-counts-hard"], answers["rule"])
    assert comparisons["word_counts_soft_minus_hard"] == evaluate.paired(
        test, answers["word-counts-soft"], answers["word-counts-hard"])
    for seed, result in comparisons["gpt_hard_minus_rule"].items():
        assert result == evaluate.paired(test, answers[f"gpt-hard-seed-{seed}"], answers["rule"])
    verdicts = {"teacher_minus_rule": comparisons["teacher_minus_rule"]["verdict"],
                "word_counts_hard_minus_rule": comparisons["word_counts_hard_minus_rule"]["verdict"],
                "word_counts_soft_minus_hard": comparisons["word_counts_soft_minus_hard"]["verdict"]}
    assert verdicts == {"teacher_minus_rule": "a-more", "word_counts_hard_minus_rule": "a-more",
                        "word_counts_soft_minus_hard": "cannot-tell"}
    assert {result["verdict"] for result in comparisons["gpt_hard_minus_rule"].values()} == {"b-more"}
    assert {result["verdict"] for result in comparisons["gpt_hard_minus_word_counts_hard"].values()} == {"b-more"}
    soft = evaluate.soft_against_hard(test, {0: answers["gpt-soft-seed-0"]},
                                      {seed: answers[f"gpt-hard-seed-{seed}"] for seed in (0, 1, 2)})
    assert comparisons["soft_against_hard"] == soft and soft["by_seed"]["0"]["verdict"] == "cannot-tell"
    hard = {seed: evaluate.accuracy(test, answers[f"gpt-hard-seed-{seed}"]) for seed in (0, 1, 2)}
    assert final["gpt_hard_seeds"] == evaluate.over_seeds(hard)
    assert comparisons["median_hard_seed"] == evaluate.median_seed(hard) == 1
    # Every pair is over all 210 queries: no answer is missing, so no pair is dropped.
    assert all(result["n"] == 210 for result in (comparisons["teacher_minus_rule"],
                                                 *comparisons["gpt_hard_minus_rule"].values()))


def test_the_teachers_certainty_is_recomputed_from_its_calls(final):
    calls = {entry["text"]: entry for entry in read_lines(STUDENTS / "teacher_test.jsonl")}
    readings = [calls[item.query]["reading"] for item in task.load_authored().test]
    assert final["teacher_certainty"] == {
        "readable": sum(1 for reading in readings if reading is not None and reading["readable"]),
        "uncertain_below_0.9": sum(1 for reading in readings if reading is not None and reading["top_p"] < 0.9),
        "unreadable_answers": 0}


def test_the_record_says_what_it_rests_on(final):
    assert final["test_n"] == 210 and final["dev_n"] == 70 and final["held_n"] == 117
    assert final["trade"]["gpt"]["parameters"] * 4 == final["trade"]["gpt"]["bytes_as_32_bit"]
    assert final["conditions"]["load_start"]["load_1m"] > 0
    assert final["comparisons"]["soft_against_hard"]["note"] == "one seed; another may differ"
    assert final["lost"]["general"]["students"] == "gives a label only (by design)"
