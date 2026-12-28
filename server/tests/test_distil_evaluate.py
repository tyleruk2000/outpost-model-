"""The distillation lesson's scores (phase 3, lab-asr.4): hand-made answers, figures from the shared statistics.

Also the order the experiment must keep: the development step cannot read the test split,
and the test split opens for final scores once per configuration, a changed one only with
its reason recorded.
"""

import ast
import inspect
import json

import pytest

from modellab.distil import evaluate, experiment, task
from modellab.evaluation import stats

ITEMS = tuple(task.Item(id=f"q{i}", query=f"query {i}", label=label, tags=tags)
              for i, (label, tags) in enumerate([("water", ()), ("water", ("slip",)), ("food", ("slip", "long")),
                                                 ("food", ()), ("power", ()), ("other", ())]))


def test_accuracy_uses_the_shared_rate_per_label_and_tag():
    answers = {"q0": "water", "q1": "food", "q2": "food", "q3": None, "q4": "power", "q5": "other"}
    scored = evaluate.accuracy(ITEMS, answers)
    expected = stats.rate(4, 6, unit="cases")
    assert scored["overall"]["k"] == 4 and scored["overall"]["low"] == expected.low
    assert scored["by_label"]["water"]["k"] == 1 and scored["by_label"]["water"]["n"] == 2
    assert scored["by_label"]["water"]["shown"] is False  # two cases: the shared rule shows no interval
    assert scored["by_tag"]["slip"] == {**scored["by_tag"]["slip"], "k": 1, "n": 2}
    assert scored["by_tag"]["plain"]["n"] == 4
    assert scored["confusion"]["water"]["food"] == 1 and scored["confusion"]["food"]["none"] == 1
    assert scored["unreadable"] == 1


def test_paired_and_agreement_match_by_item():
    a = {"q0": "water", "q1": "water", "q2": "food", "q3": "food", "q4": "power", "q5": "water"}
    b = {"q0": "water", "q1": "food", "q2": "water", "q3": "water", "q4": "water", "q5": "other"}
    result = evaluate.paired(ITEMS, a, b)
    assert (result["both_right"], result["only_a"], result["only_b"], result["both_wrong"]) == (1, 4, 1, 0)
    assert result["difference"] == pytest.approx(3 / 6)
    assert evaluate.agreement(ITEMS, a, b)["k"] == 1


def test_copied_mistakes_and_the_even_spread_expectation():
    items = tuple(task.Item(id=f"e{i}", query=f"e {i}", label="water", tags=()) for i in range(12))
    teacher = {item.id: "food" for item in items}  # wrong on all twelve
    student = {**{f"e{i}": "food" for i in range(9)}, "e9": "power", "e10": "hazard", "e11": "water"}
    result = evaluate.copied(items, teacher, student)
    assert result["teacher_errors"] == 12 and result["same_wrong_label"] == 9
    assert result["other_wrong_label"] == 2 and result["right"] == 1
    assert result["expected_same_if_even"] == pytest.approx(11 / 6)
    few = evaluate.copied(items[:4], teacher, student)
    assert few["expected_same_if_even"] is None and len(few["items"]) == 4


def test_the_design_check_of_copied_mistakes():
    # "12 items both wrong, 9 with the teacher's label: 9 against 2 expected"
    items = tuple(task.Item(id=f"e{i}", query="x", label="water", tags=()) for i in range(12))
    teacher = {item.id: "food" for item in items}
    student = {**{f"e{i}": "food" for i in range(9)}, **{f"e{i}": "power" for i in range(9, 12)}}
    assert evaluate.copied(items, teacher, student)["expected_same_if_even"] == 2


def test_outside_strings_share_labelled_other():
    strings = [{"id": "n1"}, {"id": "n2"}, {"id": "n3"}]
    result = evaluate.outside(strings, {"n1": ("other", 0.9), "n2": ("hazard", 0.5), "n3": None})
    assert result["other"]["k"] == 1 and result["other"]["n"] == 3
    assert result["mean_top_probability"] == pytest.approx(0.7) and result["answered"] == 2


def test_the_median_seed_and_a_single_seed_note():
    scores = {0: {"overall": {"k": 30}}, 1: {"overall": {"k": 10}}, 2: {"overall": {"k": 20}}}
    assert evaluate.median_seed(scores) == 2
    assert evaluate.over_seeds({0: {"overall": {"k": 3}}})["note"] == "one seed; another may differ"


def test_soft_against_hard_needs_the_interval_and_every_seed_to_agree():
    items = tuple(task.Item(id=f"s{i}", query="x", label="water", tags=()) for i in range(40))
    right = {item.id: "water" for item in items}
    wrong = {item.id: "food" for item in items}
    result = evaluate.soft_against_hard(items, {0: right}, {0: wrong})
    assert result["sentence"] == "The soft arm scored higher." and result["note"] == "one seed; another may differ"
    same = evaluate.soft_against_hard(items, {0: right}, {0: right})
    assert same["sentence"] == "On this set the two kinds of target cannot be told apart."


# ---- the order of the experiment ----


def test_the_test_split_opens_once_per_configuration(tmp_path):
    reads = evaluate.TestReads(tmp_path / "reads.json")
    first = reads.open({"steps": 2000})
    assert first == task.load_authored().test and len(reads.reads()) == 1
    again = reads.open({"steps": 2000})
    assert again == first and reads.reads()[-1]["repeat"] is True
    with pytest.raises(evaluate.TestReadRefused):
        reads.open({"steps": 500})
    assert len(reads.reads()) == 2  # the refused read is not recorded as a read
    reads.open({"steps": 500}, change="a reviewer found a bug in the trainer")
    last = reads.reads()[-1]
    assert last["change"] == "a reviewer found a bug in the trainer"
    assert last["configuration_sha256"] == evaluate.configuration_sha256({"steps": 500})
    with pytest.raises(evaluate.TestReadRefused):
        reads.open({"steps": 2000}, change="  ")


def test_the_configuration_hash_is_canonical():
    assert evaluate.configuration_sha256({"a": 1, "b": [1, 2]}) == evaluate.configuration_sha256({"b": [1, 2], "a": 1})


def _test_split_mentions(module) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(node, ast.Attribute) and node.attr == "test":
            found.append(ast.unparse(node))
    return found


def test_the_development_step_cannot_reach_the_test_split():
    from modellab.distil import counts, train
    for module in (train, counts, experiment):
        assert _test_split_mentions(module) == [], module.__name__
    # The experiment opens the test only through `TestReads` (in evaluate), never through task.load_authored.
    assert "load_authored" not in inspect.getsource(experiment)


def test_the_candidates_were_declared_with_their_rule():
    names = [candidate["name"] for candidate in experiment.CANDIDATES]
    assert names[0] == "tiny-2000" and len(set(names)) == len(names)
    results = [{"candidate": candidate, "median_dev_right": 20} for candidate in experiment.CANDIDATES]
    assert experiment.choose(results)["name"] == "tiny-2000"  # a tie goes to the earlier candidate
    results[2]["median_dev_right"] = 21
    assert experiment.choose(results)["name"] == names[2]
    json.dumps([experiment.candidate_settings(candidate) for candidate in experiment.CANDIDATES])
