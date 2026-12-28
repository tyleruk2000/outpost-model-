"""Scores of the narrow-model lesson, worked by hand on a 20-word list written for this test (not the authored test)."""

import pytest

from modellab.evaluation import stats
from modellab.narrow import evaluate, rule, words

TWENTY = ("battery torch water tins kettle candle radio blanket bucket filter "
          "matches stove phone charger bread rice beans soap towel shelf")
LISTED = words.from_passages([TWENTY, TWENTY, "lantern"])  # each of the twenty in 2 passages; "lantern" in one


def slip(id, query, typed, word, kind):
    return {"id": id, "part": "slip", "query": query, "slip": typed, "word": word, "kind": kind}


ITEMS = [
    slip("s1", "a vattery", "vattery", "battery", "first_key"),
    slip("s2", "my battry", "battry", "battery", "drop"),
    slip("s3", "a tortch", "tortch", "torch", "outside"),
    slip("s4", "a trch", "trch", "torch", "drop"),
    {"id": "c1", "part": "clean_rare", "query": "a lantern"},
    {"id": "o1", "part": "clean_offerable", "query": "rice beans"},
    {"id": "r1", "part": "real_word", "query": "a towel", "typed": "towel", "meant": "trowel"},
    {"id": "n1", "part": "nonsense", "query": "qzx vlorp"},
    {"id": "n2", "part": "nonsense", "query": "zz qq"},
]


def test_the_rules_answers_by_hand():
    answers = evaluate.answers(ITEMS, LISTED, lambda typed: rule.correct(typed, LISTED))
    # vattery -> battery (1 edit); battry -> battery; tortch -> torch (1 edit, 6 letters);
    # trch (4 letters, limit 1) -> torch (1 edit); "lantern" (7 letters) has no listed word within
    # 2 edits, so nothing is offered and the clean query is right.
    assert [answers[i]["right"] for i in ("s1", "s2", "s3", "s4")] == [True, True, True, True]
    assert answers["c1"] == {"offers": {"lantern": None}, "corrected": "a lantern", "right": True,
                             "said": None, "by_construction": False}
    # "qzx vlorp": both trigger, nothing near: right. "zz qq": nothing triggers: right by construction.
    assert answers["n1"]["right"] and not answers["n1"]["by_construction"]
    assert answers["n2"]["right"] and answers["n2"]["by_construction"]
    assert answers["o1"]["right"] is None and answers["o1"]["offers"] == {}
    assert answers["r1"]["right"] is None


def fixed(table):
    return lambda typed: table.get(typed)


def test_scores_and_the_confusion_by_hand():
    arm = evaluate.answers(ITEMS, LISTED, fixed({"vattery": "battery", "battry": "bread", "tortch": "torch",
                                                 "lantern": "candle", "qzx": "rice"}))
    scored = evaluate.score(ITEMS, arm)
    assert (scored["slips"]["k"], scored["slips"]["n"]) == (2, 4)  # s1, s3 right; s2 another word; s4 nothing
    assert scored["said"] == {"right word": 2, "another word": 1, "nothing": 1}
    assert (scored["outside"]["k"], scored["outside"]["n"]) == (1, 1)
    assert (scored["generator"]["k"], scored["generator"]["n"]) == (1, 3)
    assert {kind: (r["k"], r["n"]) for kind, r in scored["by_kind"].items()} == {
        "drop": (0, 2), "first_key": (1, 1), "outside": (1, 1)}
    assert (scored["clean_rare"]["k"], scored["clean_rare"]["n"]) == (0, 1)  # it offered a word for a right one
    assert scored["nonsense"] == {**scored["nonsense"], "triggered": 1, "by_construction": 1}
    assert (scored["nonsense"]["rate"]["k"], scored["nonsense"]["rate"]["n"]) == (0, 1)
    assert scored["clean_offerable"] == {"n": 1, "offered": 0}
    assert scored["real_word"] == {"n": 1, "offered": 0}
    # Two test words: under the bootstrap's 10, so no interval over words.
    assert scored["over_words"] is None
    assert scored["slips"]["low"] is None and scored["slips"]["reason"] == "too-few"  # an interval from 5 cases


def test_paired_against_the_rule_on_the_slip_cases_only():
    ruled = evaluate.answers(ITEMS, LISTED, lambda typed: rule.correct(typed, LISTED))
    arm = evaluate.answers(ITEMS, LISTED, fixed({"vattery": "battery"}))
    compared = evaluate.paired(ITEMS, arm, ruled)
    assert (compared["n"], compared["both_right"], compared["only_a"], compared["only_b"], compared["both_wrong"]) == (
        4, 1, 0, 3, 0)
    assert compared["verdict"] == "too-few"


def test_the_bootstrap_takes_one_entry_per_word_with_its_two_outcomes():
    items, table = [], {}
    for n in range(12):
        word = f"w{chr(97 + n)}ord"
        items.append(slip(f"a{n}", f"x {word}q", word + "q", word, "double"))
        items.append(slip(f"b{n}", f"y {word}z", word + "z", word, "double"))
        table[word + "q"] = word if n < 9 else None
        table[word + "z"] = word if n < 6 else None
    listed = words.from_passages([" ".join(entry["word"] for entry in items)] * 2)
    arm = evaluate.answers(items, listed, fixed(table))
    per_word = evaluate.by_word(items, arm)
    assert len(per_word) == 12 and all(len(pair) == 2 for pair in per_word)
    assert evaluate.score(items, arm)["over_words"] == pytest.approx(stats.bootstrap_rate(per_word))


def test_the_conclusion_follows_the_paired_verdicts_by_fixed_sentences():
    """The margins are the arm's development right answers minus the rule's, seed by seed."""
    better = {"verdict": "a-more"}
    worse = {"verdict": "b-more"}
    tell = {"verdict": "cannot-tell"}
    assert evaluate.conclusion([better, better, better], [3, 1, 2]) == "better"
    assert evaluate.conclusion([better, better, tell], [3, 1, 2]) == "not shown"
    assert evaluate.conclusion([better, better, better], [3, 0, 2]) == "not shown"
    assert evaluate.conclusion([{"verdict": "edge"}] * 3, [3] * 3) == "not shown"
    assert evaluate.conclusion([worse, worse, worse], [-1, -4, -2]) == "worse"
    assert evaluate.conclusion([worse, worse, worse], [-1, 0, -2]) == "not shown"
    assert evaluate.conclusion([better], [5]) == "better"  # the counted model: one comparison, no seed
    assert set(evaluate.CONCLUSIONS) == {"better", "worse", "not shown"}


def test_development_scores_are_right_when_the_offer_is_the_word():
    from modellab.narrow.examples import Case
    cases = [Case("d1", "vattery", "battery", "first_key"), Case("d2", "trch", "torch", "drop"),
             Case("d3", "zzzzzz", "kettle", "two")]
    scored = evaluate.development(cases, fixed({"vattery": "battery", "trch": "tins"}))
    assert (scored["rate"]["k"], scored["rate"]["n"]) == (1, 3)
    assert scored["outcomes"] == {"d1": True, "d2": False, "d3": False}
    assert scored["offers"] == {"d1": "battery", "d2": "tins", "d3": None}
