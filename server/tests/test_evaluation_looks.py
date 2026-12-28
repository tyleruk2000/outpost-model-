"""The lab-wide count of looks at each held-out case (`evaluation/looks.py`, lab-asr.1 phase 5).

A case is known by what is scored: its question and its expected answer, each as the
scorers and the copy check compare them. The planted ways round the count, each decided:

- the set copied (a second garden set): the same cases, so the same count;
- a case renamed (another id): the same case, the same count;
- the question's spaces, line breaks or capitals changed: the same case (the copy check's
  `question_text`), since the person has already seen how the model did on that problem;
- a case moved to another set: the same case, the same count;
- the expected answer changed (58 to 59): another case, which starts at 0; written down as
  a limit, since a case with a changed answer scores differently;
- 58 written as 58.0 or as the text "58": the same answer.
"""

import json

import pytest

from modellab.errors import LabError
from modellab.evaluation import looks
from modellab.evaluation.looks import LookLedger, identity

CASE = {"id": "h001", "question": "A garden has 5 beds with 6 plants in each bed. How many plants?",
        "expected": 30, "kind": "number", "part": "held-out"}


def test_a_case_is_known_by_its_question_and_expected_answer_only():
    assert identity(CASE) == identity({**CASE, "id": "h999"})  # renamed
    assert identity(CASE) == identity({**CASE, "part": "tuning", "source": "written", "edited": True})
    assert identity(CASE) != identity({**CASE, "expected": 31})  # another answer is another case
    assert identity(CASE) != identity({**CASE, "question": CASE["question"].replace("5 beds", "4 beds")})


@pytest.mark.parametrize("question", [
    "  A garden has 5 beds with 6 plants in each bed. How many plants?  ",
    "A GARDEN has 5 beds with 6 plants in each bed. How many plants?",
    "A garden has 5 beds\nwith 6 plants   in each bed.\tHow many plants?",
])
def test_spaces_line_breaks_and_capitals_do_not_make_another_case(question):
    assert identity({**CASE, "question": question}) == identity(CASE)


@pytest.mark.parametrize("question", [
    "A gar\u200bden has 5 beds with 6 plants in each bed. How many plants?",  # a zero-width space
    "A gar\u00adden has 5 beds with 6 plants in each bed. How many plants?",  # a soft hyphen
    "\ufeffA garden has 5 beds with 6 plants in each bed. How many plants?",  # a byte-order mark
    "A garden has \uff15 beds with \uff16 plants in each bed. How many plants?",  # full-width digits
    "A garden has 5 beds with 6 plants in each bed. How many plants\uff1f",  # a full-width question mark
])
def test_characters_that_do_not_show_or_show_the_same_do_not_make_another_case(question):
    """A question that reads the same on the page is the same case (review of phase 5):
    characters that print nothing, and compatibility forms such as full-width letters, are
    compared as their plain forms (NFKC, format characters dropped)."""
    assert identity({**CASE, "question": question}) == identity(CASE)


def test_two_honestly_different_questions_stay_two_cases():
    assert identity(CASE) != identity({**CASE, "question": CASE["question"].replace("plants?", "beds?")})
    assert identity({**CASE, "question": "a b", "expected": "c"}) != identity({**CASE, "question": "a", "expected": "b c"})


@pytest.mark.parametrize("expected", [30.0, "30", " 30 ", 30, "\uff13\uff10"])
def test_one_answer_written_several_ways_is_one_answer(expected):
    assert identity({**CASE, "expected": expected}) == identity(CASE)


def test_text_answers_are_compared_as_the_exact_text_scorer_compares_them():
    text = {**CASE, "expected": "Greenhouse B", "kind": "text"}
    assert identity(text) == identity({**text, "expected": "greenhouse b "})
    assert identity(text) != identity({**text, "expected": "Greenhouse C"})
    assert identity(text) == identity({**text, "expected": "Green\u200bhouse \uff22"})
    assert identity({**CASE, "expected": 0}) == identity({**CASE, "expected": -0.0})
    long = "1234567890123456789012345678901234567890"
    assert identity({**CASE, "expected": long}) != identity({**CASE, "expected": long[:-1] + "1"})


def test_nothing_looked_at_reads_zero_and_writes_nothing(tmp_path):
    ledger = LookLedger(tmp_path)
    assert ledger.summary([identity(CASE)]) == {"cases": 1, "looked": 0, "least": 0, "most": 0}
    assert ledger.summary([]) == {"cases": 0, "looked": 0, "least": 0, "most": 0}
    assert not (tmp_path / "evaluation").exists()


def test_each_look_adds_one_to_every_case_it_covers_once(tmp_path):
    ledger = LookLedger(tmp_path)
    one, two = identity(CASE), identity({**CASE, "question": "Another question?"})
    ledger.record([one, one, two])  # a case named twice in one look is looked at once
    ledger.record([one])
    assert ledger.counts([one, two, identity({**CASE, "expected": 1})]) == [2, 1, 0]
    assert ledger.summary([one, two]) == {"cases": 2, "looked": 2, "least": 1, "most": 2}
    kept = json.loads((tmp_path / "evaluation" / "looks.json").read_text())
    assert kept["v"] == looks.VERSION and kept["cases"] == {one: 2, two: 1}


def test_the_file_is_written_whole_and_no_temporary_file_is_left(tmp_path):
    ledger = LookLedger(tmp_path)
    ledger.record([identity(CASE)])
    assert sorted(p.name for p in (tmp_path / "evaluation").iterdir()) == ["looks.json"]


def test_the_count_is_bounded_and_a_full_count_refuses_the_look_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(looks, "MAX_CASES", 2)
    ledger = LookLedger(tmp_path)
    ledger.record(["a" * 64, "b" * 64])
    ledger.record(["a" * 64])  # an increase of a case already counted still fits
    with pytest.raises(LabError) as refused:
        ledger.record(["a" * 64, "c" * 64])
    assert refused.value.code == "evaluation_looks_full" and refused.value.status == 409
    assert ledger.counts(["a" * 64, "c" * 64]) == [2, 0]  # nothing of the refused look was written


@pytest.mark.parametrize("damage", [b"not json", b'{"v": 1, "cases": {"x": -1}}', b'{"v": 9, "cases": {}}',
                                    b'{"v": 1, "cases": {"' + b"a" * 64 + b'": true}}', b"[]"])
def test_a_damaged_count_is_never_read_as_zero(tmp_path, damage):
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "looks.json").write_bytes(damage)
    ledger = LookLedger(tmp_path)
    for read in (lambda: ledger.summary([identity(CASE)]), lambda: ledger.record([identity(CASE)])):
        with pytest.raises(LabError) as refused:
            read()
        assert refused.value.code == "evaluation_looks_damaged" and refused.value.status == 409
    assert (tmp_path / "evaluation" / "looks.json").read_bytes() == damage  # left for the person to see


def test_a_count_file_too_large_to_be_the_labs_is_not_read(tmp_path, monkeypatch):
    monkeypatch.setattr(looks, "MAX_BYTES", 64)
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "looks.json").write_text(json.dumps({"v": 1, "cases": {"a" * 64: 1, "b" * 64: 1}}))
    with pytest.raises(LabError) as refused:
        LookLedger(tmp_path).summary(["a" * 64])
    assert refused.value.code == "evaluation_looks_damaged"


def test_a_link_in_place_of_the_count_is_not_followed(tmp_path):
    (tmp_path / "evaluation").mkdir()
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"v": 1, "cases": {}}))
    (tmp_path / "evaluation" / "looks.json").symlink_to(elsewhere)
    with pytest.raises(LabError):
        LookLedger(tmp_path).record([identity(CASE)])
    assert json.loads(elsewhere.read_text()) == {"v": 1, "cases": {}}
