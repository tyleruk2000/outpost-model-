"""The lab-wide count of looks at each held-out case (`evaluation/looks.py`, lab-asr.1 phase 5).

A case is known by its question alone, as the copy check compares it (the coordinator's
choice after the phase 5 review, 28 December 2026: a corrected expected answer does not make
the problem unseen). The planted ways round the count, each decided:

- the set copied (a second garden set): the same cases, so the same count;
- a case renamed (another id): the same case, the same count;
- the question's spaces, line breaks or capitals changed: the same case (the copy check's
  `question_text`), since the person has already seen how the model did on that problem;
- a case moved to another set: the same case, the same count;
- the expected answer changed (58 to 59): the same case, the same count, since the person
  has seen how the model did on that problem;
- a question reworded or with other numbers: another case, which starts at 0 (a limit).

Files written before this change (version 1) hold identities of the question and the
expected answer together. They are read as `earlier`: a case's count is the larger of its
entry and its earlier one, so no count goes down; the first look that counts it writes the
new entry and drops the earlier one, which can then never be the larger.
"""

import hashlib
import json

import pytest

from modellab.errors import LabError
from modellab.evaluation import looks
from modellab.evaluation.looks import LookLedger, earlier_identity, identity, key

CASE = {"id": "h001", "question": "A garden has 5 beds with 6 plants in each bed. How many plants?",
        "expected": 30, "kind": "number", "part": "held-out"}


def test_a_case_is_known_by_its_question_only():
    assert identity(CASE) == identity({**CASE, "id": "h999"})  # renamed
    assert identity(CASE) == identity({**CASE, "part": "tuning", "source": "written", "edited": True})
    assert identity(CASE) == identity({**CASE, "expected": 31})  # a corrected answer is the same case
    assert identity(CASE) == identity({**CASE, "expected": "Greenhouse B", "kind": "text"})
    assert identity(CASE) != identity({**CASE, "question": CASE["question"].replace("5 beds", "4 beds")})
    assert identity(CASE) != earlier_identity(CASE)  # the two kinds never share a hash


@pytest.mark.parametrize("question", [
    "  A garden has 5 beds with 6 plants in each bed. How many plants?  ",
    "A GARDEN has 5 beds with 6 plants in each bed. How many plants?",
    "A garden has 5 beds\nwith 6 plants   in each bed.\tHow many plants?",
])
def test_spaces_line_breaks_and_capitals_do_not_make_another_case(question):
    assert identity({**CASE, "question": question}) == identity(CASE)


@pytest.mark.parametrize("question", [
    "A gar​den has 5 beds with 6 plants in each bed. How many plants?",  # a zero-width space
    "A gar­den has 5 beds with 6 plants in each bed. How many plants?",  # a soft hyphen
    "﻿A garden has 5 beds with 6 plants in each bed. How many plants?",  # a byte-order mark
    "A garden has ５ beds with ６ plants in each bed. How many plants?",  # full-width digits
    "A garden has 5 beds with 6 plants in each bed. How many plants？",  # a full-width question mark
])
def test_characters_that_do_not_show_or_show_the_same_do_not_make_another_case(question):
    """A question that reads the same on the page is the same case (review of phase 5):
    characters that print nothing, and compatibility forms such as full-width letters, are
    compared as their plain forms (NFKC, format characters dropped)."""
    assert identity({**CASE, "question": question}) == identity(CASE)


def test_two_honestly_different_questions_stay_two_cases():
    assert identity(CASE) != identity({**CASE, "question": CASE["question"].replace("plants?", "beds?")})
    assert earlier_identity({**CASE, "question": "a b", "expected": "c"}) != earlier_identity(
        {**CASE, "question": "a", "expected": "b c"})


# The earlier identity (version 1 files) is unchanged, so the counts those files hold are found.
@pytest.mark.parametrize("expected", [30.0, "30", " 30 ", 30, "３０"])
def test_the_earlier_identity_reads_one_answer_written_several_ways_as_one(expected):
    assert earlier_identity({**CASE, "expected": expected}) == earlier_identity(CASE)


def test_the_earlier_identity_compares_text_answers_as_the_exact_text_scorer_does():
    text = {**CASE, "expected": "Greenhouse B", "kind": "text"}
    assert earlier_identity(text) == earlier_identity({**text, "expected": "greenhouse b "})
    assert earlier_identity(text) != earlier_identity({**text, "expected": "Greenhouse C"})
    assert earlier_identity(text) == earlier_identity({**text, "expected": "Green​house Ｂ"})
    assert earlier_identity({**CASE, "expected": 0}) == earlier_identity({**CASE, "expected": -0.0})
    long = "1234567890123456789012345678901234567890"
    assert earlier_identity({**CASE, "expected": long}) != earlier_identity({**CASE, "expected": long[:-1] + "1"})


def test_the_earlier_identity_is_the_one_version_1_wrote():
    """Pinned: the SHA-256 of the question and the answer as version 1 joined them."""
    raw = json.dumps(["a garden has 5 beds with 6 plants in each bed. how many plants?", "30"],
                     ensure_ascii=False, separators=(",", ":"))
    assert earlier_identity(CASE) == hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
    assert ledger.counts([one, two, identity({**CASE, "question": "Never asked?"})]) == [2, 1, 0]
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
                                    b'{"v": 1, "cases": {"' + b"a" * 64 + b'": true}}', b"[]",
                                    b'{"v": 2, "cases": {}, "tuned": []}',  # no earlier entries
                                    b'{"v": 2, "cases": {}, "earlier": {"' + b"a" * 64 + b'": 0}, "tuned": [], '
                                    b'"tuned_earlier": []}',
                                    b'{"v": 2, "cases": {}, "earlier": {}, "tuned": [], "tuned_earlier": ["x"]}'])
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


def _write_version_1(tmp_path, cases, tuned=()):
    (tmp_path / "evaluation").mkdir(exist_ok=True)
    (tmp_path / "evaluation" / "looks.json").write_text(json.dumps({"v": 1, "cases": cases, "tuned": list(tuned)}))


def test_a_count_written_the_earlier_way_is_read_and_never_goes_down(tmp_path):
    _write_version_1(tmp_path, {earlier_identity(CASE): 3})
    ledger = LookLedger(tmp_path)
    assert ledger.counts([key(CASE)]) == [3]
    assert ledger.summary([key(CASE)]) == {"cases": 1, "looked": 1, "least": 3, "most": 3}
    assert ledger.record([key(CASE)]) == [4]
    kept = json.loads((tmp_path / "evaluation" / "looks.json").read_text())
    assert kept["v"] == looks.VERSION == 2 and kept["cases"] == {identity(CASE): 4} and kept["earlier"] == {}
    # Now the answer can be corrected without the count starting again.
    assert ledger.counts([key({**CASE, "expected": 31})]) == [4]


def test_a_corrected_answer_in_an_earlier_file_reads_at_least_what_it_read_before(tmp_path):
    """Two version 1 entries for one question with two answers (looked at 5 and 2 times): each
    case reads at least its own earlier count, and a look adds to the larger of what it finds."""
    a, b = CASE, {**CASE, "expected": 31}
    _write_version_1(tmp_path, {earlier_identity(a): 5, earlier_identity(b): 2})
    ledger = LookLedger(tmp_path)
    assert ledger.counts([key(a), key(b)]) == [5, 2]
    assert ledger.record([key(b)]) == [3]
    assert ledger.counts([key(a), key(b)]) == [5, 3]  # the 5 is kept for the case that holds it
    assert ledger.record([key(a)]) == [6]
    assert ledger.counts([key(a), key(b)]) == [6, 6]
    kept = json.loads((tmp_path / "evaluation" / "looks.json").read_text())
    assert kept["cases"] == {identity(a): 6} and kept["earlier"] == {}
    assert ledger.record([key(a), key(b)]) == [7]  # one question, one case, counted once


def test_two_earlier_entries_of_one_question_in_one_look_count_from_the_larger(tmp_path):
    a, b = CASE, {**CASE, "expected": 31}
    _write_version_1(tmp_path, {earlier_identity(a): 5, earlier_identity(b): 2})
    ledger = LookLedger(tmp_path)
    assert ledger.record([key(b), key(a)]) == [6]
    assert ledger.summary([key(a), key(b)]) == {"cases": 1, "looked": 1, "least": 6, "most": 6}


def test_a_tuning_record_written_the_earlier_way_is_kept(tmp_path):
    other = {**CASE, "question": "Another question?"}
    _write_version_1(tmp_path, {}, tuned=[earlier_identity(CASE)])
    ledger = LookLedger(tmp_path)
    assert ledger.tuned([key(CASE), key(other)]) == {identity(CASE)}
    assert ledger.tuned([key({**CASE, "expected": 31})]) == set()  # as before: that hash held only 30
    ledger.scored_as_tuning([key(other)])
    ledger.record([key(other)])
    assert ledger.tuned([key(CASE), key(other)]) == {identity(CASE), identity(other)}
    kept = json.loads((tmp_path / "evaluation" / "looks.json").read_text())
    assert kept["tuned"] == [identity(other)] and kept["tuned_earlier"] == [earlier_identity(CASE)]


def test_earlier_entries_count_towards_the_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(looks, "MAX_CASES", 2)
    _write_version_1(tmp_path, {earlier_identity(CASE): 1, "e" * 64: 1})
    ledger = LookLedger(tmp_path)
    with pytest.raises(LabError) as refused:
        ledger.record([key({**CASE, "question": "Another question?"})])
    assert refused.value.code == "evaluation_looks_full"
    assert ledger.record([key(CASE)]) == [2]  # its earlier entry is dropped as its new one is written


def test_a_damaged_earlier_file_still_refuses_the_look(tmp_path):
    _write_version_1(tmp_path, {earlier_identity(CASE): 0})
    with pytest.raises(LabError) as refused:
        LookLedger(tmp_path).record([key(CASE)])
    assert refused.value.code == "evaluation_looks_damaged"


def test_carrying_moves_earlier_entries_to_the_question_and_never_lowers_a_count(tmp_path):
    """Review: what an edit or a deletion does first, so an answer corrected afterwards keeps
    the count and the tuning mark (`LookLedger.carry`)."""
    a, other = CASE, {**CASE, "question": "Another question?"}
    _write_version_1(tmp_path, {earlier_identity(a): 5, earlier_identity(other): 2}, tuned=[earlier_identity(a)])
    ledger = LookLedger(tmp_path)
    ledger.carry([key(a)])
    kept = json.loads((tmp_path / "evaluation" / "looks.json").read_text())
    assert kept["cases"] == {identity(a): 5} and kept["earlier"] == {earlier_identity(other): 2}
    assert kept["tuned"] == [identity(a)] and kept["tuned_earlier"] == []
    corrected = {**a, "expected": 31}
    assert ledger.counts([key(corrected), key(other)]) == [5, 2]
    assert ledger.tuned([key(corrected)]) == {identity(a)}
    before = (tmp_path / "evaluation" / "looks.json").read_bytes()
    ledger.carry([key(a), key({**CASE, "question": "Never asked?"})])  # nothing to move writes nothing
    assert (tmp_path / "evaluation" / "looks.json").read_bytes() == before


def test_carrying_over_a_damaged_count_moves_nothing_and_is_not_refused(tmp_path):
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "looks.json").write_bytes(b"not json")
    LookLedger(tmp_path).carry([key(CASE)])
    assert (tmp_path / "evaluation" / "looks.json").read_bytes() == b"not json"


def test_a_tuning_run_of_cases_the_earlier_record_holds_starts_at_the_bound(tmp_path, monkeypatch):
    """Review: a version 1 record at the bound named every case of the run, so the run started
    before; it must still start (the earlier mark is moved, not added beside)."""
    monkeypatch.setattr(looks, "MAX_CASES", 1)
    _write_version_1(tmp_path, {}, tuned=[earlier_identity(CASE)])
    ledger = LookLedger(tmp_path)
    ledger.scored_as_tuning([key(CASE)])
    assert ledger.tuned([key({**CASE, "expected": 31})]) == {identity(CASE)}
