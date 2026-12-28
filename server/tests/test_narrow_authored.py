"""The authored test's checks by code, its ceiling counts, and the refusal to score it before the settings are frozen.

The checks run on items written here for the test against a small word list; the last
tests run them on the committed file. No test here reads an authored item's outcome.
"""

import copy
import json

import pytest

from modellab.errors import LabError
from modellab.narrow import authored, evaluate, words

PASSAGES = ["change the car battery today", "the car battery and the torch", "store water and tins today",
            "water tins torch", "a kettle"]


@pytest.fixture
def listed():
    return words.from_passages(PASSAGES)


def item(**fields):
    return {"id": "x1", "part": "slip", "query": "change car vattery", "slip": "vattery", "word": "battery",
            "kind": "first_key", **fields}


def problems(listed, items, test_words=("battery", "torch", "water", "tins")):
    return authored.item_problems(items, listed, test_words)


def test_a_slip_query_passes_when_only_its_slipped_word_triggers(listed):
    # "change" is held by one passage here, so it triggers too.
    assert problems(listed, [item()]) == {"x1": ["2 words trigger (change, vattery): exactly one must"]}
    assert problems(listed, [item(query="the car vattery")]) == {}


def test_a_slip_must_be_of_a_test_word_and_of_its_kind(listed):
    assert problems(listed, [item(query="the car vattery", word="today", slip="vattery")])["x1"] == [
        "its intended word today is not a test word", "vattery is not one first_key slip of today"]
    assert problems(listed, [item(query="the battry", slip="battry", kind="swap")])["x1"] == [
        "battry is not one swap slip of battery"]
    assert problems(listed, [item(query="the battry", slip="battry", kind="drop")]) == {}
    assert problems(listed, [item(query="the batttery", slip="batttery", kind="double")]) == {}
    assert problems(listed, [item(query="the bsttery", slip="bsttery", kind="near_key")]) == {}
    assert problems(listed, [item(query="the bpttery", slip="bpttery", kind="near_key")])["x1"] == [
        "bpttery is not one near_key slip of battery"]
    assert problems(listed, [item(query="the bzttery", slip="bzttery", kind="any_letter")]) == {}
    assert problems(listed, [item(query="the btatrey", slip="btatrey", kind="two")]) == {}


def test_outside_the_generator_is_an_added_letter_that_is_not_a_double_or_three_edits_or_more(listed):
    assert problems(listed, [item(query="the bastttery", slip="bastttery", kind="outside", outside="extra_letter")])[
        "x1"] == ["bastttery is not one added letter that is not a double in battery"]
    assert problems(listed, [item(query="the batsery", slip="batsery", kind="outside", outside="extra_letter")])[
        "x1"] == ["batsery is not one added letter that is not a double in battery"]
    assert problems(listed, [item(query="the basttery", slip="basttery", kind="outside", outside="extra_letter")]) == {}
    assert problems(listed, [item(query="the badtry", slip="badtry", kind="outside", outside="by_sound")])["x1"] == [
        "badtry is 2 edits from battery: a spelling by sound must be 3 or more"]
    assert problems(listed, [item(query="the badtaree", slip="badtaree", kind="outside", outside="by_sound")]) == {}


def test_the_other_parts_are_checked(listed):
    clean_rare = {"id": "c1", "part": "clean_rare", "query": "the kettle"}
    clean_bad = {"id": "c2", "part": "clean_rare", "query": "the car"}
    offerable = {"id": "o1", "part": "clean_offerable", "query": "the car battery"}
    offerable_bad = {"id": "o2", "part": "clean_offerable", "query": "the kettle"}
    real = {"id": "r1", "part": "real_word", "query": "water and tins", "typed": "tins", "meant": "tans"}
    real_bad = {"id": "r2", "part": "real_word", "query": "water and tins", "typed": "tins", "meant": "tins"}
    found = problems(listed, [clean_rare, clean_bad, offerable, offerable_bad, real, real_bad])
    assert found == {"c2": ["it must hold exactly one word held by one passage, and no other word that triggers"],
                     "o2": ["a word triggers (kettle): none may"],
                     "r2": ["its meant word must differ from the typed word tins"]}


def test_each_test_word_has_two_slips_of_different_kinds(listed):
    one = item(query="the battry", slip="battry", kind="drop")
    two = item(id="x2", query="the batery", slip="batery", kind="drop")
    assert authored.set_problems([one, two], ("battery",)) == [
        "battery has 2 slips of one kind (drop): its two must differ",
    ]
    assert authored.set_problems([one], ("battery", "torch")) == [
        "battery has 1 slip: each test word needs 2", "torch has 0 slips: each test word needs 2"]


def test_the_ceiling_counts_slips_beyond_the_limit_and_slips_with_another_word_as_near(listed):
    near = item(query="the tims", slip="tims", word="tins", kind="any_letter")  # tins at 1; nothing else within 1
    far = item(id="x2", query="the badtaree", slip="badtaree", kind="outside", outside="by_sound")
    tied = item(id="x3", query="the torh", slip="torh", word="torch", kind="drop")
    ceiling = authored.ceiling([near, far, tied], listed)
    assert ceiling["slips"] == 3
    assert ceiling["beyond_limit"] == 1  # badtaree is 4 edits from battery, past the limit of 2
    # torh: 1 edit from torch, and is any other offerable word within 1? "the" is 2. So none tied.
    assert ceiling["another_as_near"] == 0
    rival = words.from_passages(PASSAGES + ["time", "time"])
    assert authored.ceiling([near], rival)["another_as_near"] == 1  # "time" is one edit from "tims" too


def test_the_test_is_refused_while_no_frozen_configuration_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "FROZEN_FILE", tmp_path / "frozen.json")
    with pytest.raises(LabError) as raised:
        evaluate.authored_for_scoring()
    assert raised.value.code == "narrow_not_frozen" and raised.value.status == 409


def test_no_code_path_reads_the_authored_items_but_through_the_frozen_gate():
    """Only `authored.load` reads the file; only `evaluate.authored_for_scoring` calls it for scores."""
    from pathlib import Path
    package = Path(authored.__file__).parent
    readers = sorted(path.name for path in package.glob("*.py") if "AUTHORED_FILE" in path.read_text(encoding="utf-8"))
    assert readers == ["authored.py"]
    callers = sorted(path.name for path in package.glob("*.py")
                     if "authored.load(" in path.read_text(encoding="utf-8"))
    assert callers == ["evaluate.py"]
    source = Path(evaluate.__file__).read_text(encoding="utf-8")
    assert source.count("authored.load(") == 1


# ---------------------------------------------------------------- the committed file


def test_every_committed_item_passes_the_checks_by_code():
    from modellab.narrow import examples
    data = authored.load()
    listed = words.sample()
    test_words = examples.split(listed).test
    assert authored.item_problems(data["items"], listed, test_words) == {}
    assert authored.set_problems(data["items"], test_words) == []
    assert authored.totals_problems(data["items"]) == []
    assert data["written_by"] and data["checked_by"] and data["written_on"] == "2026-12-28"
    assert len(authored.nonsense()) == 30
    assert len(authored.queries()) == 350


def test_the_committed_ceiling_recomputes_and_names_the_file():
    kept = json.loads(authored.CEILING_FILE.read_text(encoding="utf-8"))
    made = authored.ceiling(authored.load()["items"], words.sample())
    assert {key: kept[key] for key in made} == made
    assert kept["authored_sha256"] == authored.file_sha256()
