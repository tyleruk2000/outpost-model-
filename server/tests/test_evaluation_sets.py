"""The evaluation lesson's kept sets (`evaluation/sets.py`), phase 3.

Sets are written whole and checked by `cases.check` first; the lab's own fields (`v`,
`id`, `created`, `held_out_looks`, each case's `source` and `edited`) cannot be set from
the page; the held-out look counter only goes up; at most 20 sets.
"""

import json
import os

import pytest

from modellab.errors import LabError
from modellab.evaluation import cases
from modellab.evaluation.sets import SetStore


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def _path(data, set_id):
    return data / "evaluation" / "sets" / f"{set_id}.json"


def _written(**changes):
    body = {"name": "Greenhouses", "cases": [
        {"id": "a", "question": "Which greenhouse has the most plants? Answer with its letter.", "expected": "B",
         "kind": "text", "part": "tuning", "source": "generated", "edited": True},
        {"id": "b", "question": "How many beds are there?", "expected": 4, "kind": "number", "part": "held-out"}],
        "prompts": [{"id": "plain", "system": "Answer briefly.", "examples": []}]}
    body.update(changes)
    return body


def test_the_shipped_set_is_kept_under_its_id_and_a_second_copy_beside_it(data):
    sets = SetStore(data)
    assert sets.ids() == [] and sets.summaries() == []
    first = sets.create({"from": "garden"})
    assert first["id"] == "garden" and first["held_out_looks"] == 0 and len(first["cases"]) == 140
    assert json.loads(_path(data, "garden").read_bytes()) == first == sets.get("garden")
    second = sets.create({"from": "garden"})
    assert second["id"] == "garden-2" and sets.ids() == ["garden", "garden-2"]
    summary = sets.summaries()[0]
    assert summary == {"id": "garden", "name": "Garden watering", "created": first["created"], "cases": 140,
                       "tuning": 40, "held_out": 100, "prompts": ["template", "example-line", "steps", "leaky"],
                       "own_judge_prompts": False, "held_out_looks": 0}


def test_a_generated_set_holds_the_count_asked_with_the_starter_prompts(data):
    made = SetStore(data).create({"from": "generated", "name": "Two hundred", "template": "two-steps-removed",
                                  "seed": 7, "count": 200})
    assert made["id"].startswith("s-") and len(made["cases"]) == 200
    assert {c["part"] for c in made["cases"]} == {"tuning"}
    leaky = next(p for p in made["prompts"] if p["id"] == "leaky")
    assert [e["question"] for e in leaky["examples"]] == [c["question"] for c in made["cases"][:3]]
    assert cases.check(made).ok


@pytest.mark.parametrize("body, field", [
    ({"from": "generated", "name": "x", "template": "nope", "seed": 1, "count": 5}, "template"),
    ({"from": "generated", "name": "x", "template": "one-step", "seed": -1, "count": 5}, "seed"),
    ({"from": "generated", "name": "x", "template": "one-step", "seed": 1, "count": 201}, "count"),
    ({"from": "generated", "name": "x", "template": "one-step", "seed": 1, "count": 200}, "count"),  # 61 usable
    ({"from": "elsewhere"}, "from"),
])
def test_a_generated_set_is_refused_naming_the_field(data, body, field):
    with pytest.raises(LabError) as raised:
        SetStore(data).create(body)
    assert raised.value.status == 422 and field in raised.value.message
    assert SetStore(data).ids() == []


def test_a_written_set_gets_the_labs_own_fields_and_every_case_is_written(data):
    sets = SetStore(data)
    made = sets.create({**_written(), "id": "chosen", "held_out_looks": 9, "created": "then", "v": 7})
    assert made["id"].startswith("s-") and made["held_out_looks"] == 0 and made["created"] != "then"
    assert made["v"] == cases.VERSION
    assert [(c["source"], c["edited"]) for c in made["cases"]] == [("written", False), ("written", False)]


def test_a_set_the_check_refuses_is_not_written_and_every_field_is_named(data):
    sets = SetStore(data)
    body = _written()
    body["cases"][0]["expected"] = ""
    body["cases"][1]["question"] = body["cases"][0]["question"]
    with pytest.raises(LabError) as raised:
        sets.create(body)
    assert raised.value.code == "evaluation_set_refused" and raised.value.status == 422
    assert "cases[0].expected" in raised.value.message and "cases[1].question" in raised.value.message
    assert sets.ids() == []


def test_a_change_keeps_the_labs_fields_and_marks_what_was_edited(data):
    sets = SetStore(data)
    kept = sets.create({"from": "garden"})
    for _ in range(2):
        sets.look("garden")
    body = json.loads(json.dumps(kept))
    body.update(held_out_looks=0, created="then", id="other")
    body["cases"][0]["question"] += " Show your working."
    body["cases"][1]["part"] = "held-out"  # moving a case is not an edit of its text
    body["cases"][2]["source"] = "written"
    body["cases"].append({"id": "mine", "question": "How many beds?", "expected": 3, "kind": "number",
                          "part": "tuning", "source": "generated", "edited": True})
    changed = sets.change("garden", body)
    assert changed["id"] == "garden" and changed["held_out_looks"] == 2 and changed["created"] == kept["created"]
    assert changed["cases"][0]["edited"] is True and changed["cases"][1]["edited"] is False
    assert changed["cases"][1]["part"] == "held-out" and changed["cases"][2]["source"] == "generated"
    assert changed["cases"][-1]["source"] == "written" and changed["cases"][-1]["edited"] is False
    # Edited stays edited, even when the text is put back.
    body["cases"][0]["question"] = kept["cases"][0]["question"]
    assert sets.change("garden", body)["cases"][0]["edited"] is True
    assert sets.get("garden") == sets.change("garden", body)


def test_own_judge_prompts_are_checked_and_can_be_removed(data):
    sets = SetStore(data)
    kept = sets.create({"from": "garden"})
    own = [{"id": "mine", "kind": "single", "inverted": False, "text": "{question} {reply} YES or NO?"}]
    assert sets.change("garden", {**kept, "judge_prompts": own})["judge_prompts"] == own
    with pytest.raises(LabError) as raised:
        sets.change("garden", {**kept, "judge_prompts": [{**own[0], "text": "{reply:>9999}"}]})
    assert "judge_prompts[0].text" in raised.value.message
    assert "judge_prompts" not in sets.change("garden", {**kept, "judge_prompts": None})


def test_generated_cases_join_a_part_with_the_next_ids(data):
    sets = SetStore(data)
    sets.create({"from": "garden"})
    grown = sets.generate("garden", "two-steps", 3, 5, "tuning")
    assert [c["id"] for c in grown["cases"][-5:]] == ["t041", "t042", "t043", "t044", "t045"]
    assert all(c["part"] == "tuning" and c["source"] == "generated" for c in grown["cases"][-5:])
    held = sets.generate("garden", "two-steps", 4, 2, "held-out")
    assert [c["id"] for c in held["cases"][-2:]] == ["h101", "h102"]
    questions = [c["question"] for c in held["cases"]]
    assert len(set(questions)) == len(questions)
    with pytest.raises(LabError) as raised:
        sets.generate("garden", "two-steps", 5, 54, "tuning")  # 147 + 54 > 200
    assert raised.value.status == 422 and len(sets.get("garden")["cases"]) == 147
    with pytest.raises(LabError):
        sets.generate("garden", "two-steps", 5, 1, "both")


def test_the_held_out_look_counter_only_goes_up(data):
    sets = SetStore(data)
    sets.create({"from": "garden"})
    assert [sets.look("garden") for _ in range(3)] == [1, 2, 3]
    assert SetStore(data).get("garden")["held_out_looks"] == 3  # kept on disk


def test_at_most_twenty_sets_are_kept(data):
    sets = SetStore(data)
    for _ in range(cases.MAX_SETS):
        sets.create(_written())
    with pytest.raises(LabError) as raised:
        sets.create({"from": "garden"})
    assert raised.value.code == "evaluation_sets_full" and len(sets.ids()) == cases.MAX_SETS


def test_a_missing_damaged_or_linked_set_is_not_served(data, tmp_path):
    sets = SetStore(data)
    with pytest.raises(LabError) as raised:
        sets.get("nothing")
    assert raised.value.status == 404
    with pytest.raises(LabError):
        sets.get("../x")
    sets.create({"from": "garden"})
    _path(data, "garden").write_text("{not json")
    with pytest.raises(LabError) as raised:
        sets.get("garden")
    assert raised.value.code == "evaluation_set_damaged"
    assert sets.summaries()[0]["error"]["code"] == "evaluation_set_damaged"
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(cases.shipped_set("x")))
    os.symlink(outside, _path(data, "linked"))
    with pytest.raises(LabError) as raised:
        sets.get("linked")
    assert raised.value.status == 404
    # A temporary file a crash left is not a set.
    (_path(data, "garden").parent / ".garden.json.tmp").write_text("{}")
    assert ".garden" not in "".join(sets.ids())


def test_a_link_in_place_of_the_sets_folder_is_refused(data, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (data / "evaluation").mkdir()
    os.symlink(outside, data / "evaluation" / "sets")
    with pytest.raises(LabError) as raised:
        SetStore(data).create({"from": "garden"})
    assert raised.value.code == "evaluation_folder"
    assert list(outside.iterdir()) == []
