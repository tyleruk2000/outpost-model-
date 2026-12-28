"""The students' store (distillation phase 3b, lab-asr.4): ids the server makes, whole files, bounds, damage.

The remote-run lesson's review found four shapes of damage that made a list fail with a
500: a record nested too deep for the JSON reader, a record without its creation time, a
time of the wrong type, and a link named like a record. Each is listed here (or, the link,
left out), never fatal, and the damaged record can be deleted in Storage.
"""

import json
import os

import pytest
import torch

from modellab.distil import students, train
from modellab.distil.students import StudentStore

DEEP = "[" * 200_000 + "]" * 200_000


def record(student_id: str, **changes) -> dict:
    value = {"v": students.VERSION, "id": student_id, "set_id": "s-20261228-100000000-abcdef",
             "created": "2026-12-28T10:00:00.000+00:00", "candidate": "tiny-500", "settings": {"steps": 3},
             "plan": [{"arm": "hard", "seed": 0}], "configuration": {}, "configuration_sha256": "0" * 64,
             "rows": {"train": 1, "held": 0, "sha256": "0" * 64}, "teacher": {}, "state": "complete",
             "error": None, "runs": [], "arms": {}, "evaluation": None}
    value.update(changes)
    return value


def place(data_dir, student_id: str, text: str) -> None:
    folder = data_dir / "distil" / "students" / student_id
    folder.mkdir(parents=True)
    (folder / students.RECORD).write_text(text, encoding="utf-8")


def test_ids_are_the_servers_and_a_record_is_written_whole_and_read_back(tmp_path):
    kept = StudentStore(tmp_path)
    made = students.new_id()
    assert students.ID.fullmatch(made) and kept.valid(made) and not kept.valid("../etc") and not kept.valid(5)
    kept.write_record(record(made))
    assert kept.ids() == [made] and kept.record(made)["candidate"] == "tiny-500"
    names = os.listdir(tmp_path / "distil" / "students" / made)
    assert names == [students.RECORD]  # no temporary file left behind


def test_a_record_over_its_bound_is_refused_and_nothing_is_written(tmp_path):
    kept = StudentStore(tmp_path)
    made = students.new_id()
    with pytest.raises(ValueError, match="over its limit"):
        kept.write_record(record(made, settings={"padding": "x" * students.MAX_RECORD_BYTES}))
    assert not (tmp_path / "distil" / "students" / made / students.RECORD).exists()


DAMAGE = {
    "a record nested too deep to parse": DEEP,
    "a record with no creation time": json.dumps({k: v for k, v in record("ID").items() if k != "created"}),
    "a record whose creation time is a number": json.dumps(record("ID", created=5)),
    "a record whose creation time is not a time": json.dumps(record("ID", created="yesterday")),
    "a record cut short": json.dumps(record("ID"))[:40],
    "a record with a state the lab never writes": json.dumps(record("ID", state="dancing")),
    "a record whose plan names another arm": json.dumps(record("ID", plan=[{"arm": "medium", "seed": 0}])),
}


@pytest.mark.parametrize("damage", list(DAMAGE))
def test_a_damaged_record_is_listed_as_damaged_and_fails_no_list(tmp_path, damage):
    kept = StudentStore(tmp_path)
    good, bad = students.new_id(), "st-20261228-090000000-000000"
    kept.write_record(record(good))
    place(tmp_path, bad, DAMAGE[damage].replace('"ID"', json.dumps(bad)))
    listed = kept.records()
    assert [row["id"] for row in listed] == [good, bad]
    assert listed[1]["damaged"] is True and listed[1]["error"]["code"] == "distil_student_damaged"
    assert listed[1]["error"]["hint"]
    with pytest.raises(students.Damaged):
        kept.record(bad)


def test_a_link_named_like_a_student_is_not_listed_and_not_followed(tmp_path):
    kept = StudentStore(tmp_path)
    good = students.new_id()
    kept.write_record(record(good))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / students.RECORD).write_text(json.dumps(record("st-20261228-090000000-111111")), encoding="utf-8")
    root = tmp_path / "distil" / "students"
    os.symlink(outside, root / "st-20261228-090000000-111111")
    os.symlink(root / good, root / "st-20261228-090000000-222222")
    assert kept.ids() == [good]
    assert [row["id"] for row in kept.records()] == [good]
    with pytest.raises(Exception) as caught:
        kept.record("st-20261228-090000000-111111")
    assert getattr(caught.value, "status", None) == 404


def test_weights_are_kept_and_read_back_and_a_damaged_file_reads_as_none(tmp_path):
    kept = StudentStore(tmp_path)
    made = students.new_id()
    kept.write_record(record(made))
    model = train.make_model(train.settings("tiny"), seed=0)
    size = kept.write_weights(made, "hard", 0, model)
    assert 400_000 < size < students.MAX_WEIGHTS_BYTES
    again = train.make_model(train.settings("tiny"), seed=1)
    again.load_state_dict(kept.read_weights(made, "hard", 0))
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))
    (tmp_path / "distil" / "students" / made / students.weights_name("hard", 0)).write_bytes(b"not weights")
    assert kept.read_weights(made, "hard", 0) is None
    assert kept.read_weights(made, "soft", 0) is None


def test_the_rows_are_kept_whole_and_a_damaged_copy_reads_as_none(tmp_path):
    kept = StudentStore(tmp_path)
    made = students.new_id()
    kept.write_rows(made, [{"text": "boil water", "label": "water"}])
    assert kept.rows(made) == [{"text": "boil water", "label": "water"}]
    (tmp_path / "distil" / "students" / made / students.ROWS).write_text('{"text": "boil\n', encoding="utf-8")
    assert kept.rows(made) is None
