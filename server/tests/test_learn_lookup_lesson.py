"""The learn-or-look-up lesson's authored notes, questions, practice text and checks."""

from modellab.learn_lookup import lesson


def test_two_snapshots_differ_only_in_the_changed_fact():
    first, second = lesson.snapshot(1), lesson.snapshot(2)
    assert [note["name"] for note in first] == [note["name"] for note in second]
    changed = [(a["name"], a["text"], b["text"]) for a, b in zip(first, second) if a["text"] != b["text"]]
    assert changed == [("falcon-servers.txt", "Falcon has 3 servers.\nFiled by operations.",
                        "Falcon has 5 servers.\nFiled by operations.")]


def test_question_kinds_cover_the_design():
    kinds = [item["kind"] for item in lesson.questions()]
    assert set(kinds) == {"once", "many", "reworded", "changed", "absent"}
    many = next(item for item in lesson.questions() if item["kind"] == "many")
    stated = sum(note["text"].count("The Falcon team meets on Friday.") for note in lesson.snapshot(1))
    assert stated == 3 and many["expected"]["1"] == "Friday"


def test_changed_question_expects_the_snapshot_it_is_asked_against():
    changed = next(item for item in lesson.questions() if item["kind"] == "changed")
    assert changed["expected"] == {"1": "3", "2": "5"}
    assert lesson.check(changed, " 3 [1]", snapshot=1)["verdict"] == "right"
    assert lesson.check(changed, " 3 [1]", snapshot=2)["verdict"] == "wrong"


def test_no_question_or_falcon_fact_leaks_into_training_text():
    practice = lesson.practice_text(seed=0, items=400)
    notes = lesson.notes_text(1) + lesson.notes_text(2)
    for item in lesson.questions():
        assert item["text"] not in practice and item["text"] not in notes
    # The base model never reads anything about Falcon: that is what the notes add.
    assert "Falcon" not in practice
    assert lesson.leaks(practice) == [] and lesson.leaks(notes) == []
    assert lesson.leaks("Q: " + lesson.questions()[0]["text"]) == [lesson.questions()[0]["id"]]


def test_practice_text_is_the_same_every_time():
    assert lesson.practice_text(seed=0, items=50) == lesson.practice_text(seed=0, items=50)
    assert lesson.practice_text(seed=0, items=50) != lesson.practice_text(seed=1, items=50)


def test_answer_is_read_up_to_the_first_line_break_without_citation_markers():
    floor = next(item for item in lesson.questions() if item["id"] == "floor")
    result = lesson.check(floor, " 4 [1]\nQ: something else 9", snapshot=1)
    assert result["verdict"] == "right" and result["read"] == "4"
    assert lesson.check(floor, " 6\n", snapshot=1)["verdict"] == "wrong"
    unchecked = lesson.check(floor, " the rota.\n", snapshot=1)
    assert unchecked["verdict"] == "unchecked" and "no number" in unchecked["reason"]
    assert "first line break" in floor["rule"] and "[1]" in floor["rule"]


def test_unanswerable_question_wants_the_word_unknown():
    absent = next(item for item in lesson.questions() if item["kind"] == "absent")
    assert lesson.check(absent, " unknown\n", snapshot=1)["verdict"] == "right"
    assert lesson.check(absent, " 8\n", snapshot=1)["verdict"] == "wrong"
