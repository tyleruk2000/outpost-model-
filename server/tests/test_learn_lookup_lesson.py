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
    # The reworded questions' wordings are new to every model, whatever the team.
    assert "On what floor is the" not in practice and "When does the" not in practice


def test_practice_mostly_asks_about_a_passage_with_made_up_names_and_values():
    pieces = lesson.practice_pieces(seed=0, items=2000)
    with_passage = [piece for piece in pieces if "\n[1] " in piece and not piece.endswith(" unknown\n")]
    assert 0.5 < len(with_passage) / len(pieces) < 0.6
    # The answer is the value the passage states, followed by its citation.
    for piece in with_passage[:200]:
        passage = piece.split("\n[1] ", 1)[1].split("\nQ: ", 1)[0]
        answer = piece.rsplit("\nA: ", 1)[1].removesuffix(" [1]\n")
        assert answer in passage
        assert not any(team in passage for team in lesson.TEAMS)
    # Many different wordings of the notes and questions, not one template.
    openings = {" ".join(piece.rsplit("\nQ: ", 1)[1].split(" ")[:3]) for piece in with_passage}
    assert len(openings) >= 8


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


def test_reading_check_asks_new_passages_the_practice_never_names():
    items = lesson.reading_check(count=60)
    practice = lesson.practice_text(seed=0, items=3000)
    assert len(items) == 60 and len({item["prompt"] for item in items}) == 60
    for item in items:
        name = item["name"]
        assert name not in practice and name != "Falcon"
        assert item["prompt"].endswith("\nA:") and "\n[1] " in item["prompt"]
        passage = item["prompt"].split("\n[1] ", 1)[1].split("\nQ: ", 1)[0]
        assert item["expected"] in passage
        assert lesson.check_reading(item, " " + item["expected"] + " [1]\n")["verdict"] == "right"
    assert {item["key"] for item in items} == set(lesson.READING_KEYS)
    assert lesson.reading_check(count=60) == items


def test_reading_check_says_what_ignoring_the_passage_would_score():
    items = lesson.reading_check(count=60)
    # 20 server counts (2 to 9), 20 floors (1 to 9), 20 days (5 weekdays).
    assert abs(lesson.reading_chance(items) - (20 / 8 + 20 / 9 + 20 / 5)) < 1e-9


def test_practice_gives_each_digit_contexts_of_its_own():
    pieces = lesson.practice_pieces(seed=0, items=2000)
    counting = [piece for piece in pieces if piece.startswith("Count: ")]
    words = [piece for piece in pieces if piece[0].isdigit() and " is " in piece]
    assert len(counting) > 40 and len(words) > 40
    assert all(f"{n} is {word}." in "".join(words) for n, word in enumerate(lesson._WORDS) if n)
