"""The lesson's authored notes (two snapshots), fixed questions, practice text and checks.

Everything here is teaching data written for the lesson, not anyone's real notes. The
notes follow the knowledge-base lab's changed-note example: "Falcon has 3 servers",
later 5. The questions are kept out of every text any model trains on; `leaks` is the
test the run applies before training.
"""

from functools import cache
import json
from pathlib import Path
import random
import re

from modellab.knowledge.prompts import INSTRUCTIONS, assemble_text
from modellab.thinking.checks import check_answer, describe

_FILE = Path(__file__).with_name("lesson.json")
KINDS = ("once", "many", "reworded", "changed", "absent")
# A citation marker such as "[1]": removed before an answer is checked.
_MARKER = re.compile(r"\[\d{1,6}\]")
_THINKING_LEAD = "Reads only the answer, not the thinking. "
READ_RULE = ("The answer is the generated text up to the first line break (the model goes on to write "
             "a next question of its own). Citation markers such as [1] are removed before it is read. ")


@cache
def _data() -> dict:
    return json.loads(_FILE.read_text(encoding="utf-8"))


def collection() -> str:
    """The made-up notes collection's name."""
    return _data()["collection"]


def snapshot(number: int) -> list[dict]:
    """Copies of the notes in snapshot 1 or 2, each a file name and its text."""
    return [dict(note) for note in _data()["snapshots"][str(number)]]


def notes_text(number: int) -> str:
    """The notes of one snapshot as one training text, one blank line between notes."""
    return "\n\n".join(note["text"] for note in snapshot(number)) + "\n"


def _check_for(item: dict, number: int) -> dict:
    check = dict(item["check"])
    expected = item["expected"][str(number)]
    if check["type"] == "number":
        check["number"] = int(expected)
    elif check["type"] == "names":
        check["name"] = expected
    return check


def rule(item: dict, number: int = 1) -> str:
    """The rule as the screen shows it, written from the settings `check` applies."""
    return READ_RULE + describe(_check_for(item, number)).removeprefix(_THINKING_LEAD)


def questions() -> list[dict]:
    """Copies of the fixed questions in teaching order, each with its rule."""
    return [{**item, "rule": rule(item)} for item in _data()["questions"]]


def read_answer(output: str) -> str:
    """The part of a generated continuation that is checked: the first line, markers removed."""
    return _MARKER.sub("", output.split("\n", 1)[0]).strip()


def check(item: dict, output: str, *, snapshot: int) -> dict:
    """Check one generated continuation against the answer the given snapshot supports.

    Reuses the thinking lesson's checker (numbers by value, a name among a list, a word),
    which says "unchecked" with its reason rather than guess."""
    read = read_answer(output)
    result = check_answer({"check": _check_for(item, snapshot)}, read)
    return {**result, "read": read, "expected": item["expected"][str(snapshot)],
            "rule": rule(item, snapshot)}


def leaks(text: str) -> list[str]:
    """Ids of the fixed questions whose exact wording appears in `text`."""
    return [item["id"] for item in _data()["questions"] if item["text"] in text]


# The practice text the base model learns from before it sees any notes: made-up notes
# about other teams, and questions in the knowledge-base lab's own layout. It never
# names Falcon. It has three kinds of question, so the base practises each skill the
# arms rely on: answering from what it has read before (no passage), answering from a
# passage placed in its input, and answering "unknown" when neither holds the answer.
TEAMS = ("Heron", "Kestrel", "Osprey", "Wren", "Robin", "Swift", "Plover", "Merlin", "Curlew", "Lapwing",
         "Dunlin", "Gannet", "Puffin", "Sparrow", "Finch", "Linnet", "Thrush", "Starling", "Martin", "Swallow")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_FILERS = ("operations", "facilities", "the office", "the rota team")
_SYLLABLES = ("ka", "lo", "mi", "ren", "to", "vy", "sa", "dor", "pel", "qu", "zi", "bra", "fen", "gol", "har", "ix")
_PRACTICE_QUESTIONS = (("How many servers does {n} have?", "servers"),
                       ("Which floor is the {n} room on?", "floor"),
                       ("Which day does the {n} team meet?", "day"))
_PRACTICE_ABSENT = ("How many printers does {n} have?", "Which colour is the {n} door?")


def _facts(r: random.Random) -> dict:
    return {"servers": r.randint(1, 9), "floor": r.randint(1, 9), "day": r.choice(DAYS)}


def _sentence(name: str, facts: dict, key: str) -> str:
    return {"servers": f"{name} has {facts['servers']} servers.",
            "floor": f"The {name} room is on floor {facts['floor']}.",
            "day": f"The {name} team meets on {facts['day']}."}[key]


def _note(r: random.Random, name: str, facts: dict, key: str) -> str:
    return _sentence(name, facts, key) + "\nFiled by " + r.choice(_FILERS) + "."


def _made_up_name(r: random.Random) -> str:
    return "".join(r.choice(_SYLLABLES) for _ in range(r.randint(2, 3))).capitalize()


def practice_text(*, seed: int, items: int) -> str:
    """The base model's training text: `items` practice pieces drawn with `seed`.

    A quarter are questions about the twenty fixed teams with no passage, answered from
    their notes, which are also in the text. Just under half put one note in the input
    and ask about it; these use made-up team names and values, so the only way to answer
    is to read the passage. About an eighth ask something no note says, answered
    "unknown". The rest are the fixed teams' notes on their own."""
    r = random.Random(seed)
    world = {name: _facts(r) for name in TEAMS}
    keys = [key for _, key in _PRACTICE_QUESTIONS]
    pieces = []
    for _ in range(items):
        name = r.choice(TEAMS)
        roll = r.random()
        if roll < 0.25:
            question, key = r.choice(_PRACTICE_QUESTIONS)
            answer = world[name][key]
            pieces.append(f"{INSTRUCTIONS}Q: {question.format(n=name)}\nA: {answer}\n")
        elif roll < 0.7:
            question, key = r.choice(_PRACTICE_QUESTIONS)
            made_up = _made_up_name(r)
            facts = _facts(r)
            text, _ = assemble_text(question.format(n=made_up), [{"id": "p", "text": _note(r, made_up, facts, key)}])
            pieces.append(f"{text} {facts[key]} [1]\n")
        elif roll < 0.82:
            question = r.choice(_PRACTICE_ABSENT).format(n=name)
            if r.random() < 0.5:
                passage = _note(r, name, world[name], r.choice(keys))
                text, _ = assemble_text(question, [{"id": "p", "text": passage}])
            else:
                text = f"{INSTRUCTIONS}Q: {question}\nA:"
            pieces.append(f"{text} unknown\n")
        else:
            pieces.append(_note(r, name, world[name], r.choice(keys)) + "\n")
    return "".join(pieces)
