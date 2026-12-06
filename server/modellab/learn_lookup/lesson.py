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
#
# Reading a passage is the skill arm D needs, so most pieces practise it, with many
# made-up names, six kinds of fact, several wordings of each note and question, and
# sometimes a second fact in the same note, so that copying the right value means
# finding the fact the question asks about. The wordings of the two "asked in other
# words" questions ("On what floor ...", "When does ...") are kept out, so those
# questions stay new to every model.
TEAMS = ("Heron", "Kestrel", "Osprey", "Wren", "Robin", "Swift", "Plover", "Merlin", "Curlew", "Lapwing",
         "Dunlin", "Gannet", "Puffin", "Sparrow", "Finch", "Linnet", "Thrush", "Starling", "Martin", "Swallow")
# Names for passage questions besides the made-up ones: ordinary words and birds, so
# that a real-sounding name such as Falcon's is also read from its passage. None is a
# fixed team, and none is Falcon.
OTHER_NAMES = ("Anchor", "Beacon", "Birch", "Cedar", "Comet", "Delta", "Ember", "Fern", "Glacier", "Granite",
               "Harbour", "Hazel", "Iris", "Juniper", "Lantern", "Maple", "Meadow", "Nova", "Orbit", "Pebble",
               "Quartz", "Ridge", "Saffron", "Summit", "Thistle", "Tundra", "Willow", "Cobalt", "Flint", "Garnet",
               "Stork", "Ibis", "Egret", "Rook", "Jay", "Pipit", "Tern", "Shrike", "Bunting", "Nightjar",
               "Grebe", "Avocet", "Godwit", "Fulmar", "Skua", "Siskin", "Twite", "Chough", "Bittern", "Redwing")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_FILERS = ("operations", "facilities", "the office", "the rota team")
_SYLLABLES = ("ka", "lo", "mi", "ren", "to", "vy", "sa", "dor", "pel", "qu", "zi", "bra", "fen", "gol", "har", "ix",
              "ne", "ost", "rul", "wen", "ca", "bel", "mor", "tis")
# Each kind of fact: the ways a note states it, and the ways a question asks for it.
_FACTS = {
    "servers": (("{n} has {v} servers.", "There are {v} servers at {n}.", "{n} runs {v} servers."),
                ("How many servers does {n} have?", "How many servers are at {n}?", "What number of servers does {n} run?")),
    "floor": (("The {n} room is on floor {v}.", "The room for {n} is on floor {v}.", "Floor {v} holds the {n} room."),
              ("Which floor is the {n} room on?", "What floor is the {n} room on?", "Which floor holds the {n} room?")),
    "day": (("The {n} team meets on {v}.", "The {n} team meets every {v}.", "On {v} the {n} team meets."),
            ("Which day does the {n} team meet?", "What day does the {n} team meet on?", "On which day does the {n} team meet?")),
    "racks": (("{n} has {v} racks.", "There are {v} racks at {n}."),
              ("How many racks does {n} have?", "How many racks are at {n}?")),
    "laptops": (("{n} has {v} laptops.", "{n} keeps {v} laptops."),
                ("How many laptops does {n} have?", "How many laptops does {n} keep?")),
    "staff": (("{v} people work at {n}.", "{n} has {v} staff."),
              ("How many people work at {n}?", "How many staff does {n} have?")),
}
_KEYS = tuple(_FACTS)
_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_BEFORE = ("", "", "", "Reminder: ", "Agenda. ", "Note: ")
_AFTER = ("\nFiled by {f}.", "\nFiled by {f}.", "\nBring the rota.", " Cables first.", "")
_PRACTICE_ABSENT = ("How many printers does {n} have?", "Which colour is the {n} door?", "Who leads the {n} team?",
                    "How many windows does {n} have?")


def _values(key: str) -> list:
    """Every value a fact of this kind can take. Floors from 1; counts from 2, so every
    note reads as plain English ("2 racks")."""
    return list(DAYS) if key == "day" else list(range(1 if key == "floor" else 2, 10))


def _facts(r: random.Random) -> dict:
    return {key: r.choice(_values(key)) for key in _KEYS}


def _sentence(r: random.Random, name: str, facts: dict, key: str) -> str:
    return r.choice(_FACTS[key][0]).format(n=name, v=facts[key])


def _note(r: random.Random, name: str, facts: dict, key: str, *, second: bool = False) -> str:
    """A note stating `key` and, with `second`, one other fact about the same name."""
    text = r.choice(_BEFORE) + _sentence(r, name, facts, key)
    if second:
        other = r.choice([item for item in _KEYS if item != key])
        text = (text + " " + _sentence(r, name, facts, other)) if r.random() < 0.5 \
            else (_sentence(r, name, facts, other) + " " + text)
    return text + r.choice(_AFTER).format(f=r.choice(_FILERS))


def _made_up_name(r: random.Random) -> str:
    return "".join(r.choice(_SYLLABLES) for _ in range(r.randint(2, 3))).capitalize()


def practice_pieces(*, seed: int, items: int) -> list[str]:
    """The base model's training text as `items` practice pieces drawn with `seed`.

    - About a sixth ask about the twenty fixed teams with no passage, answered from
      their notes, which are also in the text.
    - About three fifths put one note in the input and ask about it. These use made-up
      names or other names that no other piece mentions, with values drawn afresh, so
      the only way to answer is to read the passage. The answer is the value, then the
      citation ("[1]").
    - About an eighth ask something no note says, answered "unknown".
    - The rest are the fixed teams' notes on their own."""
    r = random.Random(seed)
    world = {name: _facts(r) for name in TEAMS}
    pieces = []
    for _ in range(items):
        name = r.choice(TEAMS)
        roll = r.random()
        key = r.choice(_KEYS)
        if roll < 0.04:
            # Counting, and each digit beside its word, give every digit contexts of its
            # own, so the model can tell the digits apart and copy the right one.
            start = r.randint(1, 6)
            pieces.append("Count: " + ", ".join(str(n) for n in range(start, r.randint(start + 3, 9) + 1)) + ".\n")
        elif roll < 0.08:
            pieces.append(" ".join(f"{n} is {_WORDS[n]}." for n in r.sample(range(1, 10), 3)) + "\n")
        elif roll < 0.25:
            question = r.choice(_FACTS[key][1]).format(n=name)
            pieces.append(f"{INSTRUCTIONS}Q: {question}\nA: {world[name][key]}\n")
        elif roll < 0.8:
            made_up = _made_up_name(r) if r.random() < 0.5 else r.choice(OTHER_NAMES)
            facts = _facts(r)
            question = r.choice(_FACTS[key][1]).format(n=made_up)
            note = _note(r, made_up, facts, key, second=r.random() < 0.3)
            text, _ = assemble_text(question, [{"id": "p", "text": note}])
            pieces.append(f"{text} {facts[key]} [1]\n")
        elif roll < 0.9:
            question = r.choice(_PRACTICE_ABSENT).format(n=name)
            if r.random() < 0.5:
                text, _ = assemble_text(question, [{"id": "p", "text": _note(r, name, world[name], key)}])
            else:
                text = f"{INSTRUCTIONS}Q: {question}\nA:"
            pieces.append(f"{text} unknown\n")
        else:
            pieces.append(_note(r, name, world[name], key) + "\n")
    return pieces


def practice_text(*, seed: int, items: int) -> str:
    """The practice pieces joined into one training text."""
    return "".join(practice_pieces(seed=seed, items=items))



# The base's reading check: new passages in the same shape as the Falcon notes and
# questions, about names no practice piece mentions, each with its value in the passage.
# How many the base answers right says whether it has learned to read a passage at all,
# which arm D depends on.
READING_NAMES = ("Eagle", "Hawk", "Owl", "Raven", "Crane", "Buzzard", "Harrier", "Goshawk", "Kittiwake", "Wagtail")
READING_KEYS = ("servers", "floor", "day")
_READING_CHECKS = {"servers": {"type": "number"}, "floor": {"type": "number"},
                   "day": {"type": "names", "names": list(DAYS)}}


def reading_check(*, count: int) -> list[dict]:
    """`count` passage questions for the reading check, the same every time."""
    r = random.Random(2026)
    items = []
    for index in range(count):
        name = READING_NAMES[index % len(READING_NAMES)]
        key = READING_KEYS[(index // len(READING_NAMES)) % len(READING_KEYS)]
        facts = _facts(r)
        note = _FACTS[key][0][0].format(n=name, v=facts[key]) + "\nFiled by " + r.choice(_FILERS) + "."
        text, _ = assemble_text(_FACTS[key][1][0].format(n=name), [{"id": "p", "text": note}])
        items.append({"name": name, "key": key, "prompt": text, "expected": str(facts[key])})
    return items


def check_reading(item: dict, output: str) -> dict:
    """Check one reading-check answer with the same reading and checker as the lesson's questions."""
    check = dict(_READING_CHECKS[item["key"]])
    if check["type"] == "number":
        check["number"] = int(item["expected"])
    else:
        check["name"] = item["expected"]
    read = read_answer(output)
    return {**check_answer({"check": check}, read), "read": read}


def reading_chance(items: list[dict]) -> float:
    """How many of `items` a model that ignored the passage would get right on average:
    one in however many values each kind of fact can take."""
    return sum(1 / len(_values(item["key"])) for item in items)
