"""The distillation lesson's task as data: labels, guide, alphabet, the labelling prompt, the authored sets.

The task: given a search query typed into a household emergency library, give its topic,
one of seven labels whose names start with seven different letters, so a student's answer
can be read from one character and a teacher's from its first token.

The authored development and test sets (`authored_test.json`) were written for this
repository by the coding agent that built the lesson, before any teacher data existed,
and each label is checked by a second agent; `outside.json` holds queries outside the
task. The split into development (10 per label) and test (30 per label) is made here, by
code, from the seed the file records, so it cannot drift from what the file says.
"""

import json
import random
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

LABELS: tuple[str, ...] = ("water", "food", "power", "medical", "hazard", "contact", "other")

# The label guide: shown on the page and sent in every labelling prompt. The keyword
# rule's word lists are read from it (`rule.keyword_lists`), so they cannot disagree.
GUIDE: dict[str, str] = {
    "water": "Storing, finding, purifying or rationing drinking water",
    "food": "Food that keeps, cooking without power, stores",
    "power": "Light, heat, batteries, generators, power cuts",
    "medical": "First aid, medicines, injuries, illness",
    "hazard": "Floods, storms, snow, heat, fire",
    "contact": "Neighbours, family plans, radios, news, messages",
    "other": "A search about something the library does not cover",
}

# The student's characters: a to z, 0 to 9, space, five marks and ">" between the query
# and its label. The character tokeniser gives id 0 to "unknown"; the lesson uses id 0 as
# its padding, so the vocabulary is these 43 and one more.
ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 '-?,.>"
VOCAB_SIZE = len(ALPHABET) + 1
SEPARATOR = ">"
MIN_CHARACTERS = 3
MAX_CHARACTERS = 60  # with ">" and one label initial, every line fits the Tiny preset's 64 positions

# Changed on the development split only, 28 December 2026, after the teacher gate failed
# (the test split was never sent). Each try is kept in
# `tests/fixtures/distil/teacher_check_dev_attempts.json`:
# 1. Guide, then "Which topic is this search query about? Answer with the topic only.",
#    then "Query: ...": verdict edge, teacher 37 of 70 against the rule's 25. 23 replies
#    echoed words of the query ("family emergency plans") instead of a topic name, as
#    nothing said the answer must be one of the seven.
# 2. The same with the question below, which names the seven: verdict cannot-tell, 23
#    against 25. 38 of 70 labelled other, 16 replies began "The search query ...".
# 3. (this one) The question kept, with two changes: the first line says what the library
#    is (the design's task is about a home emergency library, and the guide's line for
#    `other` refers to "the library", which the prompt had never named), and the query
#    comes before the question, so the instruction is the last thing the model reads.
LIBRARY = "A home emergency library sorts what it holds into these topics:"
QUESTION = ("Which topic is this search query about? "
            "Answer with one topic name only: water, food, power, medical, hazard, contact or other.")
TOP_LOGPROBS = 20  # the most alternatives the design-time probe asked for and got
NUM_PREDICT = 4  # a label is one or two tokens; four bounds the reply (design review, 28 December 2026)

HERE = Path(__file__).parent
AUTHORED_PATH = HERE / "authored_test.json"
OUTSIDE_PATH = HERE / "outside.json"


def normalise(text: str) -> str:
    """Lower-cased, with accents removed (NFKD, combining marks dropped)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def fits(query: str) -> bool:
    """Whether a normalised query fits the student's line: its alphabet less ">", 3 to 60 characters."""
    return (MIN_CHARACTERS <= len(query) <= MAX_CHARACTERS
            and all(ch in ALPHABET and ch != SEPARATOR for ch in query))


def labelling_prompt(query: str) -> str:
    """The fixed labelling prompt: what the library is, the guide one label a line, the query, the question."""
    guide = "\n".join(f"{label}: {GUIDE[label]}" for label in LABELS)
    return f"{LIBRARY}\n{guide}\n\nA person typed this into the library's search box: {query}\n\n{QUESTION}"


def labelling_request(model: str, query: str, *, temperature: float = 0) -> dict:
    """The `/api/chat` body for one labelling call: thinking off, four tokens, the top 20 log-probabilities."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": labelling_prompt(query)}],
        "stream": False, "think": False, "logprobs": True, "top_logprobs": TOP_LOGPROBS,
        "options": {"temperature": temperature, "num_predict": NUM_PREDICT},
    }


# ---- the authored sets ----


@dataclass(frozen=True)
class Item:
    id: str
    query: str
    label: str
    tags: tuple[str, ...]
    note: str | None = None


@dataclass(frozen=True)
class Authored:
    items: tuple[Item, ...]
    dev: tuple[Item, ...]
    test: tuple[Item, ...]
    seed: int


def split(items, seed: int, dev_per_label: int) -> tuple[tuple[Item, ...], tuple[Item, ...]]:
    """Per label in `LABELS` order: the items sorted by id, shuffled by `random.Random(seed)`, the first to dev.

    One generator is used for all labels in turn, so the split depends only on the seed
    and the ids. Both splits are returned in the file's order."""
    rng = random.Random(seed)
    dev_ids = set()
    for label in LABELS:
        ids = sorted(item.id for item in items if item.label == label)
        rng.shuffle(ids)
        dev_ids.update(ids[:dev_per_label])
    return (tuple(item for item in items if item.id in dev_ids),
            tuple(item for item in items if item.id not in dev_ids))


def load_authored(path: Path = AUTHORED_PATH) -> Authored:
    record = json.loads(path.read_text(encoding="utf-8"))
    items = tuple(Item(id=row["id"], query=row["query"], label=row["label"], tags=tuple(row["tags"]),
                       note=row.get("note")) for row in record["items"])
    unknown = {item.label for item in items} - set(LABELS)
    if unknown:
        raise ValueError(f"unknown labels in {path.name}: {sorted(unknown)}")
    dev, test = split(items, record["split"]["seed"], record["split"]["dev_per_label"])
    return Authored(items=items, dev=dev, test=test, seed=record["split"]["seed"])


def authorship_sentence(record: dict) -> str:
    """The sentence the page shows where the authored set first appears (decision 3)."""
    written = date.fromisoformat(record["written_on"])
    when = f"{written.day} {written.strftime('%B')} {written.year}"
    count = len(record["items"])
    return (f"These {count} queries were written by {record['written_by']} on {when}, and each label was "
            f"checked by {record['checked_by_words']}. No person typed them into a search box.")


def load_outside(path: Path = OUTSIDE_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def check_general(item: dict, reply: str) -> bool:
    """A general request's code check: one of its expected answers appears in the reply as a whole word."""
    words = "".join(ch if ch.isalnum() else " " for ch in normalise(reply)).split()
    return any(expected.lower() in words for expected in item["expect"])
