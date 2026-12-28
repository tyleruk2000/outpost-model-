"""The distillation lesson's task as data: labels, guide, alphabet, the labelling prompt, the authored sets.

The task: given a search query typed into a household emergency library, give its topic,
one of seven labels whose names start with seven different letters, so a student's answer
can be read from one character and a teacher's distribution from the one token where its
label starts.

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
# 1. The guide, then "Which topic is this search query about? Answer with the topic only.",
#    then "Query: ...": verdict edge, teacher 37 of 70 against the rule's 25. 23 replies
#    echoed words of the query ("family emergency plans") instead of a topic name, as
#    nothing said the answer must be one of the seven.
# 2. The same with the question naming the seven ("Answer with one topic name only: water,
#    food, power, medical, hazard, contact or other."): verdict cannot-tell, 23 against
#    25. 38 of 70 labelled other, 16 replies began "The search query ...".
# 3. The question of 2, a first line naming the library ("A home emergency library sorts
#    what it holds into these topics:") and the query before the question: verdict
#    cannot-tell, 23 against 25; 42 replies began "The search query", so the first answer
#    position held no label.
# 4. (this one, the fourth and final attempt on these 70 queries, stated in the design
#    before it was run) Only the reading method changed, because 16 to 42 of 70 replies in
#    1 to 3 could not be read at all: prompt 1, with its sentence about the reply's form
#    changed to ask for a JSON object; Ollama's `format` holds the reply to an object whose
#    one field is one of the seven labels; the hard label is read from the parsed object.
QUESTION = "Which topic is this search query about? Answer with a JSON object whose label is the topic."
# The JSON schema sent as Ollama's `format`: Ollama holds the reply to it while it is written.
REPLY_FORMAT: dict = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
}
TOP_LOGPROBS = 20  # the most alternatives the design-time probe asked for and got
# {"label": "medical"} is under ten tokens (estimated) and the schema's grammar allows
# white space between the parts; 16 still bounds the reply (attempt 4, 28 December 2026).
NUM_PREDICT = 16

# ---- the generation prompt (phase 2): the teacher writes queries for one label in one style ----

# The design's default prompt, editable within `MAX_TEMPLATE_BYTES` so long as it keeps its
# three required placeholders; `{style}` is filled too when it is there.
GENERATION_TEMPLATE = (
    "Write {count} different short search queries that a person might type into the search box of an offline "
    "home emergency library when they need information about {label}: {description}. Write them {style}. "
    "Lower case, one per line, no numbering, nothing else.")
REQUIRED_PLACEHOLDERS = ("{count}", "{label}", "{description}")
MAX_TEMPLATE_BYTES = 2000
# The six authored styles; "{label}" in a style is the label's name.
STYLES: tuple[str, ...] = (
    "as two or three words in a hurry",
    "as a full question",
    "as a worried parent might",
    "with one typing mistake",
    "without using the word {label}",
    "as someone in a small flat with no garden",
)
OTHER_DESCRIPTION = "something an emergency library would not cover, such as sport, shopping or travel"


def description(label: str) -> str:
    """The `{description}` of a label in the generation prompt: its guide line with a small first letter."""
    if label == "other":
        return OTHER_DESCRIPTION
    line = GUIDE[label]
    return line[:1].lower() + line[1:]


def generation_prompt(template: str, *, count: int, label: str, style: str) -> str:
    """The prompt of one generation call. Placeholders are replaced as text, so other braces stay as written."""
    style_text = style.replace("{label}", label)
    return (template.replace("{count}", str(count)).replace("{label}", label)
            .replace("{description}", description(label)).replace("{style}", style_text))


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
    """The fixed labelling prompt: the guide, one label a line, then the question, then the query."""
    guide = "\n".join(f"{label}: {GUIDE[label]}" for label in LABELS)
    return f"{guide}\n\n{QUESTION}\n\nQuery: {query}"


def labelling_request(model: str, query: str, *, temperature: float = 0) -> dict:
    """The `/api/chat` body for one labelling call.

    Thinking off, the reply held to `REPLY_FORMAT`, at most `NUM_PREDICT` tokens, and the top
    20 log-probabilities at each position."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": labelling_prompt(query)}],
        "stream": False, "think": False, "format": REPLY_FORMAT, "logprobs": True, "top_logprobs": TOP_LOGPROBS,
        "options": {"temperature": temperature, "num_predict": NUM_PREDICT},
    }


# ---- the authored sets ----


@dataclass(frozen=True)
class Item:
    """One authored query: its id, text, label, tags and an optional note."""

    id: str
    query: str
    label: str
    tags: tuple[str, ...]
    note: str | None = None


@dataclass(frozen=True)
class Authored:
    """The authored items, their development and test splits, and the seed that split them."""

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
    """Read the authored items, refuse any label not in `LABELS`, and split them with the file's seed."""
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
    """The items of the outside-the-task strings file."""
    return json.loads(path.read_text(encoding="utf-8"))["items"]


def check_general(item: dict, reply: str) -> bool:
    """A general request's code check: one of its expected answers appears in the reply as a whole word."""
    words = "".join(ch if ch.isalnum() else " " for ch in normalise(reply)).split()
    return any(expected.lower() in words for expected in item["expect"])
