"""Record cards: prompts whose correct JSON reply is known, so "right" can be counted.

Each card is a short line the lab writes, `Name: Ada. Count: 3.`, then a line `JSON: `
for the model to continue. The correct reply is `{"name":"Ada","count":3}`. A forced
reply always has that shape; whether it holds Ada and 3 is up to the model, and that is
what the lesson counts separately ("valid is not correct").

Names and counts come from fixed lists, drawn with a seed, so the same seed gives the
same cards on every machine.
"""

import json
import random

from modellab.inference import json_grammar

# The default shape: a record with `name` (text) and `count` (a whole number).
SHAPE = [("name", json_grammar.TEXT), ("count", json_grammar.WHOLE_NUMBER)]
CARD_COUNT = 32

NAMES = ["Ada", "Bo", "Cy", "Dee", "Eve", "Finn", "Gus", "Hal", "Ida", "Jo", "Kit", "Lin", "Max", "Ned", "Oona",
         "Pat", "Quin", "Rosa", "Sam", "Tia", "Uma", "Vic", "Wen", "Xan", "Yuri", "Zoe"]
COUNTS = list(range(0, 21)) + [25, 30, 42, 50, 64, 99, 100, 128, 365, 1000]


def card(name: str, count: int) -> dict:
    """One card: its prompt and the values a correct reply holds."""
    return {"prompt": f"Name: {name}. Count: {count}.\nJSON: ", "values": {"name": name, "count": count}}


def cards(seed: int = 0, count: int = CARD_COUNT) -> list[dict]:
    """`count` cards with names and counts drawn from the fixed lists by `seed`."""
    if count < 1:
        raise ValueError("Ask for at least one card.")
    rng = random.Random(seed)
    return [card(rng.choice(NAMES), rng.choice(COUNTS)) for _ in range(count)]


def answer(card: dict) -> str:
    """The correct reply to `card`, written as the shape grammar writes it (no spaces)."""
    return json.dumps(card["values"], separators=(",", ":"))
