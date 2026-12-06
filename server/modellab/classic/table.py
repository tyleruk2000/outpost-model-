"""Turn a stream of token IDs into a table that classic models can learn from.

Every model on the Classic models screen answers one yes-or-no question about each
position in the text: **does the next piece start a new word?** A piece starts a word
when its decoded text begins with a space, a tab or a new line. The lab's byte-pair
tokeniser usually attaches the space to the front of the word (" the"); its character
and whole-word tokenisers have the space as a piece of its own. Either way the question has
the same answer for the same text, so every tokeniser can be asked it.

A token ID is a name, not a quantity: ID 40 is not "more" than ID 3. Logistic
regression multiplies each column by a weight, so feeding it raw IDs would treat the
names as amounts. Each row therefore describes the preceding pieces with numbers that
do mean something: a count, a length and three yes-or-no facts.
"""

from dataclasses import dataclass

import numpy as np

# The columns of every table, in order. Each is computed from the pieces *before* the
# position only, so no model can peek at the answer.
FEATURES = (
    "since_word_start",
    "previous_length",
    "previous_starts_word",
    "previous_ends_letter",
    "previous_ends_punctuation",
)
FEATURE_LABELS = {
    "since_word_start": "Pieces since the last word start",
    "previous_length": "Characters in the previous piece",
    "previous_starts_word": "Previous piece starts a word",
    "previous_ends_letter": "Previous piece ends in a letter",
    "previous_ends_punctuation": "Previous piece ends in punctuation",
}
# A run of pieces without a word start (a long number, a URL) would otherwise give a
# column with a few huge values; past 20 the exact count says little more.
MAX_SINCE = 20
# The marks that usually end a clause or a sentence, so a space often follows them.
PUNCTUATION = frozenset(".,;:!?)\"'")
# The first rows shown on screen with their text, so a person can check them by eye.
PREVIEW_ROWS = 20


def starts_word(text: str) -> bool:
    """True when a piece's decoded text begins with whitespace (a space, tab or new line)."""
    return text[:1].isspace()


@dataclass(frozen=True)
class PieceFacts:
    """Facts about every vocabulary entry, looked up by ID when a table is built.

    Each array has one entry per ID (V,): whether it starts a word, its length in
    characters, whether its last character is a letter, and whether its last
    character is punctuation.
    """

    starts: np.ndarray  # (V,) 0 or 1
    length: np.ndarray  # (V,) characters
    ends_letter: np.ndarray  # (V,) 0 or 1
    ends_punctuation: np.ndarray  # (V,) 0 or 1


def piece_facts(pieces: list[str]) -> PieceFacts:
    """The `PieceFacts` of a vocabulary, given each ID's decoded text in ID order."""
    return PieceFacts(
        starts=np.array([starts_word(p) for p in pieces], dtype=np.float64),  # (V,)
        length=np.array([len(p) for p in pieces], dtype=np.float64),  # (V,)
        ends_letter=np.array([p[-1:].isalpha() for p in pieces], dtype=np.float64),  # (V,)
        ends_punctuation=np.array([p[-1:] in PUNCTUATION and p != "" for p in pieces], dtype=np.float64),  # (V,)
    )


@dataclass(frozen=True)
class Table:
    """Rows of features and the yes-or-no answer for each, from one split.

    `positions[r]` is the index in the split's ID stream whose piece row `r` asks
    about; the features use only IDs before that index.
    """

    features: np.ndarray  # (R, F)
    target: np.ndarray  # (R,) 1 when the piece at the position starts a word, else 0
    positions: np.ndarray  # (R,)


# [excerpt: classic_table]
def build_table(ids: np.ndarray, facts: PieceFacts, count: int) -> Table:
    """The first `count` rows of a split: one per position 1 ... count.

    Position 0 has no preceding piece, so the first row asks about position 1, as the
    N-gram and GPT scorers do. `ids` is the split's ID stream (N,); `count` must be at
    most N - 1.
    """
    ids = np.asarray(ids, dtype=np.int64)  # (N,)
    if not 0 <= count <= len(ids) - 1:
        raise ValueError("The table needs one more ID than it has rows.")
    starts = facts.starts[ids]  # (N,) does each piece start a word?
    # How many pieces since the last word start, counted at each position: walk along
    # once, resetting to 1 on a piece that starts a word. Before the first word start
    # every piece seen so far counts.
    since = np.empty(len(ids), dtype=np.float64)  # (N,)
    run = 0
    for i, start in enumerate(starts):
        run = 1 if start else run + 1
        since[i] = min(run, MAX_SINCE)
    previous = ids[:count]  # (R,) the piece just before each asked-about position
    features = np.stack([
        since[:count],  # counted up to and including the previous piece
        facts.length[previous],
        facts.starts[previous],
        facts.ends_letter[previous],
        facts.ends_punctuation[previous],
    ], axis=1)  # (R, F)
    target = starts[1:count + 1]  # (R,) the answer: does the next piece start a word?
    return Table(features, target, np.arange(1, count + 1))
# [/excerpt]


def preview(table: Table, ids: np.ndarray, pieces: list[str], rows: int = PREVIEW_ROWS) -> list[dict]:
    """The first `rows` rows with the text of the two preceding pieces and of the target."""
    shown = []
    for r in range(min(rows, len(table.target))):
        i = int(table.positions[r])
        shown.append({
            "position": i,
            "piece_before_that": pieces[int(ids[i - 2])] if i >= 2 else None,
            "previous_piece": pieces[int(ids[i - 1])],
            "next_piece": pieces[int(ids[i])],
            "features": [float(v) for v in table.features[r]],
            "target": int(table.target[r]),
        })
    return shown
