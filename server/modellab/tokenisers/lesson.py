"""Evidence for fitting and using two real tokenisers on the same small example."""

from collections import Counter
from typing import Literal, TypedDict

from modellab.tokenisers.base import Token, Tokeniser
from modellab.tokenisers.bpe import BYTE_COUNT, BPETokeniser, Merge
from modellab.tokenisers.char import CharTokeniser

MAX_MERGES = 6
MAX_TEXT_CHARS = 120  # at most 480 UTF-8 bytes per string
MAX_BODY_BYTES = 4_096  # allows both strings to arrive as escaped JSON


class Chunk(TypedDict):
    """One group of current token IDs and the number of copies in the training text."""

    ids: tuple[int, ...]
    occurrences: int


class Pair(TypedDict):
    """A counted pair of neighbouring token IDs within the training chunks."""

    left: int
    right: int
    count: int


class Round(TypedDict):
    """The training state before one merge, with its resulting number of joins."""

    chunks: list[Chunk]
    pairs: list[Pair]
    replacements: int


class Encoding(TypedDict):
    """The pieces produced for new text and what decoding them produces."""

    tokens: list[Token]
    decoded: str


class CharacterEncoding(Encoding):
    """An encoding with the positions that used the unknown ID."""

    unknown: list[int]


class BytePairEncoding(Encoding):
    """An encoding with the rule applications that produced each piece."""

    rules: list[list[int]]


class Comparison(TypedDict):
    """The two encodings on identical new text."""

    char: CharacterEncoding
    bpe: BytePairEncoding


class Vocabulary(TypedDict):
    """Character entries and the byte-pair entries seen or learned during fitting."""

    char: list[Token]
    bpe: list[Token]


class Lesson(TypedDict):
    """Recorded fitting rounds, vocabulary and optional use on new text."""

    rounds: list[Round]
    merges: list[Merge]
    outcome: Literal["merge_limit", "no_repeated_pair"]
    vocabulary: Vocabulary
    encoding: Comparison | None


def _tokens(tokeniser: Tokeniser, ids: range | list[int]) -> list[Token]:
    return [{"id": id, "text": tokeniser.token_text(id)} for id in ids]


def _compare(char: CharTokeniser, bpe: BPETokeniser, text: str) -> Comparison:
    char_ids = char.encode(text)
    bpe_ids = bpe.encode(text)

    # A learned ID can appear only if its own rule ran and first built both halves.
    # Keep repeated uses of a rule (the same half can occur on both sides of a join).
    rules: list[list[int]] = [[] for _ in range(BYTE_COUNT)]
    for merge in bpe.merges:
        rules.append(sorted([*rules[merge["left"]["id"]], *rules[merge["right"]["id"]], merge["index"]]))

    return {
        "char": {
            "tokens": _tokens(char, char_ids),
            "unknown": [index for index, id in enumerate(char_ids) if id == char.unknown_id],
            "decoded": char.decode(char_ids),
        },
        "bpe": {"tokens": _tokens(bpe, bpe_ids), "rules": [rules[id] for id in bpe_ids], "decoded": bpe.decode(bpe_ids)},
    }


def tokeniser_lesson(corpus: str, text: str | None) -> Lesson:
    """Fit the normal tokenisers in memory and report what each actually calculated."""
    rounds: list[Round] = []

    def record(chunks: tuple[tuple[tuple[int, ...], int], ...], counts: Counter[tuple[int, int]]) -> None:
        ranked = sorted(counts, key=lambda pair: (-counts[pair], pair))
        rounds.append({
            "chunks": [{"ids": ids, "occurrences": copies} for ids, copies in chunks],
            "pairs": [{"left": left, "right": right, "count": counts[(left, right)]} for left, right in ranked],
            "replacements": 0,
        })

    bpe = BPETokeniser.train(corpus, BYTE_COUNT + MAX_MERGES, on_round=record)
    char = CharTokeniser.train(corpus)
    outcome = "merge_limit" if len(bpe.merges) == MAX_MERGES else "no_repeated_pair"

    # Every join removes one piece. Counting across all copies records actual joins,
    # which can be fewer than the selected pair's count when two occurrences overlap.
    lengths = [sum(len(chunk["ids"]) * chunk["occurrences"] for chunk in round_["chunks"]) for round_ in rounds]
    if outcome == "merge_limit":
        lengths.append(len(bpe.encode(corpus)))
    for round_, before, after in zip(rounds, lengths, lengths[1:]):
        round_["replacements"] = before - after

    used_bytes = {id for chunk in rounds[0]["chunks"] for id in chunk["ids"]}
    return {
        "rounds": rounds,
        "merges": bpe.merges,
        "outcome": outcome,
        "vocabulary": {
            "char": _tokens(char, range(char.vocab_size)),
            "bpe": _tokens(bpe, sorted(used_bytes) + list(range(BYTE_COUNT, bpe.vocab_size))),
        },
        "encoding": _compare(char, bpe, text) if text is not None else None,
    }
