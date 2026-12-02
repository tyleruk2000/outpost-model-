"""A whole-word tokeniser with a bounded vocabulary and a visible unknown token."""

from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Self
from unicodedata import category

from modellab.errors import LabError
from modellab.tokenisers.char import UNKNOWN_TEXT

MIN_VOCAB_SIZE = 2
MAX_VOCAB_SIZE = 8_192
DEFAULT_VOCAB_SIZE = 1_024
MAX_PIECE_BYTES = 256


def check_vocab_size(vocab_size: int) -> None:
    """Raise `bad_vocab_size` unless the whole-word vocabulary can hold this many IDs."""
    if not MIN_VOCAB_SIZE <= vocab_size <= MAX_VOCAB_SIZE:
        raise LabError(
            "bad_vocab_size", f"Choose a whole-word vocabulary from {MIN_VOCAB_SIZE} to {MAX_VOCAB_SIZE:,} tokens.",
            "The limit includes the unknown token.",
        )


# [excerpt: word_tokeniser]
def word_pieces(chunks: Iterable[str]) -> Iterator[tuple[int, str | None]]:
    """Yield each piece and its end in Unicode code points, carrying words across chunks.

    Letters and numbers continue a word, as do attached combining marks. Other
    characters are separate pieces. An overlong word is yielded once with no text.
    """
    word: list[str] = []
    length = 0
    end = 0
    for chunk in chunks:
        for character in chunk:
            if character.isalnum() or (length and category(character).startswith("M")):
                if length <= MAX_PIECE_BYTES:
                    length += len(character.encode("utf-8"))
                    if length <= MAX_PIECE_BYTES:
                        word.append(character)
                end += 1
                continue
            if length:
                yield end, "".join(word) if length <= MAX_PIECE_BYTES else None
                word.clear()
                length = 0
            end += 1
            yield end, character
    if length:
        yield end, "".join(word) if length <= MAX_PIECE_BYTES else None


def fitting_pieces(text: str, max_chars: int | None) -> Iterator[tuple[int, str | None]]:
    """Yield the complete pieces considered for a fit, checking one point past a cap."""
    scanned = text if max_chars is None else text[:max_chars + 1]
    for end, piece in word_pieces([scanned]):
        if max_chars is not None and end > max_chars:
            break
        yield end, piece


class WordTokeniser:
    """Give each known whole word or separator its own ID, with ID 0 for other pieces."""

    type = "word"
    unknown_id = 0

    def __init__(self, pieces: list[str]) -> None:
        """Build the lookup table from the known pieces in ID order, starting at 1."""
        self.pieces = list(pieces)
        self._ids = {piece: index + 1 for index, piece in enumerate(self.pieces)}
        self.vocab_size = len(self.pieces) + 1

    @classmethod
    def train(cls, text: str, vocab_size: int = DEFAULT_VOCAB_SIZE, *, max_chars: int | None = None) -> Self:
        """Keep the most frequent pieces, using Unicode order to break equal counts."""
        return cls.fit_with_boundary(text, vocab_size, max_chars=max_chars)[0]

    @classmethod
    def fit_with_boundary(cls, text: str, vocab_size: int, *, max_chars: int | None) -> tuple[Self, int]:
        """Return the native vocabulary and the last completed fitting piece's end."""
        check_vocab_size(vocab_size)
        counts: Counter[str] = Counter()
        end = 0
        for end, piece in fitting_pieces(text, max_chars):
            if piece is not None:
                counts[piece] += 1
        ranked = sorted(counts, key=lambda piece: (-counts[piece], piece))
        return cls(ranked[:vocab_size - 1]), end  # ID 0 is already reserved.

    def iter_ids(self, chunks: Iterable[str]) -> Iterator[tuple[int, int]]:
        """Yield each piece's end and fitted ID, including one unknown ID per missing piece."""
        for end, piece in word_pieces(chunks):
            yield end, self.unknown_id if piece is None else self._ids.get(piece, self.unknown_id)

    def encode(self, text: str) -> list[int]:
        """Turn text into IDs, one for each whole word or single separator."""
        return [id_ for _, id_ in self.iter_ids([text])]

    def encode_spans(self, text: str) -> Iterator[tuple[int, int, int]]:
        """Yield the ID and original half-open code-point span of each piece, including unknowns."""
        start = 0
        for end, id_ in self.iter_ids([text]):
            yield id_, start, end
            start = end

    def decode(self, ids: list[int]) -> str:
        """Join the text of each ID, showing the replacement character for unknowns."""
        return "".join(self.token_text(id_) for id_ in ids)

    def token_text(self, id_: int) -> str:
        """Look up the piece this ID represents, or show the unknown marker for ID 0."""
        if not 0 <= id_ < self.vocab_size:
            raise ValueError(f"Token id {id_} is outside this vocabulary of {self.vocab_size}.")
        return UNKNOWN_TEXT if id_ == self.unknown_id else self.pieces[id_ - 1]

    # [/excerpt]

    def to_json(self) -> dict:
        """Save the known pieces in the same order as their IDs."""
        return {"type": self.type, "pieces": self.pieces}

    @classmethod
    def from_json(cls, data: dict) -> Self:
        """Validate and rebuild a saved whole-word vocabulary without refitting it."""
        if data.get("type") != cls.type or set(data) != {"type", "pieces"}:
            raise ValueError("Expected a whole-word tokeniser description.")
        pieces = data["pieces"]
        if not isinstance(pieces, list) or len(pieces) >= MAX_VOCAB_SIZE:
            raise ValueError("Invalid whole-word vocabulary size.")
        if any(not isinstance(piece, str) or not 0 < len(piece.encode("utf-8")) <= MAX_PIECE_BYTES
               or list(word_pieces([piece])) != [(len(piece), piece)] for piece in pieces):
            raise ValueError("Invalid piece in the whole-word vocabulary.")
        if len(set(pieces)) != len(pieces):
            raise ValueError("Repeated piece in the whole-word vocabulary.")
        return cls(pieces)
