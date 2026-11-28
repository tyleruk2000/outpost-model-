"""The character-level tokeniser: one token for each distinct character.

This is the simplest tokeniser that works. Its vocabulary is small (a few dozen to a
few hundred ids for ordinary prose), so the model has few ids to learn, but every word
takes many tokens, so the model has to learn spelling as well as language.
"""

from typing import Self

# The text shown for the unknown token: U+FFFD, the Unicode replacement character,
# which is what Unicode itself uses for "a character that could not be represented".
UNKNOWN_TEXT = "�"


# [excerpt: char_tokeniser]
class CharTokeniser:
    """Gives each character seen in training its own id; id 0 stands for any other character."""

    type = "char"

    # Id 0 is kept for characters the tokeniser never saw in training (an emoji typed
    # into a prompt, say). Without it, encoding such text would have to fail; with it,
    # the model still gets a valid id and the browser can mark the position.
    unknown_id = 0

    def __init__(self, chars: list[str]):
        """Build from the known characters in id order: `chars[0]` gets id 1, and so on."""
        self.chars = list(chars)
        # A lookup table from character to id, so encoding is one dictionary lookup
        # per character instead of a search through the list.
        self._ids = {char: index + 1 for index, char in enumerate(self.chars)}
        # One id per known character, plus the unknown token.
        self.vocab_size = len(self.chars) + 1

    @classmethod
    def train(cls, text: str) -> Self:
        """Learn the vocabulary from `text`: every distinct character, in sorted order.

        "Training" a character tokeniser is just collecting the characters it uses.
        Sorting (by Unicode code point) means the same text always gives the same ids,
        and neighbouring ids are related characters: digits together, then capitals,
        then lower-case letters.
        """
        return cls(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        """One id per character of `text`; characters not seen in training become id 0."""
        return [self._ids.get(char, self.unknown_id) for char in text]

    def decode(self, ids: list[int]) -> str:
        """The characters for `ids`, joined. Exact for any text made only of known characters."""
        return "".join(self.token_text(id) for id in ids)

    def token_text(self, id: int) -> str:
        """The character for `id`, or the replacement character for the unknown token."""
        if not 0 <= id < self.vocab_size:
            raise ValueError(f"Token id {id} is outside this vocabulary of {self.vocab_size}.")
        if id == self.unknown_id:
            return UNKNOWN_TEXT
        # Known characters start at id 1, so id n is chars[n - 1].
        return self.chars[id - 1]

    # [/excerpt]

    def to_json(self) -> dict:
        """The known characters in id order; that list is the whole tokeniser."""
        return {"type": self.type, "chars": self.chars}

    @classmethod
    def from_json(cls, data: dict) -> Self:
        """Rebuild from what `to_json` returned."""
        if data.get("type") != cls.type:
            raise ValueError(f"Expected a {cls.type!r} tokeniser, not {data.get('type')!r}.")
        return cls(data["chars"])
