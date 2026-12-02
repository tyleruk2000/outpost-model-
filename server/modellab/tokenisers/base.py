"""What every tokeniser offers, whatever way it cuts text into tokens.

A tokeniser turns text into a list of integer ids (one per token) and back. The model
only ever sees ids. A tokeniser defines which piece each id represents, such as a
character, a whole word or a run of bytes that often appear together.
"""

from typing import Literal, Protocol, Self, TypedDict


TokeniserType = Literal["char", "bpe", "word"]


class Token(TypedDict):
    """One token as the browser shows it: its id and the text it stands for."""

    id: int
    text: str


class Tokeniser(Protocol):
    """The interface the store, the model and the inspector rely on."""

    type: str
    """Which kind of tokeniser this is, such as "char"; stored with it to load it back."""

    vocab_size: int
    """How many distinct ids there are. Every id is in `range(vocab_size)`."""

    unknown_id: int | None
    """The id given to text the tokeniser cannot represent, or None if it can represent anything."""

    def encode(self, text: str) -> list[int]:
        """Cut `text` into tokens and return their ids, in order."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Join the text of each id back into one string."""
        ...

    def token_text(self, id: int) -> str:
        """The text one id stands for, as shown to a person."""
        ...

    def to_json(self) -> dict:
        """Everything needed to rebuild this tokeniser, as plain JSON-ready values."""
        ...

    @classmethod
    def from_json(cls, data: dict) -> Self:
        """Rebuild a tokeniser from what `to_json` returned."""
        ...
