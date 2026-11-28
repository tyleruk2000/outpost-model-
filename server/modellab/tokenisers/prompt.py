"""A prompt given either as text or as token ids.

Text is what a person types; ids are what a screen already holds when it carries on
from tokens the model itself wrote. They are not interchangeable: a byte-pair
tokeniser encodes text in one canonical way, but a model can write tokens that are
not that encoding (a token holding half a character, or two tokens that encoding
would have merged into one). Sending the text back would cut it differently, so a
screen that continues a generation sends the ids, and they are used as they are.
"""

from modellab.errors import LabError
from modellab.tokenisers.base import Tokeniser


def prompt_ids(tokeniser: Tokeniser, vocab_size: int, text: str | None, ids: list[int] | None) -> list[int]:
    """The prompt's token ids: `text` encoded, or `ids` checked and kept unchanged.

    Exactly one of `text` and `ids` must be given. Raises `bad_prompt` for both or
    neither, `bad_token` for an id outside the vocabulary (`range(vocab_size)`), and
    `empty_prompt` for a prompt with no tokens.
    """
    if (text is None) == (ids is None):
        raise LabError(
            "bad_prompt",
            "Give the prompt either as text or as token ids, not both or neither.",
            "Send `text` with the words, or `ids` with the tokens to continue.",
        )
    if ids is not None:
        for token_id in ids:
            if not 0 <= token_id < vocab_size:
                raise LabError(
                    "bad_token",
                    f"There is no token {token_id}; this vocabulary's ids run from 0 to {vocab_size - 1}.",
                    "Send ids from this checkpoint's vocabulary.",
                )
        encoded = list(ids)
    else:
        encoded = tokeniser.encode(text or "")
    if not encoded:
        raise LabError("empty_prompt", "The prompt is empty.", "Type some text for the model to read.")
    return encoded
