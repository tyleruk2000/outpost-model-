"""Text length limits, counted the one way the server counts them (lab-15p, lab-hhq.2).

The server bounds a person's text in UTF-8 bytes: that is what it stores, hashes and
tokenises, and a byte-level tokeniser reads exactly those bytes. A letter outside
plain ASCII takes 2 to 4 bytes, so a limit in bytes is not a limit in characters.
`GET /api/limits` reports each limit here with its unit, and the web app counts the
same bytes (`web/src/components/format.ts utf8Length`) before it sends anything.
"""

from dataclasses import dataclass

from modellab.fine_tuning.gpt2_contracts import MAX_COMPARE_PROMPT


def utf8_length(text: str) -> int:
    """How many bytes `text` takes in UTF-8.

    Raises UnicodeEncodeError for text that cannot be written as UTF-8 (a lone
    surrogate, which JSON can carry but no file can hold).
    """
    return len(text.encode("utf-8"))


def within_bytes(text: str, max_bytes: int) -> bool:
    """Whether `text` is valid UTF-8 text of at most `max_bytes` bytes."""
    try:
        return utf8_length(text) <= max_bytes
    except UnicodeEncodeError:
        return False


@dataclass(frozen=True)
class TextLimit:
    """The most a text field may hold: `bytes` UTF-8 bytes, and also at most
    `characters` characters (Unicode code points) where a route counts both."""

    bytes: int
    characters: int | None = None

    def advertised(self) -> dict:
        """This limit as `GET /api/limits` reports it."""
        return {"bytes": self.bytes, "characters": self.characters}


# A prompt for a saved GPT in the microscope, compared prompts and the architecture
# view (`inspect/model_prompt_forward.py _retained`).
PROMPT = TextLimit(4096)
# A prompt for an N-gram model (`ngram/routes.py _prompt`).
NGRAM_PROMPT = TextLimit(4096)
# A Knowledge question (`knowledge/retrieval_types.py Question`).
KNOWLEDGE_QUESTION = TextLimit(8 * 1024, 2048)
# The written prompt of a GPT-2 tuning comparison: 256 bytes and 256 characters. It is
# defined in `fine_tuning/gpt2_contracts.py` (MAX_COMPARE_PROMPT), a file the GPT-2
# product lock pins (`runtime/gpt2_product/source-hashes.json`), and read from there:
# the lock pins bytes, so a locked file must not take a limit from a file it does not
# pin. `CompareRequest` and `gpt2_comparison.py` both use it.
GPT2_COMPARE_PROMPT = TextLimit(MAX_COMPARE_PROMPT, MAX_COMPARE_PROMPT)

# Text read by a scratch encoder (`embeddings/scratch_inspect.py TextInput`).
ENCODER_TEXT = TextLimit(1024)
# An exact lookup in a passage bundle (`embeddings/routes.py`).
EMBEDDINGS_LOOKUP = TextLimit(128)

FIELDS: dict[str, TextLimit] = {
    "prompt": PROMPT,
    "ngram_prompt": NGRAM_PROMPT,
    "knowledge_question": KNOWLEDGE_QUESTION,
    "gpt2_compare_prompt": GPT2_COMPARE_PROMPT,
    "encoder_text": ENCODER_TEXT,
    "embeddings_lookup": EMBEDDINGS_LOOKUP,
}


def advertised() -> dict:
    """Every text limit, as `GET /api/limits` reports it."""
    return {name: limit.advertised() for name, limit in FIELDS.items()}
