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

# Text cut into tokens by a saved tokeniser (`tokenisers/routes.py EncodeRequest`), sent
# again each time typing pauses. Measured on the owner's Mac (Apple M2 Max) on 6 December
# 2026, encoding, building the reply and writing its JSON: 64 KiB took 0.16 to 0.22 s
# with a peak of 5 to 15 MiB and a reply of 0.6 to 1.6 MiB (byte-pair 2,048, word and
# character tokenisers); 1 MiB took 2.8 to 4.3 s, a peak of 86 to 239 MiB and a reply
# of 9 to 25 MiB. Time and memory grow in proportion to the text.
TOKENISER_TEXT = TextLimit(64 * 1024)
# A dataset's name (`datasets/routes.py NewDataset`): 100 characters, as a storage
# location's name (`locations.py`); 400 bytes holds any 100 characters.
DATASET_NAME = TextLimit(400, 100)
# The prompt of the training lesson's comparison (`inspect/training_lesson.py`).
TRAINING_LESSON_PROMPT = TextLimit(1024)

# Text pasted as a dataset source (`datasets/sources.py TextSource`): 50 MB once stored
# as UTF-8, the same as the largest upload (`sources.MAX_BYTES` is defined from this).
PASTED_TEXT = TextLimit(50_000_000)
# The title of pasted text: 200 characters; 800 bytes holds any 200.
PASTED_TITLE = TextLimit(800, 200)
# One ZIM article title, or a title prefix (`datasets/sources.py ZimSource`,
# `datasets/outpost.py read_zim`): 512 characters; 2,048 bytes holds any 512.
ZIM_TITLE = TextLimit(2048, 512)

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
    "tokeniser_text": TOKENISER_TEXT,
    "dataset_name": DATASET_NAME,
    "training_lesson_prompt": TRAINING_LESSON_PROMPT,
    "pasted_text": PASTED_TEXT,
    "pasted_title": PASTED_TITLE,
    "zim_title": ZIM_TITLE,
}


def fits(text: str, limit: TextLimit) -> bool:
    """Whether `text` is within `limit`: its UTF-8 bytes, and its characters where counted."""
    return within_bytes(text, limit.bytes) and (limit.characters is None or len(text) <= limit.characters)


def advertised() -> dict:
    """Every text limit, as `GET /api/limits` reports it."""
    return {name: limit.advertised() for name, limit in FIELDS.items()}
