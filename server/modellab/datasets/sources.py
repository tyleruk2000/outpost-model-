"""Where a dataset's text comes from: the sources a request names, and what is known about them.

A dataset is made from any mixture of sources (`Source`): a folder on this machine, a
file the person uploaded (`uploads.py`), text they pasted, the built-in sample, a web
address (`fetch.py`), one of a few well-known public texts (`PUBLIC_TEXTS`), or a
dataset on the Hugging Face Hub (`hub.py`). Each is
read into text by `extract.py`; `store.py` splits and stores it, with `text_stats`.
"""

import os
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from modellab.datasets.limits import ZIM_ARTICLE_COUNT, ZIM_TITLE_COUNT, zim_selection_problem
from modellab.errors import LabError
from modellab.text_limits import PASTED_TEXT, PASTED_TITLE, ZIM_TITLE, within_bytes

# The largest upload, pasted text, or file fetched in one go: "50 MB" in every message.
MAX_BYTES = PASTED_TEXT.bytes

# The most text and downloads one dataset may take: "20 GB" unless set otherwise.
DEFAULT_MAX_DATASET_BYTES = 20_000_000_000


def max_dataset_bytes() -> int:
    """The most one dataset may take, in bytes: `MODELLAB_MAX_DATASET_BYTES` if set, else 20 GB.

    It bounds the files a dataset downloads and the text it reads from its sources, and
    is enforced as the bytes arrive and as the text is read, not only from what a server
    or a file says its size is. (Here, not in `config.py`, so the child process that
    reads a dataset can read it without importing PyTorch.)
    """
    configured = os.environ.get("MODELLAB_MAX_DATASET_BYTES", "").strip()
    if not configured:
        return DEFAULT_MAX_DATASET_BYTES
    if not (configured.isascii() and configured.isdecimal()) or int(configured) < 1:
        raise LabError(
            "bad_max_dataset_bytes",
            f"MODELLAB_MAX_DATASET_BYTES is set to {configured!r}, which is not a number of bytes.",
            "Set it to a whole number of bytes (20000000000 is 20 GB), or unset it to use 20 GB.",
        )
    return int(configured)


_EXTENSION_PATTERN = re.compile(r"\.?[A-Za-z0-9_+-]{1,16}")


# ---------------------------------------------------------------- the sources a request names


class _Source(BaseModel):
    # An unknown field is refused, not ignored, so a request cannot carry options
    # (an address-check override, say) that look as if they were honoured.
    model_config = ConfigDict(extra="forbid")


class _FileSource(_Source):
    """The column or JSON field to use for structured text files."""

    text_column: str = Field(default="text", min_length=1, max_length=200)

    @field_validator("text_column")
    @classmethod
    def _valid_column(cls, value: str) -> str:
        return _column_name(value)


class FolderSource(_FileSource):
    """Every readable file under a folder on this machine; the folder is only read."""

    # Ephemeral scan results are shared by planning and gathering this request.
    # Retrying always selects the root and scans it afresh.
    _root_identity: list[int] = PrivateAttr(default_factory=list)
    _entries: list[dict] | None = PrivateAttr(default=None)

    _resolved_path: str | None = PrivateAttr(default=None)
    location_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    storage_mode: Literal["in_place", "copy"] | None = None

    type: Literal["folder"]
    path: str = Field(min_length=1)
    extensions: list[str] | None = None  # read as plain text, as well as the defaults

    @field_validator("extensions")
    @classmethod
    def _normalise(cls, extensions: list[str] | None) -> list[str] | None:
        if extensions is None:
            return None
        normalised = []
        for extension in extensions:
            if not _EXTENSION_PATTERN.fullmatch(extension):
                raise ValueError(f"{extension!r} is not a file extension such as .py or .csv")
            normalised.append("." + extension.lstrip(".").lower())
        return normalised


class UploadSource(_FileSource):
    """A file sent to `POST /api/uploads`, by the id that returned."""

    type: Literal["upload"]
    id: str


class TextSource(_Source):
    """Text pasted into the form."""

    type: Literal["text"]
    # PASTED_TITLE and PASTED_TEXT (`text_limits.py`), as `GET /api/limits` reports them.
    title: str = Field(min_length=1, max_length=PASTED_TITLE.characters)
    text: str = Field(min_length=1, max_length=MAX_BYTES)

    @field_validator("title")
    @classmethod
    def _title_bytes(cls, title: str) -> str:
        if not within_bytes(title, PASTED_TITLE.bytes):
            raise ValueError(f"Keep the title to {PASTED_TITLE.bytes} UTF-8 bytes.")
        return title

    @field_validator("text")
    @classmethod
    def _at_most_the_limit(cls, text: str) -> str:
        # Counted as stored (UTF-8): a character can take up to four bytes.
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError(f"the pasted text is larger than the limit of {MAX_BYTES / 1_000_000:g} MB")
        return text


class SampleSource(_Source):
    """The built-in sample text."""

    type: Literal["sample"]


# A file larger than `MAX_BYTES` is not fetched in one go but downloaded
# (`modellab.downloads`), resumably, in the background, and only once the person has
# confirmed its size (`confirmed_bytes`, as `POST /api/downloads/check` gave it).


class UrlSource(_FileSource):
    """One page or file from the web, fetched once when the dataset is made; over 50 MB,
    downloaded, once its size is confirmed (`confirmed_bytes`: the file's exact size, or
    "unknown" for a file whose server states none, taken up to the per-dataset cap and
    counted as it arrives). For an unknown size, confirmed_limit_bytes preserves the
    ceiling shown when the person approved this source, including across restarts."""

    download_location_id: str | None = Field(default=None, pattern=r"^(local|[a-f0-9]{32})$")
    type: Literal["url"]
    url: str = Field(min_length=1, max_length=2000)
    confirmed_bytes: Annotated[int, Field(ge=1)] | Literal["unknown"] | None = None
    confirmed_limit_bytes: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def _ceiling_for_unknown_size(self):
        if self.confirmed_limit_bytes is not None and self.confirmed_bytes != "unknown":
            raise ValueError("confirmed_limit_bytes requires an explicitly confirmed unknown size")
        return self


class PublicSource(_Source):
    """One of `PUBLIC_TEXTS`, by its id, fetched once when the dataset is made; one over
    50 MB is downloaded, once its size is confirmed (`confirmed_bytes`, its `bytes`)."""

    download_location_id: str | None = Field(default=None, pattern=r"^(local|[a-f0-9]{32})$")
    type: Literal["public"]
    id: str
    confirmed_bytes: int | None = Field(default=None, ge=1)


# A dataset id on the Hugging Face Hub ("name" or "owner/name"), and a configuration or
# split name: checked before any request is made, and encoded wherever they are used.
HUB_ID_PATTERN = re.compile(r"[\w.-]{1,96}(/[\w.-]{1,96})?", re.ASCII)
HUB_NAME_PATTERN = re.compile(r"[\w.-]{1,200}", re.ASCII)


def check_hub_id(dataset_id: str) -> str:
    """`dataset_id` if it has the form of a Hub dataset id, else ValueError (no part may
    be only dots, so an id cannot climb out of the address it is put in)."""
    if not HUB_ID_PATTERN.fullmatch(dataset_id) or any(set(part) == {"."} for part in dataset_id.split("/")):
        raise ValueError(f"{dataset_id!r} is not a Hugging Face dataset id such as roneneldan/TinyStories")
    return dataset_id


def check_hub_name(name: str, what: str = "name") -> str:
    """`name` if it has the form of a configuration or split name, else ValueError."""
    if not HUB_NAME_PATTERN.fullmatch(name) or set(name) == {"."}:
        raise ValueError(f"{name!r} is not a {what} name of letters, digits, '_', '-' and '.'")
    return name


class HubSource(_Source):
    """Rows of one split of a dataset on the Hugging Face Hub (`hub.py`): the chosen text
    column, or columns, of each row, each row a document of its own, up to `max_bytes`
    of text (whole rows only, counting a blank line between rows; at most the
    per-dataset cap, `max_dataset_bytes`). Parquet files over 50 MB are downloaded, once
    the person has confirmed `confirmed_bytes`: at least the total of those files.

    `join` is kept so that a request written before rows became documents still reads,
    but only its default, a blank line, is accepted: documents are always joined by one
    (`records.SEPARATOR`), so any other separator could not be what the dataset holds."""

    download_location_id: str | None = Field(default=None, pattern=r"^(local|[a-f0-9]{32})$")
    type: Literal["hub"]
    id: str
    config: str
    split: str
    column: str | None = None
    columns: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_bytes: int = Field(default=MAX_BYTES, ge=1)
    join: str = Field(default="\n\n", max_length=100)
    confirmed_bytes: int | None = Field(default=None, ge=1)

    @field_validator("max_bytes")
    @classmethod
    def _within_the_cap(cls, value: int) -> int:
        cap = max_dataset_bytes()
        if value > cap:
            raise ValueError(f"max_bytes may be at most {cap:,} (MODELLAB_MAX_DATASET_BYTES), the most a dataset may take")
        return value

    @field_validator("join")
    @classmethod
    def _a_blank_line(cls, value: str) -> str:
        if value != "\n\n":
            raise ValueError("join may only be a blank line: each row of a Hub split is a document of its own, "
                             "and documents are always separated by a blank line")
        return value

    @field_validator("id")
    @classmethod
    def _an_id(cls, value: str) -> str:
        return check_hub_id(value)

    @field_validator("config", "split")
    @classmethod
    def _a_name(cls, value: str, info) -> str:
        return check_hub_name(value, "configuration" if info.field_name == "config" else "split")

    @field_validator("column")
    @classmethod
    def _a_column(cls, value: str | None) -> str | None:
        return None if value is None else _column_name(value)

    @field_validator("columns")
    @classmethod
    def _some_columns(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if len(set(value)) != len(value):
            raise ValueError("a column is named twice")
        return [_column_name(name) for name in value]

    @model_validator(mode="after")
    def _one_way_of_naming_columns(self) -> "HubSource":
        if (self.column is None) == (self.columns is None):
            raise ValueError("give either column or columns, not both or neither")
        return self

    @property
    def chosen(self) -> list[str]:
        """The columns to read, in order."""
        return [self.column] if self.column is not None else list(self.columns or [])


def _column_name(name: str) -> str:
    # Column names are only compared with the dataset's own, never put in an address.
    if not 1 <= len(name) <= 200 or any(ord(char) < 32 for char in name):
        raise ValueError(f"{name!r} is not a column name")
    return name


class SiteSource(_Source):
    """Pages linked from a starting address, within one host and path prefix."""

    type: Literal["site"]
    start_url: str = Field(min_length=1, max_length=2000)
    path_prefix: str = Field(default="/", min_length=1, max_length=2000)
    same_host_only: Literal[True] = True
    max_pages: int = Field(default=200, ge=1, le=2000)


class OutpostMcpSource(_Source):
    """A passage already previewed and kept in the lab's upload store."""

    type: Literal["outpost_mcp"]
    receipt_id: str = Field(pattern=r"^[a-f0-9]{12}$")


class OutpostSource(_Source):
    """An Outpost data directory and an optional notes export inside it."""

    type: Literal["outpost"]
    path: str = Field(min_length=1)
    notes_export: str | None = Field(default=None, min_length=1)


class ExportSource(_Source):
    """A folder containing an exported Model lab dataset."""

    type: Literal["export"]
    path: str = Field(min_length=1)


class ZimSource(_Source):
    """A bounded selection of articles from a local ZIM archive."""

    type: Literal["zim"]
    path: str = Field(min_length=1)
    # The limits in `datasets/limits.py` and `text_limits.ZIM_TITLE`, as `GET /api/limits`
    # reports them; no default: the request names exactly one selection.
    article_count: int | None = Field(default=None, ge=ZIM_ARTICLE_COUNT.minimum, le=ZIM_ARTICLE_COUNT.maximum)
    title_prefix: str | None = Field(default=None, min_length=1, max_length=ZIM_TITLE.characters)
    titles: list[Annotated[str, Field(min_length=1, max_length=ZIM_TITLE.characters)]] | None = Field(
        default=None, min_length=ZIM_TITLE_COUNT.minimum, max_length=ZIM_TITLE_COUNT.maximum)

    @model_validator(mode="after")
    def _one_selection(self):
        # The check `outpost.py read_zim` makes when the build runs, made here first.
        if problem := zim_selection_problem(self.article_count, self.title_prefix, self.titles):
            raise ValueError(problem)
        return self


Source = Annotated[
    FolderSource | UploadSource | TextSource | SampleSource | UrlSource | PublicSource | HubSource | SiteSource | OutpostSource | OutpostMcpSource | ZimSource | ExportSource,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------- safe names and paths


def resolve_inside(root: Path, relative: str) -> Path:
    """`root / relative`, resolved, or `path_outside` if that leaves `root`.

    Every path built from something a request carries goes through here, so a `..` or a
    link cannot reach outside the lab's own folder.
    """
    base = Path(root).resolve()
    try:
        path = (base / relative).resolve()
    except (OSError, ValueError) as error:
        raise LabError("path_outside", f"{relative!r} is not a usable file name.", "Rename the file and try again.") from error
    if path == base or not path.is_relative_to(base):
        raise LabError(
            "path_outside",
            f"{relative!r} would be stored outside the lab's own folder.",
            "Rename the file and try again.",
        )
    return path


# Names Windows keeps for devices, with or without an extension: a file named so cannot
# be made there, and copying the dataset folder to Windows would fail.
_RESERVED_NAME = re.compile(r"(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]) *(\..*)?", re.IGNORECASE)
_LONGEST_NAME = 100


def safe_file_name(name: str, fallback: str = "upload") -> str:
    """A file name that is safe to store: the last part of `name` with no folders, no
    control characters, no leading dots, not a name Windows reserves (those get a `_` in
    front) and at most 100 characters (a long name loses the end of its stem, not its
    extension)."""
    last = re.split(r"[\\/]", name)[-1]
    cleaned = re.sub(r"[^\w.\- ]", "_", last, flags=re.UNICODE).strip(" .")
    if len(cleaned) > _LONGEST_NAME:
        stem, dot, suffix = cleaned.rpartition(".")
        if dot and stem and len(suffix) <= 16:
            cleaned = stem[: _LONGEST_NAME - len(suffix) - 1].rstrip(" .") + "." + suffix
        else:
            cleaned = cleaned[:_LONGEST_NAME].rstrip(" .")
    if _RESERVED_NAME.fullmatch(cleaned):
        cleaned = "_" + cleaned
    return cleaned or fallback


# ---------------------------------------------------------------- well-known public texts

# Each address and licence below was checked when the list was written (2026-11-29):
# fetched, its size measured, and its licence read at its source. `bytes` is the
# size of the download then.
PUBLIC_TEXTS: list[dict] = [
    {
        "id": "tiny-shakespeare",
        "title": "Tiny Shakespeare",
        "about": "About 40,000 lines from Shakespeare's plays, speaker by speaker: the text "
        "character-level models are classically first trained on.",
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "bytes": 1_115_394,
        "licence": "Public domain (Shakespeare's plays); collected in the char-rnn repository, MIT licence",
        "source": "Andrej Karpathy's char-rnn repository on GitHub",
    },
    {
        "id": "pride-and-prejudice",
        "title": "Pride and Prejudice",
        "about": "Jane Austen's novel (1813), as one web page, with the edition's front and back matter.",
        "url": "https://standardebooks.org/ebooks/jane-austen/pride-and-prejudice/text/single-page",
        "bytes": 861_844,
        "licence": "Public domain in the USA; this edition dedicated to the public domain (CC0 1.0)",
        "source": "Standard Ebooks",
    },
    {
        "id": "frankenstein",
        "title": "Frankenstein",
        "about": "Mary Shelley's novel (1818), as one web page, with the edition's front and back matter.",
        "url": "https://standardebooks.org/ebooks/mary-shelley/frankenstein/text/single-page",
        "bytes": 542_583,
        "licence": "Public domain in the USA; this edition dedicated to the public domain (CC0 1.0)",
        "source": "Standard Ebooks",
    },
    {
        "id": "tinystories-valid",
        "title": "TinyStories (validation part)",
        "about": "About 22,000 very short stories in simple words, written by GPT-3.5 and GPT-4 for "
        "training small models (Eldan and Li, 2023). The smaller of the dataset's two files.",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        "bytes": 19_447_282,
        "licence": "CDLA-Sharing-1.0",
        "source": "The roneneldan/TinyStories dataset on Hugging Face",
    },
    {
        "id": "tinystories-train",
        "title": "TinyStories (training part)",
        "about": "About 2.1 million very short stories in simple words, written by GPT-3.5 and GPT-4 for "
        "training small models (Eldan and Li, 2023): the dataset's large file, downloaded in the background.",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        "bytes": 1_924_281_556,
        # The SHA-256 the Hub publishes for the file (its LFS object id), checked after downloading.
        "sha256": "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f",
        "licence": "CDLA-Sharing-1.0",
        "source": "The roneneldan/TinyStories dataset on Hugging Face",
    },
    {
        "id": "names",
        "title": "Names",
        "about": "32,000 first names, one per line (the commonest US baby names of 2018): "
        "short, so a small model learns their shape quickly.",
        "url": "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt",
        "bytes": 228_145,
        "licence": "MIT licence (the makemore repository); names from the US Social Security Administration",
        "source": "Andrej Karpathy's makemore repository on GitHub",
    },
]


def public_text(text_id: str) -> dict:
    """The entry of `PUBLIC_TEXTS` with this id; `public_text_not_found` if there is none."""
    for entry in PUBLIC_TEXTS:
        if entry["id"] == text_id:
            return entry
    raise LabError(
        "public_text_not_found",
        f"There is no public text with the id {text_id!r}.",
        "Choose one from the list of public texts.",
    )


# ---------------------------------------------------------------- statistics

_WORD = re.compile(r"\w+(?:['’]\w+)*")
TOP = 20  # how many of the commonest characters and words are kept
_STATS_SLICE = 1_000_000  # characters counted at a time, so a big text is never copied whole
_SPACE = re.compile(r"\s")
_LAST_SPACE = re.compile(r"\s(?=\S*\Z)")  # the last white space in a text
_LONGEST_CARRY = 10_000_000  # characters with no white space held back at most, when counting a stream


def _slices(text: str):
    """`text` in pieces of about `_STATS_SLICE` characters, each cut at whitespace so no
    word is split between two."""
    start = 0
    while start < len(text):
        end = start + _STATS_SLICE
        if end < len(text):
            space = _SPACE.search(text, end)
            end = space.end() if space else len(text)
        yield text[start:end]
        start = end


# The most distinct words counted exactly. Past this (a large, varied corpus) the rarest
# half are let go, so the commonest are still right but rare words' counts are not; the
# statistics then say so (`words_approximate`). Each word held takes about 100 bytes.
MAX_DISTINCT_WORDS = 1_000_000


class TextStats:
    """Counts over texts added one at a time (a dataset's files, as they are read), or a
    piece at a time (`add_stream`, for a large file), with the same result either way.

    A word is a run of letters, digits or underscores (with an apostrophe inside, as in
    "don't"), counted without regard to case; a line is what a line break ends (the
    last line need not end in one).
    """

    def __init__(self) -> None:
        self.characters: Counter[str] = Counter()
        self.words: Counter[str] = Counter()
        self.chars = self.word_count = self.lines = 0
        self.words_approximate = False
        self.word_fragments = False
        self.line_lengths: Counter[int] = Counter()

    def add(self, text: str) -> None:
        """Count one more text."""
        self.chars += len(text)
        unfinished = 0
        for piece in _slices(text):
            unfinished = self._lines(piece, unfinished)
            self.characters.update(piece)
            self._words(piece)
        self._finish_line(unfinished)

    def _lines(self, piece: str, unfinished: int) -> int:
        """Count completed lines, carrying only the length of a line crossing a read."""
        parts = piece.split("\n")
        if len(parts) == 1:
            return unfinished + len(piece)
        self.line_lengths[unfinished + len(parts[0])] += 1
        self.line_lengths.update(map(len, parts[1:-1]))
        self.lines += len(parts) - 1
        return len(parts[-1])

    def _finish_line(self, unfinished: int) -> None:
        if unfinished:
            self.line_lengths[unfinished] += 1
            self.lines += 1

    def add_stream(self, pieces) -> None:
        """Count one more text that arrives in `pieces`, never held whole. The end of each
        piece after its last white space is held back for the next, so no word is cut
        in two, except when an uninterrupted piece exceeds the carry limit."""
        carry, unfinished = "", 0
        possible_word_end = False
        for piece in pieces:
            if not piece:
                continue
            if possible_word_end and (piece[0].isalnum() or piece[0] in "_'’"):
                self.word_fragments = True
            possible_word_end = False
            self.chars += len(piece)
            unfinished = self._lines(piece, unfinished)
            self.characters.update(piece)
            text = carry + piece
            space = _LAST_SPACE.search(text)
            if space is None and len(text) < _LONGEST_CARRY:
                carry = text
                continue
            cut = space.end() if space else len(text)
            # A forced cut with word characters on either side may count one
            # word as several. At the end of a document the same cut is exact.
            if space is None:
                possible_word_end = text[-1].isalnum() or text[-1] in "_'’"
            for part in _slices(text[:cut]):
                self._words(part)
            carry = text[cut:]
        for part in _slices(carry):
            self._words(part)
        self._finish_line(unfinished)

    def _words(self, piece: str) -> None:
        # A list of every occurrence can occupy several times the size of the text.
        for match in _WORD.finditer(piece.casefold()):
            self.words[match[0]] += 1
            self.word_count += 1
        if len(self.words) > MAX_DISTINCT_WORDS:
            self.words = Counter(dict(self.words.most_common(MAX_DISTINCT_WORDS // 2)))
            self.words_approximate = True

    def _line_histogram(self) -> dict | None:
        if not self.line_lengths:
            return None
        low, high = min(self.line_lengths), max(self.line_lengths)
        if low == high:
            return {"min": low, "max": high, "counts": [self.lines]}
        bins = min(16, high - low + 1)
        counts = [0] * bins
        for length, count in self.line_lengths.items():
            index = min(bins - 1, (length - low) * bins // (high - low))
            counts[index] += count
        return {"min": low, "max": high, "counts": counts}

    def result(self) -> dict:
        """The counts, in the shape `DatasetInfo.stats` holds."""
        counts = sorted(self.words.values(), reverse=True)
        # Preserve the head and tail of the curve, with evenly spaced ranks on a
        # log scale between them. A very large vocabulary still fits in the manifest.
        ranks = set(range(1, min(TOP, len(counts)) + 1))
        if counts:
            ranks.update(round(len(counts) ** (i / 127)) for i in range(128))
        result = {
            "word_ranks": [[rank, counts[rank - 1]] for rank in sorted(ranks)],
            "line_lengths": self._line_histogram(),
            "chars": self.chars,
            "words": self.word_count,
            "lines": self.lines,
            "top_chars": [[char, count] for char, count in self.characters.most_common(TOP)],
            "top_words": [[word, count] for word, count in self.words.most_common(TOP)],
            "distinct_chars": len(self.characters),
        }
        result["word_fragments"] = self.word_fragments
        if self.words_approximate:
            result["words_approximate"] = True  # the commonest words' counts are lower bounds
        return result


def text_stats(texts: list[str]) -> dict:
    """`TextStats` over the texts a dataset was made from (not its blank-line joins)."""
    stats = TextStats()
    for text in texts:
        stats.add(text)
    return stats.result()


def clear_stale_uploads(data_dir: Path) -> list[str]:
    """`uploads.clear_stale_uploads`, under the name `app.py` calls at start-up."""
    from modellab.datasets import uploads  # here: `uploads` imports this module

    return uploads.clear_stale_uploads(data_dir)
