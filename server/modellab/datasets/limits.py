"""How many articles a ZIM source may ask for, and how large an upload may be, defined once (lab-15p).

`sources.py ZimSource` checks a request with these, `outpost.py read_zim` checks again
when the build reads the archive, and `GET /api/limits` reports them under `datasets`,
so the form offers and checks the same numbers. The length of one title is a text
limit (`text_limits.ZIM_TITLE`). Kept free of PyTorch: the child process that builds a
dataset imports this.
"""

from dataclasses import dataclass

from modellab.text_limits import PASTED_TEXT, ZIM_TITLE, fits


@dataclass(frozen=True)
class Count:
    """A whole number from `minimum` to `maximum` inclusive. `suggested`: the value the
    form offers first; the route has no default and refuses a request that leaves it out."""

    minimum: int
    maximum: int
    suggested: int | None = None

    def allows(self, value: object) -> bool:
        return type(value) is int and self.minimum <= value <= self.maximum

    def advertised(self) -> dict:
        return {"minimum": self.minimum, "maximum": self.maximum, "suggested": self.suggested}


# The first articles of the archive, in archive order (each is read by its own zimdump).
ZIM_ARTICLE_COUNT = Count(1, 2000, 100)
# Exact titles to read, one per line in the form.
ZIM_TITLE_COUNT = Count(1, 2000)
# The most one uploaded file may hold (`uploads.py`), the same as pasted text
# (`sources.MAX_BYTES`); the upload form reads it from `GET /api/limits` (lab-ebu).
UPLOAD_FILE_BYTES = PASTED_TEXT.bytes


# The zero-width non-joiner and joiner (U+200C, U+200D). Persian and other scripts write
# words with them, and emoji sequences such as a family are joined by them. Python's
# `str.isprintable` refuses them, as it refuses every format character (lab-5dj).
_JOINERS = frozenset("‌‍")


def _visible(character: str) -> bool:
    return character.isprintable() and not character.isspace()


def readable_title(text: str, *, prefix: bool = False) -> bool:
    """Whether a ZIM title or prefix is printable text that cannot hide in a log or a list.

    As `str.isprintable`, which refuses control characters, line breaks and invisible
    marks such as right-to-left overrides and zero-width spaces, except that a
    zero-width non-joiner or joiner may stand between two visible characters. A prefix
    may also end with one after a visible character, as a word typed so far does. Alone,
    at the start, doubled or beside a space it joins nothing, so it is still refused."""
    for index, character in enumerate(text):
        if character in _JOINERS:
            before = index > 0 and _visible(text[index - 1])
            after = _visible(text[index + 1]) if index + 1 < len(text) else prefix
            if not (before and after):
                return False
        elif not character.isprintable():
            return False
    return True


def zim_selection_problem(count: object, prefix: object, titles: object) -> str | None:
    """Why this choice of ZIM articles is refused, or None when it is allowed."""
    if sum(value is not None for value in (count, prefix, titles)) != 1:
        return "Choose exactly one article count, title prefix or list of article titles."
    if count is not None and not ZIM_ARTICLE_COUNT.allows(count):
        return f"Choose between {ZIM_ARTICLE_COUNT.minimum} and {ZIM_ARTICLE_COUNT.maximum:,} articles."
    if titles is not None and (not isinstance(titles, list) or not ZIM_TITLE_COUNT.allows(len(titles))):
        return f"Choose between {ZIM_TITLE_COUNT.minimum} and {ZIM_TITLE_COUNT.maximum:,} article titles."
    for text in [prefix] if prefix is not None else titles or []:
        # Size first: `readable_title` walks the text a character at a time.
        if (not isinstance(text, str) or not text.strip() or not fits(text, ZIM_TITLE)
                or not readable_title(text, prefix=prefix is not None)):
            return f"Choose a readable article title or title prefix of at most {ZIM_TITLE.characters} characters."
    return None


def advertised() -> dict:
    """These limits, as `GET /api/limits` reports them."""
    return {"zim_article_count": ZIM_ARTICLE_COUNT.advertised(), "zim_title_count": ZIM_TITLE_COUNT.advertised(),
            "upload_file_bytes": UPLOAD_FILE_BYTES}
