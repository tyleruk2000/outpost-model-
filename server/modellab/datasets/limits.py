"""How many articles a ZIM source may ask for, defined once (lab-15p).

`sources.py ZimSource` checks a request with these, `outpost.py read_zim` checks again
when the build reads the archive, and `GET /api/limits` reports them under `datasets`,
so the form offers and checks the same numbers. The length of one title is a text
limit (`text_limits.ZIM_TITLE`). Kept free of PyTorch: the child process that builds a
dataset imports this.
"""

from dataclasses import dataclass

from modellab.text_limits import ZIM_TITLE, fits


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


def zim_selection_problem(count: object, prefix: object, titles: object) -> str | None:
    """Why this choice of ZIM articles is refused, or None when it is allowed."""
    if sum(value is not None for value in (count, prefix, titles)) != 1:
        return "Choose exactly one article count, title prefix or list of article titles."
    if count is not None and not ZIM_ARTICLE_COUNT.allows(count):
        return f"Choose between {ZIM_ARTICLE_COUNT.minimum} and {ZIM_ARTICLE_COUNT.maximum:,} articles."
    if titles is not None and (not isinstance(titles, list) or not ZIM_TITLE_COUNT.allows(len(titles))):
        return f"Choose between {ZIM_TITLE_COUNT.minimum} and {ZIM_TITLE_COUNT.maximum:,} article titles."
    for text in [prefix] if prefix is not None else titles or []:
        if not isinstance(text, str) or not text.strip() or not text.isprintable() or not fits(text, ZIM_TITLE):
            return f"Choose a readable article title or title prefix of at most {ZIM_TITLE.characters} characters."
    return None


def advertised() -> dict:
    """These limits, as `GET /api/limits` reports them."""
    return {"zim_article_count": ZIM_ARTICLE_COUNT.advertised(), "zim_title_count": ZIM_TITLE_COUNT.advertised()}
