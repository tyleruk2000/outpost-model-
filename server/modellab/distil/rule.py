"""The keyword rule: the cheapest thing that could sort a query with no data. The teacher must beat it.

Defined in the design review (28 December 2026) so that two builders get the same number:

- Each label's list is its name plus the words of its line in the label guide,
  lower-cased, split on anything not a letter, with the stop list below removed, and any
  word that is in two labels' lists removed from both. So "power", which is in the food
  line ("cooking without power"), counts for neither food nor power, and "heat", in the
  power and hazard lines, for neither. `other` has no list.
- A query's words (split the same way) are matched whole and exactly, with no stemming;
  each occurrence of a word that is in a list is one match for that list (a word typed
  twice counts twice; the design does not say, and this is the reading tested).
- The label with most matches wins; no match, or a tie for most, gives `other`.
"""

import re
from collections import Counter

from modellab.distil.task import GUIDE, LABELS

STOP_WORDS = frozenset({"a", "or", "that", "for", "the", "and", "of", "about", "without", "does", "not"})
FALLBACK = "other"
_NOT_A_LETTER = re.compile(r"[^a-z]+")


def words(text: str) -> list[str]:
    """The lower-cased text split on anything not a letter a to z, empty pieces dropped."""
    return [word for word in _NOT_A_LETTER.split(text.lower()) if word]


def keyword_lists(guide: dict[str, str] = GUIDE) -> dict[str, tuple[str, ...]]:
    """Each label's words in order of first appearance (name, then its guide line), shared words removed."""
    own: dict[str, list[str]] = {}
    for label, line in guide.items():
        if label == FALLBACK:
            continue
        seen: list[str] = []
        for word in words(label) + words(line):
            if word not in STOP_WORDS and word not in seen:
                seen.append(word)
        own[label] = seen
    count = Counter(word for listed in own.values() for word in listed)
    return {label: tuple(word for word in listed if count[word] == 1) for label, listed in own.items()}


LISTS = keyword_lists()
_WORD_LABEL = {word: label for label, listed in LISTS.items() for word in listed}


def matches(query: str) -> dict[str, int]:
    """How many of the query's words are in each label's list (labels with none left out)."""
    return dict(Counter(_WORD_LABEL[word] for word in words(query) if word in _WORD_LABEL))


def classify(query: str) -> str:
    """The rule's label: most matches wins; none or a tie gives `other`."""
    counts = matches(query)
    if not counts:
        return FALLBACK
    best = max(counts.values())
    leaders = [label for label in LABELS if counts.get(label) == best]
    return leaders[0] if len(leaders) == 1 else FALLBACK
