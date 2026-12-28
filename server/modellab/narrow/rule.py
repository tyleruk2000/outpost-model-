"""Outpost's correction rule and its last-word completion, written again in Python: the arm every other is scored against.

Written from this repository's record of Outpost's code, not from Outpost's code: the
25 December design (`docs/superpowers/specs/2026-12-25-narrow-model-for-outpost-design.md`,
"What exists today") read `apps/server/src/modules/search/suggest.ts` (`editDistance`,
`createSuggester`) and `query.ts` (`prefixLast`) at Outpost revision `e72ea925`. They were
**not re-read** for this lesson (its decision 3), so this is "Outpost's rule as recorded on
25 December", and it may differ from Outpost's code in what that record does not say:

- **Distance**: Damerau–Levenshtein in its optimal-string-alignment form: a letter added,
  dropped or changed, or two side by side swapped, is one edit, and a swapped pair is not
  edited again. Whether Outpost's `editDistance` is this form or the unrestricted one is
  not recorded; they differ only on strings such as "ca" and "abc".
- **Correction** (`correct`): for a word that triggers (`words.WordList.triggers`), the
  offerable words within the limit (2 edits, 1 for a typed word of 4 letters or fewer),
  nearest first, then those sharing the typed word's first letter, then the commoner (held
  by more passages), then in alphabetical order (the record names no last tie-break). A
  word whose first letter differs can still win when it is nearest ("vattery" →
  "battery"), the record's wrong-first-key case. Not written again: Outpost's
  `SPELT_RIGHT` list of words never treated as slips, and taking another household's
  passages off the counts (this lesson has one library).
- **Completion** (`PrefixIndex`): the offerable words a prefix starts, longer than it,
  commoner first, then alphabetical.
"""

from bisect import bisect_left

from .words import WordList, split

LIMIT = 2
SHORT = 4  # a typed word of this many letters or fewer may be one edit from its offer, no more
SHORT_LIMIT = 1


def distance(a: str, b: str, limit: int | None = None) -> int:
    """The optimal-string-alignment Damerau–Levenshtein distance; with `limit`, any distance above it is `limit + 1`."""
    if limit is not None and abs(len(a) - len(b)) > limit:
        return limit + 1
    previous2: list[int] = []
    previous = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        current = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                current[j] = min(current[j], previous2[j - 2] + 1)
        if limit is not None and min(current) > limit:
            return limit + 1
        previous2, previous = previous, current
    found = previous[len(b)]
    return found if limit is None or found <= limit else limit + 1


def limit_for(typed: str) -> int:
    """The most edits the rule allows between a typed word and its offer."""
    return SHORT_LIMIT if len(typed) <= SHORT else LIMIT


def ranked(typed: str, listed: WordList, limit: int | None = None) -> list[tuple[str, int]]:
    """The offerable words within the limit as (word, edits), in the rule's order."""
    allowed = limit_for(typed) if limit is None else limit
    found = []
    for word in listed.offerable:
        edits = distance(typed, word, allowed)
        if edits <= allowed:
            found.append((word, edits))
    found.sort(key=lambda pair: (pair[1], pair[0][:1] != typed[:1], -listed.count(pair[0]), pair[0]))
    return found


def correct(typed: str, listed: WordList) -> str | None:
    """The rule's offer for one typed word that triggers, or None when no offerable word is near enough."""
    if not listed.triggers(typed):
        return None
    found = ranked(typed, listed)
    return found[0][0] if found else None


def offers(query: str, listed: WordList, propose=None) -> dict[str, str | None]:
    """Each word of the query that triggers, with the offer for it (the rule's unless `propose` is given)."""
    propose = propose or (lambda typed: correct(typed, listed))
    return {typed: propose(typed) for typed in dict.fromkeys(split(query)) if listed.triggers(typed)}


def correct_query(query: str, listed: WordList, propose=None) -> str:
    """The query's words with each offer put in place of the word it corrects, joined by single spaces."""
    made = offers(query, listed, propose)
    return " ".join(made.get(typed) or typed for typed in split(query))


class PrefixIndex:
    """The offerable words in alphabetical order, so the words a prefix starts are one slice."""

    def __init__(self, listed: WordList):
        self.listed = listed
        self.words = listed.offerable

    def starting(self, prefix: str) -> list[str]:
        """Every offerable word that starts with `prefix` and is longer than it, alphabetically."""
        start = bisect_left(self.words, prefix)
        found = []
        for word in self.words[start:]:
            if not word.startswith(prefix):
                break
            if len(word) > len(prefix):
                found.append(word)
        return found

    def complete(self, prefix: str, k: int = 3) -> list[str]:
        """The first `k` completions: commoner first, then alphabetical."""
        return sorted(self.starting(prefix), key=lambda word: (-self.listed.count(word), word))[:k]
