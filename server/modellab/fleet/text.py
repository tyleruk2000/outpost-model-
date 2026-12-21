"""Cleaning text that came from another lab before it is stored or shown.

A name typed on another machine (a control lab's name, a run's name, a machine's own
error message) is shown in this lab's pages and terminal and written into its files.
Control characters and line separators could break a line or a log record,
bidirectional overrides (U+202E and its kin) could make text read differently from
what it holds, a lone surrogate cannot be written as UTF-8 at all, and a long run of
combining marks stacks into a tower that covers the text around it. All are removed
or bounded before the text is cut to its limit.
"""

import unicodedata

REMOVED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Cn", "Zl", "Zp"})
"""Controls, format characters, lone surrogates, unassigned code points (and the
noncharacters such as U+FFFF), and the line and paragraph separators U+2028, U+2029."""

COMBINING_CATEGORIES = frozenset({"Mn", "Me"})
MAX_COMBINING_RUN = 8
"""Combining marks kept in a row; real text stacks at most a few (Vietnamese two)."""


def clean_text(value: str, limit: int) -> str:
    """`value` without control, format or separator characters, cut to `limit` characters.

    Removes every character in the Unicode categories Cc (controls such as a newline,
    a tab or an escape), Cf (format characters: the bidirectional overrides U+202A to
    U+202E and isolates U+2066 to U+2069, the marks U+200E and U+200F, zero-width
    characters and the byte order mark), Cs (lone surrogates, which json.loads accepts
    but UTF-8 cannot hold), Cn (unassigned code points and noncharacters, which a
    later Unicode version may make format characters), Zl and Zp (U+2028 and U+2029,
    which end a line for str.splitlines and JavaScript). Keeps at most
    MAX_COMBINING_RUN combining marks in a row. Then keeps the first `limit`
    characters, reading no further than it needs. Private-use characters (Co) are
    kept: they only draw a glyph. Raises ValueError for a value that is not text or a
    limit that is not a whole number of at least 0.
    """
    if not isinstance(value, str):
        raise ValueError("text to clean must be a string")
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a whole number of at least 0")
    kept: list[str] = []
    combining = 0
    for character in value:
        if len(kept) >= limit:
            break
        category = unicodedata.category(character)
        if category in REMOVED_CATEGORIES:
            continue
        if category in COMBINING_CATEGORIES:
            combining += 1
            if combining > MAX_COMBINING_RUN:
                continue
        else:
            combining = 0
        kept.append(character)
    return "".join(kept)
