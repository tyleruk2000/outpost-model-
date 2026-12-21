"""Cleaning text that came from another lab before it is stored or shown.

A name typed on another machine (a control lab's name, a run's name, a machine's own
error message) is shown in this lab's pages and terminal. Control characters could
break a line or a log record, and bidirectional overrides (U+202E and its kin) could
make text read differently from what it holds, so both are removed before the text is
cut to its limit.
"""

import unicodedata


def clean_text(value: str, limit: int) -> str:
    """`value` without control or format characters, cut to `limit` characters.

    Removes every character in the Unicode categories Cc (controls such as a newline,
    a tab or an escape) and Cf (format characters: the bidirectional overrides
    U+202A to U+202E and isolates U+2066 to U+2069, the marks U+200E and U+200F,
    zero-width characters and the byte order mark), then keeps the first `limit`
    characters. Raises ValueError for a value that is not text or a limit that is not
    a whole number of at least 0.
    """
    if not isinstance(value, str):
        raise ValueError("text to clean must be a string")
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a whole number of at least 0")
    kept = "".join(c for c in value if unicodedata.category(c) not in ("Cc", "Cf"))
    return kept[:limit]
