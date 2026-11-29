"""Exercise 2. Learn and apply one byte-pair merge."""


def merge_step(ids: list[int], new_id: int) -> tuple[tuple[int, int] | None, list[int]]:
    """Choose one neighbouring pair in a single chunk of N token ids and merge it.

    Count adjacent pairs, including overlapping ones. Choose the most frequent
    pair, breaking ties by the smaller left id and then the smaller right id. If
    its count is below two, or there are no pairs, return (None, the original ids).

    Otherwise return (chosen pair, merged ids). Read from left to right, replacing
    each non-overlapping occurrence with the supplied fresh id. The output is
    shorter by one id per replacement. Leave the input list unchanged.
    """
    raise NotImplementedError("Learn and apply one merge in exercise 02.")
