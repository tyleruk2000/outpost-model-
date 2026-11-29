"""Exercise 1. Build a character tokeniser."""


def char_tokeniser(text: str):
    """Learn a vocabulary from the Python characters in the training string `text`.

    Return an object with `vocab_size`, `encode(text)` and `decode(ids)`. In sorted
    Unicode order, distinct training characters get ids starting at 1. Reserve id 0
    for unknown characters and include it in the size even for empty training text.

    Encode a string of N characters as a list of N integer ids in reading order.
    Decode a list of valid ids as a string, writing the replacement character � for 0.
    """
    raise NotImplementedError("Build the character tokeniser in exercise 01.")
