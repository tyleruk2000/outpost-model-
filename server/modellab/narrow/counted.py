"""The counted arm: a noisy-channel corrector for slips, and a character three-gram completer for prefixes.

**Correction** (`NoisyChannel`, the design's decision 7). Each of the rule's candidates
(the offerable words within its limit, `rule.ranked`) is scored by

    log P(word) + log P(slip given word)

- P(word) = (passages holding it + 1) / (the sum of every listed word's count + the
  number of listed words): its passage count, add one.
- P(slip given word) multiplies, for the edits along the fewest that turn the word into the
  slip (`edits`), each edit's share among the edits counted in the training slips: (times
  counted + 1) / (edits counted + `POSSIBLE_EDITS`). An edit is a letter dropped, a
  letter doubled, a letter added that is not a double, a pair of letters swapped, or one
  letter replaced by another, each keyed by its letters.

The highest score wins; a tie keeps the rule's order. So it can only offer what the rule
could, and it learns the slip generator's habits from the training slips: its edge on
code-made slips may not hold on authored ones.

**Completion** (`Completer`): a character three-gram model (`ngram/core.py`'s `fit_counts`,
add one) counted over the training words, each written as " word.", ranks the offerable
words a prefix starts by the log-probability of the letters after the prefix and the
closing ".".
"""

import math
from collections import Counter

from modellab.ngram.core import fit_counts
from modellab.tokenisers.char import CharTokeniser

from . import rule
from .words import WordList

LETTERS = "abcdefghijklmnopqrstuvwxyz"
# Dropped, doubled and added letters (26 each), and ordered pairs swapped or replaced (26 × 26 each).
POSSIBLE_EDITS = 3 * 26 + 2 * 26 * 26
COMPLETION_ALPHABET = LETTERS + " ."


def edits(word: str, slip: str) -> list[tuple[str, str]]:
    """The edits along one of the fewest (optimal string alignment) that turn `word` into `slip`, in word order."""
    n, m = len(word), len(slip)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if word[i - 1] == slip[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and word[i - 1] == slip[j - 2] and word[i - 2] == slip[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    found: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        here = table[i][j]
        if i > 0 and j > 0 and word[i - 1] == slip[j - 1] and here == table[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and here == table[i - 1][j - 1] + 1:
            found.append(("replace", word[i - 1] + slip[j - 1]))
            i, j = i - 1, j - 1
        elif (i > 1 and j > 1 and word[i - 1] == slip[j - 2] and word[i - 2] == slip[j - 1]
              and here == table[i - 2][j - 2] + 1):
            found.append(("swap", word[i - 2] + word[i - 1]))
            i, j = i - 2, j - 2
        elif i > 0 and here == table[i - 1][j] + 1:
            found.append(("drop", word[i - 1]))
            i -= 1
        else:
            added = slip[j - 1]
            beside = (j > 1 and slip[j - 2] == added) or (i < n and word[i] == added)
            found.append(("double" if beside else "insert", added))
            j -= 1
    return found[::-1]


class ChannelCounts:
    """How often each edit was counted in the training slips."""

    def __init__(self, counts: Counter):
        self.counts = counts
        self.total = sum(counts.values())

    @classmethod
    def fit(cls, pairs) -> "ChannelCounts":
        """Count the edits of each (word, slip) pair."""
        counts: Counter = Counter()
        for word, slip in pairs:
            counts.update(edits(word, slip))
        return cls(counts)

    def log_share(self, edit: tuple[str, str]) -> float:
        """log((times counted + 1) / (edits counted + POSSIBLE_EDITS))."""
        return math.log((self.counts.get(edit, 0) + 1) / (self.total + POSSIBLE_EDITS))

    def size(self) -> int:
        """How many numbers the counts keep: one per distinct edit counted, and the total."""
        return len(self.counts) + 1


class NoisyChannel:
    """The counted corrector over a word list and the training slips' edit counts."""

    def __init__(self, listed: WordList, counts: ChannelCounts):
        self.listed = listed
        self.counts = counts
        self.denominator = sum(listed.counts.values()) + len(listed.counts)

    def log_prior(self, word: str) -> float:
        return math.log((self.listed.count(word) + 1) / self.denominator)

    def ranked(self, typed: str) -> list[tuple[str, float]]:
        """The rule's candidates with their scores, highest first (a tie keeps the rule's order)."""
        scored = []
        for order, (word, _) in enumerate(rule.ranked(typed, self.listed)):
            score = self.log_prior(word) + sum(self.counts.log_share(edit) for edit in edits(word, typed))
            scored.append((order, word, score))
        scored.sort(key=lambda row: (-row[2], row[0]))
        return [(word, score) for _, word, score in scored]

    def offer(self, typed: str) -> str | None:
        """The highest-scoring candidate for a word that triggers, or None."""
        if not self.listed.triggers(typed):
            return None
        found = self.ranked(typed)
        return found[0][0] if found else None


class Completer:
    """A character three-gram model of the training words, ranking the offerable words a prefix starts."""

    def __init__(self, trained, listed: WordList):
        self.tokeniser = CharTokeniser(list(COMPLETION_ALPHABET))
        stream = self.tokeniser.encode("".join(f" {word}." for word in trained))
        self.model = fit_counts([stream], order=3, alpha=1.0, vocab_size=self.tokeniser.vocab_size)
        self.index = rule.PrefixIndex(listed)

    def log_probability(self, prefix: str, word: str) -> float:
        """log P(the letters after `prefix`, then ".") with the three-gram's add-one probabilities."""
        ids = self.tokeniser.encode(f". {word}.")
        start = 2 + len(prefix)
        return sum(math.log(self.model.probability(ids[:position], ids[position]))
                   for position in range(start, len(ids)))

    def complete(self, prefix: str, k: int = 3) -> list[str]:
        """The first `k` offerable words the prefix starts, likeliest first (a tie: alphabetical)."""
        found = [(word, self.log_probability(prefix, word)) for word in self.index.starting(prefix)]
        found.sort(key=lambda pair: (-pair[1], pair[0]))
        return [word for word, _ in found[:k]]

    def size(self) -> int:
        """How many numbers the model keeps: each history's total and each distinct (history, letter) count."""
        return self.model.context_count + self.model.pair_count
