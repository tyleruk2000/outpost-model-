"""The word-count student: multinomial naive Bayes over the words of each training line.

Added in the design review (28 December 2026) so the page can separate what the teacher's
data bought (keyword rule to word-count student) from what the GPT bought over counting
words (word-count student to GPT student). Fitted on exactly the GPT student's training
lines and labels; no seeds, plain Python.

- A line's words are split as the keyword rule splits them (`rule.words`: lower case,
  anything not a letter a to z separates), with no stop list.
- **hard**: each line adds one to its label's line count and one to (label, word) for each
  occurrence of a word. **soft**: each line adds its teacher probabilities as fractional
  counts instead (a line 0.9 water and 0.1 food adds 0.9 to water's counts and 0.1 to
  food's).
- The score of label l for a query is log P(l) + the sum over its words that were seen in
  training of log P(word | l), with add-one smoothing:
  P(l) = lines(l) / lines, P(w | l) = (count(w, l) + 1) / (words(l) + V), V the number of
  distinct training words. A word never seen in training is left out (it has no count
  under any label). The answer is the highest score; a tie goes to the label first in
  the task's order. The probabilities are the softmax of the scores.
- **Its heaviest words** for a label are the ten whose log P(w | l) most exceeds their
  mean over the other six labels: the words that pull a query towards that label.
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import rule, task

ARMS = ("hard", "soft")
HEAVIEST = 10


@dataclass(frozen=True)
class WordCounts:
    """A fitted word-count student: its arm, the line and word counts per label, and its vocabulary."""

    arm: str
    lines: dict  # label -> line count (fractional for soft)
    words: dict  # label -> {word: count}
    totals: dict  # label -> all its word counts
    vocabulary: tuple[str, ...]

    def log_prior(self, label: str) -> float:
        """The log of the label's share of the training lines, minus infinity if it has none."""
        total = sum(self.lines.values())
        share = self.lines.get(label, 0.0) / total if total else 0.0
        return math.log(share) if share > 0 else -math.inf

    def log_likelihood(self, word: str, label: str) -> float:
        """log P(word | label) with add-one smoothing over the vocabulary."""
        return math.log((self.words[label].get(word, 0.0) + 1) / (self.totals[label] + len(self.vocabulary)))

    def scores(self, query: str) -> dict:
        """Each label's log prior plus the log likelihoods of the query's words seen in training."""
        known = [word for word in rule.words(query) if word in self._known]
        return {label: self.log_prior(label) + sum(self.log_likelihood(word, label) for word in known)
                for label in task.LABELS}

    @property
    def _known(self) -> frozenset:
        return frozenset(self.vocabulary)

    def classify(self, query: str) -> tuple[str, dict]:
        """The label and the probabilities over the seven labels."""
        scores = self.scores(query)
        best = max(scores.values())
        label = next(label for label in task.LABELS if scores[label] == best)
        weights = {name: (math.exp(value - best) if value > -math.inf else 0.0) for name, value in scores.items()}
        total = sum(weights.values())
        return label, {name: weight / total for name, weight in weights.items()}

    def heaviest(self, count: int = HEAVIEST) -> dict:
        """Each label's `count` words that most raise it against the other labels, with that margin in nats."""
        out = {}
        for label in task.LABELS:
            others = [other for other in task.LABELS if other != label]
            margins = []
            for word in self.vocabulary:
                if self.words[label].get(word, 0) <= 0:
                    continue
                mine = self.log_likelihood(word, label)
                rest = sum(self.log_likelihood(word, other) for other in others) / len(others)
                margins.append((mine - rest, word))
            margins.sort(key=lambda pair: (-pair[0], pair[1]))
            out[label] = [[word, round(margin, 4)] for margin, word in margins[:count]]
        return out

    def size(self) -> dict:
        """How many numbers it holds: a count per (label, word) seen, plus seven line counts."""
        stored = sum(len(counted) for counted in self.words.values()) + len(task.LABELS)
        return {"vocabulary": len(self.vocabulary), "numbers": stored}


def fit(rows: list[dict], arm: str = "hard") -> WordCounts:
    """Fit on rows with `text`, `label` and (for soft) `distribution` over the seven labels."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    lines: dict = defaultdict(float)
    words: dict = {label: defaultdict(float) for label in task.LABELS}
    vocabulary: set = set()
    for row in rows:
        weights = {row["label"]: 1.0} if arm == "hard" else row["distribution"]
        counted = Counter(rule.words(row["text"]))
        vocabulary.update(counted)
        for label, weight in weights.items():
            if weight <= 0:
                continue
            lines[label] += weight
            for word, n in counted.items():
                words[label][word] += weight * n
    totals = {label: sum(words[label].values()) for label in task.LABELS}
    return WordCounts(arm=arm, lines={label: lines.get(label, 0.0) for label in task.LABELS},
                      words={label: dict(words[label]) for label in task.LABELS}, totals=totals,
                      vocabulary=tuple(sorted(vocabulary)))
