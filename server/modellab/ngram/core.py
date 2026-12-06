"""Fit an n-gram by counting which token comes after a short history.

A bigram stores one-token histories. A trigram stores both one- and two-token
histories, so a one-token prompt still has a fitted row. A full history that was
never seen gets a uniform distribution. Physical read boundaries are invisible:
the history at the end of one read carries over to the start of the next.
"""

import math
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from heapq import nsmallest
from numbers import Real
from operator import index as integer_index

from modellab.tokenisers.base import Tokeniser

INSPECTION_CANDIDATES = 20
DEFAULT_NEW_TOKENS = 256
_STOP_INTERVAL = 2048


class FitCancelled(Exception):
    """Counting stopped before producing a complete model."""


@dataclass(slots=True)
class CountRow:
    """How many times a history was followed by each observed target."""

    total: int
    counts: dict[int, int]


@dataclass(frozen=True, slots=True)
class FitProgress:
    """Real counts across all stored history lengths, after a non-empty read."""

    training_tokens: int
    context_count: int
    pair_count: int


@dataclass(frozen=True, slots=True)
class CountModel:
    """A complete fit. Rows and distinct pairs cover both lengths for trigrams.

    A pair here means one observed history and target, regardless of how often
    it occurred. For N tokens the row totals sum to N-1 in a bigram and
    (N-1)+(N-2) in a trigram. Fitting owns the rows; readers only look them up.
    """

    order: int
    alpha: float
    vocab_size: int
    training_tokens: int
    rows: dict[tuple[int, ...], CountRow]
    pair_count: int

    @property
    def context_count(self) -> int:
        return len(self.rows)

    def _prompt(self, ids: Iterable[int]) -> list[int]:
        sequence = [_token_id(id, self.vocab_size) for id in ids]
        if not sequence:
            raise ValueError("Enter at least one token to provide a history.")
        return sequence

    def _history(self, ids: list[int]) -> tuple[int, ...]:
        return tuple(ids[-(self.order - 1):])

    def probability(self, history: Iterable[int], target_id: int) -> float:
        """The double-precision fitted probability of the target after the retained suffix."""
        retained = self._history(self._prompt(history))
        target_id = _token_id(target_id, self.vocab_size)
        row = self.rows.get(retained)
        count = row.counts.get(target_id, 0) if row else 0
        return (count + self.alpha) / ((row.total if row else 0) + self.alpha * self.vocab_size)

    def inspect(self, ids: Iterable[int], candidate_id: int) -> dict:
        """Return the selected candidate's arithmetic and the highest fitted probabilities.

        Equal counts appear in ascending ID order. The selected candidate can
        have zero observations, and can be outside the displayed top candidates.
        """
        retained = self._history(self._prompt(ids))
        candidate_id = _token_id(candidate_id, self.vocab_size)
        row = self.rows.get(retained)
        counts = row.counts if row else {}
        total = row.total if row else 0
        count = counts.get(candidate_id, 0)

        # [excerpt: ngram_probability]
        # Add alpha to every token, including those never seen after this history.
        numerator = count + self.alpha
        denominator = total + self.alpha * self.vocab_size
        candidates = []
        for target_id in _top_ids(counts, self.vocab_size, INSPECTION_CANDIDATES):
            target_count = counts.get(target_id, 0)
            candidates.append({
                "id": target_id,
                "count": target_count,
                "probability": (target_count + self.alpha) / denominator,
            })
        # [/excerpt]
        return {
            "history_ids": list(retained),
            "row_total": total,
            "candidate_id": candidate_id,
            "candidate_count": count,
            "alpha": self.alpha,
            "vocab_size": self.vocab_size,
            "numerator": numerator,
            "denominator": denominator,
            "probability": numerator / denominator,
            "candidates": candidates,
        }


def _integer(value: int, name: str) -> int:
    """Accept integer scalars from the prepared NumPy shards and ordinary Python."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    try:
        return integer_index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _token_id(value: int, vocab_size: int) -> int:
    token_id = _integer(value, "Token id")
    if not 0 <= token_id < vocab_size:
        raise ValueError(f"Token id {token_id} is outside the vocabulary of {vocab_size}.")
    return token_id


def _finite_real(value: float, message: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def _alpha(value: float, vocab_size: int) -> float:
    message = "Choose a positive, finite alpha with finite total added mass."
    alpha = _finite_real(value, message)
    try:
        added_mass = alpha * vocab_size
    except OverflowError as exc:
        raise ValueError(message) from exc
    if alpha <= 0 or not math.isfinite(added_mass):
        raise ValueError(message)
    return alpha


def _top_ids(counts: dict[int, int], vocab_size: int, limit: int) -> list[int]:
    """Positive counts rank first, then unobserved IDs in ascending order."""
    limit = min(limit, vocab_size)
    best = nsmallest(limit, counts, key=lambda id: (-counts[id], id))
    if len(best) < limit:
        for id in range(vocab_size):
            if id not in counts:
                best.append(id)
                if len(best) == limit:
                    break
    return best


def fit_counts(
    chunks: Iterable[Iterable[int]],
    *,
    order: int,
    alpha: float,
    vocab_size: int,
    progress: Callable[[FitProgress], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> CountModel:
    """Count the entire ordered training stream in one pass.

    The suffix carries across chunks. Each eligible target contributes once
    per stored history length. Cancel before another read or within a long read,
    raising FitCancelled so the caller cannot publish an incomplete model.
    """
    order = _integer(order, "Model order")
    if order not in (2, 3):
        raise ValueError("Model order must be 2 (bigram) or 3 (trigram).")
    vocab_size = _integer(vocab_size, "Size of the vocabulary")
    if vocab_size < 1:
        raise ValueError("The vocabulary needs at least one token.")
    alpha = _alpha(alpha, vocab_size)
    rows: dict[tuple[int, ...], CountRow] = {}
    history: tuple[int, ...] = ()
    # Reuse a single integer object per observed ID across sparse rows. NumPy
    # shard reads give us a new scalar for every token.
    seen_ids: dict[int, int] = {}
    training_tokens = pair_count = 0

    if should_stop and should_stop():
        raise FitCancelled
    for chunk in chunks:
        before = training_tokens
        for value in chunk:
            target = _token_id(value, vocab_size)
            target = seen_ids.setdefault(target, target)
            # [excerpt: ngram_fit]
            for length in range(1, len(history) + 1):
                suffix = history[-length:]
                row = rows.get(suffix)
                if row is None:
                    rows[suffix] = CountRow(1, {target: 1})
                    pair_count += 1
                else:
                    previous = row.counts.get(target, 0)
                    row.counts[target] = previous + 1
                    row.total += 1
                    pair_count += previous == 0
            history = (*history, target)[-(order - 1):]
            # [/excerpt]
            training_tokens += 1
            if should_stop and training_tokens % _STOP_INTERVAL == 0 and should_stop():
                raise FitCancelled
        if progress and training_tokens != before:
            progress(FitProgress(training_tokens, len(rows), pair_count))
        if should_stop and should_stop():
            raise FitCancelled

    if training_tokens < order:
        raise ValueError(f"A model of order {order} needs at least {order} training tokens.")
    if alpha < sys.float_info.min:
        largest_row = max(row.total for row in rows.values())
        if alpha / (largest_row + alpha * vocab_size) == 0:
            raise ValueError("Alpha is too small for the fitted probabilities to stay positive.")
    return CountModel(order, alpha, vocab_size, training_tokens, rows, pair_count)


def continuation(
    model: CountModel,
    tokeniser: Tokeniser,
    ids: Iterable[int],
    *,
    seed: int = 0,
    temperature: float = 1.0,
    top_k: int | None = None,
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
    should_stop: Callable[[], bool] | None = None,
) -> Iterator[dict]:
    """Yield one token and its history, fitted probability and sampled probability.

    Top-k keeps every token tied with the k-th likeliest; greedy ties favour the
    lowest token ID. A private
    CPU generator keeps the seeded draws independent of other work. Each event
    carries a single new ID. Append it to the original IDs and decode them
    together, since a byte-pair token can contain only part of a character.
    """
    sequence = model._prompt(ids)
    if tokeniser.vocab_size != model.vocab_size:
        raise ValueError("The tokeniser vocabulary must match the fitted model.")
    temperature_message = "Temperature must be finite and zero or more."
    temperature = _finite_real(temperature, temperature_message)
    if temperature < 0:
        raise ValueError(temperature_message)
    if top_k is not None:
        top_k = _integer(top_k, "Top-k")
        if top_k < 0:
            raise ValueError("Top-k must be zero or more.")
    max_new_tokens = _integer(max_new_tokens, "Number of new tokens")
    if max_new_tokens < 0:
        raise ValueError("The number of new tokens must be zero or more.")
    seed = _integer(seed, "Seed")
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Seed is outside the CPU generator's 64-bit range.")

    # Only continuation needs PyTorch. The fit, inspection and evaluation of
    # individual probabilities can run without importing it.
    import torch

    from modellab.model.sampling import adjust, sample

    generator = torch.Generator(device="cpu").manual_seed(seed)
    for index in range(max_new_tokens):
        if should_stop and should_stop():
            return
        retained = model._history(sequence)
        row = model.rows.get(retained)
        counts = row.counts if row else {}
        observed = torch.zeros(model.vocab_size, dtype=torch.int64, device="cpu")
        if counts:
            observed[list(counts)] = torch.tensor(
                list(counts.values()), dtype=torch.int64, device="cpu",
            )
        # Softmax of log(count + alpha) gives the fitted probabilities at
        # temperature 1. Use the shared adjustment for the sampling changes.
        counts_float = observed.to(torch.float64)
        if model.alpha >= 1:
            # Subtract log(alpha) before rounding: log(1 + count / alpha).
            # This keeps small score differences when alpha is large.
            logits = (counts_float / model.alpha).log1p()
        else:
            # With very small alpha, count / alpha could overflow.
            logits = (counts_float + model.alpha).log()
        if top_k and top_k < model.vocab_size:
            # Keep every token counted at least as often as the k-th likeliest. Counts
            # tie often, and cutting a tie at exactly k would keep the lower IDs only
            # because of their numbers: after an unseen history every count is 0, so
            # all tokens are kept. More than k can therefore remain.
            kth = torch.topk(observed, top_k).values[-1]
            logits[observed < kth] = -math.inf
        probabilities = adjust(logits, temperature, None)
        target = sample(probabilities, generator, draw_dtype=torch.float64)
        sequence.append(target)

        fitted = (counts.get(target, 0) + model.alpha) / (
            (row.total if row else 0) + model.alpha * model.vocab_size
        )
        yield {
            "index": index,
            "history_ids": list(retained),
            "token": {"id": target, "text": tokeniser.token_text(target)},
            "fitted_probability": fitted,
            "sampled_probability": float(probabilities[target]),
        }
