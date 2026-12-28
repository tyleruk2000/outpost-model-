"""Is a pair of prompts usable for patching? Every check, with its numbers.

A patching map is only worth reading when the two prompts line up token for token,
differ somewhere, and lead the model to two different answers that it tells clearly
apart. Otherwise each restored share is a ratio of two tiny numbers: exact arithmetic,
but on a difference too small to change what the model does. So a failed check refuses
the pair, and no map is drawn.

The checks run in two steps. `tokenise_pair` needs only the tokeniser: lengths, the
position limit, what changed, and the typed answers. `judge_pair` then needs the scores
at the last position of one clean and one corrupted run: the answers the model chooses,
its ranks, and the gap between the two margins.
"""

# [excerpt: pair_checks]
import math
from dataclasses import dataclass, field
from typing import Literal

from torch import Tensor

from modellab.tokenisers.base import Tokeniser

# The "told apart" threshold on margin(clean) - margin(corrupted). A fixed choice, not
# calibrated: a gap of 1.0 means the ratio of the two answers' probabilities changes by
# at least a factor of e (about 2.7) between the prompts. A test checks that it is at
# least 1,000 times the largest difference between batched and one-at-a-time patched
# margins, so batching moves a share by at most 0.001.
TOLD_APART = 1.0
MIN_POSITIONS = 2
MAX_POSITIONS = 32  # the lesson's own limit; a model's context can lower it
MANY_CHANGES = 3  # more changed tokens than this is a caution: the map mixes their effects

Outcome = Literal["passed", "failed", "caution", "not_run"]
TOLD_APART_EXPLANATION = (
    "A gap of 1.0 between the two margins means the ratio of the two answers' probabilities changes "
    "by at least a factor of e (about 2.7) between the prompts.")
NOT_RUN = "Not checked, because an earlier check failed."


@dataclass(frozen=True)
class Check:
    """One check: its name, what came of it, the sentence the page shows, its numbers."""

    name: str
    outcome: Outcome
    message: str
    numbers: dict = field(default_factory=dict)
    explanation: str | None = None


@dataclass(frozen=True)
class TokenisedPair:
    """Both prompts as token ids, what changed, the typed answers, and the first checks."""

    clean_ids: tuple[int, ...]
    corrupted_ids: tuple[int, ...]
    changed: tuple[int, ...]  # positions whose ids differ (empty when the lengths differ)
    answers: tuple[int | None, int | None]  # None: the model's top token on that prompt
    checks: tuple[Check, ...]

    @property
    def usable(self) -> bool:
        return all(check.outcome in ("passed", "caution") for check in self.checks)


@dataclass(frozen=True)
class JudgedPair:
    """Every check, and for a usable pair its answers and the two runs' margins."""

    checks: tuple[Check, ...]
    answers: tuple[int, int] | None
    chosen_by_model: tuple[bool, bool]
    margins: tuple[float, float] | None  # (clean, corrupted)

    @property
    def usable(self) -> bool:
        return self.answers is not None and all(check.outcome in ("passed", "caution") for check in self.checks)

    @property
    def gap(self) -> float | None:
        return None if self.margins is None else self.margins[0] - self.margins[1]


def _quote(text: str) -> str:
    return f"“{text}”"


def _tokens(count: int) -> str:
    return f"{count} token" if count == 1 else f"{count} tokens"


def _number(value: float) -> str:
    """Three decimals, or two significant figures for a value too small to show in three."""
    if value != 0 and abs(value) < 0.0005:
        return f"{value:.2g}"
    return f"{value:.3f}"


def _answer(tokeniser: Tokeniser, label: str, text: str | None) -> tuple[int | None, Check | None]:
    """The typed answer's one token id, or the failed check that says why it is not one."""
    if text is None or text == "":
        return None, None
    ids = tokeniser.encode(text)
    unknown = getattr(tokeniser, "unknown_id", None)
    if len(ids) == 1 and ids[0] != unknown:
        return ids[0], None
    if len(ids) == 1 or not ids:
        message = f"The {label} answer {_quote(text)} is not in this model's vocabulary. Choose a single token."
    else:
        pieces = ", ".join(_quote(tokeniser.token_text(i)) for i in ids)
        message = f"The {label} answer {_quote(text)} is {len(ids)} tokens: {pieces}. Choose a single token."
    return None, Check("two_answers", "failed", message, {"answer": label, "tokens": len(ids)})


def _positions(found: list[int]) -> str:
    words = ", ".join(map(str, found[:-1])) + f" and {found[-1]}" if len(found) > 1 else str(found[0])
    return f"{'positions' if len(found) > 1 else 'position'} {words}"


def _unknown_where_changed(tokeniser: Tokeniser, a: tuple[int, ...], b: tuple[int, ...],
                           changed: tuple[int, ...]) -> Check | None:
    """A caution when a prompt has the tokeniser's unknown token where the prompts differ.

    The pair still lines up and differs as ids, so it can be patched; but the model reads
    the unknown token there, not the word or character the person typed, and the map is
    the effect of that token. Where both prompts have it, `something_changed` has already
    said the prompts do not differ there. A tokeniser without an unknown token (byte
    pieces) never gets this check.
    """
    unknown = getattr(tokeniser, "unknown_id", None)
    if unknown is None:
        return None
    found = {label: [p for p in changed if ids[p] == unknown] for label, ids in (("clean", a), ("corrupted", b))}
    found = {label: where for label, where in found.items() if where}
    if not found:
        return None
    parts = [f"the {label} prompt" + (" has this model's unknown token at " if index == 0 else " at ")
             + _positions(where) for index, (label, where) in enumerate(found.items())]
    where = ", and ".join(parts)
    return Check("unknown_token", "caution",
                 f"{where[0].upper()}{where[1:]}, where the prompts differ. The tokeniser reads every word or "
                 "character it does not know as that one token, so the map shows the effect of the unknown token "
                 "there, not of the text you typed.", found)


def tokenise_pair(tokeniser: Tokeniser, *, context: int, clean: str, corrupted: str,
                  clean_answer: str | None = None, corrupted_answer: str | None = None) -> TokenisedPair:
    """Tokenise both prompts and run every check that needs no forward pass.

    `context` is the model's context; the limit is the smaller of it and `MAX_POSITIONS`.
    An empty or missing answer is left for the model to choose (`judge_pair`).
    """
    a, b = tuple(tokeniser.encode(clean)), tuple(tokeniser.encode(corrupted))
    checks: list[Check] = []
    lined_up = len(a) == len(b)
    if lined_up:
        checks.append(Check("same_length", "passed", f"Both prompts are {_tokens(len(a))}.",
                            {"clean": len(a), "corrupted": len(b)}))
    else:
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        checks.append(Check(
            "same_length", "failed",
            f"The clean prompt is {_tokens(len(a))} and the corrupted one {len(b)}. A patch copies a vector from "
            "one position to the same position, so the two must line up token for token.",
            {"clean": len(a), "corrupted": len(b), "first_difference": first}))

    limit = min(context, MAX_POSITIONS)
    longest = max(len(a), len(b))
    if longest > limit:
        checks.append(Check("within_limit", "failed",
                            f"The prompts are {_tokens(longest)}. This lesson reads at most {limit}.",
                            {"tokens": longest, "limit": limit}))
    elif min(len(a), len(b)) < MIN_POSITIONS:
        shortest = min(len(a), len(b))
        checks.append(Check("within_limit", "failed",
                            f"The prompts are {_tokens(shortest)}. This lesson needs at least {MIN_POSITIONS}.",
                            {"tokens": shortest, "limit": MIN_POSITIONS}))
    else:
        checks.append(Check("within_limit", "passed", f"{_tokens(longest)}, within the limit of {limit}.",
                            {"tokens": longest, "limit": limit}))

    changed: tuple[int, ...] = ()
    if not lined_up:
        checks.append(Check("something_changed", "not_run", NOT_RUN))
        checks.append(Check("one_fact", "not_run", NOT_RUN))
    else:
        changed = tuple(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        if not changed:
            if clean == corrupted:
                message = "The prompts are the same, so there is nothing to restore."
            elif getattr(tokeniser, "unknown_id", None) in a:
                # A word or character outside the vocabulary becomes the one unknown token.
                message = ("The prompts differ as text but not as tokens: where they differ, this model's "
                           "tokeniser reads both as its unknown token. Change a word or character the model knows.")
            else:
                message = ("The prompts differ as text but not as tokens: this model's tokeniser reads them "
                           "the same way, so there is nothing to restore.")
            checks.append(Check("something_changed", "failed", message, {"changed": 0}))
            checks.append(Check("one_fact", "not_run", NOT_RUN))
        else:
            where = ", ".join(map(str, changed))
            noun = "position" if len(changed) == 1 else "positions"
            checks.append(Check("something_changed", "passed", f"Changed at {noun} {where}.",
                                {"changed": len(changed), "positions": list(changed)}))
            if len(changed) > MANY_CHANGES:
                checks.append(Check("one_fact", "caution",
                                    f"The map will mix the effects of {len(changed)} changed tokens.",
                                    {"changed": len(changed), "limit": MANY_CHANGES}))
            else:
                checks.append(Check("one_fact", "passed", f"{_tokens(len(changed))} changed.",
                                    {"changed": len(changed), "limit": MANY_CHANGES}))
            unknown = _unknown_where_changed(tokeniser, a, b, changed)
            if unknown is not None:
                checks.append(unknown)

    clean_id, failed_clean = _answer(tokeniser, "clean", clean_answer)
    corrupted_id, failed_corrupted = _answer(tokeniser, "corrupted", corrupted_answer)
    if failed_clean or failed_corrupted:
        checks.append(failed_clean or failed_corrupted)
    elif clean_id is not None and clean_id == corrupted_id:
        checks.append(Check("two_answers", "failed",
                            "The two answers are the same token, so there is no difference to restore."))
    else:
        checks.append(Check("two_answers", "passed", "Each answer is one token.", {}))
    return TokenisedPair(a, b, changed, (clean_id, corrupted_id), tuple(checks))


def _rank(logits: Tensor, token: int) -> int:
    """1 for the top-scoring token; ties are counted in the token's favour."""
    return int((logits > logits[token]).sum()) + 1


def judge_pair(pair: TokenisedPair, clean_logits: Tensor, corrupted_logits: Tensor,
               tokeniser: Tokeniser) -> JudgedPair:
    """Finish the checks from each run's last-position scores (V,).

    Raises ValueError for a pair `tokenise_pair` already refused: such a pair is never
    run through the model.
    """
    if not pair.usable:
        raise ValueError("This pair was refused before any forward pass.")
    checks = [check for check in pair.checks if check.name != "two_answers"]
    clean_top, corrupted_top = int(clean_logits.argmax()), int(corrupted_logits.argmax())
    chosen = (pair.answers[0] is None, pair.answers[1] is None)
    a = clean_top if chosen[0] else pair.answers[0]
    b = corrupted_top if chosen[1] else pair.answers[1]
    if a == b:
        message = ("Both prompts lead to the same answer, so there is no difference to restore." if all(chosen)
                   else "The two answers are the same token, so there is no difference to restore.")
        checks.append(Check("two_answers", "failed", message, {"clean": a, "corrupted": b}))
        return JudgedPair(tuple(checks), None, chosen, None)
    checks.append(Check("two_answers", "passed",
                        f"Clean answer {_quote(tokeniser.token_text(a))}, corrupted answer "
                        f"{_quote(tokeniser.token_text(b))}.", {"clean": a, "corrupted": b}))

    rank = _rank(clean_logits, a)
    if rank == 1:
        checks.append(Check("clean_right", "passed", "The clean answer is the model's top token after the clean prompt.",
                            {"rank": 1}))
    else:
        probability = float(clean_logits.softmax(-1)[clean_top])
        checks.append(Check(
            "clean_right", "failed",
            f"Your model's top token after the clean prompt is {_quote(tokeniser.token_text(clean_top))} "
            f"(probability {probability:.2f}), not {_quote(tokeniser.token_text(a))} (rank {rank}). "
            "A map would show where a wrong answer comes from.",
            {"rank": rank, "top": clean_top, "top_probability": probability}))

    clean_margin = float(clean_logits[a] - clean_logits[b])
    corrupted_margin = float(corrupted_logits[a] - corrupted_logits[b])
    gap = clean_margin - corrupted_margin
    numbers = {"clean_margin": clean_margin, "corrupted_margin": corrupted_margin, "gap": gap,
               "threshold": TOLD_APART}
    if math.isfinite(gap) and gap >= TOLD_APART:
        checks.append(Check("told_apart", "passed",
                            f"The two runs differ by {_number(gap)} in the margin between the answers.",
                            numbers, TOLD_APART_EXPLANATION))
    else:
        checks.append(Check("told_apart", "failed",
                            f"The two runs differ by {_number(gap)} in the margin between the answers. "
                            "Every share on the map would be a ratio of two tiny numbers.",
                            numbers, TOLD_APART_EXPLANATION))

    rank = _rank(corrupted_logits, b)
    if rank == 1:
        checks.append(Check("corrupted_prefers", "passed",
                            "The corrupted answer is the model's top token after the corrupted prompt.", {"rank": 1}))
    else:
        checks.append(Check(
            "corrupted_prefers", "caution",
            f"Your model's top token after the corrupted prompt is {_quote(tokeniser.token_text(corrupted_top))}, "
            f"not {_quote(tokeniser.token_text(b))} (rank {rank}): the patch can restore the margin without the top "
            "token changing back, so look at the restored share, not only at flips.",
            {"rank": rank, "top": corrupted_top}))
    return JudgedPair(tuple(checks), (a, b), chosen, (clean_margin, corrupted_margin))


# [/excerpt]
