"""Suggest a corrupted prompt: try one-token changes to the clean prompt, keep the best.

On a model trained on prose most hand-written pairs fail the checks, so the lesson
offers a search. For each position of the clean prompt after the first, it tries each
of the `CANDIDATES` tokens the model scores highest for that position on the clean run
(the scores at the position before it), skipping the token already there. A change is
kept when the changed prompt's top token at the last position differs from the clean
prompt's; those two top tokens become the answers. The one with the largest margin gap
is offered, if its gap reaches the "told apart" threshold and its text tokenises back to
the same ids. The search ranks by batched runs, which can differ from a one-row run in
the last bits, so the offer is confirmed by running the changed prompt alone: its gap
and answers are then exactly those the pair checks measure.

The search looks only at the two answers' margins, never at a patching map, so it
cannot pick a pair for the map that pair draws.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from modellab.interventions.pairs import MAX_POSITIONS, TOLD_APART
from modellab.model.gpt import GPT
from modellab.tokenisers.base import Tokeniser

CANDIDATES = 20  # tokens tried per position (call); at most 31 x 20 = 620 runs at 32 positions
BATCH = 64  # changed prompts per forward pass


@dataclass(frozen=True)
class Suggested:
    text: str
    ids: tuple[int, ...]
    position: int  # the one position changed
    answers: tuple[int, int]  # (the clean prompt's top token, the changed prompt's)
    gap: float  # margin(clean) - margin(corrupted) on those answers, from one-row runs


@dataclass(frozen=True)
class Suggestion:
    tried: int  # changed prompts run
    changed_top: int  # how many of them changed the top token
    largest_gap: float | None  # the largest gap among those (batched runs), or None if none did
    best: Suggested | None  # offered only when its gap reaches TOLD_APART
    seconds: float


def suggest_corrupted(model: GPT, tokeniser: Tokeniser, clean_ids: Sequence[int],
                      check_stop: Callable[[], None] | None = None) -> Suggestion:
    """Search the one-token changes of `clean_ids` on `model` (eval mode, no hooks needed)."""
    stop = check_stop or (lambda: None)
    started = time.perf_counter()
    ids = list(clean_ids)
    if len(ids) > MAX_POSITIONS:
        raise ValueError(f"The search reads at most {MAX_POSITIONS} positions.")
    with torch.inference_mode():
        stop()
        clean_logits, _ = model(torch.tensor([ids]))
        clean_logits = clean_logits[0]  # (T, V)
        last = clean_logits[-1]
        top = int(last.argmax())
        tries: list[tuple[int, int]] = []
        for position in range(1, len(ids)):
            for token in clean_logits[position - 1].topk(min(CANDIDATES, last.numel())).indices.tolist():
                if token != ids[position]:
                    tries.append((position, token))
        found: list[tuple[float, int, int, int]] = []  # (gap, position, token, changed top)
        for start in range(0, len(tries), BATCH):
            stop()
            chunk = tries[start:start + BATCH]
            batch = torch.tensor([ids] * len(chunk))
            for row, (position, token) in enumerate(chunk):
                batch[row, position] = token
            scores, _ = model(batch)
            scores = scores[:, -1]  # (rows, V)
            for row, (position, token) in enumerate(chunk):
                other = int(scores[row].argmax())
                if other != top:
                    gap = float((last[top] - last[other]) - (scores[row, top] - scores[row, other]))
                    found.append((gap, position, token, other))
    found.sort(key=lambda item: (-item[0], item[1], item[2]))
    best = None
    for gap, position, token, other in found:
        if gap < TOLD_APART:
            break
        changed = list(ids)
        changed[position] = token
        text = tokeniser.decode(changed)
        if tokeniser.encode(text) != changed:  # the person will send the text, not the ids
            continue
        stop()
        with torch.inference_mode():
            alone = model(torch.tensor([changed]))[0][0, -1]  # one row, as the checks run it
        if int(alone.argmax()) != other:
            continue
        exact = float(last[top] - last[other]) - float(alone[top] - alone[other])
        if exact >= TOLD_APART:
            best = Suggested(text, tuple(changed), position, (top, other), exact)
            break
    return Suggestion(len(tries), len(found), found[0][0] if found else None, best,
                      time.perf_counter() - started)
