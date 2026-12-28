"""Suggest a corrupted prompt: try one-token changes to the clean prompt, keep the best.

On a model trained on prose most hand-written pairs fail the checks, so the lesson
offers a search. For each position of the clean prompt after the first, it tries each
of the `CANDIDATES` tokens the model scores highest for that position on the clean run
(the scores at the position before it), skipping the token already there. A change is
kept when the changed prompt's top token at the last position differs from the clean
prompt's; those two top tokens become the answers. The one with the largest margin gap
is offered, if its gap reaches the "told apart" threshold and its text tokenises back to
the same ids.

The search looks only at the two answers' margins, never at a patching map, so it
cannot pick a pair for the map that pair draws.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from modellab.interventions.pairs import TOLD_APART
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
    gap: float  # margin(clean) - margin(corrupted) on those answers


@dataclass(frozen=True)
class Suggestion:
    tried: int  # changed prompts run
    changed_top: int  # how many of them changed the top token
    largest_gap: float | None  # the largest gap among those, or None if none did
    best: Suggested | None  # offered only when its gap reaches TOLD_APART
    seconds: float


def suggest_corrupted(model: GPT, tokeniser: Tokeniser, clean_ids: Sequence[int],
                      check_stop: Callable[[], None] | None = None) -> Suggestion:
    """Search the one-token changes of `clean_ids` on `model` (eval mode, no hooks needed)."""
    stop = check_stop or (lambda: None)
    started = time.perf_counter()
    ids = list(clean_ids)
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
        if tokeniser.encode(text) == changed:  # the person will send the text, not the ids
            best = Suggested(text, tuple(changed), position, (top, other), gap)
            break
    return Suggestion(len(tries), len(found), found[0][0] if found else None, best,
                      time.perf_counter() - started)
