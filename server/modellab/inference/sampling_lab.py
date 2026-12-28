"""Sampling settings, measured: what temperature, top-k and top-p do to the next token.

The lab's own sampler (`model/sampling.py`) applies top-k, then temperature
(`sampling.adjust`), then draws (`sampling.sample`). This lesson adds a third setting,
top-p (nucleus sampling), here and only here (decision 3 of the design): Chat, Explore
and the Microscope keep their sampler as it is. The order is top-k, then temperature, then
top-p.

Top-p keeps the smallest set of likeliest tokens whose probabilities add up to at least
`p`: sort the tokens by probability (ties by raw score, then by id, as
`sampling.candidates` lists them), keep each one until the running total first reaches
`p`, give the rest probability 0 and scale the kept ones back up to sum to 1. With `p` = 1
nothing is cut and the probabilities are left exactly as they were (a float32 running
total can end a hair below 1, so it is not consulted).

Two things the lesson measures with it:

- one next-token distribution under three settings (`distribution`): how many tokens the
  cuts left, the top token's probability, the entropy, and the probability the cuts took
  away;
- many replies over many seeds (`seed_sweep`): how many differ, how varied their pairs of
  neighbouring tokens are (distinct-2), how much each repeats itself (repeated 4-gram
  share), how surprising the model itself finds them, and the first step where any two
  part.

Every measure is a pure function of token ids or probabilities, defined as the design
defines it. Counts are of tokens, not words, so they depend on the tokeniser.
"""

import math
import time

import torch
from torch import Tensor

from modellab.edge.host import load_average
from modellab.inference.cache_lab import elapsed_ms, timed_forward, machine, spread
from modellab.model import sampling
from modellab.model.gpt import GPT, KVCache

# Top-p and the distribution


def _check_p(p: float) -> None:
    if not 0 < p <= 1:  # also refuses NaN, for which every comparison is False
        raise ValueError(f"Top-p must be above 0 and at most 1, not {p}.")


def likeliest_first(probs: Tensor, logits: Tensor) -> Tensor:
    """The token ids (V,) ordered by probability, highest first; equal probabilities by
    raw score, highest first; then by id, lowest first (`sampling.candidates`' order)."""
    by_logit = torch.sort(logits, descending=True, stable=True).indices  # (V,)
    by_prob = torch.sort(probs[by_logit], descending=True, stable=True).indices  # (V,)
    return by_logit[by_prob]


# [excerpt: top_p]
def top_p_keep(probs: Tensor, p: float, logits: Tensor) -> Tensor:
    """Which tokens top-p keeps (V,) of bools: likeliest first, each up to and including
    the one at which the running total of `probs` first reaches `p`. With `p` = 1, all."""
    _check_p(p)
    kept = torch.ones_like(probs, dtype=torch.bool)  # (V,)
    if p >= 1:
        return kept
    order = likeliest_first(probs, logits)  # (V,)
    totals = probs[order].cumsum(dim=-1)  # (V,): the running total, likeliest first
    reached = totals >= p
    # If rounding keeps the total below p to the end, every token is kept.
    count = int(reached.nonzero()[0]) + 1 if bool(reached.any()) else len(order)
    kept[order[count:]] = False
    return kept


def top_p(probs: Tensor, p: float, logits: Tensor) -> Tensor:
    """Top-p applied to `probs` (V,): the tokens `top_p_keep` keeps, scaled to sum to 1,
    and 0 for the rest. With `p` = 1 the probabilities are returned unchanged."""
    return _top_p(probs, p, logits)


def _top_p(probs: Tensor, p: float, logits: Tensor) -> Tensor:
    # `apply` and `distribution` take a setting named `top_p`, which hides `top_p` there.
    kept = top_p_keep(probs, p, logits)
    if bool(kept.all()):
        return probs
    cut = torch.where(kept, probs, torch.zeros_like(probs))  # (V,)
    return cut / cut.sum()
# [/excerpt: top_p]


def apply(logits: Tensor, temperature: float, top_k: int | None, top_p: float) -> Tensor:
    """The probabilities (V,) to draw from: `sampling.adjust` (top-k, then temperature),
    then top-p."""
    probs = sampling.adjust(logits, temperature, top_k)  # (V,)
    return _top_p(probs, top_p, logits)


def kept_by_cuts(logits: Tensor, temperature: float, top_k: int | None, top_p: float) -> Tensor:
    """Which tokens (V,) all three settings left in: the top-k kept by `sampling.adjust`'s
    own `torch.topk`, then greedy's single highest score among them, then top-p. A kept token's
    probability can still round to 0 at a low temperature; it is kept all the same."""
    V = logits.shape[-1]
    kept = torch.ones(V, dtype=torch.bool)
    if top_k and top_k < V:
        kept = torch.zeros(V, dtype=torch.bool)
        kept[torch.topk(logits, top_k).indices] = True
    if temperature < sampling.GREEDY_BELOW:
        # Greedy takes the first highest score among those top-k kept, as `sampling.adjust`
        # does: when top-k cut through equal scores, the first highest overall may be gone.
        best = int(torch.argmax(torch.where(kept, logits, torch.full_like(logits, float("-inf")))))
        kept = torch.zeros(V, dtype=torch.bool)
        kept[best] = True
    probs = sampling.adjust(logits, temperature, top_k)
    return kept & top_p_keep(probs, top_p, logits)


def distribution(logits: Tensor, temperature: float, top_k: int | None, top_p: float) -> dict:
    """The lesson's four numbers for one position's logits (V,) under one setting.

    - `kept`: the ids the cuts left (`kept_by_cuts`), likeliest first in the documented
      order, and `tokens_left`, their count;
    - `top_probability`: the highest probability after every setting;
    - `entropy`: `−Σ p ln p` over the final probabilities above 0, in nats;
    - `mass_cut`: the probability, after temperature but before any cut, of the tokens
      the cuts removed (top-k's and top-p's together), before the rest is scaled back up
      to 1. Greedy: 0, since at temperature 0 all of it is on the top token already.

    Computed in the logits' own dtype (float64 for the browser's reference values).
    """
    probs = apply(logits, temperature, top_k, top_p)  # (V,)
    kept = kept_by_cuts(logits, temperature, top_k, top_p)  # (V,)
    order = likeliest_first(probs, logits)
    positive = probs[probs > 0]
    if temperature < sampling.GREEDY_BELOW:
        mass_cut = 0.0
    else:
        base = torch.softmax(logits / temperature, dim=-1)  # (V,): temperature alone
        mass_cut = float(base[~kept].sum())
    return {
        "kept": [int(i) for i in order if kept[i]],
        "tokens_left": int(kept.sum()),
        "top_probability": float(probs.max()),
        "entropy": float(-(positive * positive.log()).sum()) + 0.0,  # + 0.0 turns -0.0 into 0.0
        "mass_cut": mass_cut,
    }


# The seed sweep's measures


def distinct_replies(replies: list[list[int]]) -> int:
    """How many different token sequences there are among `replies`."""
    return len({tuple(reply) for reply in replies})


def distinct_2(replies: list[list[int]]) -> float:
    """Distinct-2: the number of different pairs of neighbouring tokens over all replies,
    divided by the number of such pairs (`Σ (N_i − 1)`; pairs never span two replies).
    1 when no pair repeats; near 0 when the replies keep saying the same thing."""
    pairs = [(a, b) for reply in replies for a, b in zip(reply, reply[1:])]
    if not pairs:
        raise ValueError("Distinct-2 needs a reply of at least two tokens.")
    return len(set(pairs)) / len(pairs)


def repeated_4gram_share(reply: list[int]) -> float:
    """Of a reply's runs of four tokens (`N − 3` of them), the share equal to a run that
    started earlier in the same reply."""
    if len(reply) < 4:
        raise ValueError("A repeated 4-gram share needs a reply of at least four tokens.")
    seen, repeats = set(), 0
    for start in range(len(reply) - 3):
        run = tuple(reply[start:start + 4])
        repeats += run in seen
        seen.add(run)
    return repeats / (len(reply) - 3)


def mean_surprise_bits(log_probabilities: list[float]) -> float:
    """The mean surprise of a reply in bits per token: the mean of `−log2 p` over the
    probabilities `p` the model gave each written token, given as natural logs `ln p` (a
    probability can round to 0 in float32 when its log is still finite)."""
    return sum(-value / math.log(2) for value in log_probabilities) / len(log_probabilities)


def first_difference(replies: list[list[int]]) -> int | None:
    """The first step at which any two replies' tokens differ, or None if they never do."""
    for step, tokens in enumerate(zip(*replies)):
        if len(set(tokens)) > 1:
            return step
    return None


# Replies with top-p, and the sweep


def write_reply(model: GPT, ids: list[int], *, max_new_tokens: int, temperature: float, top_k: int | None,
                top_p: float, seed: int) -> dict:
    """Write one reply with the cache, drawing from `apply`'s probabilities with
    `sampling.sample` and a CPU generator seeded with `seed`, as `sampling.generate` does
    (so with `top_p` = 1 it writes the same tokens). Each token's surprise is `−log2` of
    the probability the model itself gave it: softmax at temperature 1, no cuts.

    Returns the tokens, the natural log of the model's own probability of each, and the measured milliseconds of the model
    calls (`forward_ms`) and of the settings and draws (`pick_ms`), summed over the steps.
    """
    if not ids:
        raise ValueError("A reply needs at least one prompt token.")
    if max_new_tokens < 1:  # a reply of no tokens has no surprise to average
        raise ValueError("A reply needs at least one new token.")
    if len(ids) + max_new_tokens > model.config.block_size:
        raise ValueError(
            f"{len(ids)} prompt tokens and {max_new_tokens} new ones are more than this model's context of "
            f"{model.config.block_size}; the lesson stays inside it."
        )
    _check_p(top_p)
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    use_cache = model.config.use_causal_mask  # as `generate`: no cache without the mask
    cache: KVCache | None = [] if use_cache else None
    sequence = list(ids)
    tokens, log_probabilities, forward_ms, pick_ms = [], [], 0.0, 0.0
    for _ in range(max_new_tokens):
        cached = cache[0][0].shape[2] if cache else 0
        logits, elapsed = timed_forward(model, sequence[cached:], cache)  # (V,), float32 on the CPU
        forward_ms += elapsed
        started = time.perf_counter_ns()
        token = sampling.sample(apply(logits, temperature, top_k, top_p), generator)
        pick_ms += elapsed_ms(started)
        # ln of the model's own probability for the token: softmax at temperature 1, no cuts.
        log_probabilities.append(float(torch.log_softmax(logits.double(), dim=-1)[token]))
        tokens.append(token)
        sequence.append(token)
    return {"tokens": tokens, "log_probabilities": log_probabilities, "forward_ms": forward_ms, "pick_ms": pick_ms}


def summarise_setting(replies: list[dict]) -> dict:
    """One setting's measures over its replies (each with `tokens` and `log_probabilities`).

    Distinct replies and distinct-2 need at least 2 replies (distinct-2 also a pair of
    neighbouring tokens), the repeated 4-gram share (median and range over the replies)
    replies of at least 8 tokens, and the first difference at least 2 replies; otherwise
    each is None. The mean surprise is the median over the replies of each reply's mean.
    """
    tokens = [reply["tokens"] for reply in replies]
    several = len(tokens) >= 2
    pairs = any(len(reply) >= 2 for reply in tokens)
    long_enough = bool(tokens) and min(len(reply) for reply in tokens) >= 8
    return {
        "distinct_replies": distinct_replies(tokens) if several else None,
        "distinct_2": distinct_2(tokens) if several and pairs else None,
        "repeated_4gram_share": spread([repeated_4gram_share(reply) for reply in tokens]) if long_enough else None,
        "mean_surprise_bits": spread([mean_surprise_bits(reply["log_probabilities"]) for reply in replies]),
        "first_difference": first_difference(tokens) if several else None,
    }


def seed_sweep(model: GPT, prompt: list[int], *, settings: list[dict], seeds: int, max_new_tokens: int) -> dict:
    """Write `seeds` replies (seeds 0 to `seeds − 1`) for each of `settings` (each a dict
    of `temperature`, `top_k` and `top_p`), with the load average before and after each
    setting's replies, and each setting's measures (`summarise_setting`)."""
    by_setting = []
    for setting in settings:
        load_before = load_average()
        replies = [{"seed": seed, **write_reply(model, prompt, max_new_tokens=max_new_tokens, seed=seed, **setting)}
                   for seed in range(seeds)]
        by_setting.append({"settings": dict(setting), "replies": replies, "load_before": load_before,
                           "load_after": load_average(), "summary": summarise_setting(replies)})
    return {"machine": machine(model), "prompt": list(prompt), "seeds": seeds, "max_new_tokens": max_new_tokens,
            "by_setting": by_setting}
