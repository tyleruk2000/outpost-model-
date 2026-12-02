"""Generation: how a trained GPT writes text, one token at a time.

The model itself only ever answers one question: "given these tokens, how likely is
each possible next token?" Writing text is a loop around that question:

1. Run the tokens so far through the model and keep the scores (logits) for the
   position after the last token: one score per vocabulary entry.
2. Reshape those scores into probabilities. A low temperature makes the model more
   cautious and predictable, a high one more adventurous; top-k rules out
   everything but the k likeliest tokens.
3. Pick one token at random, in proportion to its probability.
4. Append it to the tokens and go back to step 1.

Step 1 is where nearly all the time goes, and most of it is repeated work: the keys
and values attention computes for earlier tokens are the same every time round. A
key-value cache keeps them, so each step only runs the one new token through the
model. `generate` can run the loop either way, and both give the same text, up to
rounding: the two ways add the same numbers in a different order, so a near tie
between two tokens could in principle tip the other way.

Shapes in the comments use the letters from `gpt.py`; here B is always 1 (one text
is written at a time) and V is the vocabulary size.
"""

import time
from collections.abc import Callable, Iterator
from typing import NotRequired, TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.model.gpt import GPT, KVCache

# `Token` ({"id", "text"}) is defined with the tokenisers, which show tokens too; it is
# the same shape here, so it is reused rather than defined twice.
from modellab.tokenisers.base import Token, Tokeniser

# Temperatures below this are treated as 0 (greedy); see `adjust`.
GREEDY_BELOW = 1e-4
# The highest temperature the routes accept. Far beyond 1 every token is about
# equally likely, so higher would show nothing new.
MAX_TEMPERATURE = 100.0

# How many of the likeliest next tokens each step reports to the browser.
CANDIDATE_COUNT = 20


class Candidate(TypedDict):
    """One possible next token, with the model's raw score and its probability."""

    id: int
    text: str
    logit: float  # the raw score straight out of the model
    prob: float  # the probability it was given (after temperature and top-k in a step)


class GenStep(TypedDict):
    """Everything about one turn of the generation loop, as the browser shows it."""

    sampling_evidence: NotRequired[dict]  # optional evidence from the draw made for a local Chat reply
    index: int  # 0 for the first new token, 1 for the next...
    token: Token  # the token that was picked
    candidates: list[Candidate]  # the likeliest tokens, most likely first
    ms: float  # wall time of this step's forward pass and sampling, in milliseconds
    cache_used: bool  # whether this step ran with the key-value cache
    computed_positions: int  # how many positions were run through the model
    reused_positions: int  # how many positions' keys and values came from the cache


class NonFiniteDistribution(ValueError):
    """An observed native choice has a non-finite score or probability."""


def adjust(logits: Tensor, temperature: float, top_k: int | None) -> Tensor:
    """Turn one position's logits (V,) into the probabilities (V,) to sample from.

    `temperature` 1 leaves the model's own probabilities; lower is more cautious and
    predictable, higher more adventurous, and 0 is greedy (all the probability on the
    highest score); so is anything below `GREEDY_BELOW`.
    `top_k` keeps only the k highest-scoring tokens; 0 or None keeps them all.
    """
    if temperature < 0:
        raise ValueError(f"Temperature must be 0 or more, not {temperature}.")
    V = logits.shape[-1]

    # [excerpt: top_k]
    # Top-k: a model gives every token some probability, and the long tail of
    # unlikely tokens adds up. Sampling from it now and then picks something absurd,
    # and one bad token can derail everything after it. Keeping only the k likeliest
    # tokens cuts the tail off. Their scores become minus infinity, which softmax
    # turns into a probability of exactly 0.
    if top_k and top_k < V:
        kept = torch.topk(logits, top_k).indices  # (k,): the k highest scores
        mask = torch.full_like(logits, float("-inf"))  # (V,)
        mask[kept] = 0.0
        logits = logits + mask  # (V,): unchanged for the k kept, -inf for the rest
    # [/excerpt]

    # [excerpt: temperature]
    # Temperature divides every score before softmax. Softmax cares about the gaps
    # between scores: dividing by less than 1 widens the gaps, so the favourite gets
    # even more of the probability (more cautious, predictable and repetitive text);
    # dividing by more than 1 narrows them, so the probability spreads out (more
    # adventurous, surprising text, and more mistakes).
    if temperature < GREEDY_BELOW:
        # The limit as temperature falls to 0: every bit of probability goes to the
        # single highest score. This is "greedy" decoding, and it ignores the seed.
        # A temperature just above 0 is treated the same way: dividing by it already
        # stretches the gaps between scores so far that all but a vanishing share of
        # the probability lands on the top score (unless two scores are all but
        # tied), indistinguishable from greedy; and an exact 0 cannot be divided by.
        probs = torch.zeros_like(logits)  # (V,)
        probs[torch.argmax(logits)] = 1.0
        return probs
    probs = F.softmax(logits / temperature, dim=-1)  # (V,), sums to 1 [step: softmax_out]
    # [/excerpt]
    return probs


# [excerpt: sample]
def sample(
    probs: Tensor, generator: torch.Generator, *, draw_dtype: torch.dtype | None = None, evidence: dict | None = None,
) -> int:
    """Pick one token id at random from `probs` (V,), each in proportion to its probability.

    Think of the tokens laid end to end along a line from 0 to 1, each taking up as
    much of the line as its probability. A random point on the line lands on a
    token: likely tokens are long, so they are hit often; a token with probability 0
    takes up no room and can never be hit.

    A caller can request a higher-precision draw to hit narrower intervals.
    The default uses PyTorch's usual random precision.
    """
    # Where each token's stretch of the line ends.
    ends = probs.cumsum(dim=-1)  # (V,), rising from probs[0] to (about) 1
    # A random point on the line. Scaling by the last end, rather than assuming 1,
    # keeps the point on the line even when rounding leaves the total a hair short.
    point = torch.rand((), generator=generator, dtype=draw_dtype) * ends[-1]  # a single number
    # The token whose stretch holds the point: the first one that ends beyond it.
    picked = int(torch.searchsorted(ends, point, right=True))
    if evidence is not None:
        evidence.update(point=float(point), lower=float(ends[picked - 1]) if picked else 0.0,
                        upper=float(ends[picked]), sampled_id=picked)
    return picked


# [/excerpt]


def candidates(
    logits: Tensor, probs: Tensor, tokeniser: Tokeniser, k: int = CANDIDATE_COUNT
) -> list[Candidate]:
    """The `k` likeliest tokens by `probs` (V,), with their raw `logits` (V,).

    Most likely first. Tokens with equal probability are listed by raw score, highest
    first, then lowest id first: after top-k every token outside the k has
    probability 0, and this lists the next-best of them rather than the lowest ids.
    """
    # Two stable sorts: first by raw score, then by probability. A stable sort keeps
    # tied items in the order they arrive, so tokens of equal probability stay in
    # score order, and tokens of equal score stay in id order.
    by_logit = torch.sort(logits, descending=True, stable=True).indices  # (V,)
    by_prob = torch.sort(probs[by_logit], descending=True, stable=True).indices  # (V,)
    order = by_logit[by_prob][:k]  # (k,)
    return [
        Candidate(
            id=int(id),
            text=tokeniser.token_text(int(id)),
            logit=float(logits[id]),
            prob=float(probs[id]),
        )
        for id in order
    ]


# [excerpt: kv_cache]
def _next_logits(
    model: GPT, sequence: list[int], cache: KVCache | None
) -> tuple[Tensor, bool, int, int]:
    """Score the token that comes after `sequence`, reusing `cache` where it can.

    `cache` is None to recompute everything each step. Otherwise it is a list kept
    from step to step and filled in place by the model.

    Returns the logits (V,) for the next token, whether the cache was used, and how
    many positions were computed and how many reused.
    """
    block_size = model.config.block_size
    device = next(model.parameters()).device

    # The model can read at most `block_size` tokens, so a longer text is cut to its
    # last `block_size` tokens: the model forgets the start.
    if cache is None or len(sequence) > block_size:
        # Recompute: run the whole window through the model, every step.
        #
        # A sliding window drops the oldest token. Retained tokens have new position
        # vectors if positions are enabled. Even without those vectors, deeper layers
        # can depend on the dropped token. This sampler recomputes the window.
        if cache is not None:
            cache.clear()
        window = sequence[-block_size:]
        idx = torch.tensor([window], device=device)  # (1, T)
        with torch.no_grad():
            logits, _ = model(idx)  # (1, T, V)
        return logits[0, -1], False, len(window), 0

    # With the cache: the keys and values of every token already cached are kept from
    # the previous step, so only the tokens after them need to run through the model.
    # On the first step the cache is empty and the whole prompt runs; after that it is
    # one token a step, however long the text has grown.
    cached = cache[0][0].shape[2] if cache else 0  # positions already in the cache
    new = sequence[cached:]
    idx = torch.tensor([new], device=device)  # (1, T_new)
    with torch.no_grad():
        # The model adds the new keys and values to `cache` as it goes.
        logits, _ = model(idx, cache=cache)  # (1, T_new, V)
    return logits[0, -1], True, len(new), cached


# [/excerpt]


def generate(
    model: GPT,
    tokeniser: Tokeniser,
    ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    seed: int = 0,
    use_cache: bool = True,
    forced: dict[int, int] | None = None,
    record_draw: bool = False,
    record_candidate_mass: bool = False,
    observe_decision: Callable[[GenStep, tuple[int, ...], Tensor, Tensor], None] | None = None,
) -> Iterator[GenStep]:
    """Continue the prompt `ids` by up to `max_new_tokens` tokens, one step at a time.

    Yields a `GenStep` as each token is picked, so the browser can show the text
    growing. The same model, prompt, settings and `seed` always give the same tokens,
    with or without the cache (up to rounding). `forced` maps a step index to a token
    id to take instead of the sampled one, to see where a different choice would have
    led. The optional synchronous observer receives the selected step, exact
    pre-choice window, native logits and adjusted probabilities. It should
    copy only the data its caller will retain.
    With both recording options on, the draw also carries the two probabilities
    left outside the candidate list, before and after sampling settings.
    """
    if not ids:
        raise ValueError("Generation needs at least one token to start from.")
    forced = forced or {}
    # Evaluation mode turns dropout off: it only belongs in training.
    model.eval()
    # The random numbers come from their own generator, on the CPU whatever device the
    # model is on, so a seed means the same thing everywhere and nothing else that
    # uses randomness can change what is written.
    generator = torch.Generator().manual_seed(seed)
    # A model built without the causal mask (a break-it switch) lets every token see
    # the tokens after it. Adding a token can change earlier attention outputs and
    # therefore the keys and values at later layers. Such a model always
    # recomputes the whole window, and its steps report `cache_used` False.
    if not model.config.use_causal_mask:
        use_cache = False
    cache: KVCache | None = [] if use_cache else None
    sequence = list(ids)

    # [excerpt: generate_loop]
    for index in range(max_new_tokens):
        started = time.perf_counter()

        # 1. Ask the model how likely each next token is.
        logits, cache_used, computed, reused = _next_logits(model, sequence, cache)
        logits = logits.float().cpu()  # (V,)

        # 2. Reshape the probabilities with temperature and top-k.
        probs = adjust(logits, temperature, top_k)  # (V,)
        if observe_decision is not None and (not bool(logits.isfinite().all()) or not bool(probs.isfinite().all())):
            raise NonFiniteDistribution()

        # 3. Pick one. The random draw is made even when the token is forced, so the
        # draws for later steps are the same as they would have been without forcing.
        draw = {} if record_draw else None
        picked = sample(probs, generator, evidence=draw)
        picked = forced.get(index, picked)

        # 4. Append it; the next step reads it as part of the input.
        sequence.append(picked)
        ms = (time.perf_counter() - started) * 1000

        step = GenStep(
            index=index,
            token=Token(id=picked, text=tokeniser.token_text(picked)),
            candidates=candidates(logits, probs, tokeniser),
            ms=ms,
            cache_used=cache_used,
            computed_positions=computed,
            reused_positions=reused,
        )
        if draw is not None:
            base = F.softmax(logits, dim=-1)  # (V,)
            draw.update(forced=index in forced, logit=float(logits[picked]), prob=float(probs[picked]),
                        base_prob=float(base[picked]))
            if record_candidate_mass:
                # Add the probabilities of the omitted IDs directly. Subtraction
                # from 1 could lose a small tail through round-off in the sum.
                omitted = torch.ones_like(probs, dtype=torch.bool)  # (V,)
                omitted[[candidate["id"] for candidate in step["candidates"]]] = False
                draw.update(base_omitted_mass=min(1.0, float(base[omitted].sum(dtype=torch.float64))),
                            omitted_mass=min(1.0, float(probs[omitted].sum(dtype=torch.float64))))
            step["sampling_evidence"] = draw
        if observe_decision is not None:
            observe_decision(step, tuple(sequence[-model.config.block_size - 1:-1]), logits, probs)
        yield step
    # [/excerpt]
