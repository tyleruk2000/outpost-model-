"""The key-value cache, measured: why the second token of a reply is cheaper than the first.

Writing a reply is a loop: run the tokens so far through the model, pick the next token
from the scores for the last position, append it, repeat (`model/sampling.py`). Without a
cache every step runs the whole text again. With one, the model keeps each layer's keys
and values (`KVCache` in `model/gpt.py`), so the first step (the prefill) runs every
prompt position and each later step runs one new position, attending to the kept keys.

This module runs that loop itself, with a clock around each part, so the lesson can show:

- the first and second step's time against prompt length, with and without the cache
  (`first_and_second`);
- every step of one reply both ways, and whether the two ways compute the same numbers
  (`reply_both_ways`);
- what the cache holds and its bytes, from the tensors and from the shapes;
- what changes in the cache when one prompt token changes, and what can be kept
  (`changed_prompt`).

It calls `GPT.forward` exactly as `sampling._next_logits` does (the whole window without a
cache; only the new tokens with one) and picks with the lab's own `sampling.adjust` and
`sampling.sample`, so a reply here is the same reply `sampling.generate` writes for the
same seed. It never goes past the model's context: past it the lab drops the cache by
design, which Explore shows.

Timings are wall-clock milliseconds from `time.perf_counter_ns`. On MPS the device is
synchronised before each clock reading, so a time covers the work and not only its
queuing. The machine's load average is recorded before and after each repetition, and
the first repetition of each way is a warm-up, kept and marked, and left out of the
medians: a new process's first forward pass includes one-off work.
"""

import os
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from modellab.edge.host import load_average
from modellab.kinds.memory import gpt_memory
from modellab.model import sampling
from modellab.model.gpt import GPT, GPTConfig, KVCache

# What `GPT.forward` says when asked to cache a model built without the causal mask;
# every measurement here needs the cache, so such a model is refused with the same words.
NO_CAUSAL_MASK = "A model without the causal mask cannot use the key-value cache."

# The words for two sets of timings whose ranges overlap (see `overlap_verdict`).
NO_MEASURABLE_DIFFERENCE = "no difference this machine could measure"


# Small statistics on the repetitions


def median(values: list[float]) -> float:
    """The middle value of `values`, or the mean of the two middle ones for an even count."""
    if not values:
        raise ValueError("A median needs at least one value.")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def spread(values: list[float]) -> dict | None:
    """The median, smallest, largest and count of `values`, or None with no values."""
    if not values:
        return None
    return {"median": median(values), "min": min(values), "max": max(values), "count": len(values)}


def overlap_verdict(cached: list[float], uncached: list[float]) -> dict:
    """Compare two sets of timings by the lesson's rule.

    If the range from smallest to largest of one set overlaps the other's (touching
    counts), the machine measured no difference it can stand behind, and the verdict
    says so in words. Otherwise it gives how many times longer the uncached median is.
    On a busy machine the ranges widen, so the verdict gets weaker, never false.
    """
    overlap = max(min(cached), min(uncached)) <= min(max(cached), max(uncached))
    if overlap:
        return {"overlap": True, "ratio": None, "words": NO_MEASURABLE_DIFFERENCE}
    return {"overlap": False, "ratio": median(uncached) / median(cached), "words": None}


def straight_line(points: list[tuple[float, float]]) -> dict | None:
    """The straight line closest to `points` (x, y) by ordinary least squares.

    With x the prompt length and y a step's time, its value at 0 (`fixed`) is the cost a
    step has whatever its length (Python, and the dozens of small operations a forward
    pass makes), and its slope (`per_position`) the cost of one more position. None when
    the points do not have two different lengths.
    """
    if len({x for x, _ in points}) < 2:
        return None
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in points)
    sxx = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sxy / sxx
    return {"fixed": mean_y - slope * mean_x, "per_position": slope}


# The work and the memory, worked out from the shapes


def multiply_adds(config: GPTConfig, *, new_positions: int, keys: int) -> dict:
    """The multiply-adds of one forward call's matrix products, worked out from the shapes.

    A call runs `new_positions` positions through the model, each attending to `keys`
    keys (the cached ones plus the new ones; the whole score matrix is computed and the
    later keys are masked afterwards). With C the width, per position and per layer:

    - linear: `qkv` (C to 3C) and the attention's `proj` (C to C) are 4 C², and the
      MLP's two layers (C to 4C and back) 8 C² more, so 12 C² (4 C² without the MLP);
    - attention: scores (each query against each key, C numbers across the heads) and
      the mix (each weight times a value, C numbers again): 2 C multiply-adds per key;
    - head: the final projection scores every position the call runs, V × C each.

    Layer norms, GELU, softmax and the embedding lookups are left out: they are a few
    operations per number, not a product of matrices.
    """
    C, L, T = config.n_embd, config.n_layer, new_positions
    per_position = 12 * C * C if config.use_mlp else 4 * C * C
    linear = L * per_position * T
    attention = L * 2 * C * T * keys
    head = config.vocab_size * C * T
    return {"linear": linear, "attention": attention, "head": head, "total": linear + attention + head}


def bytes_per_token_formula(config: GPTConfig) -> int:
    """The cache's bytes per token from the shapes: 2 (a key and a value) × layers × width
    × 4 bytes of float32, as the Train screen's memory estimate (`kinds/memory.py`) gives it."""
    if not config.use_causal_mask:
        raise ValueError(NO_CAUSAL_MASK)
    # The estimate's other figures need a parameter count; the cache's does not.
    return gpt_memory(config, 0, 1, "cpu")["inference"]["kv_cache"]["bytes_per_context_token"]


def cache_bytes(cache: KVCache) -> int:
    """The bytes the cache's tensors hold, counted from the tensors themselves."""
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache)


def cache_table(cache: KVCache) -> list[dict]:
    """One row per layer: the key and value shapes (B, H, T, D), their dtype and bytes."""
    return [
        {
            "layer": layer,
            "key_shape": list(k.shape),
            "value_shape": list(v.shape),
            "dtype": str(k.dtype).removeprefix("torch."),
            "bytes": k.numel() * k.element_size() + v.numel() * v.element_size(),
        }
        for layer, (k, v) in enumerate(cache)
    ]


def weights_bytes(model: GPT) -> int:
    """The bytes of the model's weights (a tied embedding table is counted once)."""
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def cache_holdings(model: GPT, cache: KVCache) -> dict:
    """What a cache holds after a reply: per layer, in total, per token both ways, the
    cache at the full context and the weights' bytes beside it."""
    positions = cache[0][0].shape[2]
    total = cache_bytes(cache)
    per_token = bytes_per_token_formula(model.config)
    return {
        "positions": positions,
        "layers": cache_table(cache),
        "bytes": total,
        "bytes_per_token_measured": total / positions,
        "bytes_per_token_formula": per_token,
        "full_context_bytes": per_token * model.config.block_size,
        "weights_bytes": weights_bytes(model),
    }


# Comparing two runs


def worst_gap(a: list[Tensor], b: list[Tensor]) -> dict:
    """The largest difference between two runs' logits, over steps and vocabulary.

    `a` and `b` hold one row of logits (V,) per step, for the same token sequence. Given
    with the step where it happened and the largest absolute logit of `a` at that step,
    so its size can be read against the scores themselves.
    """
    worst = {"gap": -1.0, "step": 0, "largest_logit": 0.0}
    for step, (row_a, row_b) in enumerate(zip(a, b, strict=True)):
        gap = float((row_a - row_b).abs().max())
        if gap > worst["gap"]:
            worst = {"gap": gap, "step": step, "largest_logit": float(row_a.abs().max())}
    return worst


def parted_at(first: list[int], second: list[int]) -> int | None:
    """The first position where two token lists differ, or None if they never do."""
    return next((index for index, (x, y) in enumerate(zip(first, second)) if x != y), None)


# The measured loop


@dataclass
class Reply:
    """One measured reply: a row per step, the logits of each step (for comparisons, never
    recorded) and the cache at the end (None without one)."""

    rows: list[dict]
    logits: list[Tensor]
    cache: KVCache | None


def sync_device(device: torch.device) -> None:
    """Wait for the device's queued work, so a clock read next covers it.

    MPS queues work and returns at once; on the CPU there is nothing to wait for."""
    if device.type == "mps":
        torch.mps.synchronize()


def elapsed_ms(started: int) -> float:
    """Milliseconds since `started`, a reading of `time.perf_counter_ns()`."""
    return (time.perf_counter_ns() - started) / 1e6


def timed_forward(model: GPT, ids: list[int], cache: KVCache | None) -> tuple[Tensor, float]:
    """Run `ids` through the model (filling `cache` if given): the last position's logits
    (V,) as float32 on the CPU, and the milliseconds from the call to those logits."""
    device = next(model.parameters()).device
    idx = torch.tensor([ids], device=device)  # (1, T)
    sync_device(device)
    started = time.perf_counter_ns()
    with torch.no_grad():
        logits, _ = model(idx) if cache is None else model(idx, cache=cache)  # (1, T, V)
    last = logits[0, -1].float().cpu()  # (V,)
    sync_device(device)
    elapsed = elapsed_ms(started)
    # On the CPU `last` is a view that keeps all T rows of `logits` alive; a copy of
    # its own (after the clock) lets them go, since every step's row is kept.
    return last.clone(), elapsed


def _refuse_without_mask(model: GPT) -> None:
    if not model.config.use_causal_mask:
        raise ValueError(NO_CAUSAL_MASK)


def run_reply(
    model: GPT,
    ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
    use_cache: bool = True,
    feed: list[int] | None = None,
) -> Reply:
    """Write `max_new_tokens` tokens after the prompt `ids`, timing each step's two parts.

    Each row has the step's `forward_ms` (the model call, up to its logits on the CPU) and
    `pick_ms` (temperature, top-k and the draw), the positions computed and reused, the
    cache's bytes after the step and the step's worked-out multiply-adds. With `feed`,
    the step still draws its own token (`drawn`, with the same random numbers) but
    appends the fed one (`token`): an uncached run fed a cached run's tokens computes
    the same positions, so their logits can be compared step by step even if a near tie
    tips one draw.
    """
    if not ids:
        raise ValueError("A reply needs at least one prompt token.")
    block_size = model.config.block_size
    if len(ids) + max_new_tokens > block_size:
        raise ValueError(
            f"{len(ids)} prompt tokens and {max_new_tokens} new ones are more than this model's context of "
            f"{block_size}; the lesson stays inside it."
        )
    if feed is not None and len(feed) < max_new_tokens:
        raise ValueError("`feed` needs a token for every step.")
    if use_cache:
        _refuse_without_mask(model)
    model.eval()
    # As `sampling.generate`: the random numbers come from their own generator on the
    # CPU, so a seed means the same draws on every device.
    generator = torch.Generator().manual_seed(seed)
    cache: KVCache | None = [] if use_cache else None
    sequence = list(ids)
    rows, all_logits = [], []
    for index in range(max_new_tokens):
        # 1. The forward pass: the new positions only with the cache, the whole text without.
        cached = cache[0][0].shape[2] if cache else 0
        new = sequence[cached:]
        logits, forward_ms = timed_forward(model, new, cache)

        # 2. The pick: the lab's own sampler, as `generate` calls it.
        started = time.perf_counter_ns()
        probs = sampling.adjust(logits, temperature, top_k)  # (V,)
        drawn = sampling.sample(probs, generator)
        pick_ms = elapsed_ms(started)

        token = feed[index] if feed is not None else drawn
        sequence.append(token)
        all_logits.append(logits)
        rows.append({
            "index": index,
            "token": token,
            "drawn": drawn,
            "forward_ms": forward_ms,
            "pick_ms": pick_ms,
            "computed_positions": len(new),
            "reused_positions": cached,
            "cache_bytes": cache_bytes(cache) if cache is not None else 0,
            "multiply_adds": multiply_adds(model.config, new_positions=len(new), keys=cached + len(new))["total"],
        })
    return Reply(rows=rows, logits=all_logits, cache=cache)


def machine(model: GPT) -> dict:
    """Where a measurement ran: device, PyTorch's thread count, hardware threads, version."""
    return {
        "device": str(next(model.parameters()).device),
        "threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
    }


# Section 2: the first token and the second


def prompt_lengths(block_size: int) -> list[int]:
    """The prompt lengths section 2 measures: 8, 16, 32... below `block_size − 2`, then
    `block_size − 2`, the longest prompt that leaves room for two new tokens."""
    longest = block_size - 2
    lengths = []
    length = 8
    while length < longest:
        lengths.append(length)
        length *= 2
    return lengths + [longest]


def first_and_second(model: GPT, prompt: list[int], *, lengths: list[int] | None = None,
                     repetitions: int = 5) -> dict:
    """Time the first and second step of a greedy two-token reply at each prompt length,
    with the cache and without, `repetitions` times each, interleaved (with, without,
    with, without...) so both ways share any drift in the machine's speed.

    `prompt` is cut to each length from its start, so every length reads the same text.
    Each length starts with one warm-up of each way, kept and marked: on MPS the first
    call after the length changes was slower than the ones after it, even with that
    length already run once in the process (review, 28 December 2026), and one slow
    repetition would widen the range the verdict reads.
    """
    _refuse_without_mask(model)
    lengths = lengths or prompt_lengths(model.config.block_size)
    if len(prompt) < max(lengths):
        raise ValueError(f"Section 2 needs a prompt of at least {max(lengths)} tokens, not {len(prompt)}.")
    plan = [(length, warmup) for length in lengths for warmup in [True] + [False] * repetitions]
    rows = []
    for length, warmup in plan:
        for use_cache in (True, False):
            load_before = load_average()
            reply = run_reply(model, prompt[:length], max_new_tokens=2, use_cache=use_cache)
            rows.append({
                "length": length,
                "cache": use_cache,
                "warmup": warmup,
                "positions": [row["computed_positions"] for row in reply.rows],
                "forward_ms": [row["forward_ms"] for row in reply.rows],
                "multiply_adds": [row["multiply_adds"] for row in reply.rows],
                "tokens": [row["token"] for row in reply.rows],
                "load_before": load_before,
                "load_after": load_average(),
            })
    return {"machine": machine(model), "lengths": lengths, "rows": rows,
            "summary": summarise_first_and_second(rows)}


def summarise_first_and_second(rows: list[dict]) -> dict:
    """Section 2's medians and ranges per length (warm-ups left out), the verdict on the
    second step by `overlap_verdict`, and the straight line through the uncached first
    step's medians (`straight_line`)."""
    kept = [row for row in rows if not row["warmup"]]
    by_length = []
    for length in dict.fromkeys(row["length"] for row in kept):
        def times(use_cache: bool, step: int) -> list[float]:
            return [row["forward_ms"][step] for row in kept if row["length"] == length and row["cache"] == use_cache]

        by_length.append({
            "length": length,
            "first_cached": spread(times(True, 0)),
            "second_cached": spread(times(True, 1)),
            "first_uncached": spread(times(False, 0)),
            "second_uncached": spread(times(False, 1)),
            "second_step": overlap_verdict(times(True, 1), times(False, 1)),
        })
    fit = straight_line([(entry["length"], entry["first_uncached"]["median"]) for entry in by_length])
    return {"by_length": by_length, "fit": fit}


# Sections 3 and 4: one reply both ways, and what the cache holds


def compare_replies(cached: Reply, uncached: Reply) -> dict:
    """Whether a cached reply and an uncached one fed its tokens agree: the tokens each
    drew, the first position where they part, and the gap between their logits per step."""
    tokens = [row["token"] for row in cached.rows]
    drawn = [row["drawn"] for row in uncached.rows]
    first_parting = parted_at(tokens, drawn)
    return {
        "tokens_equal": first_parting is None,
        "parted_at": first_parting,
        "worst_gap": worst_gap(cached.logits, uncached.logits),
        "gap_by_step": [worst_gap([a], [b])["gap"] for a, b in zip(cached.logits, uncached.logits, strict=True)],
    }


def reply_both_ways(model: GPT, prompt: list[int], *, max_new_tokens: int, temperature: float = 0.0,
                    top_k: int | None = None, seed: int = 0, repetitions: int = 5) -> dict:
    """One reply with the cache and without, `repetitions` times each, interleaved, after
    one warm-up of each way.

    The uncached run is fed the cached run's tokens (see `run_reply`), so `same` compares
    the logits position by position, and the tokens each way drew. `cache` is what the
    last cached repetition's cache held (section 4).
    """
    _refuse_without_mask(model)
    settings = {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k, "seed": seed}
    repetitions_kept, comparisons = [], []
    last_cache: KVCache = []
    for warmup in [True] + [False] * repetitions:
        load_before = load_average()
        cached = run_reply(model, prompt, **settings)
        load_between = load_average()
        uncached = run_reply(model, prompt, **settings, use_cache=False, feed=[row["token"] for row in cached.rows])
        load_after = load_average()
        for use_cache, reply, before, after in ((True, cached, load_before, load_between),
                                                (False, uncached, load_between, load_after)):
            repetitions_kept.append({
                "cache": use_cache, "warmup": warmup, "steps": reply.rows,
                "total_ms": sum(row["forward_ms"] + row["pick_ms"] for row in reply.rows),
                "load_before": before, "load_after": after,
            })
        comparisons.append(compare_replies(cached, uncached))
        last_cache = cached.cache or []
    partings = [entry["parted_at"] for entry in comparisons if entry["parted_at"] is not None]
    same = {
        "tokens_equal": not partings,
        "parted_at": min(partings) if partings else None,
        "worst_gap": max((entry["worst_gap"] for entry in comparisons), key=lambda gap: gap["gap"]),
        "gap_by_step": [max(gaps) for gaps in zip(*(entry["gap_by_step"] for entry in comparisons))],
    }
    return {"machine": machine(model), "settings": settings, "prompt": list(prompt),
            "repetitions": repetitions_kept, "same": same, "cache": cache_holdings(model, last_cache)}


# Section 5: change one token of the prompt


def cache_difference(original: KVCache, changed: KVCache) -> dict:
    """Per layer and position, the largest absolute difference between two caches' keys
    (over heads and head width), and likewise their values: two grids, layers down,
    positions across."""
    def grid(part: int) -> list[list[float]]:
        return [
            (b[part] - a[part]).abs().amax(dim=(0, 1, 3)).tolist()  # (T,): one number per position
            for a, b in zip(original, changed, strict=True)
        ]

    return {"keys": grid(0), "values": grid(1)}


def keep_first(cache: KVCache, positions: int) -> KVCache:
    """A new cache holding only the first `positions` positions of `cache` (cut along the
    position axis); `cache` itself is left as it is."""
    if positions == 0:
        return []
    return [(k[:, :, :positions], v[:, :, :positions]) for k, v in cache]


def changed_prompt(model: GPT, prompt: list[int], *, position: int, replacement: int,
                   repetitions: int = 5) -> dict:
    """Change the prompt's token at `position` to `replacement`, and compare three runs:

    (a) the original prompt with the cache, which is kept;
    (b) the changed prompt from nothing ("rebuild"), all P positions;
    (c) the changed prompt keeping (a)'s first `position` positions ("reuse"), computing
        only the P − position positions from the change on.

    `difference` compares (a)'s cache with (b)'s: before the change every key and value is
    exactly the same, since a position never attends to later ones. `worst_gap` compares
    (b) and (c)'s logits for the first new token: not bit for bit, since (c) adds up
    shorter rows in a different order. (b) and (c) are timed `repetitions` times each,
    interleaved, after one warm-up of each.
    """
    _refuse_without_mask(model)
    P = len(prompt)
    if P > model.config.block_size:
        raise ValueError(f"{P} tokens is more than this model's context of {model.config.block_size}.")
    if not 0 <= position < P:
        raise ValueError(f"The position to change must be from 0 to {P - 1}, not {position}.")
    if not 0 <= replacement < model.config.vocab_size:
        raise ValueError(f"Token {replacement} is not in this model's vocabulary of {model.config.vocab_size}.")
    if replacement == prompt[position]:
        raise ValueError("The replacement is the token already there; nothing would change.")
    model.eval()
    changed = list(prompt)
    changed[position] = replacement

    original_cache: KVCache = []
    timed_forward(model, prompt, original_cache)  # (a)

    repetitions_kept, gaps, difference = [], [], None
    for warmup in [True] + [False] * repetitions:
        load_before = load_average()
        rebuilt_cache: KVCache = []
        rebuilt, rebuild_ms = timed_forward(model, changed, rebuilt_cache)  # (b)
        load_between = load_average()
        reused, reuse_ms = timed_forward(model, changed[position:], keep_first(original_cache, position))  # (c)
        load_after = load_average()
        repetitions_kept += [
            {"way": "rebuild", "warmup": warmup, "forward_ms": rebuild_ms, "computed_positions": P,
             "load_before": load_before, "load_after": load_between},
            {"way": "reuse", "warmup": warmup, "forward_ms": reuse_ms, "computed_positions": P - position,
             "load_before": load_between, "load_after": load_after},
        ]
        gaps.append(worst_gap([rebuilt], [reused]))
        if difference is None:
            difference = cache_difference(original_cache, rebuilt_cache)

    def times(way: str) -> list[float]:
        return [rep["forward_ms"] for rep in repetitions_kept if rep["way"] == way and not rep["warmup"]]

    return {
        "machine": machine(model),
        "original": list(prompt),
        "changed": changed,
        "position": position,
        "replacement": replacement,
        "positions": {"rebuild": P, "reuse": P - position},
        "reused_positions": position,
        "multiply_adds": {
            "rebuild": multiply_adds(model.config, new_positions=P, keys=P)["total"],
            "reuse": multiply_adds(model.config, new_positions=P - position, keys=P)["total"],
        },
        "repetitions": repetitions_kept,
        "difference": difference,
        "worst_gap": max(gaps, key=lambda gap: gap["gap"]),
        "summary": {"rebuild": spread(times("rebuild")), "reuse": spread(times("reuse")),
                    "comparison": overlap_verdict(times("reuse"), times("rebuild"))},
    }
