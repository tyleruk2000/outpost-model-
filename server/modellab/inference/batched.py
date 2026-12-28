"""Several prompts at once: a batched forward pass, and what batching buys and costs.

A server with several people waiting can run their prompts through the model as one
batch: the matrix products are wider, so the machine does more useful work per call. The
prompts are seldom the same length, though, and the model's own `GPT.forward` cannot run
rows of different lengths together. It gives every row the same positions
(`embed_tokens` uses `arange(start, start + T)` for the whole batch) and lets every query
see every earlier key, so a short row would read the filler that makes it as long as the
others:

- right padding (filler after a short prompt): the prefill's last real token is right
  (the causal mask hides what comes after it), but the first new token is appended after
  the filler, at position `max(P_i)` instead of `P_i`, and attends to it: wrong from the
  first decode step;
- left padding (filler before it): every real token is shifted by its row's filler and
  attends to it: wrong from the start.

So this module has its own forward pass, `batched_forward`, which calls the model's own
modules and functions (its embedding tables, each block's layer norms, `qkv`, `proj` and
MLP, `gpt.attention_scores`, `gpt.causal_mask` and `GPT.unembed`) and adds two things:

1. **Per-row positions.** Prompts are padded on the left, so every row's newest token is
   in the last column and the next token goes after it in every row. Row `i` has `pad_i`
   pad columns; its real token at column `c` is given position `c − pad_i`, so its first
   real token has position 0, as it would alone.
2. **A key mask.** A pad column's key is hidden from every query, by a score of minus
   infinity, which softmax turns into a weight of exactly 0. The causal mask still hides
   later columns. Each position may always attend to itself: a pad query would otherwise
   have every score minus infinity and softmax would give NaN, which would reach the real
   rows through `0 × NaN`. A pad query attends only to itself, so its numbers stay
   finite, and no real query reads them.

Each real query in row `i` then sees exactly the keys it would see alone, with the same
positions, and every hidden key has weight exactly 0. In exact arithmetic the result is
the prompt alone. In float32 it is not bit for bit: the score rows and matrix products are
longer by the padding, so the same numbers are added in a different order (tests hold it
within 1e-5; the design review measured at most 4.5e-7 on random Tiny and Small). An
unpadded batch is computed bit for bit as `GPT.forward` computes it, which the tests
check on every preset with each switch off in turn.

`write_together` writes greedy replies for a batch with the cache (static batching: the
batch runs from the first token to the last reply's last, and a finished row keeps being
computed); `batching` (the lesson's section 6) times that against writing the same replies
one after another and checks the replies agree. Timings follow `cache_lab.py`: clocks
around the model call (`forward_ms`) and the draw (`pick_ms`) only, MPS synchronised
before each reading, the load average before and after each repetition, and one warm-up
per batch size, kept and marked, left out of the medians.
"""

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.edge.host import load_average
from modellab.inference.cache_lab import (
    elapsed_ms,
    sync_device,
    machine,
    overlap_verdict,
    parted_at,
    run_reply,
    spread,
    worst_gap,
)
from modellab.model import sampling
from modellab.model.gpt import GPT, KVCache, attention_scores, causal_mask

NEEDS_CAUSAL_MASK = (
    "The batched forward pass needs the causal mask (`use_causal_mask`): without it a token's keys "
    "depend on the tokens after it, so neither left padding nor the key-value cache works."
)

# Every field of `GPTConfig`, and how `batched_forward` handles it. A test compares this
# with `dataclasses.fields(GPTConfig)`, so a new switch in `gpt.py` fails until it is
# handled here (or refused) and listed.
HANDLED_CONFIG: dict[str, str] = {
    "vocab_size": "the model's own token table and head",
    "n_layer": "one pass through each of the model's own blocks",
    "n_head": "the head split, from the block's own n_head and head_size",
    "n_embd": "the head split",
    "block_size": "refused past it: positions and keys stay inside the context",
    "dropout": "the model's own dropout layers, where GPT.forward calls them",
    "use_position": "the position table is added only if the model has one",
    "use_causal_mask": "required; a model without it is refused",
    "use_residual": "the block's own `residual` flag, one `if` as in Block.forward",
    "use_layer_norm": "the block's own ln_1, ln_2 and the model's ln_f (pass-throughs when off)",
    "use_mlp": "the block's own mlp, skipped when it is None",
    "tie_weights": "the model's own head, through GPT.unembed",
}


# [excerpt: batched_forward]
def batched_forward(
    model: GPT,
    idx: Tensor,
    positions: Tensor,
    key_mask: Tensor,
    cache: KVCache | None = None,
) -> Tensor:
    """Score the next token after each position of a padded batch `idx` (B, T).

    - `positions` (B, T): each column's position in its own row (see `left_pad`).
    - `key_mask` (B, T_total), True for a real key: one column for every key the new
      queries can see, the cached ones first, then the T new ones.
    - `cache`, as for `GPT.forward`: an empty list on the first call, then the same list,
      filled in place with each layer's keys and values (B, H, T_total, D).

    Returns the logits (B, T, V). The rows at pad columns are computed but mean nothing.
    """
    config = model.config
    if not config.use_causal_mask:
        raise ValueError(NEEDS_CAUSAL_MASK)
    B, T = idx.shape
    if positions.shape != idx.shape:
        raise ValueError(f"The positions must have the shape of idx, {tuple(idx.shape)}, not {tuple(positions.shape)}.")
    past_length = cache[0][0].shape[2] if cache else 0
    T_total = past_length + T
    if tuple(key_mask.shape) != (B, T_total):
        raise ValueError(
            f"The key mask needs one column per key, ({B}, {T_total}), not {tuple(key_mask.shape)}."
        )
    if T_total > config.block_size or int(positions.max()) >= config.block_size:
        raise ValueError(f"The batch goes past this model's context of {config.block_size}.")

    # Embeddings, each column with its own row's position.
    x = model.tok_emb(idx)  # (B, T, C)
    if model.pos_emb is not None:
        x = x + model.pos_emb(positions)  # (B, T, C): (B, T, C) position vectors, one per row
    x = model.dropout(x)  # (B, T, C)

    # Which keys each new query may see, besides what the causal mask allows: the real
    # keys of its own row, and itself (so a pad query's row of scores is never all minus
    # infinity). Query i (a new column) sits at column offset + i of the keys.
    offset = T_total - T
    rows = torch.arange(T, device=idx.device).unsqueeze(1)  # (T, 1)
    cols = torch.arange(T_total, device=idx.device).unsqueeze(0)  # (1, T_total)
    itself = cols == rows + offset  # (T, T_total)
    visible = key_mask[:, None, None, :] | itself  # (B, 1, T, T_total)

    for layer, block in enumerate(model.blocks):
        attn = block.attn
        C, H, D = config.n_embd, attn.n_head, attn.head_size
        q, k, v = attn.qkv(block.ln_1(x)).split(C, dim=-1)  # each (B, T, C)
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        v = v.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        if past_length > 0:
            past_k, past_v = cache[layer]
            k = torch.cat([past_k, k], dim=2)  # (B, H, T_total, D)
            v = torch.cat([past_v, v], dim=2)  # (B, H, T_total, D)

        scores = attention_scores(q, k)  # (B, H, T, T_total)
        scores = causal_mask(scores)  # later columns hidden, as in GPT.forward
        # The key mask: a hidden key's score becomes minus infinity, its weight exactly 0.
        # On an unpadded batch every key is visible and the scores are left as they are.
        scores = scores.masked_fill(~visible, float("-inf"))  # (B, H, T, T_total)
        pattern = F.softmax(scores, dim=-1)  # (B, H, T, T_total)
        out = attn.attn_dropout(pattern) @ v  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        attn_out = block.dropout(attn.proj(out))  # (B, T, C)

        x = (x + attn_out) if block.residual else attn_out  # (B, T, C)
        if block.mlp is not None:
            mlp_out = block.dropout(block.mlp(block.ln_2(x)))  # (B, T, C)
            x = (x + mlp_out) if block.residual else mlp_out  # (B, T, C)

        if cache is not None:
            if len(cache) > layer:
                cache[layer] = (k, v)
            else:
                cache.append((k, v))

    return model.unembed(x)  # (B, T, V)
# [/excerpt: batched_forward]


@dataclass
class PaddedBatch:
    """Prompts padded on the left to one width: token ids, positions and the key mask,
    each (B, width), and each row's number of pad columns."""

    idx: Tensor
    positions: Tensor
    key_mask: Tensor
    pads: list[int]


def left_pad(prompts: list[list[int]], *, pad_id: int = 0, width: int | None = None) -> PaddedBatch:
    """Pad `prompts` on the left to `width` columns (by default the longest prompt).

    Row `i` gets `pad_i = width − P_i` pad columns holding `pad_id` (any id will do: no
    real query sees them), then its tokens. A pad column's position is 0 (any position
    inside the context will do, for the same reason); real column `c` has position
    `c − pad_i`. The key mask is False at pad columns.
    """
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("Every prompt needs at least one token.")
    longest = max(len(prompt) for prompt in prompts)
    width = longest if width is None else width
    if width < longest:
        raise ValueError(f"A width of {width} is narrower than the longest prompt, {longest} tokens.")
    pads = [width - len(prompt) for prompt in prompts]
    idx = torch.tensor([[pad_id] * pad + prompt for pad, prompt in zip(pads, prompts, strict=True)])
    columns = torch.arange(width).unsqueeze(0)  # (1, width)
    shift = torch.tensor(pads).unsqueeze(1)  # (B, 1)
    positions = (columns - shift).clamp(min=0)  # (B, width)
    key_mask = columns >= shift  # (B, width)
    return PaddedBatch(idx=idx, positions=positions, key_mask=key_mask, pads=pads)


@dataclass
class Together:
    """A batch of greedy replies written together: each row's tokens and per-step logits
    (V,) up to its own reply length (the logits for comparisons, never recorded), one dict
    per batch step, and each row's pad columns."""

    tokens: list[list[int]]
    logits: list[list[Tensor]]
    steps: list[dict]
    pads: list[int]


def write_together(model: GPT, prompts: list[list[int]], *, reply_lengths: list[int]) -> Together:
    """Write a greedy reply for every prompt, all rows in one batch, with the cache.

    Static batching: the batch runs `max(N_i)` steps; row `i`'s reply is its first `N_i`
    tokens, and after those the row is still computed (and fed its own greedy picks) until
    the longest reply ends. Lab GPTs have no end token, so the lesson sets the endings.

    Each step's dict has `forward_ms` (the batched model call, up to the last column's
    logits on the CPU), `pick_ms` (every row's greedy pick through `sampling.adjust` and
    `sampling.sample`), `computed_positions` (B × the columns run), `key_slots` (B × the
    keys each row's newest query can see), `masked_key_slots` (the pad keys among them)
    and `rows_finished` (rows already past their reply length).
    """
    if len(reply_lengths) != len(prompts):
        raise ValueError("Every prompt needs a reply length.")
    if any(length < 1 for length in reply_lengths):
        raise ValueError("Every reply needs at least one token.")
    config = model.config
    if not config.use_causal_mask:
        raise ValueError(NEEDS_CAUSAL_MASK)
    batch = left_pad(prompts)
    steps_needed = max(reply_lengths)
    width = batch.idx.shape[1]
    if width + steps_needed > config.block_size:
        raise ValueError(
            f"The longest prompt ({width} tokens) and the longest reply ({steps_needed}) are more than this "
            f"model's context of {config.block_size}; the lesson stays inside it."
        )
    model.eval()
    device = next(model.parameters()).device
    B = len(prompts)
    generator = torch.Generator().manual_seed(0)  # greedy ignores it; `sample` needs one
    cache: KVCache = []
    idx = batch.idx.to(device)
    positions = batch.positions.to(device)
    key_mask = batch.key_mask.to(device)
    next_position = torch.tensor([len(prompt) for prompt in prompts], device=device).unsqueeze(1)  # (B, 1)
    tokens: list[list[int]] = [[] for _ in range(B)]
    logits_kept: list[list[Tensor]] = [[] for _ in range(B)]
    steps = []
    for index in range(steps_needed):
        sync_device(device)
        started = time.perf_counter_ns()
        with torch.no_grad():
            logits = batched_forward(model, idx, positions, key_mask, cache)  # (B, T, V)
        last = logits[:, -1].float().cpu()  # (B, V)
        sync_device(device)
        forward_ms = elapsed_ms(started)
        # Own copies, after the clock: on the CPU `last` is a view of all T columns.
        rows = [last[row].clone() for row in range(B)]

        started = time.perf_counter_ns()
        picks = [sampling.sample(sampling.adjust(row_logits, 0.0, None), generator) for row_logits in rows]
        pick_ms = elapsed_ms(started)

        steps.append({
            "index": index,
            "forward_ms": forward_ms,
            "pick_ms": pick_ms,
            "computed_positions": B * idx.shape[1],
            "key_slots": B * key_mask.shape[1],
            "masked_key_slots": int((~key_mask).sum()),
            "rows_finished": sum(1 for length in reply_lengths if length <= index),
        })
        for row in range(B):
            if index < reply_lengths[row]:
                tokens[row].append(picks[row])
                logits_kept[row].append(rows[row])
        # The next step: one new column, every row's own next position, a real key.
        idx = torch.tensor(picks, device=device).unsqueeze(1)  # (B, 1)
        positions = next_position
        next_position = next_position + 1
        key_mask = torch.cat([key_mask, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1)
    return Together(tokens=tokens, logits=logits_kept, steps=steps, pads=batch.pads)


# The padding, worked out from the lengths


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def padding_shares(*, prompt_lengths: list[int], reply_lengths: list[int]) -> dict:
    """The work a padded batch does that no reply reads, in three parts:

    - prefill: pad positions over all `B × max(P_i)` prompt positions;
    - decode: over the decode steps (every step after the first), masked key slots (each
      row's pad keys) over all key slots (each row's newest query against every key);
    - endings: row-steps computed after a row's reply had finished, over all `B × max(N_i)`
      row-steps.
    """
    B, width, steps = len(prompt_lengths), max(prompt_lengths), max(reply_lengths)
    pads = sum(width - length for length in prompt_lengths)
    # Decode step s (1 to steps − 1) has width + s keys per row, of which the pads are hidden.
    key_slots = sum(B * (width + step) for step in range(1, steps))
    masked = pads * (steps - 1)
    after_end = sum(steps - length for length in reply_lengths)
    return {
        "prefill": {"pad_positions": pads, "positions": B * width, "share": _share(pads, B * width)},
        "decode": {"masked_key_slots": masked, "key_slots": key_slots, "share": _share(masked, key_slots)},
        "endings": {"row_steps_after_end": after_end, "row_steps": B * steps, "share": _share(after_end, B * steps)},
    }


def spread_lengths(length: int, count: int) -> list[int]:
    """`count` lengths spread evenly from a quarter of `length` to all of it (rounded to
    the nearest whole number, halves to even, and never below 1): the "uneven" lengths."""
    if count == 1:
        return [length]
    low = length / 4
    return [max(1, round(low + (length - low) * i / (count - 1))) for i in range(count)]


# Throughput and waiting, from the step rows


def _step_ms(step: dict) -> float:
    return step["forward_ms"] + step["pick_ms"]


def summarise_alone(replies: list[list[dict]]) -> dict:
    """One after another: the measured time (each step's `forward_ms + pick_ms`, summed
    over every reply), the tokens written, tokens a second, and each reply's time to its
    first token counted from the start, so it includes every reply before it."""
    first_token, elapsed = [], 0.0
    for steps in replies:
        first_token.append(elapsed + _step_ms(steps[0]))
        elapsed += sum(_step_ms(step) for step in steps)
    tokens = sum(len(steps) for steps in replies)
    return {"total_ms": elapsed, "tokens": tokens, "tokens_per_second": tokens / (elapsed / 1000),
            "first_token_ms": first_token}


def summarise_together(steps: list[dict], *, reply_lengths: list[int]) -> dict:
    """Together: the measured time (every batch step's `forward_ms + pick_ms`), the tokens
    the replies keep (not the row-steps computed after a reply ended), tokens a second,
    each reply's time to first token (all equal: the one prefill), and the wait between
    tokens at each decode step."""
    total = sum(_step_ms(step) for step in steps)
    tokens = sum(reply_lengths)
    return {"total_ms": total, "tokens": tokens, "tokens_per_second": tokens / (total / 1000),
            "first_token_ms": [_step_ms(steps[0])] * len(reply_lengths),
            "step_wait_ms": [_step_ms(step) for step in steps[1:]]}


def _per_reply(lists: list[list[float]]) -> dict:
    """Median, smallest and largest per reply over repetitions (one list per repetition)."""
    columns = list(zip(*lists, strict=True))
    return {"median": [spread(list(c))["median"] for c in columns], "min": [min(c) for c in columns],
            "max": [max(c) for c in columns]}


# Section 6: several prompts at once


def batching(
    model: GPT,
    prompts: list[list[int]],
    *,
    batch_sizes: list[int],
    prompt_length: int,
    reply_length: int,
    uneven_prompts: bool = False,
    uneven_replies: bool = False,
    repetitions: int = 3,
) -> dict:
    """Write greedy replies for `B` prompts together and one after another, for each `B`.

    Row `i` of a batch of `B` is `prompts[i]` cut to its prompt length: `prompt_length`
    for every row, or with `uneven_prompts` the lengths `spread_lengths(prompt_length, B)`
    (and the reply lengths likewise with `uneven_replies`). For each batch size: one
    warm-up, then `repetitions`, each running the batch together (`write_together`) and
    then each reply alone with the cache (`cache_lab.run_reply`), fed the batch's tokens
    for that row so the logits can be compared position by position; the alone run draws
    its own greedy token too, which is what `same` compares (decision 8). Together runs
    first in each repetition because the alone runs are fed its tokens.
    """
    if len(prompts) < max(batch_sizes):
        raise ValueError(f"A batch of {max(batch_sizes)} needs as many prompts, not {len(prompts)}.")
    if any(len(prompt) < prompt_length for prompt in prompts[: max(batch_sizes)]):
        raise ValueError(f"Every prompt needs at least {prompt_length} tokens.")
    settings = {"batch_sizes": list(batch_sizes), "prompt_length": prompt_length, "reply_length": reply_length,
                "uneven_prompts": uneven_prompts, "uneven_replies": uneven_replies, "repetitions": repetitions}
    kept, by_size = [], []
    for size in batch_sizes:
        lengths = spread_lengths(prompt_length, size) if uneven_prompts else [prompt_length] * size
        replies = spread_lengths(reply_length, size) if uneven_replies else [reply_length] * size
        rows = [prompts[i][:lengths[i]] for i in range(size)]
        comparisons, reps = [], []
        for warmup in [True] + [False] * repetitions:
            load_before = load_average()
            together = write_together(model, rows, reply_lengths=replies)
            load_between = load_average()
            alone = [run_reply(model, rows[i], max_new_tokens=replies[i], feed=together.tokens[i])
                     for i in range(size)]
            load_after = load_average()
            reps.append({
                "batch_size": size,
                "warmup": warmup,
                "together": {"steps": together.steps, "load_before": load_before, "load_after": load_between,
                             **summarise_together(together.steps, reply_lengths=replies)},
                # Two columns per reply, not a dict per step: on Tiny (B 1 to 16, P = N =
                # 32, R = 3) the record was 840,033 bytes as rows of dicts and 202,929 as
                # columns; on Medium (P = N = 128) 741,163 as columns (28 December 2026).
                "alone": {"replies": [{"forward_ms": [row["forward_ms"] for row in reply.rows],
                                       "pick_ms": [row["pick_ms"] for row in reply.rows]} for reply in alone],
                          "load_before": load_between,
                          "load_after": load_after, **summarise_alone([reply.rows for reply in alone])},
            })
            comparisons.append([{
                "parted_at": parted_at(together.tokens[i], [row["drawn"] for row in alone[i].rows]),
                "worst_gap": worst_gap(together.logits[i], alone[i].logits),
            } for i in range(size)])
        kept += reps
        by_size.append(_summarise_size(size, lengths, replies, [rep for rep in reps if not rep["warmup"]], comparisons))
    return {"machine": machine(model), "settings": settings, "repetitions": kept,
            "summary": {"by_batch_size": by_size}}


def _summarise_size(size: int, lengths: list[int], replies: list[int], reps: list[dict],
                    comparisons: list[list[dict]]) -> dict:
    """One batch size's medians and ranges over the kept repetitions, the padding, and
    whether together and alone agree (over every repetition, warm-up included)."""
    together = [rep["together"] for rep in reps]
    alone = [rep["alone"] for rep in reps]
    partings = [entry["parted_at"] for rows in comparisons for entry in rows if entry["parted_at"] is not None]
    by_row = [max((rows[i]["worst_gap"] for rows in comparisons), key=lambda gap: gap["gap"]) for i in range(size)]
    return {
        "batch_size": size,
        "prompt_lengths": lengths,
        "reply_lengths": replies,
        "together": {
            "tokens_per_second": spread([t["tokens_per_second"] for t in together]),
            "total_ms": spread([t["total_ms"] for t in together]),
            "first_token_ms": _per_reply([t["first_token_ms"] for t in together]),
            "step_wait_ms": spread([wait for t in together for wait in t["step_wait_ms"]]),
        },
        "alone": {
            "tokens_per_second": spread([a["tokens_per_second"] for a in alone]),
            "total_ms": spread([a["total_ms"] for a in alone]),
            "first_token_ms": _per_reply([a["first_token_ms"] for a in alone]),
        },
        # Alone over together: how many times longer one after another took, or no
        # difference this machine could measure.
        "comparison": overlap_verdict([t["total_ms"] for t in together], [a["total_ms"] for a in alone]),
        "padding": padding_shares(prompt_lengths=lengths, reply_lengths=replies),
        "same": {
            "tokens_equal": not partings,
            "parted_at": min(partings) if partings else None,
            "worst_gap": max(by_row, key=lambda gap: gap["gap"]),
            "worst_gap_by_reply": [gap["gap"] for gap in by_row],
        },
    }
