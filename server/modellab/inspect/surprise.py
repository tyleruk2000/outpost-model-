"""Surprise: how unexpected the model found each token of a text.

Training lowers the loss, the average over a text of −ln p, p being the probability
the model gave each actual next token. Shown token by token instead of averaged, the
loss says where the model is at ease (a common ending it has learnt) and where it is
surprised (a name it never saw, a character it does not know). p = 1 is a loss of 0;
guessing at random among V tokens is a loss of ln V, the `uniform_loss`.

Any text can be scored, not only one that fits the context. A text longer than the
model's `block_size` B is read in windows of B tokens that overlap by half: they start
at 0, S, 2S, ... with the stride S = B // 2, and a last one ends at the text's end.
Each token is scored from the window that shows it the most tokens before it, which is
the earliest window holding it (ties go to the earlier window). So the first B tokens
are scored as the model reads the start of a text, and every token after them sees at
least B // 2 tokens before it. The model is causal: what it predicts at a position
depends only on the tokens up to it, so a window's logits at each position are exactly
what the model would say there given that window's earlier tokens.

Token i's loss is −ln p(token i | the tokens before it in its window). The first token
has no loss: nothing came before it to predict it from.
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.errors import LabError
from modellab.inspect.service import DECIMALS, DEVICE
from modellab.kinds.base import ModelAdapter, require_ability
from modellab.kinds.registry import load_adapter
from modellab.tokenisers.base import Token
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.runs import RunStore

# The longest text one request may score. A request must answer in about 3 seconds.
# Measured on a 4-thread CPU, 20,000 tokens on a Medium model (context 256) take about
# 2 seconds with a character vocabulary, and up to nearly 4 at the largest byte-pair
# vocabulary (8,192 tokens). Comparing with a second checkpoint reads the text twice,
# so half as many then.
MAX_TOKENS = 20_000
MAX_TOKENS_COMPARED = 10_000
# How many windows go through the model in one call: enough for the matrix products to
# work on a batch, few enough that a large vocabulary's (BATCH, B, V) logits stay small.
BATCH = 8


def windows(n: int, block_size: int) -> list[int]:
    """Where each window starts, for a text of `n` tokens and a context of `block_size`.

    One window from 0 if the text fits. Otherwise windows start every `block_size // 2`
    tokens (at least 1) while they end before the text does, and a last one ends at
    the text's end.
    """
    if n <= block_size:
        return [0]
    stride = max(1, block_size // 2)
    starts = list(range(0, n - block_size, stride))  # every start whose window ends before n
    return [*starts, n - block_size]


def assignments(n: int, block_size: int) -> list[tuple[int, int, int]]:
    """Which tokens each window scores: `(start, lo, hi)`, the window starting at
    `start` scoring tokens `lo` to `hi - 1`.

    Each token goes to the earliest window that holds it, which shows it the most
    tokens before it; together the windows score every token once, in order.
    """
    plan = []
    scored_to = 0  # every token before this one already has a window
    for start in windows(n, block_size):
        end = min(start + block_size, n)
        if end > scored_to:
            plan.append((start, scored_to, end))
            scored_to = end
    return plan


def _logits(adapter: ModelAdapter, batch: list[list[int]]) -> list[Tensor]:
    """Each window's logits (T, V): in one call where the adapter can take a batch
    (`BatchingAdapter`), else one window at a time."""
    batched = getattr(adapter, "forward_logits_batch", None)
    if callable(batched):
        return batched(batch)
    return [adapter.forward(ids, set())["logits"] for ids in batch]


def _rank_and_expected(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """For n predictions, logits (n, V) and the actual tokens `targets` (n,): where each
    actual token comes in the model's list (1 for its top guess), and the top guess,
    both (n,).

    Listed as the odds panel lists candidates (`sampling.candidates`): most likely
    first, ties by raw score, then by lowest id. Softmax never puts a lower score above
    a higher one, so that is the order of the raw scores, ties by lowest id, and the
    probabilities need not be compared at all.
    """
    s = logits.gather(1, targets[:, None])  # (n, 1): each actual token's score
    ids = torch.arange(logits.shape[1])[None, :]  # (1, V)
    higher = (logits > s).sum(dim=1)  # (n,)
    tied_before = ((logits == s) & (ids < targets[:, None])).sum(dim=1)  # (n,)
    rank = higher + tied_before + 1  # (n,)
    expected = logits.argmax(dim=1)  # (n,): of equal scores, argmax gives the first, the lowest id
    return rank, expected


def surprise(adapter: ModelAdapter, ids: list[int]) -> list[dict]:
    """How surprised `adapter`'s model is by each token of `ids`, read in windows as
    the module docstring says.

    Returns one dict per token, in order: `{"token": Token, "loss", "prob", "rank",
    "expected": Token, "context"}`. `loss` is −ln of `prob`, the probability the model
    gave the actual token; `rank` is where that token came among its guesses (1 for
    its top guess) and `expected` is its top guess; `context` is how many tokens
    before this one it saw. The first token has `context` 0 and None for the rest.
    Floats are not rounded. No tokens give an empty list.
    """
    tokeniser = adapter.tokeniser
    block_size = adapter.describe()["block_size"]
    # Unscored to start with: the first token stays so (and with a context of one
    # token, every token would, since no window holds a token with one before it).
    scored: list[dict] = [
        {"token": Token(id=id, text=tokeniser.token_text(id)), "loss": None, "prob": None,
         "rank": None, "expected": None, "context": 0}
        for id in ids
    ]
    plan = assignments(len(ids), block_size)
    for first in range(0, len(plan), BATCH):
        chunk = plan[first : first + BATCH]
        found = _logits(adapter, [ids[start : start + block_size] for start, _, _ in chunk])
        rows, positions, contexts = [], [], []
        for (start, lo, hi), logits in zip(chunk, found, strict=True):
            lo = max(lo, start + 1)  # a window's first token has nothing before it in it
            # The logits at window position j predict the token after it, j + 1.
            rows.append(logits[lo - start - 1 : hi - start - 1])  # (hi - lo, V)
            positions.extend(range(lo, hi))
            contexts.extend(range(lo - start, hi - start))
        if not positions:
            continue
        logits = torch.cat(rows).float()  # (n_chunk, V)
        target = torch.tensor([ids[i] for i in positions])  # (n_chunk,)
        log_probs = F.log_softmax(logits, dim=-1)  # (n_chunk, V)
        # −ln p from the log-probabilities directly: exact even where p is too small
        # for a float to hold.
        losses = -log_probs.gather(1, target[:, None])[:, 0]  # (n_chunk,)
        probs = losses.neg().exp()  # (n_chunk,): each actual token's probability
        rank, expected = _rank_and_expected(logits, target)
        for i, position in enumerate(positions):
            guess = int(expected[i])
            scored[position].update({
                "loss": float(losses[i]),
                "prob": float(probs[i]),
                "rank": int(rank[i]),
                "expected": Token(id=guess, text=tokeniser.token_text(guess)),
                "context": contexts[i],
            })
    return scored


def mean_loss(scored: list[dict]) -> float | None:
    """The mean loss over the tokens of `surprise`'s result that have one, or None."""
    losses = [token["loss"] for token in scored if token["loss"] is not None]
    return math.fsum(losses) / len(losses) if losses else None


def compare_tokenisers(config: dict, vocab_size: int, config2: dict, vocab_size2: int) -> str:
    """Whether two runs read text as the same tokens, so their losses can be compared
    token by token: `"tokeniser"` when both name the same lab tokeniser, `"vocab_size"`
    when a run brings its own (no `tokeniser_id` in its config) and the vocabularies
    are the same size, which is all that can be checked then.

    Raises `tokeniser_mismatch` otherwise.
    """
    first, second = config.get("tokeniser_id"), config2.get("tokeniser_id")
    if first is not None and second is not None:
        if first != second:
            raise LabError(
                "tokeniser_mismatch",
                f"The two checkpoints use different tokenisers ({first} and {second}), so they cut "
                "text into different tokens and cannot be compared token by token.",
                "Choose a second checkpoint from a run trained with the same tokeniser.",
            )
        return "tokeniser"
    if vocab_size != vocab_size2:
        raise LabError(
            "tokeniser_mismatch",
            f"The two models' vocabularies are a different size ({vocab_size:,} and {vocab_size2:,} "
            "tokens), so they cannot read the same tokens.",
            "Choose a second checkpoint whose model reads the same tokens.",
        )
    return "vocab_size"


PROB_FIGURES = 6  # significant figures kept for a probability


def _rounded(scored: list[dict]) -> list[dict]:
    """`scored` ready for JSON: losses to `DECIMALS` places, probabilities to
    `PROB_FIGURES` significant figures, so a surprising token's tiny probability
    (0.000003) stays non-zero instead of rounding to 0."""

    def loss(value: float | None) -> float | None:
        return None if value is None else round(value, DECIMALS)

    def prob(value: float | None) -> float | None:
        return None if value is None else float(f"{value:.{PROB_FIGURES}g}")

    return [{**token, "loss": loss(token["loss"]), "prob": prob(token["prob"])} for token in scored]


def _loaded(data_dir: Path, run_id: str, step: int | None) -> tuple[ModelAdapter, dict, int]:
    """The adapter for `run_id` at `step`, if it offers surprise, its run's config, and
    the step it is (the latest, for `step` None)."""
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True), "surprise")
    run = RunStore(data_dir).get(run_id, measure=False)
    # `load_adapter` has refused a run with nothing saved, so there is a latest step.
    return adapter, run.config, run.steps_available[-1] if step is None else step


def score_text(
    data_dir: Path,
    run_id: str,
    step: int | None,
    text: str | None,
    ids: list[int] | None,
    step2: int | None = None,
    run2: str | None = None,
) -> dict:
    """How surprised `run_id`'s model at `step` is by each token of a text (given as
    `text` or as token ids), and, with `step2` or `run2`, a second checkpoint's on the
    same tokens.

    The second checkpoint is `run2` (the same run if None) at `step2` (its latest if
    None). Returns `{"tokens", "unknown", "mean_loss", "perplexity", "uniform_loss",
    "windows", "stride", "truncated", "second", "second_mean_loss", "second_windows",
    "second_stride", "second_compared_by", "same_windows", "difference_mean"}`: `tokens`
    as `surprise` gives them, `unknown` the indexes of the tokeniser's unknown token,
    `perplexity` exp of the mean loss, `uniform_loss` ln V, `difference_mean` the
    second's mean loss less the first's. The whole text is read (in windows), so
    `truncated` is always False.

    Each model reads the text in windows of its own context, so when the two have
    different context lengths (`same_windows` False) a token may be predicted from
    more tokens by one than by the other: the difference is then partly one of
    context, not only of what was learnt. The per-token lists stay aligned either way,
    and each token's `context` says how much each model saw. Every check on the second
    checkpoint is made before anything is scored; a second checkpoint that is the
    first one again is not scored twice.

    Raises `text_too_long` past `MAX_TOKENS` tokens (`MAX_TOKENS_COMPARED` with a
    second checkpoint), `ability_unavailable` for a model
    that cannot offer surprise, `tokeniser_mismatch` for a second checkpoint that reads
    other tokens, and the errors of `prompt_ids` and `load_adapter`.
    """
    adapter, config, step = _loaded(data_dir, run_id, step)
    arch = adapter.describe()
    ids = prompt_ids(adapter.tokeniser, arch["vocab_size"], text, ids)
    comparing = step2 is not None or run2 is not None
    limit = MAX_TOKENS_COMPARED if comparing else MAX_TOKENS
    if len(ids) > limit:
        raise LabError(
            "text_too_long",
            f"The text is {len(ids):,} tokens; Surprise reads at most {limit:,}"
            + (" when comparing two checkpoints, since it reads the text once for each." if comparing else "."),
            "Paste a shorter passage.",
        )
    # The second checkpoint is loaded and checked before the first is scored, so a
    # refusal for it comes at once rather than after a long forward pass.
    second = None
    if comparing:
        run2 = run2 or run_id
        adapter2, config2, step2 = _loaded(data_dir, run2, step2)
        arch2 = adapter2.describe()
        compared_by = compare_tokenisers(config, arch["vocab_size"], config2, arch2["vocab_size"])
        second = (adapter2, arch2, compared_by, (run2, step2) == (run_id, step))

    scored = surprise(adapter, ids)
    mean = mean_loss(scored)
    unknown_id = adapter.tokeniser.unknown_id
    result = {
        "tokens": _rounded(scored),
        "unknown": [index for index, id in enumerate(ids) if id == unknown_id],
        "mean_loss": None if mean is None else round(mean, DECIMALS),
        "perplexity": None if mean is None else round(math.exp(mean), DECIMALS),
        "uniform_loss": round(math.log(arch["vocab_size"]), DECIMALS),
        "windows": len(windows(len(ids), arch["block_size"])),
        "stride": max(1, arch["block_size"] // 2),
        "truncated": False,
        "second": None,
        "second_mean_loss": None,
        "second_windows": None,
        "second_stride": None,
        "second_compared_by": None,
        "same_windows": None,
        "difference_mean": None,
    }
    if second is None:
        return result

    adapter2, arch2, compared_by, same_checkpoint = second
    scored2 = scored if same_checkpoint else surprise(adapter2, ids)
    mean2 = mean_loss(scored2)
    result.update({
        "second": result["tokens"] if same_checkpoint else _rounded(scored2),
        "second_mean_loss": None if mean2 is None else round(mean2, DECIMALS),
        "second_windows": len(windows(len(ids), arch2["block_size"])),
        "second_stride": max(1, arch2["block_size"] // 2),
        "second_compared_by": compared_by,
        "same_windows": arch2["block_size"] == arch["block_size"],
        "difference_mean": None if mean is None or mean2 is None else round(mean2 - mean, DECIMALS),
    })
    return result
