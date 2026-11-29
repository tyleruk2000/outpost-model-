"""The timeline: a run's saved steps played in order, to watch the model learn.

Each route sweeps the run's checkpoints and snapshots (a snapshot holds the weights
alone, which is all looking at a model needs) and returns one frame per step:

- **attention**: one head's row for one token of a fixed prompt, and how spread out it
  is (its entropy), as the head learns where to look;
- **vocabulary map**: the token embedding table squashed to 2-D, as Explore's map, with
  every frame turned to match the run's last, so points move only when the
  embeddings do;
- **surprise**: how unexpected the model finds each token of a fixed passage.

A run can save hundreds of steps. The timeline covers at most `MAX_STEPS` of them,
thinned evenly (`thin`). Each step means opening its file and building the model
again, about a tenth of a second on a Medium model, so a request opens at most
`STEPS_PER_REQUEST`: the screen asks for the timeline in pieces and shows frames as
they arrive. Every response says which steps the whole timeline covers
(`all_steps`), which it answered (`steps`) and which it could not open (`missing`,
for a file removed meanwhile, or a step the run does not have).

The sweep loads each step straight through the run's kind and lets it go before the
next, rather than through `registry.load_adapter`: that keeps the two models Explore
last used in memory, and a sweep would push them out and fill memory on the way.
"""

import math
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

from modellab.errors import LabError
from modellab.inspect import surprise as scoring
from modellab.inspect.service import DECIMALS, DEVICE, _check_layer_and_head, pca_points, resolve_prompt
from modellab.kinds import registry
from modellab.kinds.base import ModelAdapter, require_ability
from modellab.tokenisers.base import Token
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.runs import RunInfo, RunStore

MAX_STEPS = 60  # the most steps one timeline covers
# The most steps one request opens. Measured on a 4-thread CPU, a Medium snapshot
# takes about 0.06 s to open, and its attention or surprise (512 tokens) another
# 0.03 to 0.07 s, so 12 steps answer in under 2 s; all 60 at once would take 4 to 8.
STEPS_PER_REQUEST = 12
MAX_SURPRISE_TOKENS = 512  # read once for every step, so far fewer than Surprise's own limit
MAX_MAP_TOKENS = 2_000  # the most points a frame of the map draws


def thin(steps: list[int], limit: int = MAX_STEPS) -> list[int]:
    """At most `limit` of `steps` (in order): all of them if they fit, else the first,
    the last and the rest spread evenly by index between them."""
    if len(steps) <= limit:
        return list(steps)
    last = len(steps) - 1
    # Index i of `limit` lands at i * last / (limit - 1), rounded to the nearest whole
    # index in integers so it is the same on every machine. More steps than places
    # means each place moves on by more than one index, so none is taken twice.
    return [steps[(i * last + (limit - 1) // 2) // (limit - 1)] for i in range(limit)]


def shown_ids(vocab_size: int) -> tuple[list[int], str]:
    """Which tokens the map draws, and how they were chosen: every token of a
    vocabulary of up to `MAX_MAP_TOKENS` (`"all"`), else the first `MAX_MAP_TOKENS`
    ids (`"first"`).

    How often each token occurs in the training text is not stored, and counting it
    means encoding the whole text. The first ids are a fair stand-in: a character
    tokeniser numbers characters as it meets them, and a byte-pair one has the 256
    bytes first and then its merges in the order it learnt them, most frequent first.
    """
    if vocab_size <= MAX_MAP_TOKENS:
        return list(range(vocab_size)), "all"
    return list(range(MAX_MAP_TOKENS)), "first"


def align(points: Tensor, reference: Tensor) -> Tensor:
    """`points` (N, 2) turned, and reflected if that fits better, to lie as close as
    possible to `reference` (N, 2), the same tokens' points in another frame.

    This is the orthogonal Procrustes problem: of every rotation and reflection R (a
    2 x 2 orthogonal matrix), find the one that makes the sum of squared distances
    |points @ R - reference|^2 least. Expanding the square, only the cross term
    depends on R, so the best R makes trace(R^T M) largest, M = points^T @ reference.
    With the SVD M = U S V^T, that is R = U V^T. Turning and reflecting keep every
    distance between points, so the map's shape is untouched; only its orientation
    on the page changes, which PCA does not fix (each axis could as well point the
    other way, and two axes of nearly equal spread can swap).
    """
    cross = points.T @ reference  # (2, 2)
    u, _, vt = torch.linalg.svd(cross)  # (2, 2), (2,), (2, 2)
    return points @ (u @ vt)  # (N, 2)


def _no_steps(run_id: str) -> LabError:
    return LabError(
        "checkpoint_not_found",
        f"The run {run_id} has no checkpoints or snapshots yet.",
        "Wait for the run to save one, or choose another run.",
        status=404,
    )


def _timeline(data_dir: Path, run_id: str, steps: list[int] | None) -> tuple[RunInfo, list[int], list[int]]:
    """The run, every step its timeline covers, and the steps this request answers:
    `steps` (in order, each once), or the timeline's first `STEPS_PER_REQUEST` if None.

    Raises `run_not_found`, `checkpoint_not_found` for a run with nothing saved, and
    `bad_steps` for an empty list or one longer than `STEPS_PER_REQUEST`.
    """
    run = RunStore(data_dir).get(run_id, measure=False)
    if not run.steps_available:
        raise _no_steps(run_id)
    covered = thin(run.steps_available)
    if steps is None:
        return run, covered, covered[:STEPS_PER_REQUEST]
    chosen = sorted(set(steps))
    if not chosen or len(chosen) > STEPS_PER_REQUEST:
        raise LabError(
            "bad_steps",
            f"Ask for between 1 and {STEPS_PER_REQUEST} steps at a time; {len(chosen)} were asked for.",
            "Ask for the timeline's steps a few at a time.",
        )
    return run, covered, chosen


def _sweep(data_dir: Path, run: RunInfo, steps: list[int], missing: list[int]) -> Iterator[tuple[int, ModelAdapter]]:
    """Each of `steps` the run has, loaded in turn as `(step, adapter)`, each checked
    to offer the timeline. A step the run does not have, or whose file is gone by the
    time it is opened, is added to `missing` and skipped.

    Only one model is held at a time (two while the next is loading): the caller
    takes what it needs from each before asking for the next.
    """
    store = RunStore(data_dir)
    kind = registry.get(run.kind)
    for step in steps:
        # A full checkpoint where there is one, as `load_adapter` chooses.
        if step in run.checkpoints:
            path = store.checkpoint_path(run.id, step)
        elif step in run.snapshots:
            path = store.snapshot_path(run.id, step)
        else:
            missing.append(step)
            continue
        try:
            adapter = kind.load(run, path, data_dir, DEVICE)
        except FileNotFoundError:
            missing.append(step)  # listed when the request began, deleted since
            continue
        yield step, require_ability(adapter, "timeline")


def _nothing_opened(run_id: str, missing: list[int]) -> LabError:
    return LabError(
        "checkpoint_not_found",
        f"None of the steps asked for ({', '.join(map(str, missing))}) could be opened in run {run_id}: "
        "they are not saved, or were removed.",
        "Ask for the run's timeline again, to see which steps it has now.",
        status=404,
    )


def attention(
    data_dir: Path,
    run_id: str,
    text: str | None,
    ids: list[int] | None,
    position: int | None,
    layer: int,
    head: int,
    steps: list[int] | None = None,
) -> dict:
    """One head's attention row for one token of a prompt, at each step asked for.

    The prompt (`text`, or token ids) is read as Explore reads it: cut to the model's
    context, `position` None for its last token. Returns `{"tokens", "position",
    "truncated", "unknown", "layer", "head", "rows", "entropy", "uniform_entropy",
    "steps", "all_steps", "missing"}`: `rows[k]` is the row (T,) at `steps[k]`, how
    much the token looks at each token (zero after it, summing to 1); `entropy[k]` is
    that row's entropy in nats, -sum p ln p: 0 for a head that looks at one token
    alone, and `uniform_entropy`, ln(position + 1), for one that looks at every token
    up to it evenly.

    Raises `bad_steps`, `bad_layer`, `bad_position`, `capture_unavailable`,
    `ability_unavailable`, the prompt's errors (`prompt_ids`), and
    `checkpoint_not_found` when no step could be opened.
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    missing: list[int] = []
    answered, rows, entropies = [], [], []
    prompt = None
    for step, adapter in _sweep(data_dir, run, chosen, missing):
        if prompt is None:
            # Every step of a run has the same tokeniser and shape, so the prompt and
            # the head are checked once, on the first step opened.
            _check_layer_and_head(adapter, layer, head)
            prompt = resolve_prompt(adapter, text, ids, position)
            tokeniser = adapter.tokeniser
        prompt_tokens, _, at = prompt
        captured = adapter.forward(prompt_tokens, {"attn"})
        if "attn" not in captured:
            raise LabError(
                "capture_unavailable",
                f"The timeline's attention needs attn, which this {adapter.describe()['kind']} model does not report.",
                "Choose a panel this model supports.",
            )
        row = captured["attn"][layer][head][at].double()  # (T,): token `at` looking at each token
        looked = row[row > 0]  # 0 ln 0 counts as 0
        answered.append(step)
        rows.append(torch.round(row, decimals=DECIMALS).tolist())
        entropies.append(round(float(-(looked * looked.log()).sum()), DECIMALS))
    if prompt is None:
        raise _nothing_opened(run_id, missing)
    prompt_tokens, truncated, at = prompt
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in prompt_tokens],
        "position": at,
        "truncated": truncated,
        "unknown": [index for index, id in enumerate(prompt_tokens) if id == tokeniser.unknown_id],
        "layer": layer,
        "head": head,
        "rows": rows,
        "entropy": entropies,
        "uniform_entropy": round(math.log(at + 1), DECIMALS),
        "steps": answered,
        "all_steps": covered,
        "missing": missing,
    }


def vocab_map(data_dir: Path, run_id: str, steps: list[int] | None = None) -> dict:
    """The vocabulary map at each step asked for, each frame turned to match the run's
    last step.

    Each frame is that step's embedding table projected onto its own first two
    principal directions, exactly as Explore's vocabulary map (`service.pca_points`).
    Then the whole frame is rotated, or reflected, to lie as close as it can to the
    final step's map (`align`, over every token's point). Aligning to one fixed frame,
    rather than each frame to the one before, means a frame's points do not depend on
    which other steps were fetched with it, so the screen can fetch the timeline in
    pieces and still get the same coordinates; and the last frame is Explore's own map
    of that step. It costs one more step opened per request (the final one).

    Returns `{"steps", "frames", "explained", "tokens", "shown", "of", "chosen_by",
    "reference_step", "all_steps", "missing"}`: `frames[k]` is `[{"id", "x", "y"}]`
    for the tokens in `tokens` at `steps[k]`; `explained[k]` is the fraction of that
    step's embeddings' spread its two axes show together (per axis would mean
    nothing once the frame is turned); `shown` of the vocabulary's `of` tokens are
    drawn, chosen by `chosen_by` (see `shown_ids`).

    Raises `bad_steps`, `ability_unavailable`, and `checkpoint_not_found` when the
    final step or every step asked for could not be opened.
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    reference_step = covered[-1]
    missing: list[int] = []
    # Every point of each step (V, 2) is small, so all are kept and turned at the end,
    # once the reference is known. The reference is the latest step, so it comes last.
    found: dict[int, tuple[Tensor, float]] = {}
    for step, adapter in _sweep(data_dir, run, sorted({*chosen, reference_step}), missing):
        found[step] = pca_points(adapter.embedding_table())
        tokeniser = adapter.tokeniser
    if reference_step not in found:
        raise LabError(
            "checkpoint_not_found",
            f"The last saved step of run {run_id} ({reference_step}), which every frame is turned to match, "
            "was removed while the timeline was being read.",
            "Ask for the run's timeline again.",
            status=404,
        )
    missing = [step for step in missing if step in chosen]
    answered = [step for step in chosen if step in found]
    if not answered:
        raise _nothing_opened(run_id, missing)
    reference = found[reference_step][0].double()  # (V, 2)
    vocab_size = reference.shape[0]
    shown, chosen_by = shown_ids(vocab_size)
    frames = []
    for step in answered:
        points, _ = found[step]
        turned = torch.round(align(points.double(), reference)[shown], decimals=DECIMALS).tolist()  # (shown, 2)
        frames.append([{"id": id, "x": x, "y": y} for id, (x, y) in zip(shown, turned, strict=True)])
    return {
        "steps": answered,
        "frames": frames,
        "explained": [round(found[step][1], DECIMALS) for step in answered],
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in shown],
        "shown": len(shown),
        "of": vocab_size,
        "chosen_by": chosen_by,
        "reference_step": reference_step,
        "all_steps": covered,
        "missing": missing,
    }


def surprise(
    data_dir: Path, run_id: str, text: str | None, ids: list[int] | None, steps: list[int] | None = None
) -> dict:
    """How surprised the model is by each token of a passage, at each step asked for.

    Each step scores the passage as Explore's Surprise does (`surprise.surprise`).
    Returns `{"tokens", "unknown", "uniform_loss", "mean_loss", "losses", "steps",
    "all_steps", "missing"}`: `losses[k]` has each token's loss at `steps[k]` (None
    for the first token, which nothing came before), and `mean_loss[k]` their mean.

    Raises `text_too_long` past `MAX_SURPRISE_TOKENS` tokens (the passage is read once
    for every step), `bad_steps`, `ability_unavailable` (for the timeline or for
    surprise), the prompt's errors, and `checkpoint_not_found` when no step could be
    opened.
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    missing: list[int] = []
    answered, losses, means = [], [], []
    passage = None
    for step, adapter in _sweep(data_dir, run, chosen, missing):
        require_ability(adapter, "surprise")
        if passage is None:
            passage = prompt_ids(adapter.tokeniser, adapter.describe()["vocab_size"], text, ids)
            if len(passage) > MAX_SURPRISE_TOKENS:
                raise LabError(
                    "text_too_long",
                    f"The passage is {len(passage):,} tokens; the timeline reads at most {MAX_SURPRISE_TOKENS}, "
                    "since it reads the passage once for every step.",
                    "Choose a shorter passage.",
                )
            tokeniser = adapter.tokeniser
            vocab_size = adapter.describe()["vocab_size"]
        scored = scoring.surprise(adapter, passage)
        mean = scoring.mean_loss(scored)
        answered.append(step)
        losses.append([None if token["loss"] is None else round(token["loss"], DECIMALS) for token in scored])
        means.append(None if mean is None else round(mean, DECIMALS))
    if passage is None:
        raise _nothing_opened(run_id, missing)
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in passage],
        "unknown": [index for index, id in enumerate(passage) if id == tokeniser.unknown_id],
        "uniform_loss": round(math.log(vocab_size), DECIMALS),
        "mean_loss": means,
        "losses": losses,
        "steps": answered,
        "all_steps": covered,
        "missing": missing,
    }
