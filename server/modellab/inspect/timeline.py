"""The timeline: a run's saved steps played in order, to watch the model learn.

Each route sweeps the run's checkpoints and snapshots (a snapshot holds the weights
alone, which is all looking at a model needs) and returns one frame per step:

- **attention**: one head's row for one token of a fixed prompt, and how spread out it
  is (its entropy), as the head learns where to look;
- **vocabulary map**: the token embedding table squashed to 2-D, as Explore's map, with
  every frame turned to match a shared reference step, usually the run's last;
- **surprise**: how unexpected the model finds each token of a fixed passage.

A run can save hundreds of steps. The timeline covers at most `MAX_STEPS` of them,
thinned evenly (`thin`). Each step means opening its file and building the model
again, about a tenth of a second on a Medium model, so a request opens at most
`STEPS_PER_REQUEST`: the screen asks for the timeline in pieces and shows frames as
they arrive. Every response says which steps the whole timeline covers
(`all_steps`), which it answered (`steps`) and which it could not open (`missing`:
a step the run does not have, a file removed meanwhile, or one that would not load,
which is also listed in `unreadable`). One bad file costs its frame, not the request.
Once the page stops waiting for a request (the person cancelled or left), its sweep
opens no further step and the request ends with `timeline_stopped`.

The sweep loads each step straight through the run's kind and lets it go before the
next, rather than through `registry.load_adapter`: that keeps the two models Explore
last used in memory, and a sweep would push them out and fill memory on the way.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from modellab.errors import LabError
from modellab.inspect import surprise as scoring
from modellab.inspect.service import DECIMALS, DEVICE, _check_layer_and_head, pca_points, resolve_prompt
from modellab.kinds import registry
from modellab.kinds.base import ModelAdapter, require_ability
from modellab.tokenisers.base import Token, Tokeniser
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.loop import StepEvidenceMismatch
from modellab.training.runs import RunInfo, RunStore

MAX_STEPS = 60  # the most steps one timeline covers
# The most steps one request opens. Measured on a 4-thread CPU, a Medium snapshot
# takes about 0.06 s to open, and its attention or surprise (512 tokens) another
# 0.03 to 0.07 s, so 12 steps answer in under 2 s; all 60 at once would take 4 to 8.
STEPS_PER_REQUEST = 12
MAX_SURPRISE_TOKENS = 512  # read once for every step, so far fewer than Surprise's own limit
MAX_MAP_TOKENS = 2_000  # the most points a frame of the map draws
# The most steps tried, latest first, for a map reference that can be read: enough to
# get past a damaged file or two, few enough that a run whose files all fail is
# refused in well under a second.
REFERENCE_TRIES = 5


def _never() -> bool:
    return False


# Whether the page has stopped waiting (the route watches its connection): asked before
# every step is opened, so a cancelled or abandoned request opens no further model.
Stopped = Callable[[], bool]


def _stopped() -> LabError:
    return LabError(
        "timeline_stopped",
        "The timeline stopped reading saved steps because the page stopped waiting for them.",
        "Read the timeline again when you are ready.",
        status=409,
    )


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


# [excerpt: timeline_align]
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
# [/excerpt]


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


# The errors a kind's `load` raises for one step's own file, as opposed to anything
# the whole run shares (its tokeniser, its settings) or a fault in the code. Only
# these cost a step its frame; anything else fails the request with its own code.
# The GPT loader also identifies a step belonging to different inputs or a different run
# with StepEvidenceMismatch. A problem with the run's shared catalogue still propagates.
STEP_FILE_ERRORS = {"checkpoint_unreadable"}


@dataclass
class _Skipped:
    """The steps a sweep could not use: every one in `missing`, and those whose file
    was there but could not be read (damaged, or from a version of the lab whose
    checkpoints this one cannot rebuild) also in `unreadable`, so the screen can say why."""

    missing: list[int] = field(default_factory=list)
    unreadable: list[int] = field(default_factory=list)


def _sweep(
    data_dir: Path, run: RunInfo, steps: list[int], skipped: _Skipped, stopped: Stopped = _never
) -> Iterator[tuple[int, ModelAdapter]]:
    """Each of `steps` the run has, loaded in turn as `(step, adapter)`, each checked
    to offer the timeline. A step whose own file is at fault is recorded in `skipped`
    and passed over: one the run does not have, one whose file is gone by the time it
    is opened, and one whose file the kind cannot read (`STEP_FILE_ERRORS`, recorded as
    `unreadable` too). One bad file costs its frame, not the whole timeline. Any other
    failure (the run's tokeniser, a fault in the code) fails the request as it is.
    Before each step is opened it asks `stopped`, and raises `timeline_stopped` once
    the page has gone.

    Only one model is held at a time (two while the next is loading): the sweep drops
    its reference after each yield, and the caller drops its own before asking for the
    next.
    """
    store = RunStore(data_dir)
    for step in steps:
        if stopped():
            raise _stopped()
        if step not in run.steps_available:
            skipped.missing.append(step)
            continue
        try:
            adapter = registry.read_step(store, run, step, DEVICE)
        except LabError as error:
            if error.code == "checkpoint_not_found":
                skipped.missing.append(step)
                continue
            if error.code not in STEP_FILE_ERRORS and not isinstance(error, StepEvidenceMismatch):
                raise
            skipped.missing.append(step)
            skipped.unreadable.append(step)
            continue
        yield step, require_ability(adapter, "timeline")
        del adapter


def _nothing_opened(run_id: str, skipped: _Skipped) -> LabError:
    return LabError(
        "checkpoint_not_found",
        f"None of the steps asked for ({', '.join(map(str, skipped.missing))}) could be opened in run {run_id}: "
        + (
            f"{', '.join(map(str, skipped.unreadable))} could not be read, the rest are not saved or were removed."
            if skipped.unreadable
            else "they are not saved, or were removed."
        ),
        "Ask for the run's timeline again, to see which steps it has now.",
        status=404,
    )


def _check_shape(run: RunInfo, layer: int, head: int) -> None:
    """Refuse a layer or head the run's settings say its model does not have, before
    any checkpoint is opened. A kind whose settings do not name its shape is checked
    on its first loaded model instead."""
    n_layer, n_head = run.config.get("n_layer"), run.config.get("n_head")
    if isinstance(n_layer, int) and not 0 <= layer < n_layer:
        raise LabError(
            "bad_layer",
            f"There is no layer {layer}; this model's layers are numbered 0 to {n_layer - 1}.",
            "Choose one of the model's layers.",
        )
    if isinstance(n_head, int) and not 0 <= head < n_head:
        raise LabError(
            "bad_layer",
            f"There is no head {head}; each layer's heads are numbered 0 to {n_head - 1}.",
            "Choose one of the layer's heads.",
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
    stopped: Stopped = _never,
) -> dict:
    """One head's attention row for one token of a prompt, at each step asked for.

    The prompt (`text`, or token ids) is read as Explore reads it: cut to the model's
    context, `position` None for its last token. Returns `{"tokens", "position",
    "truncated", "unknown", "layer", "head", "rows", "entropy", "uniform_entropy", "visible_positions",
    "steps", "all_steps", "missing", "unreadable"}`: `rows[k]` is the row (T,) at
    `steps[k]`, how much the token looks at each token (summing to 1);
    `entropy[k]` is that row's entropy in nats, -sum p ln p: 0 for a head that looks
    at one token alone. The uniform reference is ln(visible_positions). A causal
    mask limits it to the prefix. Without that mask the reference covers the prompt.

    Raises `bad_steps`, `bad_layer`, `bad_position`, `capture_unavailable`,
    `ability_unavailable`, the prompt's errors (`prompt_ids`), and
    `checkpoint_not_found` when no step could be opened.
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    _check_shape(run, layer, head)
    skipped = _Skipped()
    answered, rows, entropies = [], [], []
    prompt = None
    for step, adapter in _sweep(data_dir, run, chosen, skipped, stopped):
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
        del adapter  # before the next is loaded: one model at a time
        row = captured.pop("attn")[layer][head][at].double()  # (T,): token `at` looking at each token
        looked = row[row > 0]  # 0 ln 0 counts as 0
        answered.append(step)
        rows.append(torch.round(row, decimals=DECIMALS).tolist())
        entropies.append(round(float(-(looked * looked.log()).sum()), DECIMALS))
    if prompt is None:
        raise _nothing_opened(run_id, skipped)
    prompt_tokens, truncated, at = prompt
    # Earlier GPT runs predate the switch and always used the causal mask. For other
    # kinds no mask is declared: show every measured cell and use the full-row reference.
    visible = at + 1 if run.kind == "gpt" and run.config.get("use_causal_mask", True) else len(prompt_tokens)
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in prompt_tokens],
        "position": at,
        "truncated": truncated,
        "unknown": [index for index, id in enumerate(prompt_tokens) if id == tokeniser.unknown_id],
        "layer": layer,
        "head": head,
        "rows": rows,
        "entropy": entropies,
        "uniform_entropy": round(math.log(visible), DECIMALS),
        "visible_positions": visible,
        "steps": answered,
        "all_steps": covered,
        "missing": skipped.missing,
        "unreadable": skipped.unreadable,
    }


def _reference(
    data_dir: Path, run: RunInfo, asked: int | None, stopped: Stopped = _never
) -> tuple[int, tuple[Tensor, float], Tokeniser, _Skipped]:
    """The step every frame of the map is turned to match, its map
    (`service.pca_points`), the run's tokeniser, and the later steps passed over
    because their files were missing or unreadable.

    With no step specified, try up to `REFERENCE_TRIES` saved steps, latest first.
    A reference can come from outside the thinned list of displayed frames. An
    explicitly requested reference is never replaced because earlier frames may
    already use it. Raises `bad_reference_step` for an unlisted explicit reference
    and `timeline_reference_unavailable` when the eligible files are gone or
    unreadable. Other load failures keep their original errors.
    """
    if asked is not None and asked not in run.steps_available:
        raise LabError(
            "bad_reference_step",
            f"The run {run.id} has no saved step {asked} to turn the map's frames to match.",
            "Send the reference_step of the timeline's first response, or none for the run's final step.",
        )
    candidates = [asked] if asked is not None else run.steps_available[-REFERENCE_TRIES:][::-1]
    skipped = _Skipped()
    for candidate in candidates:
        for step, adapter in _sweep(data_dir, run, [candidate], skipped, stopped):
            return step, pca_points(adapter.embedding_table()), adapter.tokeniser, skipped
    if asked is not None:
        why = "could not be read" if asked in skipped.unreadable else "was no longer available"
        message = f"The map's reference, step {asked} of run {run.id}, {why}."
    elif len(candidates) == 1:
        message = f"The last saved step ({_listed(candidates)}) of run {run.id} could not be opened as a map reference."
    else:
        message = (
            f"None of the last {len(candidates)} saved steps ({_listed(candidates)}) of run {run.id} "
            "could be opened as a map reference."
        )
    raise LabError(
        "timeline_reference_unavailable",
        message,
        "Read the map again to choose a reference from the available steps.",
        status=404,
    )


def _listed(steps: list[int]) -> str:
    """Steps as a person reads them: "step 30" or "steps 30, 25 and 20"."""
    if len(steps) == 1:
        return f"step {steps[0]}"
    return f"steps {', '.join(map(str, steps[:-1]))} and {steps[-1]}"


def vocab_map(
    data_dir: Path,
    run_id: str,
    steps: list[int] | None = None,
    reference_step: int | None = None,
    stopped: Stopped = _never,
) -> dict:
    """The vocabulary map at each step asked for, each frame turned to match one
    reference step: the run's final step, unless `reference_step` names another.

    Each frame is that step's embedding table projected onto its own first two
    principal directions, exactly as Explore's vocabulary map (`service.pca_points`).
    Then the whole frame is rotated, or reflected, to lie as close as it can to the
    reference step's map (`align`, over every token's point). It is never scaled: when
    the points spread out or draw together, the embeddings did. Aligning to one fixed
    frame, rather than each frame to the one before, means a frame's points do not
    depend on which other steps were fetched with it, so the screen can fetch the
    timeline in pieces and still get the same coordinates; and the reference frame is
    left as it is, so it is Explore's own map of that step. It costs one more step
    opened per request.

    A run still training saves new steps between pieces, which would move its final
    step: the screen should send back the `reference_step` of its first response with
    every later piece, so every frame is turned to match the same one.

    Turning only makes sense between two pictures of the same kind. Early in a run the
    embeddings are near their random start, and their two widest directions span a
    different plane of the C-dimensional space from the final map's, so the best turn
    still leaves them far from it: `fit[k]` says how far, as |X R - Ref|^2 / |Ref|^2 over
    every token (0 for a perfect match, about 1 or more for a frame with nothing in
    common with the reference; None when the reference has no spread at all, so there
    is nothing to fit). A frame with a large `fit` is placed as well as it can be,
    which means little.

    Returns `{"steps", "frames", "explained", "fit", "tokens", "shown", "of",
    "chosen_by", "reference_step", "all_steps", "missing", "unreadable"}`: `frames[k]`
    is `[{"id", "x", "y"}]` for the tokens in `tokens` at `steps[k]`; `explained[k]` is
    the fraction of that step's embeddings' spread its two axes show together (per axis
    would mean nothing once the frame is turned); `shown` of the vocabulary's `of`
    tokens are drawn, chosen by `chosen_by` (see `shown_ids`). If the final step cannot
    be opened, the first readable candidate among the latest eligible steps is the
    reference, and `reference_step` says which.

    Raises `bad_steps`, `bad_reference_step`, `ability_unavailable`,
    `timeline_reference_unavailable` when no reference could be opened, and
    `checkpoint_not_found` when no frame could be opened (see `_reference`).
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    reference_step, reference_map, tokeniser, passed_over = _reference(data_dir, run, reference_step, stopped)
    skipped = _Skipped()
    # The reference and any later candidates have already been tried.
    skipped.missing.extend(step for step in passed_over.missing if step in chosen)
    skipped.unreadable.extend(step for step in passed_over.unreadable if step in chosen)
    # Every point of each step (V, 2) is small, so all are kept and turned at the end.
    found: dict[int, tuple[Tensor, float]] = {reference_step: reference_map}
    to_load = [step for step in chosen if step != reference_step and step not in passed_over.missing]
    for step, adapter in _sweep(data_dir, run, to_load, skipped, stopped):
        found[step] = pca_points(adapter.embedding_table())
        del adapter  # before the next is loaded: one model at a time
    answered = [step for step in chosen if step in found]
    if not answered:
        raise _nothing_opened(run_id, skipped)
    missing = sorted(skipped.missing)
    unreadable = sorted(skipped.unreadable)
    reference = reference_map[0].double()  # (V, 2)
    vocab_size = reference.shape[0]
    shown, chosen_by = shown_ids(vocab_size)
    reference_size = float(reference.square().sum())
    frames, fits = [], []
    for step in answered:
        points = found[step][0].double()  # (V, 2)
        # The reference is left exactly as Explore draws it.
        turned = points if step == reference_step else align(points, reference)  # (V, 2)
        residual = float((turned - reference).square().sum())
        # A reference with no spread (every token at one point) has nothing to fit.
        fits.append(round(residual / reference_size, DECIMALS) if reference_size > 0 else None)
        rounded = torch.round(turned[shown], decimals=DECIMALS).tolist()  # (shown, 2)
        frames.append([{"id": id, "x": x, "y": y} for id, (x, y) in zip(shown, rounded, strict=True)])
    return {
        "steps": answered,
        "frames": frames,
        "explained": [round(found[step][1], DECIMALS) for step in answered],
        "fit": fits,
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in shown],
        "shown": len(shown),
        "of": vocab_size,
        "chosen_by": chosen_by,
        "reference_step": reference_step,
        "all_steps": covered,
        "missing": missing,
        "unreadable": unreadable,
    }


def surprise(
    data_dir: Path,
    run_id: str,
    text: str | None,
    ids: list[int] | None,
    steps: list[int] | None = None,
    stopped: Stopped = _never,
) -> dict:
    """How surprised the model is by each token of a passage, at each step asked for.

    Each step scores the passage as Explore's Surprise does (`surprise.surprise`).
    Returns `{"tokens", "unknown", "uniform_loss", "mean_loss", "losses", "steps",
    "all_steps", "missing", "unreadable"}`: `losses[k]` has each token's loss at
    `steps[k]` (None for the first token, which nothing came before), and
    `mean_loss[k]` their mean.

    Raises `text_too_long` past `MAX_SURPRISE_TOKENS` tokens (the passage is read once
    for every step; ids are counted before any checkpoint is opened), `bad_steps`,
    `ability_unavailable` (for the timeline or for surprise), the prompt's errors, and
    `checkpoint_not_found` when no step could be opened.
    """
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    if ids is not None and len(ids) > MAX_SURPRISE_TOKENS:
        raise _too_long(len(ids))
    skipped = _Skipped()
    answered, losses, means = [], [], []
    passage = None
    for step, adapter in _sweep(data_dir, run, chosen, skipped, stopped):
        require_ability(adapter, "surprise")
        if passage is None:
            passage = prompt_ids(adapter.tokeniser, adapter.describe()["vocab_size"], text, ids)
            if len(passage) > MAX_SURPRISE_TOKENS:
                raise _too_long(len(passage))
            tokeniser = adapter.tokeniser
            vocab_size = adapter.describe()["vocab_size"]
        scored = scoring.surprise(adapter, passage)
        del adapter  # before the next is loaded: one model at a time
        mean = scoring.mean_loss(scored)
        answered.append(step)
        losses.append([None if token["loss"] is None else round(token["loss"], DECIMALS) for token in scored])
        means.append(None if mean is None else round(mean, DECIMALS))
    if passage is None:
        raise _nothing_opened(run_id, skipped)
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in passage],
        "unknown": [index for index, id in enumerate(passage) if id == tokeniser.unknown_id],
        "uniform_loss": round(math.log(vocab_size), DECIMALS),
        "mean_loss": means,
        "losses": losses,
        "steps": answered,
        "all_steps": covered,
        "missing": skipped.missing,
        "unreadable": skipped.unreadable,
    }


CHANCE_CANDIDATES = 5  # the candidates chosen when none are given: the likeliest at the first step answered
MAX_CHANCE_CANDIDATES = 8


def chances(
    data_dir: Path,
    run_id: str,
    text: str | None,
    ids: list[int] | None,
    position: int | None,
    candidates: list[int] | None,
    steps: list[int] | None = None,
    stopped: Stopped = _never,
) -> dict:
    """The next-token chances of the same candidate ids for one prompt, at each step asked for.

    The prompt is read as the attention timeline reads it. At each step the scores at
    `position` (None: the last token) go through a softmax over the whole vocabulary,
    as Explore's odds do, and only then are the candidates' chances picked out, so
    `others[k]` is every other id's share at `steps[k]`, not zero. With no
    `candidates`, the likeliest `CHANCE_CANDIDATES` at the first step answered are
    used; send those back with later steps to keep the same ids. Returns `{"tokens",
    "position", "truncated", "unknown", "candidates", "candidate_tokens", "chances",
    "others", "steps", "all_steps", "missing", "unreadable"}`.

    Raises `bad_candidates`, `bad_steps`, the prompt's errors and `checkpoint_not_found`.
    """
    if candidates is not None and not 0 < len(candidates) <= MAX_CHANCE_CANDIDATES:
        raise LabError("bad_candidates", f"Ask for between 1 and {MAX_CHANCE_CANDIDATES} candidate ids.",
                       "Send the candidates the first answer chose.")
    if candidates is not None and len(set(candidates)) != len(candidates):
        # A repeated id would be counted twice in `others`, and listed twice.
        raise LabError("bad_candidates", "Name each candidate id once.", "Send the candidates the first answer chose.")
    run, covered, chosen = _timeline(data_dir, run_id, steps)
    skipped = _Skipped()
    answered, rows, others = [], [], []
    prompt = None
    for step, adapter in _sweep(data_dir, run, chosen, skipped, stopped):
        if prompt is None:
            prompt = resolve_prompt(adapter, text, ids, position)
            tokeniser = adapter.tokeniser
            vocab_size = adapter.describe()["vocab_size"]
            if candidates is not None and any(not 0 <= id < vocab_size for id in candidates):
                raise LabError("bad_candidates", f"Every candidate must be a token id from 0 to {vocab_size - 1}.",
                               "Send the candidates the first answer chose.")
        prompt_tokens, _, at = prompt
        logits = adapter.forward(prompt_tokens, set())["logits"][at].float()  # (V,)
        del adapter  # before the next is loaded: one model at a time
        probs = torch.softmax(logits, dim=-1)  # over the whole vocabulary, before any slicing
        if candidates is None:
            candidates = torch.topk(probs, min(CHANCE_CANDIDATES, vocab_size)).indices.tolist()
        picked = probs[candidates]
        answered.append(step)
        rows.append([round(float(value), DECIMALS) for value in picked])
        others.append(round(max(0.0, 1.0 - float(picked.sum())), DECIMALS))
    if prompt is None:
        raise _nothing_opened(run_id, skipped)
    prompt_tokens, truncated, at = prompt
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in prompt_tokens],
        "position": at,
        "truncated": truncated,
        "unknown": [index for index, id in enumerate(prompt_tokens) if id == tokeniser.unknown_id],
        "candidates": candidates,
        "candidate_tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in candidates],
        "chances": rows,
        "others": others,
        "steps": answered,
        "all_steps": covered,
        "missing": skipped.missing,
        "unreadable": skipped.unreadable,
    }


def _too_long(tokens: int) -> LabError:
    return LabError(
        "text_too_long",
        f"The passage is {tokens:,} tokens; the timeline reads at most {MAX_SURPRISE_TOKENS}, "
        "since it reads the passage once for every step.",
        "Choose a shorter passage.",
    )
