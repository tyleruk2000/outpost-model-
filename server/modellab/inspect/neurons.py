"""Neurons: what one MLP neuron responds to.

Each block's MLP widens every token's vector from C numbers to 4C, bends each of
those through GELU, and narrows them back (`model/gpt.py`, `MLP`). Each of the 4C
numbers after GELU is one *neuron*'s activation: how strongly it fires for this token,
here. Neuron n of a layer then adds its activation times column n of the MLP's output
projection (`proj.weight[:, n]`, (C,)) to the residual stream.

To ask "what does this neuron respond to?", the lab builds an *index* of one
checkpoint: it reads a fixed sample of the run's own training text and keeps, for every
neuron of every layer,

- the `TOP_EXAMPLES` passages that make it fire most: each a window of the text, the
  position of its strongest token, and its activation at every position of the window
  (at most one example per window, so the examples are different passages);
- its *firing rate*: the fraction of every position read where its activation is
  above 0.

Why "above 0". GELU(x) = x * Φ(x), Φ being the standard normal distribution function.
It is positive exactly when x is, zero at 0, and slightly negative (never below about
-0.17) for every negative x. So "activation > 0" is exactly "the neuron's input is
positive": the neuron is on the rising side of its bend. Any higher threshold would be
a choice of ours, not the model's. A neuron that is not firing is not quite silent: it
adds a small negative multiple of its output weights to the stream.

The sample is `MAX_WINDOWS` (2,000) windows of the model's context length (at most
`PASSAGE_TOKENS`, 256), drawn with a fixed seed from the training split cut into
windows that do not overlap, so the same checkpoint always gives the same index; a text
with fewer windows gives all of them, and the status says how many. A Medium model
(6 layers of 1,152 neurons, context 256) reads all 2,000 in about 60 seconds (65
tokens) to 67 seconds (4,096) on two PyTorch threads of a 4-core CPU, and its index is
about 46 MB. A bigger model reads fewer (`window_cap`), so that no build does much more
work than a Medium model's.

The build runs on a background thread, one at a time across the lab: the work is
PyTorch's, which lets go of Python's lock while it computes, so requests and a training
run carry on, and it pauses briefly between batches to let them. The best examples are
kept as it goes (a streaming top-k): the activations of all 2,000 windows are never
held at once. It is stored at `runs/<id>/neurons/step_<N>.pt`, written under a
temporary name and renamed into place, with a header saying which version of this
code built it; an index from another version counts as not built.

What the neuron does when it fires, its "raises" and "lowers", is read from the weights
alone: its output column through the final norm's weight and the unembedding gives,
for every token, how much one unit of its activation adds to that token's score. That
is its *direct* effect, as attribution counts direct effects (`inspect/attribution.py`):
what later layers do with what it wrote is left out, and the final norm's division by
the stream's spread is held at 1 (it is positive, so it changes the sizes, not the
order). In a model this small most neurons do not have a tidy meaning: a neuron often
fires for several unrelated things, and the screen says so.
"""

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import Tensor

from modellab.datasets.store import get_dataset, load_split
from modellab.errors import LabError
from modellab.inspect.service import DECIMALS, DEVICE, resolve_prompt
from modellab.kinds.base import ComponentAdapter, ModelAdapter, require_ability
from modellab.kinds.registry import load_adapter
from modellab.tokenisers.base import Token
from modellab.tokenisers.store import Publisher, get_tokeniser
from modellab.training.runs import RunInfo, RunStore

logger = logging.getLogger(__name__)

MAX_WINDOWS = 2_000  # the most windows of the training text an index reads
# The longest window read. Each example keeps its whole window, so this bounds the
# index too: it grows with layers x neurons x 12 examples x window length.
PASSAGE_TOKENS = 256
# How much reading one build may do, in parameter-tokens (each token read costs about
# one multiply-add per parameter): 2,000 windows of 256 tokens on a 9-million-parameter
# model, a little more than a Medium shape with the largest vocabulary (8,192 tokens,
# 8.4 million), so about 85 seconds by the measurements in the module docstring.
# Medium shapes with any vocabulary the lab trains read all 2,000.
WORK_BUDGET = 2_000 * 256 * 9_000_000
MIN_WINDOWS = 100  # however big the model: fewer would leave too little to choose from
TOP_EXAMPLES = 12  # the passages kept for each neuron
EFFECT_TOKENS = 10  # the tokens listed as raised and as lowered
ACTIVE_SHOWN = 20  # the neurons listed as most active at one token
# How many windows go through the model at once: enough for the matrix products to work
# on a batch, few enough that each batch is quick to stop between and holds little.
BATCH = 8
SEED = 0  # which windows are drawn: fixed, so an index can be built again the same
INDEX_VERSION = 1  # raised when what an index holds changes, so older ones are rebuilt
# The pause between batches, which lets a training run and requests have the CPU.
PAUSE_SECONDS = 0.005

EFFECT_NOTE = (
    "The neuron's direct effect on the scores when it fires: its output weights passed "
    "through the final norm's weight and the unembedding, per unit of activation. What "
    "later layers do with what it writes is left out, and so is the final norm's division "
    "by the stream's spread, which changes the sizes but not the order."
)


class BuildStopped(Exception):
    """A scan stopped between batches because it was asked to."""


# The scan


def sample_windows(ids: Tensor, block_size: int, cap: int, seed: int) -> Tensor:
    """Up to `cap` windows of the token ids `ids` (N,), each `block_size` long (or the
    whole text, if it is shorter): (W, T).

    The text is cut into windows that do not overlap (a last part shorter than a window
    is left out), and `cap` of them are drawn at random with `seed`, then put back in
    reading order. All of them if there are no more than `cap`.
    """
    T = min(block_size, len(ids))
    count = len(ids) // T  # whole windows in the text
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(count, generator=generator)[:cap].sort().values  # (W,)
    starts = chosen * T  # (W,)
    return ids[starts[:, None] + torch.arange(T)]  # (W, T)


def _activations(adapter: ComponentAdapter, batch: Tensor) -> Tensor:
    """The MLP activations (B, L, T, M) of each window of `batch` (B, T): in one call
    where the adapter can take a batch, else one window at a time."""
    batched = getattr(adapter, "mlp_activations_batch", None)
    if callable(batched):
        return batched(batch)
    return torch.stack([adapter.mlp_activations(row.tolist()) for row in batch])


def scan(
    adapter: ModelAdapter,
    windows: Tensor,
    top: int = TOP_EXAMPLES,
    batch: int = BATCH,
    on_batch: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Read every window of `windows` (W, T) through the model and keep, for each of
    its L layers' M neurons, the `top` windows where it fires most, and how often it
    fires.

    Returns `{"values" (L, M, top), "window" (L, M, top), "position" (L, M, top),
    "rows" (L, M, top, T), "fires" (L, M), "tokens"}`: for each neuron its `top` highest
    activations, best first, each the highest in its window (so one per window), with
    the window's index into `windows`, the position in it, and the neuron's activation
    at every position of it (float16, to keep the index small); `fires` counts the
    positions where it was above 0, out of `tokens`, every position read. With fewer
    than `top` windows, the rest have window -1 and value minus infinity.

    `on_batch(done)` is called after each batch with how many windows are done;
    `should_stop()` is asked before each, and raises `BuildStopped` when it is true.
    Raises `ability_unavailable` for a model without neurons to show.
    """
    adapter = require_ability(adapter, "neurons")
    W, T = windows.shape
    L = adapter.describe()["n_layer"]
    K = top
    # Filled at the first batch, once the number of neurons M is known. For each neuron
    # the best K so far, best first: `values`, `window`, `position` (L, M, K). The rows
    # of activations are the bulk, so they are not moved as the order changes: each
    # entry's row lives in one of K places in `pool` (L, M, K, T), `slot` (L, M, K)
    # says which, and only the rows of entries that come in are written.
    values = window = position = slot = pool = fires = None
    for first in range(0, W, batch):
        if should_stop is not None and should_stop():
            raise BuildStopped
        chunk = windows[first : first + batch]  # (B, T)
        B = chunk.shape[0]
        acts = _activations(adapter, chunk).float()  # (B, L, T, M)
        if values is None:
            M = acts.shape[-1]
            values = torch.full((L, M, K), float("-inf"))  # empty places lose to anything
            window = torch.full((L, M, K), -1, dtype=torch.long)
            position = torch.zeros((L, M, K), dtype=torch.long)
            slot = torch.arange(K).expand(L, M, K).clone()
            pool = torch.zeros((L, M, K, T), dtype=torch.float16)
            fires = torch.zeros((L, M), dtype=torch.long)
        # Counted along T first, in int32: several times faster than one sum over both.
        fires += (acts > 0).sum(dim=2, dtype=torch.int32).sum(dim=0)  # (L, M)
        # Each window offers one candidate per neuron: its strongest position.
        peak, where = acts.max(dim=2)  # (B, L, M) each
        peak, where = peak.permute(1, 2, 0), where.permute(1, 2, 0)  # (L, M, B) each
        offered = torch.arange(first, first + B).expand(L, M, B)  # (L, M, B): which window
        # The best K of the K kept and the B offered; `keep` says which of the K + B
        # candidates fills each place (below K: one kept; from K on: one offered).
        values, keep = torch.cat([values, peak], dim=2).topk(K, dim=2)  # (L, M, K) each
        window = torch.cat([window, offered], dim=2).gather(2, keep)  # (L, M, K)
        position = torch.cat([position, where], dim=2).gather(2, keep)  # (L, M, K)
        # Each entry that comes in takes the place in the pool of one it pushed out.
        # Both are listed neuron by neuron (boolean indexing reads in order), and a
        # neuron gains as many entries as it loses, so the i-th to come in and the i-th
        # place freed belong to the same neuron.
        still_kept = torch.zeros(L, M, K + B, dtype=torch.bool).scatter_(2, keep, True)[..., :K]  # (L, M, K)
        freed = slot[~still_kept]  # (n,): the places of the entries pushed out
        slot = torch.cat([slot, slot.new_full((L, M, B), -1)], dim=2).gather(2, keep)  # (L, M, K)
        incoming = keep >= K  # (L, M, K): the places now held by an offered window
        slot[incoming] = freed
        layer, unit, _ = incoming.nonzero(as_tuple=True)  # (n,) each
        b = keep[incoming] - K  # (n,): which window of this batch
        pool[layer, unit, slot[incoming]] = acts[b, layer, :, unit].half()  # (n, T) rows written
        if on_batch is not None:
            on_batch(first + B)
    rows = pool.gather(2, slot[..., None].expand(-1, -1, -1, T))  # (L, M, K, T): best first
    return {
        "values": values,  # (L, M, top)
        "window": window,  # (L, M, top)
        "position": position,  # (L, M, top)
        "rows": rows,  # (L, M, top, T), float16
        "fires": fires,  # (L, M)
        "tokens": W * T,
    }


# One build at a time


@dataclass
class _Build:
    """The build in progress: whose, how far it has got, and how to stop it."""

    data_dir: Path
    run_id: str
    step: int
    stop: threading.Event = field(default_factory=threading.Event)
    done: int = 0  # windows read so far
    total: int = 0  # windows to read, once the text has been sampled
    thread: threading.Thread | None = None

    def is_for(self, data_dir: Path, run_id: str, step: int) -> bool:
        return (self.data_dir, self.run_id, self.step) == (Path(data_dir), run_id, step)


_lock = threading.Lock()
_current: _Build | None = None
# Why the last build of a step failed, by (data_dir, run_id, step), for its status to
# say; forgotten when it is built again. Lost at a restart, like the build itself.
_failures: dict[tuple[Path, str, int], dict] = {}


def building() -> bool:
    """Whether an index is being built now, for any run."""
    with _lock:
        return _current is not None


def _resolve(store: RunStore, run_id: str, step: int | None) -> tuple[RunInfo, int]:
    """The run and the step meant: `step`, or the latest checkpoint or snapshot if None.
    Raises `run_not_found` or `checkpoint_not_found`, as Explore's loader does."""
    run = store.get(run_id, measure=False)
    if step is None and run.steps_available:
        step = run.steps_available[-1]
    if step is None or step not in run.steps_available:
        raise LabError(
            "checkpoint_not_found",
            f"The run {run_id} has no checkpoint or snapshot at step {step}."
            if step is not None
            else f"The run {run_id} has no checkpoints yet.",
            "Choose one of the run's saved checkpoints.",
            status=404,
        )
    return run, step


def _read_index(store: RunStore, run_id: str, step: int) -> dict | None:
    """The index of `run_id` at `step`, or None if there is none built by this version
    of the lab. Mapped from the file rather than read whole: a Medium model's is tens
    of megabytes, and a request needs one neuron of it."""
    path = store.neurons_path(run_id, step)
    if not path.is_file():
        return None
    try:
        index = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # cut short or damaged: as good as not built
        logger.warning("The neuron index %s cannot be read", path, exc_info=True)
        return None
    if not isinstance(index, dict) or index.get("header", {}).get("version") != INDEX_VERSION:
        return None
    return index


def status(data_dir: Path, run_id: str, step: int | None) -> dict:
    """Where the index of `run_id` at `step` (None for the latest) has got to:
    `{"state": "none" | "building" | "ready", "done", "total", "windows", "error"}`,
    `done` and `total` counting windows of the training text, `windows` how many the
    index reads (fewer than `MAX_WINDOWS` for a short text), `error` why the last
    build of it failed, if it did. Raises `run_not_found` or `checkpoint_not_found`."""
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    with _lock:
        job = _current if _current is not None and _current.is_for(data_dir, run_id, step) else None
        if job is not None:
            return {"state": "building", "done": job.done, "total": job.total, "windows": job.total, "error": None}
    index = _read_index(store, run_id, step)
    if index is not None:
        windows = index["header"]["windows"]
        return {"state": "ready", "done": windows, "total": windows, "windows": windows, "error": None}
    return {"state": "none", "done": 0, "total": 0, "windows": 0, "error": _failures.get((Path(data_dir), run_id, step))}


def _text_missing(message: str) -> LabError:
    return LabError(
        "training_text_missing",
        message,
        "An index can be built only for a run whose dataset and tokeniser are still in the lab.",
        status=409,
    )


def _check_training_text(data_dir: Path, run: RunInfo) -> str:
    """The id of the dataset `run` trained on, if it and the run's tokeniser are still
    here to read its training text with; raises `training_text_missing` otherwise."""
    dataset_id, tokeniser_id = run.config.get("dataset_id"), run.config.get("tokeniser_id")
    if dataset_id is None or tokeniser_id is None:
        raise _text_missing(
            f"The run {run.id} did not train on one of the lab's datasets, so there is no "
            "training text to look for what its neurons respond to."
        )
    try:
        get_dataset(data_dir, dataset_id)
    except LabError as error:
        if error.code != "dataset_not_found":
            raise
        raise _text_missing(
            f"The dataset {dataset_id} that run {run.id} trained on has been deleted, so there is "
            "no training text to look for what its neurons respond to."
        ) from error
    try:
        get_tokeniser(data_dir, tokeniser_id)
    except LabError as error:
        if error.code != "tokeniser_not_found":
            raise
        raise _text_missing(
            f"The tokeniser {tokeniser_id} that run {run.id} trained with has been deleted, so its "
            "training text cannot be cut into the tokens the model read."
        ) from error
    return dataset_id


def _refuse_busy(job: _Build) -> LabError:
    return LabError(
        "neurons_building",
        f"The neuron index of run {job.run_id} at step {job.step} is being built, and the lab "
        "builds one at a time.",
        "Wait for it to finish (it shows its progress), then build this one.",
        status=409,
    )


def build(data_dir: Path, bus: Publisher, run_id: str, step: int | None) -> dict:
    """Start building the index of `run_id` at `step` (None for the latest) in the
    background, and return its status (see `status`).

    One that is ready is not built again, and asking again for the build in progress
    answers with its status. Progress is published as `neurons.progress` events
    (`{"run_id", "step", "done", "total"}`), then `neurons.ready` or `neurons.failed`
    (with `error`). Raises `neurons_building` while another index is being built,
    `training_text_missing` for a run whose dataset or tokeniser is gone,
    `ability_unavailable` for a model without MLPs, and the errors of `load_adapter`.
    """
    global _current
    data_dir = Path(data_dir)
    store = RunStore(data_dir)
    run, step = _resolve(store, run_id, step)
    with _lock:
        job = _current
    # The quick answers first, before the model is loaded.
    if job is not None and not job.is_for(data_dir, run_id, step):
        raise _refuse_busy(job)
    if job is not None or _read_index(store, run_id, step) is not None:
        return status(data_dir, run_id, step)
    dataset_id = _check_training_text(data_dir, run)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE), "neurons")
    with _lock:
        # Checked again: another request may have started a build while this one loaded.
        if _current is not None:
            if not _current.is_for(data_dir, run_id, step):
                raise _refuse_busy(_current)
            job = None
        else:
            job = _current = _Build(data_dir=data_dir, run_id=run_id, step=step)
            _failures.pop((data_dir, run_id, step), None)
            job.thread = threading.Thread(
                target=_run, args=(job, adapter, bus, dataset_id), name=f"neurons-{run_id}-{step}", daemon=True
            )
            job.thread.start()
    return status(data_dir, run_id, step)


def _step_exists(store: RunStore, job: _Build) -> bool:
    """Whether the run still has the step being built (not deleted meanwhile)."""
    try:
        return job.step in store.get(job.run_id, measure=False).steps_available
    except LabError:
        return False


def _gone(job: _Build) -> LabError:
    return LabError(
        "checkpoint_not_found",
        f"The checkpoint of run {job.run_id} at step {job.step} was removed while its neuron index was being built.",
        "Choose one of the run's saved checkpoints.",
        status=404,
    )


def window_length(arch: dict) -> int:
    """How long each window read for a model shaped like `arch` is: its context, at
    most `PASSAGE_TOKENS`."""
    return min(arch["block_size"], PASSAGE_TOKENS)


def window_cap(arch: dict) -> int:
    """How many windows an index of a model shaped like `arch` reads at most:
    `WORK_BUDGET` / (window length x parameters), between `MIN_WINDOWS` and
    `MAX_WINDOWS`. Every preset gets `MAX_WINDOWS`; the largest model the settings
    allow (12 layers 1,024 wide, about 160 million parameters) gets about 110."""
    affordable = WORK_BUDGET // (window_length(arch) * max(1, arch["parameters"]))
    return max(MIN_WINDOWS, min(MAX_WINDOWS, affordable))


def _save(store: RunStore, job: _Build, windows: Tensor, index: dict) -> None:
    """Write the index under a temporary name, then rename it into place."""
    path = store.neurons_path(job.run_id, job.step)  # raises run_not_found if it went
    # Not `parents=True`: a run folder deleted meanwhile must not be made again.
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    W, T = windows.shape
    header = {
        "step": job.step,
        "windows": W,
        "tokens": index["tokens"],
        "seed": SEED,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": INDEX_VERSION,
        "block_size": T,
        "top": index["values"].shape[-1],
    }
    try:
        torch.save(
            {
                "header": header,
                "window_ids": windows.to(torch.int32),  # (W, T): each window's tokens, once
                "values": index["values"],  # (L, M, top)
                "window": index["window"].to(torch.int32),  # (L, M, top)
                "position": index["position"].to(torch.int32),  # (L, M, top)
                "rows": index["rows"],  # (L, M, top, T), float16
                "fires": index["fires"],  # (L, M)
            },
            temporary,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _error_info(error: LabError) -> dict:
    return {"code": error.code, "message": error.message, "hint": error.hint}


def _run(job: _Build, adapter: ComponentAdapter, bus: Publisher, dataset_id: str) -> None:
    """Build `job`'s index: runs on its own thread. However it ends, the build is over
    afterwards, and a failure is kept for the status to say (a stop is not a failure)."""
    global _current
    store = RunStore(job.data_dir)
    event = {"run_id": job.run_id, "step": job.step}
    try:
        text = load_split(job.data_dir, dataset_id, "train")
        ids = torch.tensor(adapter.tokeniser.encode(text), dtype=torch.long)  # (N,)
        if len(ids) == 0:
            raise _text_missing(f"The training text of run {job.run_id} is empty.")
        arch = adapter.describe()
        windows = sample_windows(ids, window_length(arch), window_cap(arch), SEED)  # (W, T)
        job.total = len(windows)
        bus.publish({"type": "neurons.progress", **event, "done": 0, "total": job.total})

        def on_batch(done: int) -> None:
            job.done = done
            bus.publish({"type": "neurons.progress", **event, "done": done, "total": job.total})
            time.sleep(PAUSE_SECONDS)  # let a training run and requests have the CPU

        def should_stop() -> bool:
            if job.stop.is_set():
                return True
            if not _step_exists(store, job):
                raise _gone(job)
            return False

        index = scan(adapter, windows, on_batch=on_batch, should_stop=should_stop)
        if not _step_exists(store, job):
            raise _gone(job)
        _save(store, job, windows, index)
        # Deleted while it was being written: what was written describes nothing.
        if not _step_exists(store, job):
            store.neurons_path(job.run_id, job.step).unlink(missing_ok=True)
            raise _gone(job)
        bus.publish({"type": "neurons.ready", **event, "windows": job.total})
    except BuildStopped:
        pass  # the lab is stopping; nothing was written, and nothing failed
    except Exception as caught:
        if isinstance(caught, LabError):
            error = _error_info(caught)
        else:
            logger.exception("Building the neuron index of run %s at step %s failed", job.run_id, job.step)
            error = {
                "code": "neurons_failed",
                "message": f"Building the neuron index failed ({type(caught).__name__}).",
                "hint": "Try building it again; if it fails again, the lab's log has the details.",
            }
        _failures[(job.data_dir, job.run_id, job.step)] = error
        try:
            bus.publish({"type": "neurons.failed", **event, "error": error})
        except Exception:
            logger.exception("Could not announce that a neuron index failed")
    finally:
        with _lock:
            if _current is job:
                _current = None


def stop_building(data_dir: Path, timeout: float = 2.0) -> None:
    """Stop the build working for `data_dir`, if there is one: the lab is stopping. It
    stops at the end of the batch it is in, without writing anything."""
    with _lock:
        job = _current if _current is not None and _current.data_dir == Path(data_dir) else None
    if job is None:
        return
    job.stop.set()
    if job.thread is not None:
        job.thread.join(timeout)


# Reading an index


def _bad_neuron(message: str, hint: str) -> LabError:
    return LabError("bad_neuron", message, hint)


def _check_layer(adapter: ComponentAdapter, layer: int) -> None:
    n_layer = adapter.describe()["n_layer"]
    if not 0 <= layer < n_layer:
        raise _bad_neuron(
            f"There is no layer {layer}; this model's layers are numbered 0 to {n_layer - 1}.",
            "Choose one of the model's layers.",
        )


def _not_built(run_id: str, step: int) -> LabError:
    return LabError(
        "neurons_not_built",
        f"The neuron index of run {run_id} at step {step} has not been built yet.",
        f"Build it first: it reads up to {MAX_WINDOWS:,} passages of the training text, "
        "which takes a while, and is kept for next time.",
        status=404,
    )


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _effects(adapter: ComponentAdapter, layer: int, neuron: int) -> tuple[list[dict], list[dict]]:
    """The `EFFECT_TOKENS` tokens whose scores one unit of the neuron's activation
    raises most and lowers most, directly: `([{"id", "text", "logit"}], [...])`, the
    largest change first in each."""
    readout = adapter.neuron_readout(layer)
    column = readout["output_weights"][:, neuron].float()  # (C,): what it adds per unit
    if readout["mean_removed"]:
        # The final norm takes away the mean of the stream, and so of each part of it.
        column = column - column.mean()
    # The norm's division by the stream's spread is held at 1 (see the module docstring).
    effect = readout["unembedding"].float() @ (column * readout["norm_weight"].float())  # (V,)
    k = min(EFFECT_TOKENS, effect.shape[0])
    tokeniser = adapter.tokeniser

    def listed(values: Tensor, ids: Tensor) -> list[dict]:
        return [
            {"id": int(id), "text": tokeniser.token_text(int(id)), "logit": _round(value)}
            for value, id in zip(values, ids, strict=True)
        ]

    up = effect.topk(k)
    down = effect.topk(k, largest=False)
    return listed(up.values, up.indices), listed(down.values, down.indices)


def neuron(data_dir: Path, run_id: str, step: int | None, layer: int, neuron: int) -> dict:
    """What neuron `neuron` of layer `layer` responds to, from the index of `run_id` at
    `step` (None for the latest): `{"layer", "neuron", "step", "firing_rate",
    "windows", "examples", "raises", "lowers", "effect_note"}`.

    Each example is `{"tokens": [Token], "position", "activation", "activations"}`: a
    window of the training text, the position where the neuron fired most in it, that
    activation, and its activation at every position of the window; best first.
    `raises` and `lowers` are the tokens whose scores it raises and lowers most, with
    `logit` the change per unit of activation (see the module docstring).

    Raises `bad_neuron` for a layer or neuron the model does not have,
    `neurons_not_built` before the index is built, `ability_unavailable` for a model
    without MLPs, and the errors of `load_adapter`.
    """
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE), "neurons")
    _check_layer(adapter, layer)
    width = adapter.neuron_readout(layer)["output_weights"].shape[1]
    if not 0 <= neuron < width:
        raise _bad_neuron(
            f"There is no neuron {neuron}; each layer's neurons are numbered 0 to {width - 1}.",
            "Choose one of the layer's neurons.",
        )
    index = _read_index(store, run_id, step)
    if index is None:
        raise _not_built(run_id, step)

    tokeniser = adapter.tokeniser
    examples = []
    for k in range(index["values"].shape[-1]):
        window = int(index["window"][layer, neuron, k])
        if window < 0:
            break  # fewer windows than examples: the rest are empty
        ids = index["window_ids"][window].tolist()
        examples.append({
            "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
            "position": int(index["position"][layer, neuron, k]),
            "activation": _round(index["values"][layer, neuron, k]),
            # In double precision first, so the rounding gives short numbers.
            "activations": torch.round(index["rows"][layer, neuron, k].double(), decimals=DECIMALS).tolist(),
        })
    raises, lowers = _effects(adapter, layer, neuron)
    header = index["header"]
    return {
        "layer": layer,
        "neuron": neuron,
        "step": step,
        "firing_rate": _round(int(index["fires"][layer, neuron]) / header["tokens"]),
        "windows": header["windows"],
        "examples": examples,
        "raises": raises,
        "lowers": lowers,
        "effect_note": EFFECT_NOTE,
    }


def active(
    data_dir: Path,
    run_id: str,
    step: int | None,
    text: str | None,
    ids: list[int] | None,
    position: int | None,
    layer: int,
) -> dict:
    """The `ACTIVE_SHOWN` neurons of layer `layer` that fire most at token `position`
    (None for the last) of a prompt, given as `text` or as token ids:
    `{"tokens", "position", "layer", "built", "neurons": [{"neuron", "activation",
    "firing_rate"}]}`, most active first.

    `firing_rate` is from the index, and None if it is not built (`built` False): a
    neuron active here but rare overall is the more telling. Raises `bad_neuron`, the
    errors of `resolve_prompt`, `ability_unavailable` and those of `load_adapter`.
    """
    if text == "" and ids is None:
        raise LabError("empty_prompt", "The prompt is empty.", "Type some text to run through the model.")
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE), "neurons")
    _check_layer(adapter, layer)
    ids, _, position = resolve_prompt(adapter, text, ids, position)
    acts = adapter.mlp_activations(ids)[layer, position]  # (M,)
    found = acts.topk(min(ACTIVE_SHOWN, acts.shape[0]))
    index = _read_index(store, run_id, step)
    rates = None
    if index is not None:
        rates = index["fires"][layer].double() / index["header"]["tokens"]  # (M,)
    tokeniser = adapter.tokeniser
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
        "position": position,
        "layer": layer,
        "step": step,
        "built": index is not None,
        "neurons": [
            {
                "neuron": int(unit),
                "activation": _round(value),
                "firing_rate": None if rates is None else _round(rates[unit]),
            }
            for value, unit in zip(found.values, found.indices, strict=True)
        ],
    }
