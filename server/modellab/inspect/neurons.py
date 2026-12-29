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

A simplified readout projects one unit of a neuron's output column onto the token
scores. With final layer norm it centres the column and applies the learned scale,
holding the positive divisor at one. Without that norm it projects the raw column.
This omits downstream computation, including any change to normalisation. Without
residual connections an earlier block has no direct additive path to the final stream.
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

from modellab.catalogue import owner as catalogue_owner
from modellab.datasets.encoded import EncodeStopped, token_source
from modellab.datasets.shards import TokenSource
from modellab.datasets.store import get_dataset
from modellab.errors import LabError
from modellab.inspect.service import DECIMALS, DEVICE, resolve_prompt
from modellab.kinds.base import ComponentAdapter, ModelAdapter, require_ability
from modellab.kinds.registry import load_adapter, on_forget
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
INDEX_VERSION = 3  # raised when what an index holds changes, so older ones are rebuilt
# The pause between batches, which lets a training run and requests have the CPU.
PAUSE_SECONDS = 0.005

class BuildStopped(Exception):
    """A scan stopped between batches because it was asked to."""


# The scan


def sample_windows(ids: Tensor | TokenSource, block_size: int, cap: int, seed: int,
                   should_stop: Callable[[], bool] | None = None) -> Tensor:
    """Up to `cap` windows of the token ids `ids` (N,), each `block_size` long (or the
    whole text, if it is shorter): (W, T). `ids` may be a tensor or the `TokenSource`
    reading them from their shards; only the windows chosen are read.

    The text is cut into windows that do not overlap (a last part shorter than a window
    is left out), and `cap` of them are drawn at random with `seed`, then put back in
    reading order. All of them if there are no more than `cap`.
    """
    T = min(block_size, len(ids))
    count = len(ids) // T  # whole windows in the text
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(count, generator=generator)[:cap].sort().values  # (W,)
    starts = chosen * T  # (W,)
    if not len(starts):
        return torch.zeros(0, T, dtype=torch.long)  # (0, T)
    windows = []
    for start in starts.tolist():
        if should_stop is not None and should_stop():
            raise BuildStopped
        windows.append(ids[start : start + T])
    return torch.stack(windows)  # (W, T)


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
    at every position of it (usually float16; widened on demand); `fires` counts the
    positions where it was above 0, out of `tokens`, every position read. With fewer
    than `top` windows, the rest have window -1 and value minus infinity.

    `on_batch(done)` is called after each batch with how many windows are done;
    `should_stop()` is asked before each, and raises `BuildStopped` when it is true.
    Raises `ability_unavailable` for a model without neurons to show and
    `model_not_finite` for activations that are not all finite.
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
        if not bool(torch.isfinite(acts).all()):
            raise _not_finite()  # a diverged model: NaN would win no comparison and break the file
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
        incoming_rows = acts[b, layer, :, unit]  # (n, T), including positions away from the peak
        if pool.dtype == torch.float16 and bool((incoming_rows.abs() > torch.finfo(torch.float16).max).any()):
            # Preserve the finite value. Earlier rows may already have half-precision rounding.
            pool = pool.float()
        pool[layer, unit, slot[incoming]] = incoming_rows.to(pool.dtype)
        if on_batch is not None:
            on_batch(first + B)
    rows = pool.gather(2, slot[..., None].expand(-1, -1, -1, T))  # (L, M, K, T): best first
    return {
        "values": values,  # (L, M, top)
        "window": window,  # (L, M, top)
        "position": position,  # (L, M, top)
        "rows": rows,  # (L, M, top, T), float16 or float32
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
    bus: Publisher
    # The checkpoint or snapshot file the model was loaded from, as (path, inode,
    # file times and device): a step deleted and saved again meanwhile is another file.
    identity: tuple | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    published: bool = False  # guarded by _lock together with the final atomic rename
    # "preparing" while the training text is made into token ids (`done` and `total` in
    # characters), then "scanning" (in windows).
    phase: str = "preparing"
    done: int = 0
    total: int = 0
    windows: int = 0  # windows to read, once the text has been sampled
    context: int = 0  # the model's context length
    thread: threading.Thread | None = None

    def is_for(self, data_dir: Path, run_id: str, step: int) -> bool:
        return (self.data_dir, self.run_id, self.step) == (Path(data_dir), run_id, step)


_lock = threading.Lock()
_current: _Build | None = None
# How long a request to build waits for the last build's worker to go, once that
# build's index is saved and all the worker has left is to announce it.
FINISHING_SECONDS = 5.0


@dataclass
class _Failure:
    """A build error belonging to one application and one version of its weights."""

    bus: Publisher
    identity: tuple
    error: dict


_failures: dict[tuple[Path, str, int], _Failure] = {}


def _forget_run_failures(run_id: str) -> None:
    """A removed or rewritten run no longer owns its old build errors."""
    with _lock:
        for key in list(_failures):
            if key[1] == run_id:
                del _failures[key]


on_forget(_forget_run_failures)


def current_build(data_dir: Path) -> _Build | None:
    """The index being built now if it is one of `data_dir`'s runs, else None."""
    with _lock:
        job = _current
        return job if job is not None and job.data_dir == data_dir else None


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


def _window_fields(header: dict | None) -> dict:
    """What the index read of each passage: `window_tokens`, the model's `context`, and
    `window_note`, a sentence when the windows were shorter than the context."""
    if header is None:
        return {"window_tokens": None, "context": None, "window_note": None}
    T, context = header["block_size"], header["context"]
    note = None
    if T < context:
        note = (
            f"The model reads up to {context:,} tokens, but each passage here is {T:,}: positions "
            f"beyond the first {T:,} of a window were not read, so what a neuron does with a longer "
            "context is not shown."
        )
    return {"window_tokens": T, "context": context, "window_note": note}


def status(data_dir: Path, run_id: str, step: int | None, *, bus: Publisher | None = None) -> dict:
    """Where the index of `run_id` at `step` (None for the latest) has got to:
    `{"state": "none" | "building" | "stopping" | "ready", "phase", "done", "total", "windows",
    "error", "window_tokens", "context", "window_note"}`.

    While building, `phase` is "preparing" (the training text being made into token
    ids; `done` and `total` count characters) or "scanning" (`done` and `total` count
    windows); otherwise None. `windows` is how many the index reads (fewer than
    `MAX_WINDOWS` for a short text or a big model), `error` why the last build of it
    failed, if it did; the window fields are those of `_window_fields` once it is
    ready. Raises `run_not_found` or `checkpoint_not_found`."""
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    key = (Path(data_dir), run_id, step)
    with _lock:
        job = _current if _current is not None and _current.is_for(data_dir, run_id, step) else None
        if job is not None and not job.published:
            return {
                "state": "stopping" if job.stop.is_set() else "building", "phase": job.phase, "done": job.done, "total": job.total,
                "windows": job.windows, "error": None, **_window_fields(None),
            }
        observed = _failures.get(key)
    index = _read_index(store, run_id, step)
    if index is not None:
        windows = index["header"]["windows"]
        return {
            "state": "ready", "phase": None, "done": windows, "total": windows, "windows": windows,
            "error": None, **_window_fields(index["header"]),
        }
    error = None
    if observed is not None:
        identity = _file_identity(store, run_id, step)
        with _lock:
            failure = _failures.get(key)
            if failure is not None and failure.identity == identity:
                if bus is None or failure.bus is bus:
                    error = failure.error
            elif failure is observed:
                del _failures[key]
    return {
        "state": "none", "phase": None, "done": 0, "total": 0, "windows": 0,
        "error": error, **_window_fields(None),
    }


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
    `ability_unavailable` for a model without MLPs, `model_not_finite` for one whose
    weights are not all finite (a run that diverged), and the errors of `load_adapter`.
    """
    global _current
    data_dir = Path(data_dir)
    store = RunStore(data_dir)
    run, step = _resolve(store, run_id, step)
    with _lock:
        job = _current
    if job is not None and job.published and not job.is_for(data_dir, run_id, step) and job.thread is not None:
        # That index is saved and already shows as ready; its worker has only its
        # announcement left. Wait for it rather than refuse as "being built".
        # No lock is held here.
        job.thread.join(FINISHING_SECONDS)
        with _lock:
            job = _current
    # The quick answers first, before the model is loaded.
    if job is not None and not job.is_for(data_dir, run_id, step):
        raise _refuse_busy(job)
    if job is not None or _read_index(store, run_id, step) is not None:
        return status(data_dir, run_id, step, bus=bus)
    dataset_id = _check_training_text(data_dir, run)
    # Before the model is loaded: if the file changes after this, the build notices.
    identity = _file_identity(store, run_id, step)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True), "neurons")
    _check_finite(adapter)
    with _lock:
        # Checked again: another request may have started a build while this one
        # loaded, or finished one.
        if _current is not None:
            if not _current.is_for(data_dir, run_id, step):
                raise _refuse_busy(_current)
        elif _read_index(store, run_id, step) is None:
            job = _Build(data_dir=data_dir, run_id=run_id, step=step, identity=identity, bus=bus)
            _failures.pop((data_dir, run_id, step), None)
            job.thread = threading.Thread(
                target=_run,
                args=(job, adapter, bus, dataset_id, run.config["tokeniser_id"]),
                name=f"neurons-{run_id}-{step}",
                daemon=True,
            )
            try:
                catalogue_owner.start_thread(job.thread, host=catalogue_owner.current(data_dir))
            except Exception as error:
                raise LabError("neurons_start_failed", "The lab could not start the neuron index worker.",
                               "Check that the machine can start another thread, then try building again.", status=503) from error
            _current = job  # still under the lock needed by shutdown and by the finishing worker
    return status(data_dir, run_id, step, bus=bus)


def _check_finite(adapter: ComponentAdapter) -> None:
    """Refuse a model whose weights hold infinities or NaNs (training diverged): every
    activation and score would be one too."""
    n_layer = adapter.describe()["n_layer"]
    readouts = [adapter.neuron_readout(layer) for layer in range(n_layer)]
    weights = [tensor for readout in readouts for tensor in readout.values() if isinstance(tensor, Tensor)]
    # One token through the model reaches every weight the activations depend on.
    weights.append(adapter.mlp_activations([0]))
    if not all(bool(torch.isfinite(tensor).all()) for tensor in weights):
        raise _not_finite()


def _not_finite() -> LabError:
    return LabError(
        "model_not_finite",
        "This checkpoint holds numbers that are not finite (infinite, or not a number): its "
        "training went wrong before it was saved, so its neurons have nothing to show.",
        "Open an earlier checkpoint of the run, from before its loss went wrong.",
        status=409,
    )


def _file_identity(store: RunStore, run_id: str, step: int) -> tuple | None:
    """The path, device, inode and file times of these weights, or None if gone.

    Call outside _lock. Reset can hold the storage transfer lock while reading
    the current neuron job, and resolving these weights needs that storage lock.
    """
    try:
        run = store.get(run_id, measure=False)
        with store.open_step(run, step) as saved:
            path, stat = saved.path, saved.stat()
    except (LabError, OSError):
        return None
    return (str(path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)


def _step_exists(store: RunStore, job: _Build) -> bool:
    """Whether the run still has the step being built, as the same file the model was
    loaded from (not deleted, nor deleted and saved again with new weights, meanwhile)."""
    current = _file_identity(store, job.run_id, job.step)
    return current is not None and current == job.identity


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
    """Write the index under a temporary name, then rename it into place. Raises
    `_gone` if the run's folder went meanwhile (deleting a run moves it aside first)."""
    try:
        path = store.neurons_path(job.run_id, job.step)
        # Not `parents=True`: a run folder deleted meanwhile must not be made again.
        path.parent.mkdir(exist_ok=True)
    except (LabError, FileNotFoundError) as error:
        raise _gone(job) from error
    temporary = path.with_name(f".{path.name}.tmp")
    W, T = windows.shape
    header = {
        "step": job.step,
        "windows": W,
        "tokens": index["tokens"],
        "seed": SEED,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "version": INDEX_VERSION,
        "block_size": T,  # each window's length
        "context": job.context,  # the model's own context, which may be longer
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
                "rows": index["rows"],  # (L, M, top, T), float16 or float32
                "fires": index["fires"],  # (L, M)
            },
            temporary,
        )
        with _lock:
            if job.stop.is_set():
                raise BuildStopped
            os.replace(temporary, path)
            job.published = True
    except FileNotFoundError as error:
        raise _gone(job) from error
    finally:
        temporary.unlink(missing_ok=True)


def _error_info(error: LabError) -> dict:
    return {"code": error.code, "message": error.message, "hint": error.hint}


def _run(job: _Build, adapter: ComponentAdapter, bus: Publisher, dataset_id: str, tokeniser_id: str) -> None:
    """Build `job`'s index: runs on its own thread. However it ends, the build is over
    afterwards, and a failure is kept for the status to say (a stop is not a failure)."""
    global _current
    store = RunStore(job.data_dir)
    event = {"run_id": job.run_id, "step": job.step}
    stopped = False
    try:

        def preparing(done: int, total: int) -> None:
            job.done, job.total = done, total

        # The token ids are kept per dataset and tokeniser, and made (if not yet) away
        # from this thread: a byte-pair encode in a child process (`datasets/encoded.py`).
        try:
            location = store.get(job.run_id, measure=False).config.get("token_location_id", "local")
            placement = {"location_id": location} if location != "local" else {}
            ids = token_source(
                job.data_dir, dataset_id, tokeniser_id, "train",
                should_stop=job.stop.is_set, on_progress=preparing, **placement,
            )  # (N,)
        except EncodeStopped as stopped:
            raise BuildStopped from stopped
        if job.stop.is_set():
            raise BuildStopped
        if len(ids) == 0:
            raise _text_missing(f"The training text of run {job.run_id} is empty.")
        arch = adapter.describe()
        job.context = arch["block_size"]
        windows = sample_windows(ids, window_length(arch), window_cap(arch), SEED, job.stop.is_set)  # (W, T)
        job.phase, job.done, job.total, job.windows = "scanning", 0, len(windows), len(windows)
        bus.publish({"type": "neurons.progress", **event, "phase": "scanning", "done": 0, "total": job.total})

        def on_batch(done: int) -> None:
            job.done = done
            bus.publish({"type": "neurons.progress", **event, "phase": "scanning", "done": done, "total": job.total})
            time.sleep(PAUSE_SECONDS)  # let a training run and requests have the CPU

        def should_stop() -> bool:
            if job.stop.is_set():
                return True
            if not _step_exists(store, job):
                raise _gone(job)
            return False

        index = scan(adapter, windows, on_batch=on_batch, should_stop=should_stop)
        if job.stop.is_set():
            raise BuildStopped
        if not _step_exists(store, job):
            raise _gone(job)
        _save(store, job, windows, index)
        # Deleted while it was being written: what was written describes nothing.
        if not _step_exists(store, job):
            store.neurons_path(job.run_id, job.step).unlink(missing_ok=True)
            raise _gone(job)
        bus.publish({"type": "neurons.ready", **event, "windows": job.total})
    except BuildStopped:
        stopped = True
    except Exception as caught:
        if isinstance(caught, LabError) and caught.code == "checkpoint_changed" and not _step_exists(store, job):
            # A model read from its step file refuses once the file is deleted: it is gone.
            caught = _gone(job)
        if isinstance(caught, LabError):
            error = _error_info(caught)
        else:
            logger.exception("Building the neuron index of run %s at step %s failed", job.run_id, job.step)
            error = {
                "code": "neurons_failed",
                "message": f"Building the neuron index failed ({type(caught).__name__}).",
                "hint": "Try building it again; if it fails again, the lab's log has the details.",
            }
        if not job.stop.is_set() and job.identity is not None and _step_exists(store, job):
            with _lock:
                if _current is job and not job.stop.is_set():
                    _failures[(job.data_dir, job.run_id, job.step)] = _Failure(bus, job.identity, error)
        try:
            bus.publish({"type": "neurons.failed", **event, "error": error})
        except Exception:
            logger.exception("Could not announce that a neuron index failed")
    finally:
        with _lock:
            if _current is job:
                _current = None
        if stopped:
            bus.publish({"type": "neurons.stopped", **event})


def stop(data_dir: Path, run_id: str, step: int | None, *, bus: Publisher | None = None) -> dict:
    """Ask only this checkpoint's worker to stop at its next boundary, without joining it."""
    _, step = _resolve(RunStore(data_dir), run_id, step)
    with _lock:
        if _current is not None and _current.is_for(data_dir, run_id, step) and not _current.published:
            _current.stop.set()
    return status(data_dir, run_id, step, bus=bus)


def stop_building(data_dir: Path, timeout: float = 2.0, *, bus: Publisher | None = None) -> None:
    """Stop the build working for `data_dir`, if there is one: the lab is stopping. It
    stops at the end of the batch it is in, without writing anything."""
    with _lock:
        for key, failure in list(_failures.items()):
            if key[0] == Path(data_dir) and (bus is None or failure.bus is bus):
                del _failures[key]
        job = _current
        if job is None or job.data_dir != Path(data_dir) or (bus is not None and job.bus is not bus):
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
        f"Run {run_id} at step {step} needs a current neuron index.",
        f"Build the index for this version of the lab. It reads up to {MAX_WINDOWS:,} passages of the training text, "
        "which takes a while, and is kept for next time.",
        status=404,
    )


def _round(value: float) -> float:
    return round(float(value), DECIMALS)


def _effects(readout: dict, tokeniser, neuron: int) -> tuple[list[dict], list[dict]]:
    """Up to `EFFECT_TOKENS` positive and negative token-score projections per unit
    of activation: `([{"id", "text", "logit"}], [...])`, the
    largest change first in each."""
    column = readout["output_weights"][:, neuron].float()  # (C,): what it adds per unit
    if readout["mean_removed"]:
        # The final norm takes away the mean of the stream, and so of each part of it.
        column = column - column.mean()
    # The norm's division by the stream's spread is held at 1 (see the module docstring).
    effect = readout["unembedding"].float() @ (column * readout["norm_weight"].float())  # (V,)
    k = min(EFFECT_TOKENS, effect.shape[0])

    def listed(values: Tensor, ids: Tensor) -> list[dict]:
        return [
            {"id": int(id), "text": tokeniser.token_text(int(id)), "logit": float(value)}
            for value, id in zip(values, ids, strict=True)
        ]

    up = effect.topk(k)
    down = effect.topk(k, largest=False)
    positive, negative = up.values > 0, down.values < 0
    return listed(up.values[positive], up.indices[positive]), listed(down.values[negative], down.indices[negative])


def layer_rates(data_dir: Path, run_id: str, step: int | None, layer: int) -> dict:
    """All measured counts in one layer of the saved index, in neuron-number order."""
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True), "neurons")
    _check_layer(adapter, layer)
    index = _read_index(store, run_id, step)
    if index is None:
        raise _not_built(run_id, step)
    tokens = index["header"]["tokens"]
    return {"run_id": run_id, "step": step, "layer": layer, "tokens": tokens,
            "neurons": [{"neuron": unit, "fires": count, "firing_rate": count / tokens}
                        for unit, count in enumerate(index["fires"][layer].tolist())]}


def neuron(data_dir: Path, run_id: str, step: int | None, layer: int, neuron: int) -> dict:
    """What neuron `neuron` of layer `layer` responds to, from the index of `run_id` at
    `step` (None for the latest): `{"layer", "neuron", "step", "firing_rate",
    "never_fired", "windows", "window_tokens", "context", "window_note", "precision",
    "examples", "raises", "lowers", "effect_note"}`.

    Each example is `{"tokens": [Token], "position", "activation", "activations"}`: a
    window of the training text, the position where the neuron fired most in it, that
    activation, and its activation at every position of the window (see `precision`); best first, and only windows where it
    fired. A neuron that never fired in the sample has `never_fired` true and no
    examples. `window_tokens`, `context` and `window_note` say what was read of each
    passage (see `status`).
    `raises` and `lowers` hold positive and negative projected scores per unit
    of activation (see the module docstring).

    Raises `bad_neuron` for a layer or neuron the model does not have,
    `neurons_not_built` before the index is built, `ability_unavailable` for a model
    without MLPs, and the errors of `load_adapter`.
    """
    store = RunStore(data_dir)
    _, step = _resolve(store, run_id, step)
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True), "neurons")
    _check_layer(adapter, layer)
    readout = adapter.neuron_readout(layer)
    width = readout["output_weights"].shape[1]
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
    # A neuron above 0 nowhere in the sample has no passage that makes it fire: its
    # "best" would be the least negative, which says nothing, so none are shown.
    never_fired = int(index["fires"][layer, neuron]) == 0
    for k in range(0 if never_fired else index["values"].shape[-1]):
        window = int(index["window"][layer, neuron, k])
        peak = float(index["values"][layer, neuron, k])
        if window < 0 or peak <= 0:
            break  # fewer windows than examples, or the rest are windows where it did not fire
        ids = index["window_ids"][window].tolist()
        position = int(index["position"][layer, neuron, k])
        # Peaks were kept at 32 bits. Put the peak back in a private, higher-precision
        # display row so rounding gives the same result for both reported values.
        row = index["rows"][layer, neuron, k].double()  # (T,)
        row[position] = peak
        examples.append({
            "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
            "position": position,
            "activation": _round(peak),
            # Rounded in double precision, so the numbers come out short.
            "activations": torch.round(row, decimals=DECIMALS).tolist(),
        })
    raises, lowers = _effects(readout, tokeniser, neuron)
    header = index["header"]
    norm_note = (
        "With final layer norm enabled, this readout centres the output column, applies the learned scale and holds the positive divisor at one."
        if readout["mean_removed"] else
        "Final layer norm is off, so this readout uses the raw output column."
    )
    note = f"One unit of activation is projected onto token scores through the output weights. {norm_note} The readout omits later computations."
    if readout.get("direct_path") is False:
        note += " With residual connections off, this earlier block has no direct additive path to the final stream."
    return {
        "layer": layer,
        "neuron": neuron,
        "step": step,
        "firing_rate": _round(int(index["fires"][layer, neuron]) / header["tokens"]),
        "never_fired": never_fired,
        "windows": header["windows"],
        **_window_fields(header),
        "precision": "half" if index["rows"].dtype == torch.float16 else "mixed",
        "examples": examples,
        "raises": raises,
        "lowers": lowers,
        "effect_note": note,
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
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True), "neurons")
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
