"""Which model kinds the lab knows, and loading a trained run as an adapter.

The registry is the socket later kinds plug into: a kind registers itself here, and
the routes, the training worker and Explore find it by the `kind` stored with each run.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from modellab.config import pick_device
from modellab.errors import LabError
from modellab.kinds.base import ModelAdapter, ModelKind
from modellab.training.runs import RunInfo, RunStore

_kinds: dict[str, ModelKind] = {}

# The adapters loaded most recently, keyed by (run_id, step file, device). Moving between
# Explore panels reloads the same checkpoint again and again; keeping two means a
# comparison of two checkpoints does not reload either.
_ADAPTERS_KEPT = 2
_adapters: OrderedDict[tuple[str, Path, str], ModelAdapter] = OrderedDict()
_adapters_lock = threading.Lock()


def register(kind: ModelKind) -> None:
    """Make `kind` available; a kind registered again under the same id replaces it."""
    _kinds[kind.id] = kind


def unregister(kind_id: str) -> None:
    """Forget the kind with this id, if there is one."""
    _kinds.pop(kind_id, None)


def get(kind_id: str) -> ModelKind:
    """The kind with this id; raises `kind_not_found` if none is registered."""
    kind = _kinds.get(kind_id)
    if kind is None:
        raise LabError(
            "kind_not_found",
            f"There is no model kind {kind_id!r}.",
            "Choose one of the kinds the lab lists.",
            status=404,
        )
    return kind


def all() -> list[ModelKind]:
    """Every registered kind, in the order they were registered."""
    return list(_kinds.values())


def register_builtin() -> None:
    """Register the kinds that come with the lab."""
    # Imported here so that importing the registry does not pull in every kind.
    from modellab.kinds.gpt_kind import GPTKind

    register(GPTKind())


# Others that keep something in memory from a run's checkpoints (One step's stepped
# model) and must forget it with the adapters; see `on_forget`.
_forget_hooks: list[Callable[[str], None]] = []


def on_forget(hook: Callable[[str], None]) -> None:
    """Call `hook(run_id)` whenever `forget_adapters(run_id)` is."""
    if hook not in _forget_hooks:
        _forget_hooks.append(hook)


def forget_adapters(run_id: str) -> None:
    """Drop every adapter kept in memory for `run_id`, and anything else kept from its
    checkpoints (see `on_forget`), for when its files are deleted or rewritten, so a
    step that is gone (or saved again) is never answered from memory."""
    with _adapters_lock:
        for key in [key for key in _adapters if key[0] == run_id]:
            del _adapters[key]
    for hook in _forget_hooks:
        hook(run_id)


def read_step(store: RunStore, run: RunInfo, step: int, path: Path, device: str) -> ModelAdapter:
    """Read a model without caching. Retry if an archive transfer moved the file as it was opened."""
    kind = get(run.kind)
    for attempt in (1, 2):
        try:
            return kind.load(run, path, store.root.parent, device)
        except FileNotFoundError as error:
            current = store.saved_step_path(run, step)
            if attempt == 1 and current != path:
                path = current
                continue
            if current.is_file():
                raise  # a missing file shared by every step, such as the tokeniser
            raise LabError(
                "checkpoint_not_found",
                f"The checkpoint of run {run.id} at step {step} was removed while it was being opened.",
                "Choose one of the run's saved checkpoints.",
                status=404,
            ) from error


def load_adapter(data_dir: Path, run_id: str, step: int | None, device: str | None = "cpu") -> ModelAdapter:
    """Load the checkpoint or snapshot of `run_id` at `step` (the latest of either if
    None) with its kind's loader.

    `device` "auto" or None means the best device this machine has. Raises
    `run_not_found`, `checkpoint_not_found`, `kind_not_found` or `device_unavailable`.
    The two most recently used adapters are kept in memory and returned again
    without reloading.
    """
    # Resolved first, so "auto" and the device it stands for share one cache entry.
    device = pick_device(None if device in (None, "auto") else device)
    store = RunStore(data_dir)
    # Only the steps are needed, not what the folder holds on disk.
    run = store.get(run_id, measure=False)
    # Exploring needs only the weights, which a snapshot holds as well as a checkpoint.
    if step is None:
        if not run.steps_available:
            raise LabError(
                "checkpoint_not_found",
                f"The run {run_id} has no checkpoints yet.",
                "Wait for the run to save its first checkpoint.",
                status=404,
            )
        step = run.steps_available[-1]
    elif step not in run.steps_available:
        raise LabError(
            "checkpoint_not_found",
            f"The run {run_id} has no checkpoint or snapshot at step {step}.",
            "Choose one of the run's saved checkpoints.",
            status=404,
        )
    # Resolving the file before consulting the cache checks the archive identity even
    # when the model is already in memory. A move to another disk gets its own entry.
    path = store.saved_step_path(run, step)
    key = (run_id, path, device)
    with _adapters_lock:
        if key in _adapters:
            _adapters.move_to_end(key)
            return _adapters[key]

    adapter = read_step(store, run, step, path, device)

    with _adapters_lock:
        _adapters[key] = adapter
        while len(_adapters) > _ADAPTERS_KEPT:
            _adapters.popitem(last=False)
    return adapter
