"""Which model kinds the lab knows, and loading a trained run as an adapter.

The registry is the socket later kinds plug into: a kind registers itself here, and
the routes, the training worker and Explore find it by the `kind` stored with each run.
"""

import threading
from collections import OrderedDict
from pathlib import Path

from modellab.config import pick_device
from modellab.errors import LabError
from modellab.kinds.base import ModelAdapter, ModelKind
from modellab.training.runs import RunStore

_kinds: dict[str, ModelKind] = {}

# The adapters loaded most recently, keyed by (run_id, step, device). Moving between
# Explore panels reloads the same checkpoint again and again; keeping two means a
# comparison of two checkpoints does not reload either.
_ADAPTERS_KEPT = 2
_adapters: OrderedDict[tuple[str, int, str], ModelAdapter] = OrderedDict()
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


def load_adapter(data_dir: Path, run_id: str, step: int | None, device: str | None = "cpu") -> ModelAdapter:
    """Load the checkpoint of `run_id` at `step` (the latest if None) with its kind's loader.

    `device` "auto" or None means the best device this machine has. Raises
    `run_not_found`, `checkpoint_not_found`, `kind_not_found` or `device_unavailable`.
    The two most recently used adapters are kept in memory and returned again
    without reloading.
    """
    # Resolved first, so "auto" and the device it stands for share one cache entry.
    device = pick_device(None if device in (None, "auto") else device)
    store = RunStore(data_dir)
    run = store.get(run_id)
    if step is None:
        if not run.checkpoints:
            raise LabError(
                "checkpoint_not_found",
                f"The run {run_id} has no checkpoints yet.",
                "Wait for the run to save its first checkpoint.",
                status=404,
            )
        step = run.checkpoints[-1]
    elif step not in run.checkpoints:
        raise LabError(
            "checkpoint_not_found",
            f"The run {run_id} has no checkpoint at step {step}.",
            "Choose one of the run's saved checkpoints.",
            status=404,
        )

    key = (run_id, step, device)
    with _adapters_lock:
        if key in _adapters:
            _adapters.move_to_end(key)
            return _adapters[key]

    kind = get(run.kind)
    # The kind loads its own tokeniser: the lab's for the GPT, its own for an open model.
    adapter = kind.load(run, store.checkpoint_path(run_id, step), data_dir, device)

    with _adapters_lock:
        _adapters[key] = adapter
        while len(_adapters) > _ADAPTERS_KEPT:
            _adapters.popitem(last=False)
    return adapter
