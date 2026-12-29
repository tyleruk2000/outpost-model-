"""Which model kinds the lab knows, and loading a trained run as an adapter.

The registry is the socket later kinds plug into: a kind registers itself here, and
the routes, the training worker and Explore find it by the `kind` stored with each run.
"""

import shutil
import tempfile
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from modellab import storage
from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.config import pick_device
from modellab.errors import LabError
from modellab.kinds.base import ModelAdapter, ModelKind
from modellab.storage import SavedStep
from modellab.training.runs import RunInfo, RunStore

_kinds: dict[str, ModelKind] = {}

# The adapters loaded most recently, keyed by (run_id, step file, device). Moving between
# Explore panels reloads the same checkpoint again and again; keeping two means a
# comparison of two checkpoints does not reload either.
_ADAPTERS_KEPT = 2
_adapters: OrderedDict[tuple[str, Path, str, tuple[int, ...] | None, tuple[int, int] | None], ModelAdapter] = OrderedDict()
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
    from modellab.kinds.embedding_kind import EmbeddingKind
    from modellab.kinds.gpt_kind import GPTKind

    from modellab.kinds.minilm_kind import MiniLMKind

    register(GPTKind())
    register(EmbeddingKind())
    register(MiniLMKind())
    from modellab.kinds.chat_tuning_kind import ChatTuningKind
    register(ChatTuningKind())
    from modellab.kinds.gpt2_kind import Gpt2Kind
    register(Gpt2Kind())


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


class _PluginAdapter:
    """Keep a private checkpoint alive for a plugin adapter which cannot be weakly referenced."""

    def __init__(self, adapter, temporary):
        self._adapter = adapter
        self._temporary = temporary

    def __getattr__(self, name):
        return getattr(self._adapter, name)


def _load(kind: ModelKind, run: RunInfo, saved: SavedStep, data_dir: Path, device: str):
    from modellab.kinds.embedding_kind import EmbeddingKind
    from modellab.kinds.gpt_kind import GPTKind

    if saved.file is None or type(kind) in (GPTKind, EmbeddingKind):
        with saved.for_kind() as path:
            return kind.load(run, path, data_dir, device)

    # A plugin may resolve a path, pass it to another process, or read lazily
    # after load returns. Give it a real private file copied from the pinned source.
    temporary = tempfile.TemporaryDirectory(prefix="modellab-plugin-step-")
    try:
        path = Path(temporary.name) / saved.path.name
        with path.open("xb") as target:
            shutil.copyfileobj(saved.file, target)
        adapter = kind.load(run, path, data_dir, device)
        try:
            weakref.finalize(adapter, temporary.cleanup)
        except TypeError:  # a slots-only adapter need not support weak references
            return _PluginAdapter(adapter, temporary)
        return adapter
    except BaseException:
        temporary.cleanup()
        raise


def _verify_managed_load(store, run, step, saved, version, catalogue, adapter, options):
    from modellab.kinds.gpt_kind import GPTAdapter
    from modellab.training.loop import step_file_version

    current_run = store.get_for_inspection(run.id)
    with store.open_step(current_run, step, **options) as current:
        if (current_run.kind != run.kind or catalogue_runtime.source_identity(store.root.parent) != catalogue
                or current.path != saved.path
                or step_file_version(current.stat()) != version
                or step_file_version(saved.stat()) != version
                or isinstance(adapter, GPTAdapter) and adapter.checkpoint_version != version):
            raise LabError("checkpoint_changed", "The selected saved step changed while it was being read.",
                           "Select its current saved version and try again.", status=409)


def _backing_current(adapter) -> bool:
    """Whether a cached adapter's weights can still be used: false for a GPT read from its
    step file whose version changed since it was verified (lab-xtv; its check forgets the
    run's adapters). Called outside `_adapters_lock`, which forgetting takes."""
    check = getattr(adapter, "check_backing", None)
    if check is None:
        return True
    try:
        check()
    except LabError as error:
        if error.code == "checkpoint_changed":
            return False
        raise
    return True


def read_step(store: RunStore, run: RunInfo, step: int, device: str, *, cached=False,
              on_cache: Callable[[bool], None] | None = None, require_settled: bool = False,
              format=None) -> ModelAdapter:
    """Use the selected step's verified file throughout the kind load, including on retries."""
    kind = get(run.kind)
    if kind.id == "minilm":
        from modellab.kinds.minilm_kind import minilm_reader_required

        raise minilm_reader_required()
    if kind.id == "embedding":
        from modellab.training.embedding_saved import require_privacy
        require_privacy(run, False)
        cached = False
    data_dir = store.root.parent
    catalogue = catalogue_runtime.reader_identity(data_dir)
    if catalogue is None and kind.id == "gpt":
        catalogue = catalogue_runtime.source_identity(data_dir)
    options = {"require_settled": require_settled}
    if format is not None:
        options["format"] = format
    for attempt in (1, 2):
        with ExitStack() as held:
            with storage.transfer_lock:
                saved = held.enter_context(store.open_step(run, step, **options))
                version = None
                selected_format = format or ("checkpoint" if step in run.checkpoints else "snapshot")
                if catalogue is not None:
                    from modellab.training.loop import step_file_version
                    version = step_file_version(saved.stat())
            # A load for `Lab.load` is never mapped, so it is kept apart from Explore's.
            from modellab.kinds.mapped_weights import copying
            key = (run.id, saved.path, device, version, catalogue, copying())
            if cached:
                with _adapters_lock:
                    existing = _adapters.get(key)
                    if existing is not None:
                        _adapters.move_to_end(key)
                if existing is not None and not _backing_current(existing):
                    existing = None  # its file changed since it was verified, and it is forgotten: read it again
                if existing is not None:
                    if catalogue is not None:
                        _verify_managed_load(store, run, step, saved, version, catalogue, existing, options)
                    if on_cache is not None:
                        on_cache(True)
                    return existing
            try:
                adapter = _load(kind, run, saved, store.root.parent, device)
            except FileNotFoundError as error:
                with store.open_step(run, step, **options) as current:
                    if attempt == 1 and current.path != saved.path:
                        continue
                    if current.file is not None or current.path.is_file():
                        raise  # a shared file, such as the tokeniser, is missing
                raise LabError("checkpoint_not_found",
                               f"The checkpoint of run {run.id} at step {step} was removed while it was being opened.",
                               "Choose one of the run's saved checkpoints.", status=404) from error
            if catalogue is not None:
                _verify_managed_load(store, run, step, saved, version, catalogue, adapter, options)
            if kind.id == "gpt":
                from modellab.kinds.gpt_kind import GPTAdapter
                if isinstance(adapter, GPTAdapter):
                    adapter.checkpoint_format = selected_format
            if cached:
                with _adapters_lock:
                    _adapters[key] = adapter
                    while len(_adapters) > _ADAPTERS_KEPT:
                        _adapters.popitem(last=False)
            if on_cache is not None:
                on_cache(False)
            return adapter


def load_adapter(data_dir: Path, run_id: str, step: int | None, device: str | None = "cpu", *,
                 on_cache: Callable[[bool], None] | None = None, host_owned: bool = False, format=None) -> ModelAdapter:
    """Load the checkpoint or snapshot of `run_id` at `step` (the latest of either if
    None) with its kind's loader.

    `device` "auto" or None means the best device this machine has. Raises
    `run_not_found`, `checkpoint_not_found`, `kind_not_found` or `device_unavailable`.
    The two most recently used adapters are kept in memory and returned again
    without reloading. A hosted caller may opt into its already admitted operation
    with `host_owned`. Without that exact active host, ordinary external admission applies.
    """
    with catalogue_runtime.external_read(data_dir, host_owned=host_owned):
        return _load_adapter(data_dir, run_id, step, device, on_cache=on_cache, format=format)


def _load_adapter(data_dir, run_id, step, device, *, on_cache, format):
    # Resolved first, so "auto" and the device it stands for share one cache entry.
    device = pick_device(None if device in (None, "auto") else device)
    store = RunStore(data_dir)
    # Only the steps are needed, not what the folder holds on disk.
    run = (store.get_for_inspection(run_id) if catalogue_owner.current(data_dir) is not None
           else store.get(run_id, measure=False))
    # Exploring needs only the weights, which a snapshot holds as well as a checkpoint.
    available = {"checkpoint": run.checkpoints, "snapshot": run.snapshots}.get(format, run.steps_available)
    if step is None:
        if not available:
            raise LabError(
                "checkpoint_not_found",
                f"The run {run_id} has no checkpoints yet.",
                "Wait for the run to save its first checkpoint.",
                status=404,
            )
        step = available[-1]
    elif step not in available:
        raise LabError(
            "checkpoint_not_found",
            f"The run {run_id} has no checkpoint or snapshot at step {step}.",
            "Choose one of the run's saved checkpoints.",
            status=404,
        )
    return read_step(store, run, step, device, cached=True, on_cache=on_cache, format=format)
