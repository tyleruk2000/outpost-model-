"""An exact, short-lived CPU view of one or two selected saved GPT states."""
from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal, TypeVar

import torch
from pydantic import BaseModel, ConfigDict, Field

from modellab import storage
from modellab.catalogue import runtime as catalogue_runtime
from modellab.chat.inspector import revision
from modellab.datasets.input_evidence import is_v1_evidence, mismatch
from modellab.datasets.provenance import require_private_training_confirmation
from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError
from modellab.inspect import checkpoint_decode as decode
from modellab.inspect import checkpoint_metadata as header
from modellab.inspect import checkpoint_optimiser as optim
from modellab.inspect import checkpoint_tensors as tensors
from modellab.inspect.checkpoint_frames import SavedFormat, frame_stamp, run_stamp
from modellab.inspect.checkpoint_inputs import BatchSettings, SavedInputSource, SplitEvidence, TrainingInputs
from modellab.inspect.checkpoint_tensors import MAX_WINDOW
from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_BATCH, MAX_CONTEXT, MAX_HEADS, MAX_LAYERS, MAX_PARAMETERS, MAX_VOCAB, MAX_WIDTH,
)
from modellab.inspect.model_debugger_protocol import failure as capture_failure
from modellab.kinds.gpt_kind import GPTAdapter, checkpoint_changed
from modellab.model.gpt import GPT, GPTConfig
from modellab.ngram.store import checked_tokeniser
from modellab.tokenisers.base import TokeniserType
from modellab.tokenisers.store import ReadyTokeniser
from modellab.training.retention import sources as retention_sources
from modellab.training.retention.plan import SaveIdentity
from modellab.training.gpt_rng import SavedDropoutStateError, checked_cpu_rng_state, training_rng_device
from modellab.training.lesson import is_training_lesson
from modellab.training.loop import model_config, step_file_version, verify_step_inputs
from modellab.training.runs import RunInfo, RunStore

_slot = BoundedSemaphore(1)
MAX_MODEL_BYTES = 32 * 1024**2
_ID = re.compile("[0-9a-f]{12}")
_BUILD_FLAGS = ("use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp", "tie_weights")
T = TypeVar("T")
P = TypeVar("P")


class StateRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    step: int = Field(ge=0, le=10**18 - 1)
    format: SavedFormat | None = None
    expected_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    expected_frame: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    confirm_private: bool = False


@dataclass(frozen=True)
class Source:
    """A run and its explicitly requested, independently authorised saved step."""
    run_id: str
    request: StateRequest
    include_optimiser: bool = False


@dataclass(frozen=True)
class TokeniserIdentity:
    id: str
    type: TokeniserType
    sha256: str


class TrainingSettings(BaseModel):
    """Only numerical controls and the known sampling modes may leave the checkpoint."""
    model_config = ConfigDict(strict=True, frozen=True, allow_inf_nan=False)
    seed: int = Field(ge=0, le=2**63 - 1)
    batch_size: int = Field(gt=0, le=2**31 - 1)
    steps: int = Field(gt=0, le=2**31 - 1)
    learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    warmup_steps: int = Field(ge=0, le=2**31 - 1)
    grad_clip: float = Field(ge=0)
    sampling: Literal["random", "epochs"] = "random"


@dataclass(frozen=True)
class Architecture:
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    dropout: float
    use_position: bool
    use_causal_mask: bool
    use_residual: bool
    use_layer_norm: bool
    use_mlp: bool
    tie_weights: bool
    head_size: int
    parameter_count: int
    parameter_bytes: int


@dataclass(frozen=True)
class Manifest:
    run_id: str
    step: int
    revision: str
    kind: Literal["gpt"]
    format: Literal["checkpoint", "snapshot"]
    file_bytes: int
    architecture: Architecture
    settings: TrainingSettings
    tokeniser: TokeniserIdentity
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class _Selection:
    run: RunInfo
    request: StateRequest
    format: Literal["checkpoint", "snapshot"]
    version: tuple[int, ...]
    run_identity: bytes


class OptimiserUnavailable(ValueError):
    """This selected full GPT save has no verified moment array for that parameter."""


class Observation:
    """Only immutable facts leave the read callback. The CPU state expires on return."""

    def __init__(self, manifest: Manifest, weights: dict[str, torch.Tensor],
                 optimiser: optim.OptimiserInfo | None = None, moments: dict[str, optim.Moments] | None = None,
                 *, source_check: _ClaimCheck | None = None, frozen_tokeniser: bytes | None = None):
        self._manifest = manifest
        self._weights: dict[str, torch.Tensor] | None = weights
        self._catalogue: tuple[tensors.TensorInfo, ...] | None = None
        self._optimiser = optimiser
        self._moments = moments
        self._source_check = source_check
        self._frozen_tokeniser = frozen_tokeniser

    @property
    def manifest(self) -> Manifest:
        return self._manifest

    def parameter_window(self, name: str, start: int, count: int) -> tuple[float, ...]:
        """Consecutive values in row-major order from a validated named GPT parameter."""
        if self._weights is None:
            raise RuntimeError("This checkpoint observation has closed.")
        weight = self._weights.get(name)
        if (weight is None or type(start) is not int or type(count) is not int
                or not 1 <= count <= MAX_WINDOW or start < 0 or start + count > weight.numel()):
            raise ValueError("Choose a bounded window within a named parameter.")
        return tuple(weight.view(-1)[start:start + count].tolist())

    def frozen_tokeniser(self):
        """The saved tokeniser this observation was verified with, rebuilt within the same bounds."""
        if self._frozen_tokeniser is None:
            raise RuntimeError("This checkpoint observation has closed.")
        return checked_tokeniser(self._frozen_tokeniser)

    def tensor_catalogue(self) -> tuple[tensors.TensorInfo, ...]:
        """One immutable row per unique parameter, including its exact native aliases."""
        if self._weights is None:
            raise RuntimeError("This checkpoint observation has closed.")
        if self._catalogue is None:
            self._catalogue = tensors.catalogue(self._weights)
        return self._catalogue

    def _tensor(self, name: str) -> tensors.TensorInfo:
        entries = self.tensor_catalogue()
        entry = next((item for item in entries if name == item.name or name in item.aliases), None)
        if entry is None:
            raise tensors.InvalidWindow("Choose a parameter present in this model.")
        return entry

    def tensor_window(self, name: str, window: tensors.Window, *, include_statistics: bool = True) -> tensors.TensorWindow:
        """A row-major rectangle and optional exact full-tensor finite statistics."""
        entry = self._tensor(name)
        assert self._weights is not None
        return tensors.measure(self._weights[entry.name], entry, window, include_statistics)

    def optimiser_info(self) -> optim.OptimiserInfo:
        if self._weights is None:
            raise RuntimeError("This checkpoint observation has closed.")
        if self._optimiser is not None:
            return self._optimiser
        if self.manifest.format == "snapshot":
            return optim.OptimiserInfo("unavailable", None, "A weights-only snapshot omits optimiser state.")
        return optim.OptimiserInfo("unavailable", None, "This observation did not inspect optimiser state.")

    def moment_window(self, name: str, kind: optim.Moment, window: tensors.Window, *,
                      include_statistics: bool = True) -> tuple[tensors.TensorWindow, int]:
        """Use a bounded rectangle of a verified saved AdamW moment."""
        entry = self._tensor(name)
        if kind not in ("first_moment", "second_moment"):
            raise tensors.InvalidWindow("Choose a supported optimiser moment.")
        state = self._moments.get(entry.name) if self._moments is not None else None
        if state is None:
            raise OptimiserUnavailable(self.optimiser_info().reason or
                                       "This parameter has no saved optimiser moments.")
        array = state.first_moment if kind == "first_moment" else state.second_moment
        return tensors.measure(array, entry, window, include_statistics), state.step

    def require_finite_weights(self) -> None:
        """Reject a native training start if a selected parameter is non-finite."""
        if self._weights is None:
            raise RuntimeError("This checkpoint observation has closed.")
        for entry in self.tensor_catalogue():
            if not bool(torch.isfinite(self._weights[entry.name]).all()):
                raise LabError("native_weights_not_finite", "A selected weight is not finite.",
                               "Choose another saved step.", status=409)

    def starting_evidence(self, stream) -> tuple[str, bytes]:
        """Write the bounded unique FP32 arrays by canonical name, with the exact tokeniser."""
        if self._weights is None or self._frozen_tokeniser is None:
            raise RuntimeError("This checkpoint observation has closed.")
        digest = hashlib.sha256()
        for entry in sorted(self.tensor_catalogue(), key=lambda item: item.name):
            raw = self._weights[entry.name].detach().numpy().astype("<f4", copy=False).tobytes()
            stream.write(raw)
            digest.update(raw)
        return digest.hexdigest(), self._frozen_tokeniser

    def source_check(self) -> _ClaimCheck:
        """Keep only a descriptor recheck for the publication of a checked copy."""
        if self._source_check is None:
            raise RuntimeError("This checkpoint observation has closed.")
        return self._source_check

    def _close(self):
        self._weights = None
        self._moments = None
        self._source_check = None
        self._frozen_tokeniser = None


def _run(store: RunStore, run_id: str, request: StateRequest) -> RunInfo:
    run = store.get_for_inspection(run_id)
    if run.kind != "gpt":
        raise LabError("model_state_unsupported", "This inspection supports saved GPT runs.",
                       "Choose a saved GPT run.", status=409)
    provenance = run.config.get("trained_on")
    if not isinstance(provenance, dict) or type(provenance.get("dataset_private")) is not bool:
        raise mismatch("This run has no verified record of its training data privacy.")
    if not request.confirm_private:
        try:
            require_private_training_confirmation(run.config)
        except LabError:
            raise LabError("private_training_data", "This run uses a private dataset.",
                           "Confirm viewing this run's private model state.", status=403) from None
    with catalogue_runtime.source_folder(store.root.parent, "runs", run_id) as opened:
        storage.require_idle(store.root / run_id if opened is None else opened)
    return run


@contextmanager
def _descriptor(store: RunStore, run: RunInfo, step: int, format: SavedFormat | None = None) -> Iterator:
    with store.open_inspection_step(run, step, format=format) as entry:
        if entry.file is not None:  # named placement and archives already pin a safe descriptor
            yield entry.file
        else:
            folder = "checkpoints" if format == "checkpoint" or (format is None and step in run.checkpoints) else "snapshots"
            directory = store.root.parent.resolve() / "runs" / run.id / folder
            with Folder.anchored(directory) as parent, parent.open(f"step_{step}.pt", "rb") as stream:
                yield stream


def _saved_format(run: RunInfo, request: StateRequest) -> SavedFormat | None:
    if request.format != "snapshot" and request.step in run.checkpoints:
        return "checkpoint"
    if request.format != "checkpoint" and request.step in run.snapshots:
        return "snapshot"
    return None


def _request_descriptor(store: RunStore, run: RunInfo, request: StateRequest):
    if request.format is None:
        return _descriptor(store, run, request.step)
    return _descriptor(store, run, request.step, request.format)


def _select(store: RunStore, run_id: str, request: StateRequest) -> _Selection:
    run = _run(store, run_id, request)
    format = _saved_format(run, request)
    if format is None:
        if request.expected_revision is not None or request.expected_frame is not None:
            raise checkpoint_changed(request.step)
        raise LabError("checkpoint_not_found", "The selected step has no saved weights.",
                       "Choose a step from this run's saved steps.", status=404)
    evidence = run.config.get("input_evidence")
    if not is_v1_evidence(evidence) or not _ID.fullmatch(evidence["tokeniser_id"]):
        raise mismatch("This run has no verified record of its saved tokeniser and training inputs.")
    _architecture(run.config, run.config.get("vocab_size", 1))
    run_identity = run_stamp(run)
    with _request_descriptor(store, run, request) as stream:
        version = step_file_version(os.fstat(stream.fileno()))
        if request.expected_frame is not None and request.expected_frame != frame_stamp(
            run_identity, request.step, format, version,
        ):
            raise checkpoint_changed(request.step)
    if version[2] > decode.MAX_FILE_BYTES:
        if request.expected_revision is not None:
            raise LabError("checkpoint_revision_unavailable", "The selected revision cannot be verified within the file size limit.",
                           "Refresh the saved steps and choose a smaller file.", status=409)
        raise decode.too_large()
    return _Selection(run, request, format, version, run_identity)


def _architecture(config, vocab) -> GPTConfig:
    try:
        shape = model_config(config, vocab)
    except (KeyError, TypeError) as error:
        raise decode.unreadable() from error
    for value, maximum in ((shape.n_layer, 12), (shape.n_head, 16), (shape.n_embd, 1024),
                           (shape.block_size, 1024), (vocab, 8192)):
        if type(value) is not int or value < 1:
            raise decode.unreadable()
        if value > maximum:
            raise decode.too_large()
    if (shape.n_embd % shape.n_head or type(shape.dropout) not in (int, float)
            or not 0 <= shape.dropout <= 1 or any(type(getattr(shape, key)) is not bool for key in _BUILD_FLAGS)):
        raise decode.unreadable()
    return shape


@contextmanager
def _pin_descriptor(store: RunStore, run_id: str, request: StateRequest, format: str, version: tuple[int, ...],
                    run_identity: bytes):
    """Reauthorise and pin the current descriptor together."""
    with ExitStack() as held:
        try:
            with storage.transfer_lock:
                current = _run(store, run_id, request)
                if run_stamp(current) != run_identity or _saved_format(current, request) != format:
                    raise checkpoint_changed(request.step)
                stream = held.enter_context(_request_descriptor(store, current, request))
                if step_file_version(os.fstat(stream.fileno())) != version:
                    raise checkpoint_changed(request.step)
        except FileNotFoundError as error:
            raise checkpoint_changed(request.step) from error
        except LabError as error:
            if error.code in {"run_not_found", "checkpoint_not_found", "model_state_unsupported"}:
                raise checkpoint_changed(request.step) from error
            raise
        yield stream


def _checked_descriptor(store: RunStore, selected: _Selection):
    return _pin_descriptor(store, selected.run.id, selected.request, selected.format,
                           selected.version, selected.run_identity)


@dataclass(frozen=True)
class _ClaimCheck:
    store: RunStore
    request: StateRequest
    source: SaveIdentity
    run_identity: bytes
    private: bool
    input_evidence: dict

    def __call__(self) -> None:
        with _pin_descriptor(self.store, self.source.run_id, self.request, self.source.format,
                             self.source.version, self.run_identity):
            pass

    @contextmanager
    def protected(self):
        data_dir = self.store.root.parent
        with catalogue_runtime.external_read(data_dir, host_owned=True):
            with storage.transfer_lock:
                self()
                use = retention_sources.protect(data_dir, (self.source,))
            with use:
                yield


def _claim_check(store: RunStore, selected: _Selection) -> _ClaimCheck:
    """Keep a short source identity and its explicit authorisation for one ready job."""
    source = SaveIdentity(run_id=selected.run.id, step=selected.request.step,
                          format=selected.format, version=selected.version)
    config = selected.run.config
    return _ClaimCheck(store, selected.request, source, selected.run_identity,
                       config["trained_on"]["dataset_private"], config["input_evidence"])


def _recheck(store: RunStore, selected: _Selection):
    with _checked_descriptor(store, selected):
        pass


def _bytes(store, selected):
    with _checked_descriptor(store, selected) as stream:
        size = selected.version[2]
        raw = stream.read(size + 1)
        if len(raw) != size or step_file_version(os.fstat(stream.fileno())) != selected.version:
            raise checkpoint_changed(selected.request.step)
        return raw


def _manifest(selected: _Selection, saved: dict) -> tuple[Manifest, GPT, ReadyTokeniser]:
    run, step = selected.run, selected.request.step
    evidence = run.config["input_evidence"]
    raw = verify_step_inputs(saved, run, step, evidence)
    config = saved["config"]
    shape = _architecture(config, config.get("vocab_size"))
    if shape != _architecture(run.config, run.config.get("vocab_size", shape.vocab_size)):
        raise mismatch("The run and saved step have different model settings.")
    privacy = run.config.get("trained_on", {}).get("dataset_private")
    if type(privacy) is not bool or config.get("trained_on", {}).get("dataset_private") is not privacy:
        raise mismatch("The run and saved step do not share a verified privacy record.")
    full = selected.format == "checkpoint"
    if full:
        optimiser, rng = saved.get("optimiser"), saved.get("batch_rng")
        if (type(optimiser) is not dict or type(optimiser.get("state")) is not dict
                or type(optimiser.get("param_groups")) is not list or not optimiser["param_groups"]
                or not isinstance(rng, header.Tensor) or len(rng.shape) != 1 or rng.storage.item_bytes != 1):
            raise decode.unreadable()
    elif {"optimiser", "batch_rng", "cpu_rng", "training_rng"} & saved.keys():
        raise decode.unreadable()
    tokeniser = checked_tokeniser(raw)
    if tokeniser.vocab_size != shape.vocab_size:
        raise mismatch("The saved tokeniser and model have different vocabulary sizes.")

    # Native model construction on meta supplies the complete expected key/shape
    # inventory, including disabled branches, with no parameter allocation or random draw.
    with torch.device("meta"):
        schema = GPT(shape)
    count = schema.parameter_count()
    if 4 * count > MAX_MODEL_BYTES:
        raise decode.too_large()
    weights = saved["model"]
    expected = schema.state_dict()
    if weights.keys() != expected.keys() or any(
        not isinstance(weights[key], header.Tensor) or weights[key].storage.item_bytes != 4
        or weights[key].shape != tensor.shape for key, tensor in expected.items()
    ):
        raise decode.unreadable()
    # A file cannot promise tying but store two separate tables, or silently
    # share parameters which the actual model declares independently learned.
    groups = {}
    for name, param in schema.named_parameters(remove_duplicate=False):
        groups.setdefault(id(param), set()).add(weights[name].storage.key)
    storage_count = len({tensor.storage.key for tensor in weights.values()})
    if any(len(group) != 1 for group in groups.values()) or storage_count != len(groups):
        raise decode.unreadable()
    adapter = GPTAdapter(schema, tokeniser)
    adapter.checkpoint_version = selected.version
    actual = revision(adapter)
    if selected.request.expected_revision is not None and selected.request.expected_revision != actual:
        raise checkpoint_changed(step)
    architecture = Architecture(**vars(shape), head_size=shape.n_embd // shape.n_head, parameter_count=count,
                                parameter_bytes=4 * count)
    # Weight inspection establishes read-only model abilities. Replaying an update also
    # requires validated optimiser, RNG and training inputs, outside this observation.
    capabilities = tuple(ability for ability in adapter.describe()["abilities"] if ability != "one_step")
    manifest = Manifest(run.id, step, actual, "gpt", selected.format, selected.version[2], architecture,
                        TrainingSettings.model_validate(config),
                        TokeniserIdentity(evidence["tokeniser_id"], tokeniser.type, evidence["tokeniser_sha256"]),
                        capabilities)
    return manifest, schema, ReadyTokeniser(manifest.tokeniser.id, raw, manifest.tokeniser.sha256, tokeniser)


@contextmanager
def _checked_archive(store, selected):
    try:
        checked = decode.metadata(_bytes(store, selected))
        manifest, schema, tokeniser = _manifest(selected, checked.metadata)
        _recheck(store, selected)
        yield checked, manifest, schema, tokeniser
    except (OSError, LabError) as error:
        # A disappeared/changed source after selection is stale, even when the
        # intermediate read encountered a format or filesystem error.
        _recheck(store, selected)
        if (selected.request.expected_revision is not None and isinstance(error, LabError)
                and error.code in {"checkpoint_unreadable", "input_evidence_mismatch"}):
            raise checkpoint_changed(selected.request.step) from error
        raise
    except (TypeError, ValueError, AttributeError, OverflowError, RecursionError) as error:
        raise decode.unreadable() from error


def _checked_cpu_weights(checked: decode.CheckedArchive, *, include_optimiser: bool = False):
    if include_optimiser:
        weights, raw_optimiser = decode.cpu_weights_and_optimiser(checked)
    else:
        weights, raw_optimiser = decode.cpu_weights(checked), None
    declared = checked.metadata["model"]
    if (weights.keys() != declared.keys() or any(
            tensor.device.type != "cpu" or tensor.dtype != torch.float32 or tensor.shape != declared[name].shape
            for name, tensor in weights.items())):
        raise decode.unreadable()
    return weights, raw_optimiser


def _measure(store: RunStore, selected: _Selection, measure: Callable[[Observation], T],
             include_optimiser: bool) -> T:
    with _checked_archive(store, selected) as (checked, manifest, schema, tokeniser):
        inspect_optimiser = include_optimiser and manifest.format == "checkpoint"
        weights, raw_optimiser = _checked_cpu_weights(checked, include_optimiser=inspect_optimiser)
        optimiser = moments = None
        if inspect_optimiser:
            optimiser, moments = optim.inspect(raw_optimiser, schema, weights, manifest.step,
                                                manifest.settings.learning_rate, manifest.settings.weight_decay)
            del raw_optimiser
    observation = Observation(manifest, weights, optimiser, moments,
                              source_check=_claim_check(store, selected), frozen_tokeniser=tokeniser.raw)
    del checked, weights, schema, moments, tokeniser
    try:
        return measure(observation)
    finally:
        observation._close()


def _training_inputs(selected: _Selection, checked, manifest, tokeniser, include_batch_rng: bool) -> TrainingInputs:
    recorded = selected.run.config
    config = checked.metadata["config"]
    saved_settings = manifest.settings
    run_settings = TrainingSettings.model_validate(recorded)
    location = config.get("token_location_id", "local")
    if (not isinstance(location, str) or not re.fullmatch(r"local|[a-f0-9]{32}", location)
            or recorded.get("token_location_id", "local") != location
            or any(getattr(saved_settings, key) != getattr(run_settings, key)
                   for key in ("seed", "steps", "batch_size", "sampling"))):
        raise mismatch("The run and saved step do not share the same batch and input settings.")
    source = SavedInputSource(manifest.run_id, manifest.step, manifest.revision, manifest.format)
    evidence = recorded["input_evidence"]
    train, val = (SplitEvidence(entry["tokens"], entry["text_sha256"], entry["ids_sha256"])
                  for entry in (evidence["splits"]["train"], evidence["splits"]["val"]))
    rng = decode.cpu_batch_rng(checked) if include_batch_rng and source.format == "checkpoint" else None
    return TrainingInputs(source, tokeniser, evidence["dataset_id"], evidence["dataset_fingerprint"],
                          recorded["trained_on"]["dataset_private"], location, train, val,
                          BatchSettings(saved_settings.batch_size, manifest.architecture.block_size,
                                        saved_settings.steps, saved_settings.sampling, saved_settings.seed,
                                        manifest.architecture.use_causal_mask), rng)


def _measure_inputs(store: RunStore, selected: _Selection, measure: Callable[[TrainingInputs], T],
                    include_batch_rng: bool) -> T:
    with _checked_archive(store, selected) as (checked, manifest, schema, tokeniser):
        inputs = _training_inputs(selected, checked, manifest, tokeniser, include_batch_rng)
    del checked, manifest, schema, tokeniser
    return measure(inputs)


@contextmanager
def _public_read_errors():
    """Use the same public diagnostics during a read and a delayed claim."""
    try:
        yield
    except UnsafeFile as error:
        raise decode.unreadable() from error
    except LabError as error:
        if error.code == "run_unreadable":
            raise LabError(error.code, "This run's saved record is unreadable.",
                           "Choose another run or restore its original record.", status=409) from error
        if error.code in {"archive_files", "location_offline", "location_record_damaged", "location_write_failed"}:
            raise LabError(error.code, "The recorded storage location could not be read safely.",
                           "Reconnect the original location and check its saved files.", status=409) from error
        raise
    except FileNotFoundError as error:
        raise LabError("checkpoint_not_found", "The selected saved file is missing.",
                       "Check its storage location and choose a saved step.", status=404) from error
    except (MemoryError, torch.OutOfMemoryError) as error:
        raise LabError("out_of_memory", "There was too little memory for this inspection.",
                       "Choose a smaller saved model.", status=503) from error
    except OSError as error:
        raise LabError("checkpoint_read_failed", "The selected saved file could not be read.",
                       "Check that its storage is connected and readable.", status=503) from error


@contextmanager
def _protected_sources(data_dir: Path, sources: tuple[Source, ...], maximum: int):
    if not 1 <= len(sources) <= maximum:
        raise ValueError("The selection has too many saved steps.")
    with _public_read_errors(), catalogue_runtime.external_read(data_dir, host_owned=True), ExitStack() as held:
        store = RunStore(data_dir)
        with storage.transfer_lock:
            selected = []
            for source in sources:
                try:
                    selected.append(_select(store, source.run_id, source.request))
                except LabError as error:
                    error.step = source.request.step
                    raise
            held.enter_context(retention_sources.protect(data_dir, tuple(
                SaveIdentity(run_id=item.run.id, step=item.request.step, format=item.format, version=item.version)
                for item in selected
            )))
        yield store, tuple(selected)


def reserve_source(data_dir: Path, source: Source):
    """Return one detachable managed lease for a bounded ready result."""
    from contextlib import nullcontext
    from modellab.catalogue.owner import current

    if current(data_dir) is None or catalogue_runtime.reading(data_dir):
        return nullcontext()
    with _public_read_errors(), storage.transfer_lock:
        selected = _select(RunStore(data_dir), source.run_id, source.request)
        identity = SaveIdentity(run_id=source.run_id, step=source.request.step,
                                format=selected.format, version=selected.version)
        return retention_sources.protect(data_dir, (identity,))


@contextmanager
def protect_sources(data_dir: Path, sources: tuple[Source, ...]):
    """Protect a complete bounded operation cohort before its first numerical read."""
    with _protected_sources(data_dir, sources, 4):
        yield


@contextmanager
def _selected_sources(data_dir: Path, sources: tuple[Source, ...]):
    """Select exact identities and recheck them after the caller assembles its result."""
    with _protected_sources(data_dir, sources, 2) as (store, selected):
        yield store, selected
        with storage.transfer_lock:
            for item in selected:
                _recheck(store, item)


def _observe_selected(data_dir: Path, sources: tuple[Source, ...],
                      measure: Callable[[RunStore, _Selection, Source], T]) -> tuple[T, ...]:
    """Pin one or two states, measure each once, then recheck both before publication."""
    with _selected_sources(data_dir, sources) as (store, selected):
        return tuple(measure(store, item, source) for item, source in zip(selected, sources, strict=True))


def _observe(data_dir: Path, sources: tuple[Source, ...],
             measure: Callable[[Observation], T]) -> tuple[T, ...]:
    return _observe_selected(data_dir, sources,
                             lambda store, selected, source: _measure(store, selected, measure, source.include_optimiser))


@contextmanager
def admission():
    """Refuse immediately, including on the HTTP event loop before worker dispatch."""
    if not _slot.acquire(blocking=False):
        raise LabError("model_state_busy", "A saved model inspection is already in progress.",
                       "Try again when it finishes.", status=409)
    try:
        yield _observe
    finally:
        _slot.release()


def verify_browser_source(data_dir: Path, source: Source, tab: str):
    """Issue an opaque receipt after verifying the exact public saved revision."""
    from modellab.training.retention import browser as retention_browser

    retention_browser.require_managed(data_dir)
    if source.request.expected_revision is None or source.request.format is None:
        raise ValueError("Browser protection requires an exact format and revision.")

    def check(store, selected, _):
        with _checked_archive(store, selected) as (_, manifest, _, _):
            verified = _claim_check(store, selected)
            private = selected.run.config["trained_on"]["dataset_private"]
            return retention_browser.issue(data_dir, tab, retention_browser.VerifiedSource(
                verified.source, manifest.revision, private, verified,
            ))

    with admission():
        receipt, = _observe_selected(data_dir, (source,), check)
        return receipt


def observe(data_dir: Path, sources: tuple[Source, ...],
            measure: Callable[[Observation], T]) -> tuple[T, ...]:
    """Synchronously admit and measure one or two exact steps, including across runs."""
    with admission() as admitted:
        return admitted(data_dir, sources, measure)


def _mib(size: int) -> str:
    """A byte limit as people read it: "32 MiB", or the exact bytes when not whole MiB."""
    return f"{size // 1024**2} MiB" if size % 1024**2 == 0 else f"{size:,}-byte"


def _observe_eval(
    data_dir: Path, sources: tuple[Source, ...], *, max_archive_bytes: int,
    prepare: Callable[[Manifest, ReadyTokeniser], P],
    materialise: Callable[[GPT, dict[str, torch.Tensor]], GPT],
    evaluate: Callable[[GPT, P, Callable[[], None]], T],
    finish: Callable[[tuple[T, ...]], bytes], check_stop: Callable[[], None],
) -> bytes:
    """Calculate on disposable CPU eval models through trusted, request-local callbacks."""
    if any(source.request.expected_revision is None or source.include_optimiser for source in sources):
        raise LabError("prompt_source_incomplete", "Choose exact saved revisions for the prompt.",
                       "Reopen the selected saved steps and calculate again.", status=409)

    def run_arm(store, item):
        check_stop()
        with _checked_archive(store, item) as (checked, manifest, schema, tokeniser):
            plan = prepare(manifest, tokeniser)
            check_stop()
            _recheck(store, item)
            check_stop()
            weights, _ = _checked_cpu_weights(checked)
            model = materialise(schema, weights)
        del checked, schema, weights, tokeniser
        check_stop()
        return evaluate(model, plan, check_stop)

    check_stop()
    with _selected_sources(data_dir, sources) as (store, selected):
        largest = max(item.version[2] for item in selected)
        if largest > max_archive_bytes:
            # The limit is the caller's, so the words name it and the file's size; the
            # numbers are kept on the error for a caller that explains its own limit.
            error = LabError("checkpoint_revision_unavailable",
                             f"A selected saved file is {largest:,} bytes; this reading takes files of at most "
                             + (f"{_mib(max_archive_bytes)} ({max_archive_bytes:,} bytes)."
                                if max_archive_bytes % 1024**2 == 0 else f"{max_archive_bytes:,} bytes."),
                             "Reopen the saved steps and choose a smaller file.", status=413)
            error.file_bytes, error.limit_bytes = largest, max_archive_bytes
            raise error
        arms = tuple(run_arm(store, item) for item in selected)
        check_stop()
        raw = finish(arms)
        check_stop()
    check_stop()
    return raw


@contextmanager
def evaluation_admission():
    """Reserve the same saved-state slot before dispatching an exact evaluation."""
    with admission():
        yield _observe_eval


def observe_embedding(data_dir: Path, source: Source, *, check_shape: Callable[[int, int], None],
                      measure: Callable[[Manifest, ReadyTokeniser, bytes, Callable[[bool], None]], T],
                      check_stop: Callable[[], None]) -> T:
    """Copy one exact native token embedding table, with a short-lived vocabulary and a durable identity check."""
    if source.request.expected_revision is None:
        raise LabError("projection_source_mismatch", "Choose the exact saved revision first.", status=409)

    def read(store, selected, _):
        check_stop()
        with _checked_archive(store, selected) as (checked, manifest, schema, tokeniser):
            # The caller limits the entire table and fit before native decoding.
            check_shape(manifest.architecture.vocab_size, manifest.architecture.n_embd)
            check_stop()
            weights, _ = _checked_cpu_weights(checked)
            table = weights["tok_emb.weight"].detach().numpy().astype("<f4", copy=False).tobytes(order="C")
        del checked, schema, weights
        check_stop()
        pinned = _claim_check(store, selected)
        private_confirmation = source.request.confirm_private

        def recheck(confirm_private: bool) -> None:
            if confirm_private is not private_confirmation:
                raise LabError("private_training_data", "This claim requires the original privacy confirmation.", status=403)
            with _public_read_errors():
                pinned()

        return measure(manifest, tokeniser, table, recheck)

    with admission():
        observed, = _observe_selected(data_dir, (source,), read)
    return observed


def _observe_inputs(data_dir: Path, source: Source, measure: Callable[[TrainingInputs], T], *,
                    include_batch_rng: bool = False) -> T:
    result, = _observe_selected(data_dir, (source,), lambda store, selected, _:
                                _measure_inputs(store, selected, measure, include_batch_rng))
    return result


@contextmanager
def input_admission():
    """Reserve the shared reader before dispatching an inputs-only observation."""
    with admission():
        yield _observe_inputs


def observe_inputs(data_dir: Path, source: Source, measure: Callable[[TrainingInputs], T], *,
                   include_batch_rng: bool = False) -> T:
    """Read an exact saved GPT's inputs without materialising model or optimiser tensors."""
    with input_admission() as admitted:
        return admitted(data_dir, source, measure, include_batch_rng=include_batch_rng)


def _capture_state(checked, manifest: Manifest, selected: _Selection) -> None:
    arch, settings = manifest.architecture, manifest.settings
    for name, actual, limit in (
        ("parameters", arch.parameter_count, MAX_PARAMETERS),
        ("vocabulary tokens", arch.vocab_size, MAX_VOCAB),
        ("layers", arch.n_layer, MAX_LAYERS),
        ("attention heads", arch.n_head, MAX_HEADS),
        ("features", arch.n_embd, MAX_WIDTH),
        ("input positions", arch.block_size, MAX_CONTEXT),
        ("batch rows", settings.batch_size, MAX_BATCH),
        ("scheduled updates", settings.steps, 100_000),
    ):
        if actual > limit:
            raise LabError("debugger_budget", f"This save uses {actual:,} {name}. The capture limit is {limit:,}.",
                           "Choose an earlier eligible run or start a small CPU training experiment.", status=413)
    if manifest.step >= settings.steps:
        raise capture_failure("debugger_no_scheduled_update")
    saved = checked.metadata
    config = saved["config"]
    recorded = selected.run.config
    if settings != TrainingSettings.model_validate(recorded) or is_training_lesson(config) != is_training_lesson(recorded):
        raise capture_failure("debugger_source_mismatch")
    if config.get("device", "auto") not in ("auto", "cpu") or recorded.get("device", "auto") not in ("auto", "cpu"):
        raise capture_failure("debugger_unsupported_device")
    try:
        source_device = training_rng_device(saved, arch.dropout)
    except SavedDropoutStateError as error:
        raise capture_failure("debugger_dropout_state_unavailable") from error
    if source_device not in (None, "cpu"):
        raise capture_failure("debugger_unsupported_device")
    native = saved["optimiser"]["state"]
    if (any(tensor.storage.device != "cpu" for tensor in saved["model"].values()) or any(
            isinstance(tensor, header.Tensor) and tensor.storage.device != "cpu"
            for state in native.values() if type(state) is dict for tensor in state.values())):
        raise capture_failure("debugger_unsupported_device")
    for field, needed, code in (
        ("batch_rng", True, "debugger_batch_state_unavailable"),
        ("cpu_rng", bool(arch.dropout or manifest.step == 0 or is_training_lesson(config)), "debugger_dropout_state_unavailable"),
    ):
        if not needed and field not in saved:
            continue
        try:
            raw = decode.cpu_generator_state(checked, field)
            if raw is None:
                raise capture_failure(code)
            checked_cpu_rng_state(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
        except SavedDropoutStateError as error:
            raise capture_failure(code) from error


def _observe_capture(data_dir: Path, source: Source,
                     measure: Callable[[Manifest, TrainingInputs, bytes, Callable[[], None]], T], *,
                     check_stop: Callable[[], None]) -> T:
    def read(store, selected, _):
        check_stop()
        if selected.format != "checkpoint":
            raise capture_failure("debugger_weights_only")
        if selected.version[2] > MAX_ARCHIVE_BYTES:
            raise LabError("debugger_budget", "The saved file exceeds the 8 MiB capture limit.",
                           "Choose a smaller full CPU checkpoint.", status=413)
        with _checked_archive(store, selected) as (checked, manifest, schema, tokeniser):
            _capture_state(checked, manifest, selected)
            inputs = _training_inputs(selected, checked, manifest, tokeniser, True)
            archive = checked.data
        del checked, schema, tokeniser
        check_stop()
        claim = _claim_check(store, selected)
        retention_sources.keep_for_work(data_dir, (claim.source,))
        return measure(manifest, inputs, archive, claim)

    if source.request.expected_revision is None:
        raise capture_failure("debugger_source_mismatch")
    result, = _observe_selected(data_dir, (source,), read)
    return result


@contextmanager
def capture_admission():
    """Reserve one exact capture before dispatching work off the request thread."""
    with admission():
        yield _observe_capture
