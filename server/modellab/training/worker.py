"""The training worker: runs one training run at a time on a background thread.

The routes ask the worker to start, pause, resume or stop a run; the worker builds the
run's `TrainContext`, hands it to the run's model kind, and records how it ended.
Every change of status is written to the run's `status.json` and published on the
event bus as `{"type": "run.status", "run_id", "status", "error"}`, and every row the
kind reports is written to `metrics.jsonl` and published as it is.

Pause and stop are requests: the kind's loop honours them between steps, by calling
`wait_if_paused` and `should_stop`, so a step is never cut off half-way.

While a run trains, a `HardwareSampler` on a thread of its own records what the
machine is doing (`modellab/hardware.py`) to the run's `hardware.jsonl` and publishes
each row. It reads only the step the run has reported; the training loop knows
nothing of it. It also guards the disk: below three checkpoints' worth of free space the
run is warned about (`run.warning`, once), and below two it is stopped as a person's
stop would, with a `disk_low` error. A run that reports exhausted space or quota,
or fails with less than one checkpoint’s worth of space free, ends the same way. A run
stopped either way does not hand over to the
next queued run, which would only fill the same disk: the queue waits until a run is
next started or carried on, or the lab next starts.

A run asked for while another is training waits in the queue: it is stored with the
status "queued", and the queue is simply the queued runs, first in, first out by when
each joined (see `RunStore.queue`). Whenever the active run ends, however it ends, the worker starts the
next queued run. Pausing does not: a paused run still holds its place.
"""

import errno
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import torch
from torch import Tensor

from modellab import hardware
from modellab.config import pick_device
from modellab.datasets.encoded import EncodeStopped, token_source
from modellab.datasets.input_evidence import capture_evidence, mismatch
from modellab.datasets.provenance import trained_on
from modellab.datasets.shards import TokenSource, check_sampling
from modellab.datasets.store import using_dataset
from modellab import retention_host
from modellab.errors import LabError
from modellab.events import EventBus
from modellab.fine_tuning import NATIVE_MARKER
from modellab.kinds import registry
from modellab.kinds.base import ModelKind, TrainContext
from modellab.kinds.gpt_kind import GPTKind, mature_rng_overhead
from modellab import locations
from modellab.ngram.limits import MAX_TOKENISER_BYTES
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import ReadyTokeniser, get_tokeniser, read_ready_tokeniser
from modellab.training.embedding import EmbeddingTrainingState
from modellab.training.embedding_input import (
    CHECKPOINT_LIMIT, INPUT_EVIDENCE, EmbeddingInputs, checkpoint_destination, encoder_settings, recorded_settings,
    resolve_embedding_inputs,
)
from modellab.training.embedding_saved import checkpoint_changed, entry_version, read_embedding_step, unreadable
from modellab.training.lesson import LESSON_MARKER, LESSON_VERSION, has_training_lesson_marker, is_training_lesson
from modellab.training.loop import GPTTrainingState, prepare_gpt_state, read_checkpoint, step_file_version, verify_step_inputs
from modellab.training.continue_confirmation import continue_confirmation, require_continue_confirmation
from modellab.training.minilm_input import (
    CHECKPOINT_LIMIT as MINILM_CHECKPOINT_LIMIT,
    INPUT_EVIDENCE as MINILM_INPUT_EVIDENCE,
    AdmissionEvidence as MiniLMAdmission,
    MiniLMInputs, minilm_settings, prepare_minilm_inputs, recorded_evidence as recorded_minilm,
)
from modellab.training.minilm_loop import MiniLMTraining, open_minilm_training
from modellab.training.minilm_saved import ensure_checkpoint_space, latest_committed_step
from modellab.training.runs import RunInfo, RunStatus, RunStore, require_full_checkpoint
from modellab.training.weight_updates import weight_update_budget

if TYPE_CHECKING:
    from modellab.fine_tuning.native import NativeAdmission
    from modellab.tuning.chat_run import ChatInputs

logger = logging.getLogger(__name__)

OUT_OF_MEMORY_HINT = "Lower the batch size or the model size, or switch the device to CPU."
DEVICE_FAILED_HINT = "Switch the device to CPU and start the run again."

# How long the app waits, when it is shutting down, for the run to save and stop.
SHUTDOWN_SECONDS = 60.0

# The statuses a run can be carried on from: it ended before its last step.
RESUMABLE: set[RunStatus] = {"interrupted", "stopped", "failed"}

# How many runs may wait in the queue behind the one training.
QUEUE_LIMIT = 10


@dataclass
class TrainInputs:
    """The lab tokeniser and dataset splits a run trains on, or Nones for a kind that
    brings its own."""

    tokeniser: Tokeniser | None
    train_ids: Tensor | TokenSource | None  # (N_train,): the training split, as token ids
    val_ids: Tensor | TokenSource | None  # (N_val,): the validation split, as token ids

    tokeniser_bytes: bytes | None = None
    evidence: dict | None = None
    embedding: EmbeddingInputs | None = None
    minilm: MiniLMInputs | MiniLMAdmission | None = None
    chat: "ChatInputs | None" = None
    gpt2: object | None = None

    def close(self) -> None:
        """Release the opened shard readers, including after a refused admission."""
        for ids in (self.train_ids, self.val_ids):
            if isinstance(ids, TokenSource):
                ids.close()

    def measure(self, data_dir: Path, config: dict, should_stop=None, *, max_tokeniser_bytes=None) -> dict:
        """Hash both open splits and their source text with the bytes of the training tokeniser."""
        if self.tokeniser_bytes is None:
            # A caller may have constructed TrainInputs with the original three fields.
            ready = read_ready_tokeniser(data_dir, config["tokeniser_id"])
            if self.tokeniser is None or self.tokeniser.to_json() != ready.tokeniser.to_json():
                raise mismatch("The supplied tokeniser differs from the saved tokeniser.")
            self.tokeniser_bytes = ready.raw
        self.evidence = capture_evidence(data_dir, config, self.tokeniser_bytes, self.train_ids, self.val_ids,
                                         should_stop=should_stop, vocab_size=self.tokeniser.vocab_size,
                                         max_tokeniser_bytes=max_tokeniser_bytes)
        return self.evidence

    def sizes(self) -> tuple[int, int]:
        """How many tokens each split has, 0 when the kind brings its own data."""
        if self.train_ids is None or self.val_ids is None:
            return 0, 0
        return len(self.train_ids), len(self.val_ids)


def prepare_inputs(data_dir: Path, config: dict, should_stop: Callable[[], bool] | None = None, *,
                   map_above: int | None = None, ready: ReadyTokeniser | None = None) -> TrainInputs:
    """Load the tokeniser named in `config` and both splits of its dataset as token ids.

    The ids are encoded once per dataset and tokeniser and kept as shards
    (`datasets/encoded.py`), a byte-pair encode in a child process, so a run starting
    does not slow one training; each split is a `TokenSource` reading them.
    A queued caller can cancel its own wait with `should_stop`. `map_above` overrides
    the byte threshold for mapping each split from disk.
    A config without both a `dataset_id` and a `tokeniser_id` belongs to a kind that
    brings its own tokeniser and data, and gets Nones. Raises `tokeniser_not_found`,
    `tokeniser_not_ready`, `dataset_not_found`, `encoding_failed` or `bad_sampling`.
    """
    if "dataset_id" not in config or "tokeniser_id" not in config:
        return TrainInputs(tokeniser=None, train_ids=None, val_ids=None)
    check_sampling(config)
    ready = ready or read_ready_tokeniser(data_dir, config["tokeniser_id"])

    def encode(split) -> TokenSource:
        if should_stop is not None and should_stop():
            raise EncodeStopped
        return token_source(data_dir, config["dataset_id"], config["tokeniser_id"], split, should_stop=should_stop,
                            frozen=ready, location_id=config.get("token_location_id", "local"), map_above=map_above)

    train_ids = encode("train")
    try:
        return TrainInputs(ready.tokeniser, train_ids, encode("val"), tokeniser_bytes=ready.raw)
    except BaseException:
        train_ids.close()
        raise


def prepare_training_inputs(data_dir: Path, kind_id: str, config: dict,
                            should_stop: Callable[[], bool] | None = None, *, recorded=False) -> TrainInputs:
    """Choose checked corpus inputs before the legacy tokeniser/dataset path."""
    if kind_id == "gpt2_lora":
        from modellab.fine_tuning.gpt2_training import recorded_inputs, unavailable
        if not recorded:
            raise unavailable()
        return TrainInputs(None, None, None, gpt2=recorded_inputs(config))
    if kind_id == "chat_tuning":
        if not recorded:
            from modellab.kinds.chat_tuning_kind import dedicated_reader_required
            raise dedicated_reader_required()
        from modellab.tuning.chat_run import recorded_inputs
        return TrainInputs(None, None, None, chat=recorded_inputs(config))
    if kind_id == "gpt":
        if recorded and NATIVE_MARKER in config:
            from modellab.fine_tuning.native import open_recorded_inputs
            return open_recorded_inputs(data_dir, config, should_stop)
        # Check before any encoding, since GPT validates against opened splits.
        read_mode = config.get("token_read_mode", "auto")
        if read_mode not in ("auto", "mapped"):
            raise LabError("bad_config", "token_read_mode must be auto or mapped.",
                           "Choose Automatic or Read token windows from disk.")
        if read_mode == "mapped":
            return prepare_inputs(data_dir, config, should_stop, map_above=0)
    if kind_id == "minilm":
        def check_stop():
            if should_stop is not None and should_stop():
                raise EncodeStopped

        minilm = recorded_minilm(config)[1] if recorded else prepare_minilm_inputs(data_dir, minilm_settings(config), check_stop)
        return TrainInputs(None, None, None, minilm=minilm)
    if kind_id != "embedding":
        return prepare_inputs(data_dir, config, should_stop)
    settings = recorded_settings(config) if recorded else encoder_settings(config)
    inputs = resolve_embedding_inputs(data_dir, settings.pair_bundle_id, should_stop=should_stop)
    return TrainInputs(None, None, None, embedding=inputs)


def _check_input_kind(kind_id: str, inputs: TrainInputs) -> None:
    from modellab.fine_tuning.gpt2_training import Gpt2Inputs
    if (kind_id == "gpt2_lora") != isinstance(inputs.gpt2, Gpt2Inputs):
        raise LabError("bad_config", "Typed GPT-2 inputs are required.", status=422)
    from modellab.tuning.chat_run import ChatInputs
    if inputs.chat is not None and not isinstance(inputs.chat, ChatInputs):
        raise LabError("bad_config", "Typed chat inputs are required.", status=422)
    compatible = ((kind_id == "embedding") == (inputs.embedding is not None)
                  and (kind_id == "minilm") == (inputs.minilm is not None)
                  and (kind_id == "chat_tuning") == (inputs.chat is not None))
    if not compatible or (kind_id in {"embedding", "minilm", "chat_tuning", "gpt2_lora"} and any(value is not None for value in
            (inputs.tokeniser, inputs.train_ids, inputs.val_ids, inputs.tokeniser_bytes, inputs.evidence))):
        raise LabError("bad_config", "The prepared inputs do not belong to this model kind.",
                       "Use only the settings and inputs of the selected model kind.", status=422)


def _recorded(data_dir: Path, new) -> dict:
    """The config a new run is stored with: its settings, and what it trains on, so a
    result can be traced to the exact data (`provenance.trained_on`). Worked out here,
    when the run is made, and never again."""
    if NATIVE_MARKER in new.config and (new.kind != "gpt" or new.native is None):
        _reject_native_marker(new.config)
    if new.kind == "gpt2_lora" or "gpt2_product" in new.config:
        from modellab.fine_tuning.gpt2_training import Gpt2Admission, recorded_inputs, unavailable
        if new.kind != "gpt2_lora" or not isinstance(new.gpt2,Gpt2Admission) or recorded_inputs(new.config) != new.inputs.gpt2:
            raise unavailable()
        new.gpt2.recheck()
        return new.config
    tokeniser_limit = MAX_TOKENISER_BYTES if new.native is not None else None
    if "tiny_laboratory" in new.config and not new.tiny:
        raise LabError("bad_config", "The tiny laboratory supplies its own worker operation.",
                       "Initialise a model in Tiny model laboratory.", status=422)
    if new.kind == "chat_tuning":
        from modellab.tuning.chat_run import recorded_inputs
        if recorded_inputs(new.config) != new.inputs.chat:
            raise LabError("chat_inputs", "The typed preparation changed.", status=409)
        return new.config
    if new.kind == "minilm":
        settings = minilm_settings(new.config)
        prepared = new.inputs.minilm
        if not isinstance(prepared, MiniLMInputs) or prepared.settings != settings:
            raise LabError("minilm_inputs", "The MiniLM preparation does not belong to these settings.",
                           "Prepare the selected pair bundle again.", status=409)
        return {**settings.recorded(), **checkpoint_destination(data_dir, settings.checkpoint_location_id),
                MINILM_INPUT_EVIDENCE: prepared.evidence.model_dump()}
    if new.kind == "embedding":
        settings = encoder_settings(new.config)
        if new.inputs.embedding.evidence["bundle_id"] != settings.pair_bundle_id:
            raise unreadable("The admitted prepared corpus belongs to a different run.")
        return {**settings.model_dump(), **checkpoint_destination(data_dir, settings.checkpoint_location_id),
                INPUT_EVIDENCE: new.inputs.embedding.evidence}
    if new.inputs is None or new.inputs.train_ids is None:
        return new.config
    try:
        provenance = trained_on(data_dir, new.config, len(new.inputs.train_ids), max_tokeniser_bytes=tokeniser_limit)
    except FileNotFoundError:
        # The tokeniser can be deleted until a run records its id. Report that
        # through the same not-found error as the initial input check.
        get_tokeniser(data_dir, new.config["tokeniser_id"])
        raise
    labels = {}
    for role in ("token", "checkpoint"):
        if (lid := new.config.get(f"{role}_location_id", "local")) != "local":
            labels[f"{role}_location_name"] = locations.location_name(data_dir, lid)
    config = {**new.config, **labels, "trained_on": provenance}
    if new.kind == "gpt":
        evidence = new.inputs.measure(data_dir, config, max_tokeniser_bytes=tokeniser_limit)
        if (provenance["tokeniser_sha256"] != evidence["tokeniser_sha256"]
                or provenance["dataset_fingerprint"] != evidence["dataset_fingerprint"]):
            raise mismatch("The training inputs changed while the run was being prepared.")
        if new.native is not None:
            new.native.validate_record(evidence, provenance)
        config["input_evidence"] = evidence
        # The lesson admission route supplies the marker. Put it in the record
        # made here too, so an old arbitrary setting cannot give a run lesson semantics.
        if has_training_lesson_marker(new.config):
            provenance[LESSON_MARKER] = LESSON_VERSION
    if new.tiny:
        from modellab.tiny import journal
        if len(journal.encoded(config)) > journal.OVERHEAD // 2:
            raise journal.problem("These saved input settings exceed the tiny run’s metadata allowance.")
    return config


# Under this many parameters, "auto" means the CPU. A small model's steps are many small
# sums, and a graphics processor spends about as long launching each one and copying
# data to it as doing it, so for small models the CPU is usually as fast or faster. The
# boundary is a judgement, not measured on every machine (and not measured on a Mac
# at all while this was written); the device can always be chosen by hand.
AUTO_CPU_BELOW = 1_000_000


def model_parameters(kind: ModelKind, config: dict, inputs: TrainInputs) -> int | None:
    """How many parameters a run of `kind` with `config` will have, if the kind can say
    (a `parameter_count(config, vocab_size)` method); None otherwise."""
    count = getattr(kind, "parameter_count", None)
    if count is None:
        return None
    vocab_size = (inputs.embedding.data.tokeniser.vocab_size if inputs.embedding is not None
                  else inputs.tokeniser.vocab_size if inputs.tokeniser is not None else None)
    return count(config, vocab_size)


def resolve_device(config: dict, parameters: int | None = None) -> str:
    """The device a run with `config` computes on: its `device` if one is named, else
    ("auto", or none given) the CPU for a model of under `AUTO_CPU_BELOW` parameters and
    the machine's best device otherwise or when the size is not known. Raises
    `device_unavailable`."""
    device = config.get("device", "auto")
    if device not in (None, "auto"):
        return pick_device(device)
    if parameters is not None and parameters < AUTO_CPU_BELOW:
        return "cpu"
    return pick_device()


def _training_device(kind: ModelKind, config: dict, inputs: TrainInputs) -> str:
    if kind.id == "chat_tuning":
        return inputs.chat.identity.device
    if kind.id == "minilm":
        return "cpu"
    if kind.id == "gpt2_lora":
        _check_input_kind(kind.id,inputs)
        return "cpu"
    parameters = model_parameters(kind, config, inputs)
    device = resolve_device(config, parameters)
    if kind.id == "gpt" and config.get("measure_weight_updates") is True and parameters is not None:
        weight_update_budget(parameters, device)
    return device


def _check_initial_room(data_dir: Path, kind: GPTKind, config: dict, inputs: TrainInputs) -> None:
    """Check room for the first write without requiring all scheduled saves to fit today."""
    size = kind.step_bytes(config, inputs.tokeniser.vocab_size,
                           tokeniser_bytes=len(inputs.tokeniser_bytes or b"")).initial
    with locations.location_root(data_dir, config.get("checkpoint_location_id", "local")) as folder:
        try:
            free = hardware._disk_free(folder.path)
        except OSError:
            return  # the actual save will still report a disk error
    if free < size:
        raise LabError("disk_low", f"The starting checkpoint needs about {size:,} bytes, and the selected drive has "
                       f"{free:,} bytes free.", "Free space or choose a different location for saved weights.", status=507)


def check_can_train(data_dir: Path, kind_id: str, config: dict, inputs: TrainInputs | None = None) -> TrainInputs:
    """Everything a new run is checked for before it is created: its kind exists, its
    tokeniser and dataset load, its settings pass the kind's checks against the splits'
    sizes, and its device is here. Returns the inputs, so they are not built twice;
    `inputs` already built for the same dataset and tokeniser are checked, not rebuilt."""
    kind = registry.get(kind_id)
    with ExitStack() as opened:
        if inputs is None:
            inputs = prepare_training_inputs(data_dir, kind_id, config)
            opened.callback(inputs.close)
        _check_input_kind(kind_id, inputs)
        kind.validate(config, *inputs.sizes())
        _training_device(kind, config, inputs)
        if isinstance(kind, GPTKind) and config.get("save_initial") is True:
            _check_initial_room(data_dir, kind, config, inputs)
        if kind.id == "minilm":
            with locations.location_root(data_dir, minilm_settings(config).checkpoint_location_id) as folder:
                ensure_checkpoint_space(data_dir, folder.path)
        opened.pop_all()
    return inputs


def _reject_native_marker(config: dict) -> None:
    if NATIVE_MARKER in config:
        raise LabError("bad_config", "Fine-tuning supplies its own starting evidence.",
                       "Start from a saved GPT step using fine-tuning.", status=422)


def admit_run(worker: "TrainingWorker", kind: str, config: dict, *,
              prepare: Callable[[Path, str, dict], TrainInputs] = check_can_train) -> RunInfo:
    """The shared HTTP and Python admission path, with queue capacity checked twice."""
    _reject_native_marker(config)
    worker.check_queue_room()
    inputs = prepare(worker.data_dir, kind, config)
    [run] = worker.create_runs([NewRun(kind, config, inputs)])
    return run


def checkpoint_estimate(kind: ModelKind, config: dict, inputs: TrainInputs) -> int | None:
    """The bytes one full checkpoint of a run of `kind` with `config` takes, from the
    kind's `disk_estimate` if it has one; None otherwise."""
    if inputs.embedding is not None:
        return inputs.embedding.checkpoint_estimate()
    estimate = getattr(kind, "disk_estimate", None)
    if estimate is None:
        return None
    vocab_size = inputs.tokeniser.vocab_size if inputs.tokeniser is not None else None
    disk = estimate(config, vocab_size)
    if not disk or not disk.get("checkpoints"):
        return None
    return disk["checkpoint_bytes"] // disk["checkpoints"]


def _checkpoint_reservation(mature: int, pending_initial: int) -> int:
    """The downloader reserves a multiple of this size. Round up its share of zero."""
    each, remainder = divmod(pending_initial, hardware.WARN_CHECKPOINTS)
    return mature + each + int(remainder > 0)


def _disk_errno(error: BaseException) -> int | None:
    """Whether `error`, or an error it was raised from, is the disk (or the person's
    disk quota) running out of space."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in (errno.ENOSPC, errno.EDQUOT):
            return current.errno
        current = current.__cause__ or current.__context__
    return None


def is_disk_full(error: BaseException) -> bool:
    """Whether the operating system reported exhausted space or disk quota."""
    return _disk_errno(error) is not None


def error_info(error: BaseException) -> dict:
    """What to store and show for a run that failed with `error`: `{"code", "message", "hint"}`."""
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    # CUDA raises its own out-of-memory error; Apple's MPS raises a plain RuntimeError.
    if isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower()
    ):
        return {
            "code": "out_of_memory",
            "message": f"The device ran out of memory: {error}",
            "hint": OUT_OF_MEMORY_HINT,
        }
    # Apple's GPU backend (MPS) does not implement every operation, and says so in the
    # message; the same run works on the CPU.
    text = str(error)
    if "mps" in text.lower() or "not implemented for" in text:
        return {
            "code": "training_failed",
            "message": f"Training failed on the device: {error}",
            "hint": DEVICE_FAILED_HINT,
        }
    return {
        "code": "training_failed",
        "message": f"Training failed: {error}",
        "hint": "Look at the settings and start the run again; if it fails again, the lab's log has the details.",
    }


def mark_interrupted_runs(store: RunStore) -> None:
    """Mark as interrupted every run left running or paused, for use when the lab starts.

    No thread survives a restart, so such a run would otherwise look busy for ever.
    An interrupted run can be carried on from its last checkpoint. Queued runs stay
    queued: they had not started, and the worker starts the first once the lab is up.
    Temporary files a save cut short left behind are deleted too.
    """
    store.clear_temporary_files()
    for run in store.list():
        previous = run.hardware_summary if isinstance(run.hardware_summary, dict) else {}
        old_interruption = run.status == "interrupted" and not previous.get("duration_incomplete")
        if run.status not in ("running", "paused") and not old_interruption:
            continue
        device = run.config.get("device") or "auto"
        if device == "auto":
            device = "unknown"
        try:
            active, resolved = store.hardware_session(run.id)
            if old_interruption and active is not None:
                continue  # already recovered using its recorded session id
            device = resolved or device
            summary = _interrupted_summary(store, run, active, device)
        except (LabError, OSError, ValueError, AttributeError, TypeError):
            logger.exception("Could not read the recorded time of interrupted run %s", run.id)
            summary = {**(previous or hardware.summarise([], [], device, 0)),
                       "device": device, "duration_incomplete": True}
        # Save the count and the status together so restarting recovery is safe.
        store.update_status(run.id, {"status": "interrupted", "error": None, "hardware_summary": summary})


def _interrupted_summary(store: RunStore, run: RunInfo, active: str | None, device: str) -> dict:
    """Recover only the interrupted sampler's observed elapsed seconds. Nothing
    records the time from its final reading to the crash or the restart."""
    previous = run.hardware_summary if isinstance(run.hardware_summary, dict) else {}
    rows = store.read_hardware(run.id)
    last = rows[-1] if rows else {}
    counted = previous.get("session")
    duration = float(previous.get("duration_s") or 0)
    if active and active == counted:
        return previous  # the summary reached disk before the final status did

    # Before launches kept a session id, a retained counted marker identifies
    # the earlier sessions. A rewind can remove that marker: then abstain.
    after_counted = not previous
    elapsed_by_session = {}
    for row in rows:
        session = row.get("session")
        if not isinstance(session, str):
            continue
        if not active and session == counted:
            after_counted = True
            elapsed_by_session.clear()
            continue
        if (active and session != active) or (not active and not after_counted):
            continue
        elapsed = row.get("elapsed_s")
        if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0:
            elapsed_by_session[session] = max(elapsed_by_session.get(session, 0), elapsed)
    duration += sum(elapsed_by_session.values())
    if device == "unknown" and active and last.get("session") == active and "gpu" in last:
        gpu = last["gpu"]
        if gpu is None:
            device = "cpu"
        elif isinstance(gpu, dict) and gpu.get("kind") in ("mps", "cuda"):
            device = gpu["kind"]
    steps = [row for row in store.read_metrics(run.id) if row.get("type") == "run.step"]
    return {**hardware.summarise(rows, steps, device, duration), "session": last.get("session"),
            "duration_incomplete": True}


@dataclass
class _PreparedCheckpoint:
    state: GPTTrainingState | EmbeddingTrainingState | MiniLMTraining | None
    run_config: dict
    version: tuple[int, ...] | None


@dataclass
class NewRun:
    """A run to create: its kind, its settings, the inputs already built from them, and
    its experiment tag (see `RunInfo.experiment`), if it belongs to one."""

    kind: str
    config: dict
    inputs: TrainInputs
    experiment: dict | None = None
    tiny: bool = field(default=False, kw_only=True)
    native: "NativeAdmission | None" = field(default=None, kw_only=True)
    gpt2: object | None = field(default=None, kw_only=True)
    run_id: str | None = None  # chosen beforehand with `RunStore.new_id`, or None for a new one


class TrainingWorker:
    """Trains one run at a time on a background thread, and takes pause, resume and stop
    requests for it from any thread."""

    def __init__(self, data_dir: Path, bus: EventBus, store: RunStore):
        """A worker that trains runs from `store`, with inputs from `data_dir`, and
        publishes on `bus`. Nothing runs until `start` is called."""
        self.data_dir = Path(data_dir)
        self.bus = bus
        self.store = store
        # One condition guards the state below and wakes a paused run when it changes.
        # Its lock is re-entrant, so a method holding it can call another that takes it.
        self._changed = threading.Condition(threading.RLock())
        self._host = retention_host.current()
        self._thread: threading.Thread | None = None
        self._run_id: str | None = None
        self._paused = False
        self._stop_requested = False
        # Whether the training loop has been told to stop (see `_should_stop`).
        self._stop_seen = False
        # Set by `shutdown`: a run ending then must not start the next one.
        self._closing = False
        self._minilm_force_stop = threading.Event()
        self._minilm_in_progress = False
        # The queued run whose inputs are loading to start it next (see `_hand_over`),
        # or None. It holds the worker's one place as `_run_id` does, so nothing else
        # starts meanwhile, but without the lock held while it loads.
        self._starting: str | None = None
        # The thread that made that claim, so only it gives the claim up (see
        # `_hand_over_safely`).
        self._starting_thread: int | None = None
        self._starting_token = None
        self._starting_cancel = None
        self._gpt2_lease = None
        self.gpt2_runs = None
        self._gpt2_force_stop = threading.Event()
        self._auxiliary = None
        self._auxiliary_scans = {}
        self._pending_custody = {}
        # Whether the active run draws dropout from PyTorch's shared CPU generator (see
        # `shares_cpu_generator`).
        self._run_uses_cpu_dropout = False
        # The active run's hardware sampler, its device, the last step it reported (all
        # the sampler reads of the run), and the error it is being stopped with if the
        # disk ran low (see `_stop_for_low_disk`).
        self._sampler: hardware.HardwareSampler | None = None
        self._device: str | None = None
        self._step_now = 0
        self._low_disk: dict | None = None
        # The size of one checkpoint of the active run, or None while it is not known.
        self._checkpoint_bytes: Callable[[], int | None] = lambda: None
        self._initial_checkpoint_bytes = 0
        self._initial_checkpoint_pending = False

    @property
    def active_run_id(self) -> str | None:
        """The run being trained (or paused) now, or None."""
        with self._changed:
            return self._run_id

    def work_status(self) -> tuple[str | None, int, bool]:
        """Snapshot the active run, waiting count and whether training owns work."""
        with self._changed:
            queued = len(self.store.queue())
            return self._run_id, queued, self._busy() or bool(self._auxiliary_scans) or bool(self._pending_custody)

    def pending_job_custody(self, **identity):
        """Issue reset-visible evidence before job persistence/thread registration."""
        from .custody import issue
        return issue(self, **identity)

    def auxiliary_operation(self, operation_id, cancelled):
        """Reserve the one model slot for an explicitly admitted auxiliary job."""
        from .auxiliary import operation
        return operation(self, operation_id, cancelled)

    def auxiliary_job(self, *, operation_id, kind, check_stop):
        """Give scans reset ownership and native jobs the shared model slot."""
        from .auxiliary import job
        return job(self, operation_id=operation_id, kind=kind, check_stop=check_stop)

    def verifies_auxiliary_lease(self, lease):
        """Check concrete current model ownership without blocking native callbacks."""
        from .auxiliary import verifies
        return verifies(self, lease)

    def shares_cpu_generator(self) -> bool:
        """Whether this kind may use the CPU dropout generator without the GPT's lock."""
        with self._changed:
            return self._run_id is not None and self._run_uses_cpu_dropout

    def _busy(self) -> bool:
        """Whether a new run must wait its turn: one is training or about to, or others
        are already waiting (they go first). Call with `_changed` held."""
        return (self._run_id is not None or self._starting is not None
                or self._auxiliary is not None or bool(self.store.queue()))

    def checkpoint_bytes_ahead(self) -> int | None:
        """Per-checkpoint disk allowance for downloads, or None with no run ahead.

        Downloads leave three of these free. When an initial file is still pending,
        the combined allowance also leaves space for that file before the larger ones.
        """
        with self._changed:
            active, size = self._run_id, self._checkpoint_bytes
            pending_initial = self._initial_checkpoint_bytes if self._initial_checkpoint_pending else 0
        if active is not None:
            mature = size() or self.store.latest_checkpoint_bytes(active)
            return _checkpoint_reservation(mature, pending_initial) if mature else None
        queued = self.store.queue()
        if not queued:
            return None
        try:
            run = self.store.get(queued[0], measure=False)
            latest = self.store.latest_checkpoint_bytes(run.id)
            if latest and (run.kind != "gpt" or any(step > 0 for step in run.checkpoints)):
                # An older ordinary save may omit the receipt and CPU dropout state.
                return latest + (mature_rng_overhead(run.config) if run.kind == "gpt" else 0)
            if run.kind == "embedding":
                # No read or re-fit is needed just to keep a queued run's disk space free.
                return CHECKPOINT_LIMIT
            tokeniser_id = run.config.get("tokeniser_id")
            kind = registry.get(run.kind)
            if isinstance(kind, GPTKind) and tokeniser_id:
                tokeniser = read_ready_tokeniser(self.data_dir, tokeniser_id)
                sizes = kind.step_bytes(run.config, tokeniser.tokeniser.vocab_size,
                                        tokeniser_bytes=len(tokeniser.raw) if "input_evidence" in run.config else 0)
                return _checkpoint_reservation(sizes.checkpoint, 0 if run.checkpoints else sizes.initial)
            vocab_size = get_tokeniser(self.data_dir, tokeniser_id).vocab_size if tokeniser_id else None
            estimate = getattr(kind, "disk_estimate", None)
            disk = estimate(run.config, vocab_size) if estimate is not None else None
            return disk["checkpoint_bytes"] // disk["checkpoints"] if disk and disk.get("checkpoints") else None
        except LabError:
            return None

    def check_queue_room(self, joining: int = 1) -> None:
        """Raise `queue_full` unless `joining` more runs can wait in the queue.

        Called by the routes before the inputs load, so a refusal is quick; checked
        again under the lock when the runs are made. A run that can start at once
        does not wait, so it takes no place.
        """
        # The condition's lock is re-entrant, so this is also called with it held.
        with self._changed:
            waiting = len(self.store.queue())
            waits = joining if self._busy() else joining - 1
            if waiting + waits <= QUEUE_LIMIT:
                return
            raise LabError(
                "queue_full",
                f"{waiting} runs are already waiting, and the queue holds at most {QUEUE_LIMIT}.",
                "Wait for a run to finish, or stop a queued one to take it out of the queue.",
                status=409,
            )

    def check_can_delete(self, run_id: str, action: str = "delete") -> None:
        """Raise `run_in_progress` if `run_id`'s files are in use by training, or
        `run_queued` if it is waiting to train, so it cannot be deleted now. Call with
        `_changed` held, so the run cannot start between this check and the deletion."""
        try:
            current = self.store.get(run_id, measure=False)
            status = current.status
            if current.kind == "gpt2_lora" and current.checkpoint_operation_pending:
                raise LabError("gpt2_publication_pending", "Checkpoint publication needs exact recovery before deletion or movement.",status=409)
        except LabError as error:
            # A damaged run can be deleted, as its error suggests. A transfer
            # requires a readable run so we can establish where its weights belong.
            if action != "delete" or error.code in {"run_not_found", "gpt2_publication_pending"}:
                raise
            status = None
        if (self._run_id == run_id or (self._starting == run_id and status != 'queued')
                or status in ("running", "paused")):
            raise LabError(
                "run_in_progress",
                f"The run {run_id} is still preparing or training, so its files are in use.",
                f"Stop it and wait for its work to finish, then {action} it.",
                status=409,
            )
        if status == "queued":
            raise LabError(
                "run_queued",
                f"The run {run_id} is waiting in the queue to train.",
                f"Stop it to take it out of the queue, then {action} it.",
                status=409,
            )

    def storage_operation[T](self, run_id: str, start: Callable[[], T]) -> T:
        """Reserve a transfer while a competing Continue or queue start is excluded."""
        with self._changed:
            if self.store.get(run_id, measure=False).kind == "chat_tuning":
                from modellab.kinds.chat_tuning_kind import dedicated_reader_required
                raise dedicated_reader_required()
            self.check_can_delete(run_id, action="move")
            return start()

    def delete_tokeniser[T](self, tokeniser_id: str, remove: Callable[[], T]) -> T:
        """Move a tokeniser aside for deletion only while no stored run refers to it."""
        with self._changed:
            users = self.store.runs_using_tokeniser(tokeniser_id)
            if users:
                raise LabError(
                    "tokeniser_in_use",
                    f"Run {users[0]} uses this tokeniser.",
                    "Delete the runs that use this tokeniser first.", status=409,
                )
            return remove()

    def delete(self, run_id: str) -> None:
        """Delete the run's folder and forget any model loaded from it; refused while it
        trains. Raises `run_not_found` or `run_in_progress`. A run whose files cannot be
        read can still be deleted: that is what its error says to do."""
        with self._changed:
            self.check_can_delete(run_id)
            self.store.delete(run_id)
            registry.forget_adapters(run_id)

    def delete_snapshots(self, run_id: str) -> None:
        """Delete the run's snapshots, keeping its checkpoints; refused while it trains."""
        with self._changed:
            self.check_can_delete(run_id)
            if self.store.get(run_id, measure=False).kind == "chat_tuning":
                from modellab.kinds.chat_tuning_kind import dedicated_reader_required
                raise dedicated_reader_required()
            self.store.delete_snapshots(run_id)
            registry.forget_adapters(run_id)

    def _latest_continue_step(self, run: RunInfo) -> int | None:
        """Guard committed history when a run's saved weights disappear."""
        if run.kind == "gpt2_lora":
            if self.gpt2_runs is None:
                from modellab.fine_tuning.gpt2_training import unavailable
                raise unavailable()
            return self.gpt2_runs.latest(run)
        if run.kind == "chat_tuning":
            from modellab.tuning.chat_saved import latest
            return latest(self.store, run)
        latest = run.checkpoints[-1] if run.checkpoints else None
        if run.kind == "minilm":
            recorded = latest_committed_step(self.store.root / run.id)
            if recorded is not None and latest != recorded:
                raise LabError("minilm_checkpoint", "The latest committed MiniLM checkpoint is missing.",
                               "Restore that exact saved step before continuing.", status=409)
        elif run.kind == "embedding":
            recorded = self.store.latest_recorded_embedding_checkpoint(run.id)
            if recorded is not None and (latest is None or latest < recorded):
                raise LabError("embedding_checkpoint_missing", f"The encoder's latest committed step {recorded} is missing.",
                               "Restore that exact checkpoint before continuing this run.", status=409)
        elif run.kind == "gpt" and run.config.get("save_initial") is True and not is_training_lesson(run.config):
            if latest is None and (run.step > 0 or any(
                row.get("type") in {"run.checkpoint", "run.step"} for row in self.store.read_metrics(run.id)
            )):
                raise LabError("checkpoint_not_found", "This run's saved weights are missing.",
                               "Restore a saved checkpoint or start a new run.", status=409)
        return latest

    def _startable(self, run_id: str, resume: bool, step: int | None = None) -> tuple[RunInfo, int | None]:
        """The run, if it can start now, and the step it carries on from (None to start
        afresh); raises `run_not_found` or `run_not_resumable`, and for a `step` given
        that is not the latest full checkpoint, `needs_full_checkpoint`,
        `not_latest_checkpoint` or `checkpoint_not_found`."""
        self.store.require_local(run_id)
        run = self.store.get(run_id, measure=False)
        if not resume:
            return run, None
        if run.status not in RESUMABLE:
            raise LabError(
                "run_not_resumable",
                f"The run {run_id} is {run.status}, so there is nothing to carry on.",
                "Only an interrupted, stopped or failed run can carry on.",
                status=409,
            )
        latest = self._latest_continue_step(run)
        if run.kind == "gpt2_lora" and latest is not None and latest >= run.total_steps:
            raise LabError("run_not_resumable", "The descendant completed its original goal.",status=409)
        if run.kind == "chat_tuning" and latest == 12:
            raise LabError("run_not_resumable", "This run completed all twelve updates. Evaluation is a separate operation.", status=409)
        if step is None or step == latest:
            return run, latest
        # A snapshot has no optimiser state to carry on with.
        require_full_checkpoint(run, step)
        # Carrying on from an earlier checkpoint would leave the later ones describing a
        # future that is then trained differently; that is not offered.
        raise LabError(
            "not_latest_checkpoint",
            f"The run {run_id} carries on from its latest full checkpoint, step {latest}, not step {step}.",
            f"Carry it on from step {latest}.",
            status=409,
        )

    def _prepare_continuation(self, run, step, inputs, device, should_stop=None):
        """Verify immutable inputs and restore the selected full step before rewinding."""
        from modellab.tuning.chat_ownership import assert_jobs_settled
        assert_jobs_settled(self.data_dir)
        if run.kind == "gpt2_lora":
            _check_input_kind(run.kind,inputs)
            if self.gpt2_runs is None:
                from modellab.fine_tuning.gpt2_training import unavailable
                raise unavailable()
            if step is not None and step >= run.total_steps:
                raise LabError("run_not_resumable", "The original GPT-2 goal is already complete.",status=409)
            execution = self.gpt2_runs.open_training(run,self._gpt2_lease,step,check_stop=should_stop)
            self._gpt2_lease.execution = execution
            return _PreparedCheckpoint(execution,run.config,None)
        if run.kind == "chat_tuning":
            _check_input_kind(run.kind, inputs)
            return None
        if run.kind == "minilm":
            _check_input_kind(run.kind, inputs)
            if recorded_minilm(run.config)[1] != inputs.minilm:
                raise LabError("minilm_inputs", "The recorded MiniLM preparation changed.", status=409)
            if step is not None and step >= run.total_steps:
                raise LabError("run_not_resumable", "This encoder completed all its scheduled updates.",
                               "Start a new encoder run to try different settings.", status=409)

            def stop():
                if self._closing or (should_stop is not None and should_stop()):
                    raise EncodeStopped

            state = (None if step is None else
                     open_minilm_training(self.data_dir, self.store, run, resume_step=step, check_stop=stop))
            return _PreparedCheckpoint(state, run.config, None)
        if run.kind == "embedding":
            _check_input_kind(run.kind, inputs)
            if inputs.embedding.evidence != run.config.get(INPUT_EVIDENCE):
                raise unreadable("The current bundle evidence differs from the run's admitted inputs.")
            if step is None:
                return _PreparedCheckpoint(None, run.config, None)
            if step >= run.total_steps:
                raise LabError("run_not_resumable", "This encoder completed all its scheduled updates.",
                               "Start a new encoder run to try different settings.", status=409)
            verified = read_embedding_step(self.store, run, step, inputs=inputs.embedding)
            return _PreparedCheckpoint(verified.state, run.config, verified.version)
        if run.kind != "gpt":
            return None
        if "input_evidence" in run.config:
            tokeniser_limit = MAX_TOKENISER_BYTES if NATIVE_MARKER in run.config else None
            if inputs.measure(self.data_dir, run.config, should_stop, max_tokeniser_bytes=tokeniser_limit) != run.config["input_evidence"]:
                raise mismatch("The current training inputs differ from those recorded at admission.")
        if step is None:
            if NATIVE_MARKER in run.config:
                return _PreparedCheckpoint(None, run.config, None)
            return None
        with self.store.open_step(run, step, full_checkpoint=True) as entry, entry.for_kind() as path:
            version = step_file_version(entry.stat())
            payload = read_checkpoint(path, expected_version=version)
        if "input_evidence" in run.config:
            verify_step_inputs(payload, run, step, run.config["input_evidence"])
            if payload["config"] != {**run.config, "vocab_size": inputs.tokeniser.vocab_size}:
                raise mismatch("The saved full checkpoint differs from the run's training settings.")
        state = prepare_gpt_state(run.config, inputs.tokeniser.vocab_size, device, saved=payload)
        return _PreparedCheckpoint(state, run.config, version)

    def _rewind_verified(self, run, step, inputs, checkpoint):
        if run.kind == "gpt2_lora":
            if checkpoint is None or checkpoint.run_config != run.config or checkpoint.state.resume_step != step:
                raise LabError("gpt2_checkpoint", "The validated restore changed before launch.",status=409)
            checkpoint.state.recheck()
            self._gpt2_lease.assert_active()
            self.store.rewind(run.id,step or 0)
            return
        if run.kind == "chat_tuning":
            # The native restore and rewind occur only after _launch claims the slot.
            return
        if run.kind == "minilm":
            _check_input_kind(run.kind, inputs)
            if (checkpoint is None or checkpoint.run_config != run.config
                    or recorded_minilm(run.config)[1] != inputs.minilm):
                raise LabError("minilm_inputs", "The queued MiniLM preparation changed before launch.", status=409)
            state = checkpoint.state
            if step is not None:
                if not isinstance(state, MiniLMTraining) or state.step != step:
                    raise LabError("minilm_checkpoint_changed", "The selected MiniLM checkpoint changed.", status=409)
                state.recheck(self.store, run)
            elif state is not None:
                raise LabError("minilm_checkpoint_changed", "The selected MiniLM checkpoint changed.", status=409)
            self.store.rewind(run.id, step or 0)
            return
        if run.kind == "embedding" or inputs.embedding is not None:
            _check_input_kind(run.kind, inputs)
            if (checkpoint is None or checkpoint.run_config != run.config
                    or inputs.embedding.evidence != run.config.get(INPUT_EVIDENCE)):
                raise unreadable("The run or its admitted inputs changed before it could start.")
            if step is None:
                if checkpoint.state is not None or checkpoint.version is not None:
                    raise checkpoint_changed(checkpoint.state.completed if checkpoint.state else 0)
                self.store.rewind(run.id, 0)
                return
            if not isinstance(checkpoint.state, EmbeddingTrainingState) or checkpoint.state.completed != step:
                raise checkpoint_changed(step)
            with self.store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry:
                if entry_version(entry, step) != checkpoint.version:
                    raise checkpoint_changed(step)
                self.store.rewind(run.id, step)
            return
        if run.kind == "gpt":
            if inputs.evidence != run.config.get("input_evidence"):
                raise mismatch("The run's recorded inputs changed before it could start.")
            if step is None and NATIVE_MARKER in run.config:
                if checkpoint is None or checkpoint.run_config != run.config or checkpoint.state is not None:
                    raise mismatch("The fine-tuning run changed before its first launch.")
                self.store.rewind(run.id, 0)
                return
            if (checkpoint is None) != (step is None):
                raise mismatch("The selected full checkpoint changed before the run could start.")
            if checkpoint is not None:
                if (type(checkpoint.state.completed) is not int or checkpoint.state.completed != step
                        or checkpoint.run_config != run.config):
                    raise mismatch("The restored state differs from the selected run or step.")
                with self.store.open_step(run, step, full_checkpoint=True) as selected:
                    if step_file_version(selected.stat()) != checkpoint.version:
                        raise mismatch("The selected checkpoint was replaced before the run could start.")
                    self.store.rewind(run.id, step)
                return
        # Rewind removes history and later snapshots. Verify the selected published
        # version before that change, in the immediate and queued continuations.
        if step is not None and run.config.get("checkpoint_location_id", "local") != "local":
            with self.store.open_step(run, step, full_checkpoint=True):
                self.store.rewind(run.id, step)
        else:
            self.store.rewind(run.id, step or 0)

    def _set_status(self, run_id: str, status: RunStatus, error: dict | None = None) -> None:
        """Record a status and announce it."""
        self.store.set_status(run_id, status, error)
        self.bus.publish({"type": "run.status", "run_id": run_id, "status": status, "error": error})

    def _queue(self, run: RunInfo) -> None:
        """Put a stored run in the queue, after `check_queue_room`. Call with `_changed`
        held. A failed run carried on keeps its error on show while it waits."""
        self._set_status(run.id, "queued", run.error)

    def start(
        self, run_id: str, resume: bool = False, *, step: int | None = None, inputs: TrainInputs | None = None,
        tiny_request: str | None = None, confirm_private: bool = False,
    ) -> None:
        """Begin training `run_id` on the background thread.

        With `resume`, carry on from the run's last full checkpoint, which needs the
        run to be interrupted, stopped or failed; rows and snapshots after that
        checkpoint are dropped, and a run with no checkpoint starts again from step 0
        with its rows cleared. A `step` given must be that checkpoint (see
        `_startable`). `inputs` are the tokeniser and splits if the caller has already
        built them.

        While another run is active (or others wait), the run joins the queue instead,
        and carries on from its checkpoint when its turn comes. Raises `queue_full`
        when there is no room.
        """
        # The quick checks come first, so a refusal (or a run that only joins the
        # queue) does not wait for the inputs to load.
        with self._changed:
            if self._closing:
                raise LabError('training_busy', 'The training worker is closing.', status=409)
            run, selected = self._startable(run_id, resume, step)
            if run.kind == "gpt2_lora" and self.gpt2_runs is None:
                from modellab.fine_tuning.gpt2_training import unavailable
                raise unavailable()
            # The same rule the run page is shown (continue_confirmation.py).
            require_continue_confirmation(continue_confirmation(run.kind, run.config), confirm_private)
            # Still read each recorded input, so an unreadable record is refused as before.
            if run.kind == "gpt2_lora":
                self.gpt2_runs.require_consent(run, True)
            if run.kind == "minilm":
                recorded_minilm(run.config)
            if run.config.get("tiny_laboratory") == 1:
                from modellab.tiny import journal
                if tiny_request is None:
                    raise journal.problem("Continue this run from Tiny model laboratory to choose a saved step count.")
                with journal.folder(self.store, run_id) as directory:
                    if journal.pending(directory).request != tiny_request:
                        raise journal.problem("The tiny operation has changed.")
            if inputs is not None:
                _check_input_kind(run.kind, inputs)
            if self._busy():
                self.check_queue_room()
                self._queue(run)
                queued = True
            else:
                queued = False
                claim = object()
                cancelled = threading.Event()
                self._starting = run_id
                self._starting_thread = threading.get_ident()
                self._starting_token = claim
                self._starting_cancel = cancelled
                if run.kind == "gpt2_lora":
                    from .gpt2_ownership import Gpt2RunLease
                    Gpt2RunLease.claim(self,run_id,claim)
        if queued:
            # Nothing may be training while others wait (between one run and the next,
            # say); then the queue moves on now rather than at the next run's end.
            self._hand_over_in_background()
            return
        def abandoned():
            return self._closing or cancelled.is_set() or self._starting_token is not claim
        try:
            kind = registry.get(run.kind)
            with ExitStack() as readers:
                if inputs is None or run.kind in {"embedding", "minilm"}:
                    inputs = prepare_training_inputs(self.data_dir, run.kind, run.config, abandoned, recorded=True)
                    readers.callback(inputs.close)
                device = _training_device(kind, run.config, inputs)
                checkpoint = self._prepare_continuation(run, selected, inputs, device, abandoned)
                if checkpoint is not None and isinstance(checkpoint.state, MiniLMTraining):
                    readers.callback(checkpoint.state.close)
                with self._changed:
                    if abandoned():
                        return
                    run, resume_step = self._startable(run_id, resume, step)
                    if resume:
                        self._rewind_verified(run, resume_step, inputs, checkpoint)
                        registry.forget_adapters(run_id)
                        run = self.store.get(run_id, measure=False)
                    self._launch(kind, run, device, inputs, resume_step, restored=checkpoint.state if checkpoint else None)
                    readers.pop_all()  # the training thread now owns the readers
        finally:
            if run.kind == "gpt2_lora":
                self._finish_unlaunched_gpt2(run_id)
            with self._changed:
                if self._starting_token is claim:
                    self._release_claim()
            self._hand_over_in_background()

    def create_runs(self, runs: list[NewRun]) -> list[RunInfo]:
        """Store new runs, in order, and begin training the first if nothing is
        training and nothing waits; the rest (or all of them) join the queue.

        Each run's inputs were built (and its settings checked) by the caller, outside
        the lock, because encoding a big dataset takes a while. The check for room,
        the runs' creation and the first one's start happen together under the lock,
        so two requests that race (a double-click on Start) make one running run and
        one queued one, never two running. Raises `queue_full`, before any run is
        made, when there is no room for all of them.

        If the first run cannot be launched, it is returned marked failed (`_launch`
        records why) rather than raised, so the caller still learns of every run made
        (an experiment still records both of its runs).
        """
        with ExitStack() as readers:
            first = readers.enter_context(ExitStack())
            for inputs in {id(new.inputs): new.inputs for new in runs if new.inputs is not None}.values():
                owner = first if inputs is runs[0].inputs else readers
                owner.callback(inputs.close)
            for new in runs:
                _check_input_kind(new.kind, new.inputs)
            for dataset_id in dict.fromkeys(
                new.config["dataset_id"] for new in runs
                if new.kind != "embedding" and isinstance(new.config.get("dataset_id"), str)
            ):
                readers.enter_context(using_dataset(self.data_dir, dataset_id))
            return self._create_runs(runs, first)

    def _create_runs(self, runs: list[NewRun], first_readers: ExitStack) -> list[RunInfo]:
        kinds = [registry.get(new.kind) for new in runs]
        devices = [
            _training_device(kind, new.config, new.inputs)
            for kind, new in zip(kinds, runs, strict=True)
        ]
        # What each trains on, worked out before the lock: it may hash an older dataset's text.
        configs = [_recorded(self.data_dir, new) for new in runs]
        with self._changed:
            self.check_queue_room(len(runs))
            # Inputs loaded outside this lock. Their tokeniser may have been deleted
            # before we could record the run that now needs it.
            for new in runs:
                if new.native is None and new.inputs is not None and new.inputs.tokeniser is not None:
                    get_tokeniser(self.data_dir, new.config["tokeniser_id"])
            start_first = not self._busy()
            created = [
                (new.gpt2.publish(self.store,config) if new.gpt2 is not None else
                 new.native.publish(self.store, config) if new.native is not None else
                 self.store.create(new.kind, config, new.experiment, new.run_id))
                for new, config in zip(runs, configs, strict=True)
            ]
            waiting = created[1:] if start_first else created
            for run in waiting:
                # Stored as "queued" already; announced, so the lists show it waiting.
                self.bus.publish({"type": "run.status", "run_id": run.id, "status": "queued", "error": None})
            if start_first:
                try:
                    self._launch(kinds[0], created[0], devices[0], runs[0].inputs, resume_step=None)
                    first_readers.pop_all()
                except Exception:
                    logger.exception("Run %s was created but could not start", created[0].id)
        if created and created[0].kind == "gpt2_lora":
            self._finish_unlaunched_gpt2(created[0].id)
        # If nothing is training now (the first failed to launch, or the worker was
        # between runs), the oldest waiting run starts.
        self._hand_over_in_background()
        return [self.store.get(run.id, measure=False) for run in created]

    def _claim_next(self) -> tuple[str, str] | None:
        """Take the worker's place for the first queued run and return its id and when
        it joined the queue, or None if a run is training or starting, the lab is
        closing or nothing waits."""
        with self._changed:
            if self._run_id is not None or self._starting is not None or self._auxiliary is not None or self._closing:
                return None
            for run_id in self.store.queue():
                try:
                    queued_at = self.store.queued_since(run_id)
                except (LabError, OSError, ValueError, KeyError, TypeError):
                    continue  # its files went or are damaged; `queue` leaves such a run out too
                if queued_at is None:
                    continue  # it left the queue since the queue was read
                self._starting = run_id
                self._starting_thread = threading.get_ident()
                self._starting_token = object()
                return run_id, queued_at
            return None

    def _release_claim(self) -> None:
        """Give up the place `_claim_next` took. Call with `_changed` held."""
        if self._gpt2_lease is not None and self._gpt2_lease.phase == 'preparing':
            raise RuntimeError('GPT-2 preparation custody has not been released')
        self._starting = None
        self._starting_thread = None
        self._starting_token = None
        self._starting_cancel = None
        self._changed.notify_all()

    def _hand_over(self) -> None:
        """Start the first queued run that can start, if nothing is training or starting.

        Call without `_changed` held. The run's place is claimed under the lock
        (`_starting`), its inputs load with the lock released, so pause, stop, new runs
        and every other request carry on meanwhile, and the lock is taken again to
        launch it. If it has left the queue meanwhile (it was stopped) or the lab is
        closing, it is not launched. A queued run whose inputs are no longer good (its
        dataset or tokeniser deleted, its settings refused) is marked failed with the
        reason. Either way the next queued run is tried. A run with checkpoints (one
        carried on while another trained) carries on from its latest, as `start` with
        `resume` would.

        A run that left the queue and joined it again while its inputs loaded (stopped,
        then continued) is not launched either: it joined at the back, so the run now
        at the front goes first. Nor is anything launched if a run has become active
        meanwhile; that run's end hands over again.
        """
        while (claim := self._claim_next()) is not None:
            run_id, queued_at = claim
            if self.store.get(run_id,measure=False).kind == "gpt2_lora":
                self._hand_over_gpt2(run_id,queued_at)
                if self._run_id is not None:
                    return
                continue
            with ExitStack() as readers:
                try:
                    self.store.require_local(run_id)
                    run = self.store.get(run_id, measure=False)
                    kind = registry.get(run.kind)
                    resume_step = self._latest_continue_step(run)

                    # The same run can rejoin at the back while its old encode is waiting.
                    def abandoned() -> bool:
                        return self._closing or not self._still_claimed(run_id, queued_at)

                    inputs = prepare_training_inputs(self.data_dir, run.kind, run.config, abandoned, recorded=True)
                    readers.callback(inputs.close)
                    if run.kind not in {"embedding", "minilm"}:
                        kind.validate(run.config, *inputs.sizes())
                    device = _training_device(kind, run.config, inputs)
                    checkpoint = self._prepare_continuation(run, resume_step, inputs, device, abandoned)
                    if checkpoint is not None and isinstance(checkpoint.state, MiniLMTraining):
                        readers.callback(checkpoint.state.close)
                except Exception as caught:  # whatever stops this run, the next may still start
                    with self._changed:
                        self._release_claim()
                        if self._closing or self._run_id is not None:
                            return
                        if self._still_claimed(run_id, queued_at):
                            logger.warning("Queued run %s cannot start: %s", run_id, caught)
                            self._record_failure_quietly(run_id, caught)
                    continue
                with self._changed:
                    self._release_claim()
                    if self._closing or self._run_id is not None:
                        return
                    if not self._still_claimed(run_id, queued_at):
                        continue  # stopped (and perhaps queued again) while its inputs loaded
                    try:
                        run = self.store.get(run_id, measure=False)
                        resume_step = self._latest_continue_step(run)
                        # As for a run carried on: rows and snapshots after the checkpoint go
                        # (a fresh run has none), and no model loaded from them is kept.
                        self._rewind_verified(run, resume_step, inputs, checkpoint)
                        registry.forget_adapters(run_id)
                        run = self.store.get(run_id, measure=False)
                        self._launch(kind, run, device, inputs, resume_step, restored=checkpoint.state if checkpoint else None)
                        readers.pop_all()
                    except Exception as caught:
                        # `_launch` marks its own failures; anything before it is marked here.
                        logger.warning("Queued run %s could not be launched: %s", run_id, caught)
                        if self._still_claimed(run_id, queued_at):
                            self._record_failure_quietly(run_id, caught)
                        continue
                    return

    def _hand_over_gpt2(self, run_id, queued_at):
        """Validate a queued restore while retaining its exact claim generation."""
        from .gpt2_ownership import Gpt2RunLease
        with self._changed:
            lease = Gpt2RunLease.claim(self,run_id,self._starting_token)
        try:
            run = self.store.get(run_id,measure=False)
            inputs = prepare_training_inputs(self.data_dir,run.kind,run.config,recorded=True)
            step = self._latest_continue_step(run)
            def abandoned():
                return self._closing or not self._still_claimed(run_id,queued_at)
            checkpoint = self._prepare_continuation(run,step,inputs,"cpu",abandoned)
            with self._changed:
                if abandoned() or self._run_id is not None:
                    return
                current = self.store.get(run_id,measure=False)
                if self._latest_continue_step(current) != step:
                    raise LabError("gpt2_checkpoint","The committed state changed while restoring.",status=409)
                self._rewind_verified(current,step,inputs,checkpoint)
                self._launch(registry.get(run.kind),current,"cpu",inputs,step,restored=checkpoint.state)
        except Exception as error:
            if self._still_claimed(run_id,queued_at):
                self._record_failure_quietly(run_id,error)
        finally:
            self._finish_unlaunched_gpt2(run_id)

    def _finish_unlaunched_gpt2(self, run_id):
        """Clean preparation or failed dispatch outside the scheduler condition."""
        lease = self._gpt2_lease
        if lease is None or lease.run_id != run_id:
            return
        if lease.phase == 'running' and self._thread is not None and self._thread.is_alive():
            return
        self._finish_gpt2_custody(run_id)
        with self._changed:
            if self._starting == run_id:
                self._release_claim()
            if self._run_id == run_id:
                self._run_id = None
            self._changed.notify_all()

    def _still_claimed(self, run_id: str, queued_at: str) -> bool:
        """Whether `run_id` still exists and waits in the queue from the same moment
        (`queued_at`) as when its place was claimed."""
        try:
            return self.store.queued_since(run_id) == queued_at
        except (LabError, OSError, ValueError, KeyError, TypeError):
            return False

    def _hand_over_safely(self) -> None:
        """`_hand_over`, logging anything it raises outside its per-run handling (the
        disk, say) and trying once more, so the queue does not sit idle until the next
        request."""
        for attempt in (1, 2):
            try:
                self._hand_over()
                return
            except Exception:
                logger.exception("Handing over to the next queued run failed (attempt %d)", attempt)
                if self._gpt2_lease is not None and self._starting_thread == threading.get_ident():
                    self._finish_unlaunched_gpt2(self._gpt2_lease.run_id)
                with self._changed:
                    # Only this thread's own claim: another hand-over may hold the place now.
                    if self._starting_thread == threading.get_ident():
                        self._release_claim()

    def _hand_over_in_background(self) -> None:
        """Run `_hand_over_safely` on its own thread if there may be work for it, so the
        caller (a request, or the lab starting) does not wait for inputs to load."""
        with self._changed:
            if self._run_id is not None or self._starting is not None or self._auxiliary is not None or self._closing:
                return
            if not self.store.queue():
                return
        thread = threading.Thread(target=self._hand_over_safely, name="queue-hand-over", daemon=True)
        retention_host.start_thread(thread, host=self._host)

    def start_queued(self) -> None:
        """Start the first queued run, if nothing is training, on a background thread:
        for when the lab starts, which does not wait for it."""
        self._hand_over_in_background()

    def _launch(
        self, kind: ModelKind, run: RunInfo, device: str, inputs: TrainInputs, resume_step: int | None,
        *, restored: GPTTrainingState | EmbeddingTrainingState | MiniLMTraining | None = None,
    ) -> None:
        """Mark `run` running and start its thread. Call with `_changed` held, with no run active.

        If either fails, the worker is left free (so later starts are not refused for a
        run that never began) and the run is marked failed with the reason.
        """
        from modellab.tuning.chat_ownership import assert_jobs_settled
        if self._auxiliary is not None:
            raise LabError('training_busy', 'An auxiliary operation owns the shared training slot.', status=409)
        assert_jobs_settled(self.data_dir)
        run_id = run.id
        def report_phases(row):
            self.store.append_hardware(run_id, row)
            self.bus.publish(row)

        tiny_operation = None
        if run.config.get("tiny_laboratory") == 1:
            from modellab.tiny import journal
            with journal.folder(self.store, run_id) as directory:
                tiny_operation = journal.pending(directory)
        if kind.id == "gpt2_lora" and self._gpt2_lease is None:
            from .gpt2_ownership import Gpt2RunLease
            self._starting = run_id
            self._starting_token = object()
            self._starting_thread = threading.get_ident()
            Gpt2RunLease.claim(self,run_id,self._starting_token)
        ctx = TrainContext(
            gpt2_inputs=inputs.gpt2,
            _restored_gpt2=restored if kind.id == "gpt2_lora" else None,
            gpt2_service=self.gpt2_runs,
            gpt2_lease=self._gpt2_lease,
            _gpt2_force_stop=self._gpt2_force_stop,
            tiny_operation=tiny_operation,
            run=run,
            store=self.store,
            data_dir=self.data_dir,
            tokeniser=inputs.tokeniser,
            train_ids=inputs.train_ids,
            val_ids=inputs.val_ids,
            device=device,
            report=lambda row: self._report(run_id, row),
            report_phases=report_phases,
            token_location_name=run.config.get("token_location_name", "Lab data folder"),
            wait_if_paused=lambda: (self._wait_if_paused() if ctx.pause_health is None
                                    else self._wait_if_paused(ctx.pause_health)),
            should_stop=self._should_stop,
            resume_step=resume_step,
            tokeniser_bytes=inputs.tokeniser_bytes,
            input_evidence=inputs.evidence,
            _worker_prepared_inputs=inputs.evidence is not None,
            _restored_gpt=restored if isinstance(restored, GPTTrainingState) else None,
            embedding_inputs=inputs.embedding,
            _restored_embedding=restored if isinstance(restored, EmbeddingTrainingState) else None,
            minilm_inputs=inputs.minilm if isinstance(inputs.minilm, MiniLMInputs) else None,
            _restored_minilm=restored if isinstance(restored, MiniLMTraining) else None,
            _minilm_force_stop=self._minilm_force_stop,
            chat_inputs=inputs.chat,
            chat_service=getattr(self, "chat_runs", None),
            _chat_force_stop=self._minilm_force_stop,
        )
        # Claimed before the thread starts, so the thread never runs as a run the
        # worker does not know about. The thread cannot finish (and clear it) before
        # this returns, because recording the end takes `_changed`, which is held here.
        self._run_id = run_id
        if kind.id == "gpt2_lora":
            self._gpt2_lease.transfer_running()
            self._release_claim()
            self._gpt2_force_stop.clear()
        self._minilm_in_progress = kind.id in {"minilm", "chat_tuning"}
        dropout = run.config.get("dropout")
        # Both built-ins fence their CPU dropout draws. Plugins may use the shared
        # generator while One step is borrowing it.
        self._run_uses_cpu_dropout = (kind.id not in {"gpt", "embedding", "minilm"} and device == "cpu"
                                      and isinstance(dropout, int | float) and dropout > 0)
        self._paused = False
        self._stop_requested = False
        self._stop_seen = False
        self._low_disk = None
        self._checkpoint_bytes = lambda: None
        self._initial_checkpoint_bytes = 0
        self._initial_checkpoint_pending = kind.id == "gpt" and resume_step is None
        self._device = device
        self._step_now = resume_step or 0
        try:
            # A warning from an earlier session (the disk was low) is for that session.
            session = uuid4().hex
            self.store.update_status(run_id, {"warning": None, "hardware_session": session, "hardware_device": device})
            self._set_status(run_id, "running")
            # A daemon thread does not keep the process alive if the app dies without
            # shutting down; the run is then marked interrupted when the lab next starts.
            self._thread = threading.Thread(
                target=self._train, args=(kind, ctx), name=f"run-{run_id}", daemon=True
            )
            retention_host.start_thread(self._thread, host=self._host)
        except BaseException as caught:
            if kind.id != "gpt2_lora":
                self._run_id = None
            self._minilm_in_progress = False
            if kind.id != "gpt2_lora" or self._thread is None or self._thread.ident is None:
                self._thread = None
            logger.exception("Run %s could not start", run_id)
            self._record_failure_quietly(run_id, caught)
            raise
        # A paused tiny operation can wait indefinitely. Its reserved run folder
        # must not grow with hardware samples while it waits. Step timings remain.
        if tiny_operation is None:
            self._sampler = self._start_sampler(kind, run, device, inputs, session)

    def _start_sampler(
        self, kind: ModelKind, run: RunInfo, device: str, inputs: TrainInputs, session: str
    ) -> hardware.HardwareSampler | None:
        """Start recording what the machine does while `run` trains; None (and the run
        trains unwatched) if that cannot start. Call with `_changed` held."""
        run_id = run.id
        try:
            if isinstance(kind, GPTKind) and inputs.tokeniser is not None:
                tokeniser_bytes = len(inputs.tokeniser_bytes or b"") if "input_evidence" in run.config else 0
                sizes = kind.step_bytes(run.config, inputs.tokeniser.vocab_size, tokeniser_bytes=tokeniser_bytes)
                per_checkpoint = sizes.checkpoint
                self._initial_checkpoint_bytes = sizes.initial
            else:
                per_checkpoint = checkpoint_estimate(kind, run.config, inputs)
            # The kind's estimate if it has one, else the size of the run's latest checkpoint.
            self._checkpoint_bytes = lambda: per_checkpoint or self.store.latest_checkpoint_bytes(run_id)
            guard = hardware.LowDiskGuard(
                self._checkpoint_bytes,
                warn=lambda free, size: self._warn_low_disk(run_id, free, size),
                stop=lambda free, size: self._stop_for_low_disk(run_id, free, size),
            )

            def record(row: dict) -> None:
                # First, so a disk too full to write the row to still stops the run.
                if run.config.get("checkpoint_location_id", "local") != "local":
                    row["disk_free_bytes"] = self._destination_free(run_id)
                    if "run_bytes" in row:
                        row["run_bytes"] = self.store.get(run_id).disk_bytes
                guard.check(row)
                self.store.append_hardware(run_id, row)
                self.bus.publish(row)

            sampler = hardware.HardwareSampler(run_id, device, self.store.root / run_id, lambda: self._step_now, record)
            sampler.session = session
            sampler.start()
            return sampler
        except Exception:
            logger.exception("Run %s trains without its hardware recorded: the sampler could not start", run_id)
            return None

    def _destination_free(self, run_id):
        try:
            return hardware._disk_free(self.store.checkpoint_disk(run_id))
        except (OSError, LabError):
            return None

    def _weights_disk(self, run_id):
        config = self.store.get(run_id, measure=False).config
        name = config.get("checkpoint_location_name")
        if name is None:
            name = locations.location_name(self.data_dir, config.get("checkpoint_location_id", "local"))
        return f"the saved-weights location {name!r}"

    def _warn_low_disk(self, run_id: str, free: int, size: int) -> None:
        """Record and announce that `run_id`'s disk has under three checkpoints' worth free."""
        warning = {
            "code": "disk_low",
            "message": (
                f"Only {hardware.gigabytes(free)} is free on {self._weights_disk(run_id)}: "
                f"less than three more checkpoints ({hardware.gigabytes(3 * size)})."
            ),
            "hint": (
                "Free some space (delete snapshots or runs you no longer need). If less than two "
                "checkpoints' worth is left, the lab requests a stop so the run can save its progress."
            ),
        }
        self.store.update_status(run_id, {"warning": warning})
        self.bus.publish({"type": "run.warning", "run_id": run_id, "step": self._step_now, **warning})

    def _stop_for_low_disk(self, run_id: str, free: int, size: int) -> None:
        """Stop `run_id`, the active run, as Stop would, because less than two checkpoints
        (`size` bytes each) fit in the `free` bytes left: the stop's own save still fits.
        It ends "stopped" with a `disk_low` error (see `_low_disk_error`). A stop already
        asked for is left as it is."""
        with self._changed:
            if self._run_id != run_id or self._stop_requested:
                return
            self._low_disk = {
                "code": "disk_low",
                "message": (
                    f"Training stopped: only {hardware.gigabytes(free)} is free on {self._weights_disk(run_id)}, "
                    f"less than two checkpoints ({hardware.gigabytes(2 * size)})."
                ),
            }
            self._stop_requested = True
            self._changed.notify_all()

    def _record_failure_quietly(self, run_id: str, error: BaseException) -> None:
        """Mark the run failed with `error`, and announce it if the bus allows; never raises.

        For when recording a status has itself gone wrong: the run must not be left
        looking as if it were still training.
        """
        info = error_info(error)
        if self._gpt2_lease is not None and self._gpt2_lease.run_id == run_id:
            from modellab.fine_tuning.gpt2_training import failure_info
            info = failure_info(error)
        try:
            self.store.set_status(run_id, "failed", info)
        except Exception:
            logger.exception("Could not mark run %s failed", run_id)
            return
        try:
            self.bus.publish({"type": "run.status", "run_id": run_id, "status": "failed", "error": info})
        except Exception:
            logger.exception("Could not announce that run %s failed", run_id)

    def _train(self, kind: ModelKind, ctx: TrainContext) -> None:
        """The background thread: train, then record how the run ended."""
        run_id = ctx.run.id
        error = None
        disk_full: dict | None = None
        began = time.monotonic()
        try:
            kind.train(ctx)
        except Exception as caught:  # any failure must end the run as failed, not kill the thread
            logger.exception("Run %s failed", run_id)
            error = error_info(caught)
            # Asked now, while the save that failed (if one did) still holds its space.
            disk_full = self._ran_out_of_disk(run_id, caught)
            if kind.id == "gpt2_lora":
                from modellab.fine_tuning.gpt2_training import failure_info
                error = failure_info(caught)
                if disk_full is not None:
                    disk_full = {'message':'GPT-2 stopped because checkpoint space is unavailable.',
                                 'detail':'The bounded checkpoint write could not finish.'}
        if kind.id == "gpt2_lora":
            self._finish_gpt2_custody(run_id)
        # The splits may be mapped from their shards: let go of the maps (and their file
        # handles) now that nothing of this run reads them.
        for ids in (ctx.train_ids, ctx.val_ids):
            if isinstance(ids, TokenSource):
                ids.close()
        # Stopped first, with the lock released: the sampler's disk guard takes it.
        with self._changed:
            sampler, low_disk = self._sampler, self._low_disk
        if sampler is not None:
            sampler.stop()
        if error is not None:
            # Whatever went wrong, a save it cut short is never read: its file goes.
            self._quietly(self.store.remove_partial_saves, run_id)
        # Stopped for the disk: the guard asked and the run stopped and saved, or it
        # failed with the disk out of space. Any other failure is recorded as what it
        # was, and a run that took its last step before hearing the guard has finished.
        stopped_for_disk = disk_full is not None or (low_disk is not None and error is None and self._stop_seen)
        self._quietly(
            self._record_summary, run_id, ctx.device, time.monotonic() - began, sampler.session if sampler else None
        )
        held = False
        with self._changed:
            try:
                if stopped_for_disk:
                    status: RunStatus = "stopped"
                    error = self._low_disk_error(run_id, low_disk, disk_full)
                    held = True
                elif error is not None:
                    status = "failed"
                else:
                    # Stopped if the loop was told to stop (it asked, and the answer was
                    # yes); a stop asked for after its last check, as the last step
                    # finished, still finished the run. This needs nothing from the
                    # config, so it holds for a kind with no `steps` too.
                    status = "stopped" if self._stop_seen or ctx.tiny_boundary_reached else "finished"
                self._set_status(run_id, status, error)
            except Exception as caught:
                # Recording the end went wrong (the disk, say); the run must not be left
                # "running" with no thread behind it.
                logger.exception("Could not record how run %s ended", run_id)
                self._record_failure_quietly(run_id, caught)
            finally:
                # Whatever happened above, the worker is free for the next run.
                self._run_id = None
                self._minilm_in_progress = False
                self._paused = False
                self._stop_requested = False
                self._sampler = None
                self._changed.notify_all()
        if held:
            # The next run would fill the same disk; the queue waits (see the module).
            logger.warning("Run %s was stopped for low disk; the queue waits", run_id)
            return
        # However this run ended, the next in the queue starts (unless the lab is
        # shutting down, when the queue is left for the next start). On this thread,
        # with the lock released: its inputs load while requests carry on.
        self._hand_over_safely()

    def verifies_gpt2_run_lease(self, lease):
        """Authenticate only this worker's exact ordinary run generation."""
        from .gpt2_ownership import Gpt2RunLease
        if type(lease) is not Gpt2RunLease or lease.worker is not self:
            return False
        try:
            lease.assert_active()
            return True
        except RuntimeError:
            return False

    def _finish_gpt2_custody(self, run_id):
        """Retain the original owning thread until every actual native owner settles."""
        from modellab.fine_tuning.gpt2_assets import cleanup_owned
        lease = self._gpt2_lease
        if lease is None or lease.run_id != run_id:
            return
        pause = threading.Event()
        while True:
            execution = getattr(lease,'execution',None)
            execution_closed = execution is None
            if execution is not None:
                try:
                    execution.close()
                    execution_closed = True
                except BaseException:
                    pass
            for owner, _ in lease.owners:
                try:
                    cleanup_owned(owner)
                except BaseException:
                    pass
            try:
                if not execution_closed:
                    raise RuntimeError('GPT-2 input cleanup is not confirmed')
                lease.confirm_teardown()
            except RuntimeError:
                self._quietly(self._set_status,run_id,"interrupted",{
                    'code':'cleanup_unconfirmed','message':'Native cleanup is unconfirmed; the training slot remains held.'})
                pause.wait(.25)
                continue
            lease.release()
            return

    def _ran_out_of_disk(self, run_id: str, error: BaseException) -> dict | None:
        """Keep a reported space error distinct from a low-space reading after failure."""
        detail = f"{type(error).__name__}: {error}"
        reported = _disk_errno(error)
        if reported is not None:
            reason = "the disk quota was reached" if reported == errno.EDQUOT else "there was no space left"
            return {"message": f"Training stopped because the system reported {reason}.", "detail": detail}
        try:
            size = self._checkpoint_bytes()
            free = self._destination_free(run_id)
        except Exception:
            logger.exception("Could not check free space after run %s failed", run_id)
            return None
        if free is None:
            logger.warning("Could not measure free space after run %s failed", run_id)
        elif size and free < size:
            try:
                location = self._weights_disk(run_id)
            except Exception:
                logger.exception("Could not read the saved-weights location name after run %s failed", run_id)
                location = "the saved-weights location"
            return {"message": f"Training failed with less than one checkpoint’s worth of space free on "
                               f"{location} ({hardware.gigabytes(free)} free).",
                    "detail": detail}
        return None

    def _low_disk_error(self, run_id: str, low_disk: dict | None, failure: dict | None = None) -> dict:
        """Describe the disk reading or operating system error and the available recovery."""
        try:
            checkpoints = self.store.get(run_id, measure=False).checkpoints
        except Exception:
            checkpoints = []
        if checkpoints:
            then = f"then carry the run on from its checkpoint at step {checkpoints[-1]}"
        else:
            then = "then start the run again (it has no checkpoint to carry on from)"
        hint = (
            f"Free some space (delete snapshots or runs you no longer need), {then}. "
            "Runs waiting in the queue stay queued until a run is next started or carried on."
        )
        found = failure or low_disk or {"message": f"Space is low on {self._weights_disk(run_id)}."}
        return {**found, "code": "disk_low", "hint": hint}

    def _record_summary(self, run_id: str, device: str, seconds: float, session: str | None = None) -> None:
        """Write the run's hardware summary, from all its hardware rows and steps; the
        time is added to that of its earlier sessions (it may have been carried on), and
        `session`, the sampler's, is noted as counted."""
        earlier = self.store.get(run_id, measure=False).hardware_summary or {}
        duration = float(earlier.get("duration_s") or 0.0) + seconds
        steps = [row for row in self.store.read_metrics(run_id) if row.get("type") == "run.step"]
        rows = self.store.read_hardware(run_id)
        summary = hardware.summarise(rows, steps, device, duration)
        if earlier.get("duration_incomplete"):
            summary["duration_incomplete"] = True
        # When no new reading was written, the last retained row still belongs
        # to a session already counted, including after a rewind.
        summary["session"] = rows[-1].get("session") if rows else session
        self.store.update_status(run_id, {"hardware_summary": summary})

    @staticmethod
    def _quietly(call, *args) -> None:
        """`call(*args)`, logging rather than raising: for bookkeeping that must not
        change how a run ended."""
        try:
            call(*args)
        except Exception:
            logger.exception("Bookkeeping for a run's end failed (%s)", getattr(call, "__name__", call))

    def _report(self, run_id: str, row: dict) -> None:
        """Write a reported row to metrics.jsonl and publish it."""
        self.store.append_metric(run_id, row)
        if row.get("type") == "run.checkpoint" and row.get("step") == 0:
            self._initial_checkpoint_pending = False
        self.bus.publish(row)
        if row.get("type") == "run.step" and isinstance(row.get("step"), int):
            # All the hardware sampler reads of the run: one number, set here.
            self._step_now = row["step"]

    def live_hardware(self) -> dict:
        """One reading for the machine now, `{"run_id", "device", "step", ...sample}`:
        the active run's latest sample while one trains (at most `SAMPLE_SECONDS` old),
        otherwise a fresh reading with no GPU and `run_id` and `device` None."""
        with self._changed:
            sampler, run_id, device = self._sampler, self._run_id, self._device
        latest = sampler.latest if sampler is not None else None
        if latest is not None:
            reading = {key: value for key, value in latest.items() if key not in ("type", "run_id")}
            return {"run_id": run_id, "device": device, **reading}
        # Measured on the CPU alone: asking a GPU from a request could start its driver.
        reading = hardware.sample("cpu", self.store.root.parent)
        return {"run_id": run_id, "device": device if run_id is not None else None, "step": None, **reading}

    def _wait_if_paused(self, health=None) -> None:
        """Block the training thread while the run is paused, until it is resumed or stopped."""
        with self._changed:
            while self._paused and not self._stop_requested:
                if health is not None:
                    health()
                self._changed.wait(0.125 if health is not None else None)

    def _should_stop(self) -> bool:
        """Whether a stop has been asked for; the training loop checks it between steps.

        A yes is remembered: the loop has been told to stop, so the run is "stopped".
        """
        with self._changed:
            if self._stop_requested:
                self._stop_seen = True
            return self._stop_requested

    def _active(self, run_id: str) -> None:
        """Raise `run_not_found`, or `run_not_active` unless `run_id` is the run training now.

        Call with `_changed` held, so the run cannot end or change between this check
        and the request it guards.
        """
        run = self.store.get(run_id, measure=False)  # raises run_not_found
        if self._run_id != run_id:
            raise LabError(
                "run_not_active",
                f"The run {run_id} is not training (it is {run.status}).",
                "Pause, resume and stop apply to the run that is training now.",
                status=409,
            )

    def pause(self, run_id: str) -> None:
        """Ask run `run_id`, the active one, to wait after the step it is on. Pausing a paused run does nothing."""
        with self._changed:
            self._active(run_id)
            if not self._paused and not self._stop_requested:
                self._paused = True
                self._set_status(run_id, "paused")

    def resume(self, run_id: str) -> None:
        """Let run `run_id`, the active one, carry on if paused. Resuming a run that is not paused does nothing."""
        with self._changed:
            self._active(run_id)
            if self._paused and not self._stop_requested:
                self._paused = False
                self._set_status(run_id, "running")
                self._changed.notify_all()

    def stop(self, run_id: str) -> None:
        """Ask run `run_id`, the active one, to save a checkpoint and stop after the step it
        is on; a paused run stops at once. Returns without waiting: the run is "stopped"
        once it has.

        A queued run is taken out of the queue at once, as "stopped": it can be carried
        on (or started afresh, if it had not begun) later.
        """
        with self._changed:
            if self._starting == run_id and self._starting_cancel is not None:
                self._starting_cancel.set()
                self._set_status(run_id, 'stopped')
                self._changed.notify_all()
                return
            if self._run_id != run_id:
                run = self.store.get(run_id, measure=False)
                if run.status == "queued":
                    # Also for the run whose inputs are loading to start it: the hand-over
                    # sees it has left the queue and moves on to the next. A failed run
                    # carried on keeps its error on show.
                    self._set_status(run_id, "stopped", run.error)
                    return
            self._active(run_id)
            self._stop_requested = True
            self._changed.notify_all()

    def shutdown(self, timeout: float = SHUTDOWN_SECONDS) -> None:
        """Stop the active run, if any, and wait up to `timeout` seconds for it to save.
        Queued runs stay queued, for the next start."""
        deadline = time.monotonic() + timeout
        with self._changed:
            self._closing = True
            pending_custody = list(self._pending_custody.values())
            for ticket in pending_custody:
                ticket.cancelled.set()
            auxiliary = list(self._auxiliary_scans.values())
            if self._auxiliary is not None:
                auxiliary.append(self._auxiliary)
            for lease in auxiliary:
                lease.cancelled.set()
            if self._starting_cancel is not None:
                self._starting_cancel.set()
            thread = self._thread
            gpt2 = self._gpt2_lease is not None
            minilm = self._minilm_in_progress
            if self._run_id is not None:
                self._stop_requested = True
                self._changed.notify_all()
        if thread is not None:
            reap_window = min(2.0, timeout / 4) if minilm or gpt2 else 0.0
            thread.join(timeout - reap_window)
            if (minilm or gpt2) and thread.is_alive():
                if gpt2:
                    self._gpt2_force_stop.set()
                    if self._gpt2_lease is not None:
                        self._gpt2_lease.revoke()
                self._minilm_force_stop.set()
                thread.join(reap_window)
        # A run that did not stop in time is marked interrupted at the next start; its
        # sampler must not outlive the app meanwhile.
        with self._changed:
            sampler = self._sampler
        if sampler is not None:
            sampler.stop()
        for ticket in pending_custody:
            ticket.finished.wait(max(0, deadline - time.monotonic()))
        for lease in auxiliary:
            lease.finished.wait(max(0, deadline - time.monotonic()))
        if self._gpt2_lease is not None:
            self._gpt2_lease.revoke()
            raise RuntimeError('GPT-2 run custody is still stopping')
        if any(not lease.finished.is_set() for lease in auxiliary):
            raise RuntimeError('Training auxiliary custody is still stopping')
        if any(not ticket.finished.is_set() for ticket in pending_custody):
            raise RuntimeError('Training pending custody is still stopping')
        with self._changed:
            # Existing queued-input shutdown retains its deferred queue semantics.
            # A direct preparation reservation is newly owned by this request.
            while self._starting_cancel is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('Training preparation is still stopping')
                self._changed.wait(remaining)
