"""The training worker: runs one training run at a time on a background thread.

The routes ask the worker to start, pause, resume or stop a run; the worker builds the
run's `TrainContext`, hands it to the run's model kind, and records how it ended.
Every change of status is written to the run's `status.json` and published on the
event bus as `{"type": "run.status", "run_id", "status", "error"}`, and every row the
kind reports is written to `metrics.jsonl` and published as it is.

Pause and stop are requests: the kind's loop honours them between steps, by calling
`wait_if_paused` and `should_stop`, so a step is never cut off half-way.
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from modellab.config import pick_device
from modellab.datasets.store import load_split
from modellab.errors import LabError
from modellab.events import EventBus
from modellab.kinds import registry
from modellab.kinds.base import ModelKind, TrainContext
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import load_tokeniser
from modellab.training.runs import RunInfo, RunStatus, RunStore, require_full_checkpoint

logger = logging.getLogger(__name__)

OUT_OF_MEMORY_HINT = "Lower the batch size or the model size, or switch the device to CPU."
DEVICE_FAILED_HINT = "Switch the device to CPU and start the run again."

# How long the app waits, when it is shutting down, for the run to save and stop.
SHUTDOWN_SECONDS = 60.0

# The statuses a run can be carried on from: it ended before its last step.
RESUMABLE: set[RunStatus] = {"interrupted", "stopped", "failed"}


@dataclass
class TrainInputs:
    """The lab tokeniser and dataset splits a run trains on, or Nones for a kind that
    brings its own."""

    tokeniser: Tokeniser | None
    train_ids: Tensor | None  # (N_train,): the training split, as token ids
    val_ids: Tensor | None  # (N_val,): the validation split, as token ids

    def sizes(self) -> tuple[int, int]:
        """How many tokens each split has, 0 when the kind brings its own data."""
        if self.train_ids is None or self.val_ids is None:
            return 0, 0
        return len(self.train_ids), len(self.val_ids)


def prepare_inputs(data_dir: Path, config: dict) -> TrainInputs:
    """Load the tokeniser named in `config` and encode both splits of its dataset.

    A config without both a `dataset_id` and a `tokeniser_id` belongs to a kind that
    brings its own tokeniser and data, and gets Nones. Raises `tokeniser_not_found`,
    `tokeniser_not_ready` or `dataset_not_found`.
    """
    if "dataset_id" not in config or "tokeniser_id" not in config:
        return TrainInputs(tokeniser=None, train_ids=None, val_ids=None)
    tokeniser = load_tokeniser(data_dir, config["tokeniser_id"])

    def encode(split) -> Tensor:
        text = load_split(data_dir, config["dataset_id"], split)
        return torch.tensor(tokeniser.encode(text), dtype=torch.long)  # (N,)

    return TrainInputs(tokeniser=tokeniser, train_ids=encode("train"), val_ids=encode("val"))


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
    vocab_size = inputs.tokeniser.vocab_size if inputs.tokeniser is not None else None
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


def check_can_train(data_dir: Path, kind_id: str, config: dict) -> TrainInputs:
    """Everything a new run is checked for before it is created: its kind exists, its
    tokeniser and dataset load, its settings pass the kind's checks against the splits'
    sizes, and its device is here. Returns the inputs, so they are not built twice."""
    kind = registry.get(kind_id)
    inputs = prepare_inputs(data_dir, config)
    kind.validate(config, *inputs.sizes())
    resolve_device(config, model_parameters(kind, config, inputs))
    return inputs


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
    """Mark as interrupted every run left running, paused or queued, for use when the lab starts.

    No thread survives a restart, so such a run would otherwise look busy for ever.
    An interrupted run can be carried on from its last checkpoint. Temporary files a
    save cut short left behind are deleted too.
    """
    store.clear_temporary_files()
    for run in store.list():
        if run.status in ("running", "paused", "queued"):
            store.set_status(run.id, "interrupted")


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
        self._thread: threading.Thread | None = None
        self._run_id: str | None = None
        self._paused = False
        self._stop_requested = False
        # Whether the training loop has been told to stop (see `_should_stop`).
        self._stop_seen = False

    @property
    def active_run_id(self) -> str | None:
        """The run being trained (or paused) now, or None."""
        with self._changed:
            return self._run_id

    def check_idle(self) -> None:
        """Raise `run_in_progress`, naming the active run, if one is training."""
        # The condition's lock is re-entrant, so this is also called with it held.
        with self._changed:
            if self._run_id is None:
                return
            raise LabError(
                "run_in_progress",
                f"The run {self._run_id} is still training; only one run trains at a time.",
                "Wait for it to finish, or stop it, then try again.",
                status=409,
            )

    def check_can_delete(self, run_id: str) -> None:
        """Raise `run_in_progress` if `run_id`'s files are in use by training, so they
        cannot be deleted now. Call with `_changed` held, so the run cannot start
        between this check and the deletion."""
        if self._run_id == run_id:
            raise LabError(
                "run_in_progress",
                f"The run {run_id} is still training, so its files are in use.",
                "Stop it first, then delete it.",
                status=409,
            )

    def delete(self, run_id: str) -> None:
        """Delete the run's folder and forget any model loaded from it; refused while it
        trains. Raises `run_not_found` or `run_in_progress`. A run whose files cannot be
        read can still be deleted: that is what its error says to do."""
        with self._changed:
            self.check_can_delete(run_id)
            registry.forget_adapters(run_id)
            self.store.delete(run_id)

    def delete_snapshots(self, run_id: str) -> None:
        """Delete the run's snapshots, keeping its checkpoints; refused while it trains."""
        with self._changed:
            self.check_can_delete(run_id)
            registry.forget_adapters(run_id)
            self.store.delete_snapshots(run_id)

    def _startable(self, run_id: str, resume: bool, step: int | None = None) -> tuple[RunInfo, int | None]:
        """The run, if it can start now, and the step it carries on from (None to start
        afresh); raises `run_not_found` or `run_not_resumable`, and for a `step` given
        that is not the latest full checkpoint, `needs_full_checkpoint`,
        `not_latest_checkpoint` or `checkpoint_not_found`."""
        run = self.store.get(run_id)
        if not resume:
            return run, None
        if run.status not in RESUMABLE:
            raise LabError(
                "run_not_resumable",
                f"The run {run_id} is {run.status}, so there is nothing to carry on.",
                "Only an interrupted, stopped or failed run can carry on.",
                status=409,
            )
        latest = run.checkpoints[-1] if run.checkpoints else None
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

    def _set_status(self, run_id: str, status: RunStatus, error: dict | None = None) -> None:
        """Record a status and announce it."""
        self.store.set_status(run_id, status, error)
        self.bus.publish({"type": "run.status", "run_id": run_id, "status": status, "error": error})

    def start(
        self, run_id: str, resume: bool = False, *, step: int | None = None, inputs: TrainInputs | None = None
    ) -> None:
        """Begin training `run_id` on the background thread.

        With `resume`, carry on from the run's last full checkpoint, which needs the
        run to be interrupted, stopped or failed; rows and snapshots after that
        checkpoint are dropped, and a run with no checkpoint starts again from step 0
        with its rows cleared. A `step` given must be that checkpoint (see
        `_startable`). `inputs` are the tokeniser and splits if the caller has already
        built them. Raises `run_in_progress` while another run is active.
        """
        # The quick checks come first, so a refusal does not wait for the inputs to load.
        with self._changed:
            self.check_idle()
            run, _ = self._startable(run_id, resume, step)
        kind = registry.get(run.kind)
        if inputs is None:
            inputs = prepare_inputs(self.data_dir, run.config)
        device = resolve_device(run.config, model_parameters(kind, run.config, inputs))

        with self._changed:
            # Checked again: another request may have started a run while this one loaded.
            self.check_idle()
            run, resume_step = self._startable(run_id, resume, step)
            if resume:
                # Steps after the checkpoint will be taken again, so their old rows and
                # snapshots go, and no model loaded from them is kept.
                self.store.rewind(run_id, resume_step or 0)
                registry.forget_adapters(run_id)
                run = self.store.get(run_id)
            self._launch(kind, run, device, inputs, resume_step)

    def create_and_start(self, kind_id: str, config: dict, inputs: TrainInputs) -> RunInfo:
        """Store a new run of `kind_id` with `config` and begin training it.

        `inputs` were built (and the settings checked) by the caller, outside the lock,
        because encoding a big dataset takes a while. The idle check, the run's
        creation and its start happen together under the lock, so a request that
        loses a race (a double-click on Start) is refused with `run_in_progress`
        before it has made a run directory.
        """
        kind = registry.get(kind_id)
        device = resolve_device(config, model_parameters(kind, config, inputs))
        with self._changed:
            self.check_idle()
            run = self.store.create(kind_id, config)
            self._launch(kind, run, device, inputs, resume_step=None)
        return self.store.get(run.id)

    def _launch(
        self, kind: ModelKind, run: RunInfo, device: str, inputs: TrainInputs, resume_step: int | None
    ) -> None:
        """Mark `run` running and start its thread. Call with `_changed` held, after `check_idle`.

        If either fails, the worker is left free (so later starts are not refused for a
        run that never began) and the run is marked failed with the reason.
        """
        run_id = run.id
        ctx = TrainContext(
            run=run,
            store=self.store,
            data_dir=self.data_dir,
            tokeniser=inputs.tokeniser,
            train_ids=inputs.train_ids,
            val_ids=inputs.val_ids,
            device=device,
            report=lambda row: self._report(run_id, row),
            wait_if_paused=self._wait_if_paused,
            should_stop=self._should_stop,
            resume_step=resume_step,
        )
        # Claimed before the thread starts, so the thread never runs as a run the
        # worker does not know about. The thread cannot finish (and clear it) before
        # this returns, because recording the end takes `_changed`, which is held here.
        self._run_id = run_id
        self._paused = False
        self._stop_requested = False
        self._stop_seen = False
        try:
            self._set_status(run_id, "running")
            # A daemon thread does not keep the process alive if the app dies without
            # shutting down; the run is then marked interrupted when the lab next starts.
            self._thread = threading.Thread(
                target=self._train, args=(kind, ctx), name=f"run-{run_id}", daemon=True
            )
            self._thread.start()
        except BaseException as caught:
            self._run_id = None
            self._thread = None
            logger.exception("Run %s could not start", run_id)
            self._record_failure_quietly(run_id, caught)
            raise

    def _record_failure_quietly(self, run_id: str, error: BaseException) -> None:
        """Mark the run failed with `error`, and announce it if the bus allows; never raises.

        For when recording a status has itself gone wrong: the run must not be left
        looking as if it were still training.
        """
        info = error_info(error)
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
        try:
            kind.train(ctx)
        except Exception as caught:  # any failure must end the run as failed, not kill the thread
            logger.exception("Run %s failed", run_id)
            error = error_info(caught)
        with self._changed:
            try:
                if error is not None:
                    status: RunStatus = "failed"
                else:
                    # Stopped if the loop was told to stop (it asked, and the answer was
                    # yes); a stop asked for after its last check, as the last step
                    # finished, still finished the run. This needs nothing from the
                    # config, so it holds for a kind with no `steps` too.
                    status = "stopped" if self._stop_seen else "finished"
                self._set_status(run_id, status, error)
            except Exception as caught:
                # Recording the end went wrong (the disk, say); the run must not be left
                # "running" with no thread behind it.
                logger.exception("Could not record how run %s ended", run_id)
                self._record_failure_quietly(run_id, caught)
            finally:
                # Whatever happened above, the worker is free for the next run.
                self._run_id = None
                self._paused = False
                self._stop_requested = False
                self._changed.notify_all()

    def _report(self, run_id: str, row: dict) -> None:
        """Write a reported row to metrics.jsonl and publish it."""
        self.store.append_metric(run_id, row)
        self.bus.publish(row)

    def _wait_if_paused(self) -> None:
        """Block the training thread while the run is paused, until it is resumed or stopped."""
        with self._changed:
            while self._paused and not self._stop_requested:
                self._changed.wait()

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
        run = self.store.get(run_id)  # raises run_not_found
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
        once it has."""
        with self._changed:
            self._active(run_id)
            self._stop_requested = True
            self._changed.notify_all()

    def shutdown(self, timeout: float = SHUTDOWN_SECONDS) -> None:
        """Stop the active run, if any, and wait up to `timeout` seconds for it to save."""
        with self._changed:
            thread = self._thread
            if self._run_id is not None:
                self._stop_requested = True
                self._changed.notify_all()
        if thread is not None:
            thread.join(timeout)
