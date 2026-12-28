"""The held-back text a variant is measured on: the run's own evaluation windows, drawn in the parent.

The windows are the ones every evaluation of the run used (`training/loop.py`
`estimate_loss`): `EVAL_BATCHES` batches of the run's batch size and context, drawn by
`get_batch` from the validation split with a generator seeded at the run's seed plus
`EVAL_SEED_OFFSET`. The split comes from `training/worker.py` `prepare_inputs`, called as
`training/one_step.py` calls it (a native fine-tune reopens its recorded inputs, which
call it too). The parent draws them and sends the ids to the child, which never opens
the data folder. Each window carries one more id than its context, since a target is
the token one place after its input.

Where the run recorded an evaluation at the measured step (every `eval_interval` steps,
and the last), the 32-bit variant's loss is compared with that record.
"""

import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from modellab.edge.protocol import MAX_WINDOW_BYTES
from modellab.errors import LabError
from modellab.fine_tuning import NATIVE_MARKER
from modellab.training.lesson import EVAL_BATCHES, EVAL_SEED_OFFSET
from modellab.training.loop import get_batch
from modellab.training.runs import RunInfo, RunStore

PROMPT_TOKENS = 32
# The shared windows of the size comparison: 20 batches of 8 at the shortest context of
# the chosen runs, from the first run's held-back split (the design's decision 12).
SHARED_BATCH_SIZE = 8
# How close the 32-bit loss must be to the run's own record. Measured on the owner's Mac
# (26 December 2026, PyTorch 2.15.0) on 20 models: Tiny, Small, Medium, a narrow model
# with a long context and a wide one with a short context, at two seeds each, with
# vocabularies of 58 and 4,096 tokens:
# - On the CPU, at 1, 4 and 8 threads, `estimate_loss` and this bench's child gave the
#   same number exactly whenever a batch's scores were computed whole. So a run that
#   evaluated on the CPU must match exactly (`CPU_TOLERANCE` 0): any difference is a fault.
# - When the child computes a batch's scores in chunks (`worker.CHUNK_SCORE_BYTES`, met
#   with a large vocabulary) its losses are added in another order: the largest
#   difference measured was 4.3e-8 of the loss. A run that evaluated on MPS differed from
#   the CPU by at most 4.4e-8 of the loss (3.8e-7 at a loss of 8.7). Both are under one
#   float32 rounding step of the loss (1.2e-7 of it), so the bound is four such steps,
#   about ten times the largest measured: `RELATIVE_TOLERANCE` times the loss (1.4e-6 at
#   a loss of 3). It finds a fault that moves the mean loss by more, such as one wrong
#   window among 640 whose own loss moved by more than about 0.001; a smaller fault, or
#   one that leaves the loss as it was, is not found by this check.
# - CUDA was not measured, and not every run records its device: those keep the wide
#   bound phase 1 set (`UNMEASURED_TOLERANCE`), and the check says it was not measured.
# - All of the above was measured with one PyTorch build on one kind of machine (macOS on
#   Apple silicon). Another PyTorch version, operating system or processor type, or
#   another thread count where that was not measured (an x86 BLAS may split its sums by
#   thread), can add in another order, so exact and the measured bound apply only where
#   the run's `environment.json` records this bench's PyTorch version, operating system
#   and processor type (`environment_matches`); otherwise the bound is the unmeasured
#   one, said so, rather than a correct run reported as differing (review, 26 December).
CPU_TOLERANCE = 0.0
RELATIVE_TOLERANCE = 4 * 2.0**-23
UNMEASURED_TOLERANCE = 1e-4
GONE_CODES = ("dataset_not_found", "tokeniser_not_found", "tokeniser_not_ready")
GONE = "Not available: the held-back text this run trained against is no longer in the lab."


@dataclass(frozen=True)
class HeldBack:
    """One run's evaluation windows as the child receives them, and what they are."""

    windows: np.ndarray  # (EVAL_BATCHES, B, T + 1) little-endian 32-bit ids
    batch_size: int
    context: int
    seed: int
    default_prompt: list[int]

    def shape(self) -> dict:
        return {"batches": int(self.windows.shape[0]), "batch_size": self.batch_size, "context": self.context}


def window_bytes(batches: int, batch_size: int, context: int) -> int:
    """The bytes of `batches` x `batch_size` windows of `context` + 1 ids at 4 bytes each."""
    return 4 * batches * batch_size * (context + 1)


def _inputs(data_dir: Path, config: dict, should_stop):
    if NATIVE_MARKER in config:
        from modellab.fine_tuning.native import open_recorded_inputs
        return open_recorded_inputs(data_dir, config, should_stop)
    from modellab.training.worker import prepare_inputs
    return prepare_inputs(data_dir, config, should_stop)


def _draw(ids, batches: int, batch_size: int, context: int, seed: int) -> np.ndarray:
    generator = torch.Generator().manual_seed(seed)
    drawn = []
    for _ in range(batches):
        inputs, targets = get_batch(ids, batch_size, context, generator)  # (B, T) each
        drawn.append(torch.cat([inputs, targets[:, -1:]], dim=1))  # (B, T + 1)
    return torch.stack(drawn).numpy().astype("<i4")  # (N, B, T + 1)


def open_held_back(data_dir: Path, run: RunInfo, *, shared_context: int | None = None, should_stop=None
                   ) -> tuple[HeldBack | None, np.ndarray | None, str | None]:
    """The run's own windows, the shared windows at `shared_context` (if asked), or the reason there are none.

    Returns (held back, shared windows or None, None) or (None, None, reason).
    """
    config = run.config
    batch_size, context = config["batch_size"], config["block_size"]
    if window_bytes(EVAL_BATCHES, batch_size, context) + (
            window_bytes(EVAL_BATCHES, SHARED_BATCH_SIZE, shared_context) if shared_context else 0) > MAX_WINDOW_BYTES:
        return None, None, (f"Not available: this run's held-back windows ({EVAL_BATCHES} batches of {batch_size} "
                            f"windows of {context} tokens) are more than the bench sends to its child.")
    try:
        inputs = _inputs(Path(data_dir), config, should_stop)
    except LabError as error:
        if error.code in GONE_CODES or error.status == 404:
            return None, None, GONE
        raise
    try:
        val_ids = inputs.val_ids
        if val_ids is None or len(val_ids) <= context:
            return None, None, "Not available: this run's held-back split is shorter than one window."
        seed = config["seed"] + EVAL_SEED_OFFSET
        windows = _draw(val_ids, EVAL_BATCHES, batch_size, context, seed)
        shared = _draw(val_ids, EVAL_BATCHES, SHARED_BATCH_SIZE, shared_context, seed) if shared_context else None
        prompt = [int(token) for token in val_ids[:min(PROMPT_TOKENS, context)]]
    finally:
        inputs.close()
    return HeldBack(windows, batch_size, context, seed, prompt), shared, None


def evaluated_on(run: RunInfo) -> str | None:
    """The device the run computed (and evaluated) on, as recorded, or None when it is not known."""
    summary = run.hardware_summary if isinstance(run.hardware_summary, dict) else {}
    device = summary.get("device") or run.config.get("device")
    return device if device in ("cpu", "mps", "cuda") else None


# Where 1, 4 and 8 threads were measured to give the same sums (the owner's Mac).
THREADS_MEASURED_ON = ("Darwin", "arm64")
OTHER_BUILD = ("not measured: the run did not record its PyTorch version, operating system and processor type, "
               "or they differ from this bench's, or it used another thread count where that was not measured")


def environment_matches(environment: dict | None, threads: int) -> bool:
    """Whether the run's recorded environment is this bench's build, so the measured bounds apply.

    `environment` is the run's `environment.json` (`training/environment.py`), or None;
    `threads` is the bench's quality child's thread count.
    """
    if not isinstance(environment, dict):
        return False
    here = (platform.system(), platform.machine())
    if (environment.get("torch_version") != str(torch.__version__)
            or (environment.get("operating_system"), environment.get("machine")) != here):
        return False
    return environment.get("threads") == threads or here == THREADS_MEASURED_ON


# The thread counts at which a run's own evaluation and the child at one thread were
# measured to give the same number exactly (26 December 2026, the owner's Mac). Another
# count is not exact: a Small GPT the lab trained at 6 threads (its default on that 12-core
# Mac), checked at 1, differed from its record by 1.19e-8 of a loss of 1.98 (phase 6, 28
# December 2026).
THREADS_MEASURED = (1, 4, 8)
# The bound at another thread count, measured (phase 6 review, 28 December 2026, the
# owner's Mac, PyTorch 2.15.0): the 32-bit loss at 2 to 12 threads against 1 thread, on a
# Tiny (vocabulary 57), a Tiny with 300 byte-pair tokens and a Small GPT. 31 of the 33 were
# exact; 7 threads on the Tiny and 11 on the Small differed by 1.19e-8. The loss is the
# mean of 20 batch losses, each a float32: 1.19e-8 is one batch one float32 step off (two
# batches at a loss below 2, as in the 6-thread run). The bound, 2**-23 of the loss, is
# every batch one to two float32 steps off in the same direction: 20 to 25 times the
# largest measured, and a quarter of the bound for chunks and MPS (`RELATIVE_TOLERANCE`).
# A planted fault in the review's Small GPT (loss 2.54, bound 3.0e-7) is found when it
# moves the loss by more: one weight of an MLP layer set to 0 (4.5e-7 and 6.9e-7), one
# layer-norm bias set to 0 (9.5e-7), every layer norm's epsilon 1e-6 instead of 1e-5
# (3.0e-6); `test_planted_export_faults_are_found_at_another_thread_count` plants some. It is not found when it moves the loss by less: one attention weight
# set to 0 (4.8e-8), or one weight matrix rounded through 16 bits (3.6e-8 to 1.9e-7).
THREAD_TOLERANCE = 2.0**-23
OTHER_THREADS = ("measured: every batch's loss one or two float32 rounding steps off in the same direction; the run "
                 "evaluated at another thread count, which adds in another order (the largest difference measured "
                 "between thread counts was 1.2e-8)")


def exact_threads(environment: dict | None, threads: int) -> bool:
    """Whether the run evaluated at a thread count measured to add in the same order as the child at `threads`."""
    if not isinstance(environment, dict):
        return False
    recorded = environment.get("threads")
    if recorded == threads:
        return True
    return (platform.system(), platform.machine()) == THREADS_MEASURED_ON and recorded in THREADS_MEASURED


def tolerance_for(device: str | None, chunked: bool, recorded: float, *, environment_matches: bool = True,
                  exact: bool = True) -> tuple[float, str]:
    """The bound for the 32-bit loss against the run's record, and in words what it rests on.

    `exact`: the run evaluated at a thread count measured to give the child's sums exactly
    (`exact_threads`); without it a CPU run that is otherwise exact gets the measured bound.
    """
    if device in ("cpu", "mps") and not environment_matches:
        return UNMEASURED_TOLERANCE, OTHER_BUILD
    if device == "cpu" and not chunked and not exact:
        return THREAD_TOLERANCE * abs(recorded), OTHER_THREADS
    if device == "cpu" and not chunked:
        return CPU_TOLERANCE, "exact: the same device adds the same numbers in the same order"
    if device == "cpu":
        return (RELATIVE_TOLERANCE * abs(recorded),
                "measured: four float32 rounding steps of the loss, about ten times the largest difference "
                "measured when a batch is computed in chunks")
    if device == "mps":
        return (RELATIVE_TOLERANCE * abs(recorded),
                "measured: four float32 rounding steps of the loss, about ten times the largest difference "
                "measured between MPS and the CPU")
    return UNMEASURED_TOLERANCE, "not measured: no difference was measured for this device"


def recorded_check(store: RunStore, run: RunInfo, step: int, measured: float, *, chunked: bool = False,
                   threads: int = 1) -> dict:
    """The 32-bit loss against the run's own validation loss at `step`, where the run recorded one."""
    rows = [row for row in store.read_metrics(run.id) if row.get("type") == "run.eval" and row.get("step") == step]
    recorded = rows[-1].get("val_loss") if rows else None
    device = evaluated_on(run)
    if not isinstance(recorded, (int, float)) or not math.isfinite(recorded):
        return {"recorded_validation_loss": None, "evaluated_on": device,
                "reason": f"The run recorded no evaluation at step {step}; it evaluates every "
                          f"{run.config.get('eval_interval')} steps and at its last."}
    from modellab.training.environment import read_environment

    environment = read_environment(store.root.parent, run.id)
    matches = environment_matches(environment, threads)
    tolerance, basis = tolerance_for(device, chunked, recorded, environment_matches=matches,
                                     exact=exact_threads(environment, threads))
    difference = abs(measured - recorded)
    return {"recorded_validation_loss": recorded, "evaluated_on": device, "difference": difference,
            "tolerance": tolerance, "tolerance_basis": basis, "environment_matches": matches,
            "within": difference <= tolerance}
