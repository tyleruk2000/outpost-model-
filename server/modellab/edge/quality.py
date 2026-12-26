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
# The 32-bit loss here and the run's own record are the same sums on the same windows.
# On the CPU they agree to rounding: the Model tree's test holds its fine-tune to 1e-6.
CPU_TOLERANCE = 1e-6
# A run that evaluated on another device (or did not record which) summed in another
# order with other kernels. On the owner's Mac (26 December 2026) the same Medium
# weights' held-back loss on MPS differed from the CPU's by 1.2e-8; one measurement on
# one model, so the tolerance keeps a wide margin. CUDA was not measured.
DEVICE_TOLERANCE = 1e-4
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


def recorded_check(store: RunStore, run: RunInfo, step: int, measured: float) -> dict:
    """The 32-bit loss against the run's own validation loss at `step`, where the run recorded one."""
    rows = [row for row in store.read_metrics(run.id) if row.get("type") == "run.eval" and row.get("step") == step]
    recorded = rows[-1].get("val_loss") if rows else None
    device = evaluated_on(run)
    if not isinstance(recorded, (int, float)) or not math.isfinite(recorded):
        return {"recorded_validation_loss": None, "evaluated_on": device,
                "reason": f"The run recorded no evaluation at step {step}; it evaluates every "
                          f"{run.config.get('eval_interval')} steps and at its last."}
    tolerance = CPU_TOLERANCE if device == "cpu" else DEVICE_TOLERANCE
    difference = abs(measured - recorded)
    return {"recorded_validation_loss": recorded, "evaluated_on": device, "difference": difference,
            "tolerance": tolerance, "within": difference <= tolerance}
