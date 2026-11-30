"""Measured GPT training phases. A logging interval holds up to ten completed steps."""
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from time import perf_counter
from uuid import uuid4

import torch

from modellab.datasets.shards import TokenSource
from modellab.kinds.base import TrainContext

PHASES = ("data", "transfer", "forward", "backward", "optimiser", "evaluation", "checkpoint", "snapshot", "other")
INTERVAL_STEPS = 10
Measure = Callable[[str], AbstractContextManager]
_OFF = nullcontext()


def untimed(phase: str) -> AbstractContextManager:
    """The ordinary training path takes no extra clock readings or device waits."""
    return _OFF


def synchronise(device: str) -> None:
    """Wait for already submitted accelerator work so the mark belongs to the right phase."""
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize(device)


class PhaseTiming:
    """Non-overlapping phase durations and the active wall time that contains them."""

    def __init__(self, ctx: TrainContext, completed: int):
        self.ctx = ctx
        self.session = uuid4().hex
        self.start_step = completed + 1
        self.seconds = dict.fromkeys(PHASES, 0.0)
        self.elapsed = 0.0
        ids = ctx.train_ids
        width = ids.itemsize if isinstance(ids, TokenSource) else ids.element_size()
        self.mode = "mapped" if isinstance(ids, TokenSource) and ids.mapped else "memory"
        # get_batch asks for both B × T arrays, even where their slices overlap.
        self.bytes_per_batch = 2 * ctx.run.config["batch_size"] * ctx.run.config["block_size"] * width

    @contextmanager
    def measure(self, phase: str):
        """Measure one existing operation, including the wait for its result on a GPU."""
        synchronise(self.ctx.device)
        began = perf_counter()
        try:
            yield
        finally:
            synchronise(self.ctx.device)
            self.seconds[phase] += perf_counter() - began

    @contextmanager
    def active(self):
        """Time this step or its final stop-save. Leave pauses and model setup outside."""
        began = perf_counter()
        try:
            yield
        finally:
            self.elapsed += perf_counter() - began

    def flush(self, step: int, force: bool = False) -> None:
        """Write whole steps together. End at each checkpoint so rewind cuts at a boundary."""
        steps = step - self.start_step + 1
        if steps <= 0 or (steps < INTERVAL_STEPS and not force):
            return
        logical_bytes = steps * self.bytes_per_batch
        self.seconds["other"] = max(0.0, self.elapsed - sum(self.seconds.values()))
        self.ctx.report_phases({
            "type": "run.phases", "run_id": self.ctx.run.id, "session": self.session,
            "start_step": self.start_step, "step": step, "steps": steps,
            "seconds": self.seconds, "elapsed_s": self.elapsed, "device": self.ctx.device,
            "location_name": self.ctx.token_location_name, "read_mode": self.mode,
            "logical_bytes": logical_bytes,
            "logical_mb_per_s": logical_bytes / 1e6 / self.seconds["data"] if self.seconds["data"] else None,
        })
        self.start_step = step + 1
        self.seconds = dict.fromkeys(PHASES, 0.0)
        self.elapsed = 0.0
