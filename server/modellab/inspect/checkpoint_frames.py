"""Take a bounded descriptor-only inventory of the actual saves in one playback."""
import hashlib
import json
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from modellab import storage
from modellab.errors import LabError
from modellab.training.loop import step_file_version
from modellab.training.runs import RunInfo, RunStore

MAX_PLAYBACK_SAVES = 120
MAX_FRAMES_REQUEST_BYTES = 2560
Step = Annotated[int, Field(ge=0, le=10**18 - 1)]
SavedFormat = Literal["checkpoint", "snapshot"]


class FramesRequest(BaseModel):
    """An explicitly chosen, increasing sequence from the run's actual saves."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    steps: list[Step] = Field(min_length=1, max_length=MAX_PLAYBACK_SAVES)
    confirm_private: bool = False

    @field_validator("steps")
    @classmethod
    def increasing(cls, value):
        if any(first >= second for first, second in zip(value, value[1:])):
            raise ValueError("Saved steps must be unique and in increasing order.")
        return value


class Frame(BaseModel):
    """A descriptor stamp fixes file selection before any tensor data is read."""

    step: int
    format: SavedFormat
    stamp: str


class Frames(BaseModel):
    """The exact cohort available from the selected run when playback was started."""

    run_id: str
    frames: list[Frame]


def run_stamp(run: RunInfo) -> bytes:
    """Bind a stamp to the same immutable run and placement an exact observation checks."""
    record = [run.id, run.created_at, run.kind, run.archived, run.config]
    try:
        # Canonical JSON distinguishes boolean switches from numerically equal 0/1.
        return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).digest()
    except (RecursionError, ValueError) as error:
        raise LabError("run_unreadable", "This run's saved record is unreadable.",
                       "Choose another run or restore its original record.", status=409) from error


def frame_stamp(run_identity: bytes, step: int, format: SavedFormat, version: tuple[int, ...]) -> str:
    """Fingerprint the selected format and descriptor, without decoding the checkpoint."""
    frame = json.dumps([step, format, version]).encode()
    return hashlib.sha256(run_identity + frame).hexdigest()


def inventory(data_dir: Path, run_id: str, body: FramesRequest) -> Frames:
    """Authorise once, then bind each explicitly selected existing native file."""
    # The exact reader also uses frame_stamp before reading a selected file.
    from modellab.inspect.checkpoint import StateRequest, _descriptor, _public_read_errors, _run

    with _public_read_errors(), storage.transfer_lock:
        store = RunStore(data_dir)
        run = _run(store, run_id, StateRequest(step=body.steps[0], confirm_private=body.confirm_private))
        available = set(run.steps_available)
        checkpoints = set(run.checkpoints)
        identity = run_stamp(run)
        frames = []
        for step in body.steps:
            if step not in available:
                raise LabError("checkpoint_not_found", f"Step {step} has no saved weights.",
                               "Refresh the saved steps and start playback again.", status=404)
            format: SavedFormat = "checkpoint" if step in checkpoints else "snapshot"
            with _descriptor(store, run, step) as stream:
                version = step_file_version(os.fstat(stream.fileno()))
            frames.append(Frame(step=step, format=format, stamp=frame_stamp(identity, step, format, version)))
    return Frames(run_id=run_id, frames=frames)
