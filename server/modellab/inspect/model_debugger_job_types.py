"""Exact source, bounded probe and status for one temporary capture job."""

from typing import Annotated, Literal

from pydantic import Field

from modellab.inspect.model_debugger_frames import CapturedStep, ChosenWindow, Digest, Frozen, Probe, RunID

Token = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{32}$")]
Phase = Literal["preparing", "running", "verifying", "ready", "failed", "cancelled"]
WorkerPhase = Literal["running", "verifying"]


class CaptureSource(Frozen):
    run_id: RunID
    step: int = Field(ge=0, le=100_000)
    expected_revision: Digest
    confirm_private: bool
    format: Literal["checkpoint", "snapshot"] | None = None


class CaptureStart(Frozen):
    source: CaptureSource
    probe: Probe
    include_arithmetic: bool = False


class ChosenCaptureStart(CaptureStart):
    chosen_window: ChosenWindow


class CaptureTicket(Frozen):
    source: CaptureSource
    token: Token


class CaptureProblem(Frozen):
    code: str
    message: str
    hint: str | None = None


class CaptureStatus(Frozen):
    token: Token
    phase: Phase
    error: CaptureProblem | None = None
    capture: CapturedStep | None = None
