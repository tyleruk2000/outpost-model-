"""Drive an admitted MiniLM run one exact optional-process update at a time."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modellab.embeddings.optional import MiniLMEncoderSession
from modellab.embeddings.store import load_pair_bundle
from modellab.errors import LabError
from modellab.kinds.base import TrainContext
from modellab.training.minilm_input import (
    AdmissionEvidence, MiniLMInputs, MiniLMSettings, project_pair_bundle, read_embedded_projection, recorded_evidence,
    stage_projection, verify_admitted_projection, verify_session_inputs,
)
from modellab.training.minilm_saved import (ExactCheckpoint, ensure_checkpoint_space, publish_checkpoint,
                                          recheck_checkpoint, recover_pending_checkpoint, stage_checkpoint)
from modellab.training.runs import RunInfo, RunStore

_Positive = Annotated[float, Field(gt=0)]


class _Exact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Coordinate(_Exact):
    parameter: Literal["encoder.layer.5.output.dense.bias"]
    index: Annotated[int, Field(ge=0, le=383)]
    before: float
    gradient: float
    gradient_after_clip: float
    after: float


class _MeasuredUpdate(_Exact):
    step: Annotated[int, Field(ge=1, le=120)]
    loss: Annotated[float, Field(ge=0)]
    grad_norm: Annotated[float, Field(ge=0)]
    learning_rate: _Positive
    input_tokens: Annotated[int, Field(ge=1, le=132096)]
    duration_seconds: Annotated[float, Field(ge=0)]
    query_ids: Annotated[list[Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,95}$")]], Field(min_length=1, max_length=4)]
    passage_ids: Annotated[list[Annotated[str, Field(pattern=r"^pas_[0-9a-f]{64}$")]], Field(min_length=1, max_length=512)]
    gradient_parameter_tensors: Literal[101]
    gradient_parameter_elements: Literal[22565376]
    coordinate: _Coordinate


def _bad_update() -> LabError:
    return LabError("minilm_protocol", "The local MiniLM process returned invalid update evidence.",
                    "Continue from the last completed checkpoint.", status=503)


@dataclass
class MiniLMTraining:
    """An owned child whose inputs and exact starting state the parent has verified."""

    session: MiniLMEncoderSession
    settings: MiniLMSettings
    evidence: AdmissionEvidence
    step: int
    checkpoint: ExactCheckpoint | None = None
    closed: bool = False

    def close(self) -> None:
        """Close a child even when the queued or immediate run loses its start claim."""
        if not self.closed:
            self.closed = True
            self.session.close()

    def recheck(self, store: RunStore, run: RunInfo) -> None:
        """Verify the prepared run and its immutable saved step before queue handover."""
        if recorded_evidence(run.config) != (self.settings, self.evidence):
            raise _bad_update()
        if self.checkpoint is not None:
            recheck_checkpoint(store, run, self.checkpoint)


def open_minilm_training(data_dir: Path, store: RunStore, run: RunInfo, *, prepared: MiniLMInputs | None = None,
                         resume_step: int | None = None, check_stop: Callable[[], None] = lambda: None) -> MiniLMTraining:
    """Verify either the admitted fresh inputs or the latest complete saved MiniLM state."""
    settings, evidence = recorded_evidence(run.config)
    check_stop()
    recover_pending_checkpoint(store, run, check_stop)
    session = MiniLMEncoderSession(data_dir, run.id, training=True)
    execution = MiniLMTraining(session, settings, evidence, 0 if resume_step is None else resume_step)
    try:
        if resume_step is None:
            projection = (prepared.projection if prepared is not None else
                          project_pair_bundle(load_pair_bundle(data_dir, settings.pair_bundle_id)))
            verify_admitted_projection(evidence, projection)
            stage_projection(session.root, projection)
            result = session.exchange(
                "start", 0, {"config": settings.training_config(), "confirm_private": evidence.private,
                             "expected_prepared_sha256": evidence.identity.prepared_sha256}, check_stop=check_stop,
            )
        else:
            if resume_step >= settings.steps:
                raise LabError("run_not_resumable", "This MiniLM run already completed all its planned updates.",
                               "Start another run to use different settings.", status=409)
            identity = evidence.identity_for(run.id, resume_step)
            staged = session.root / "read-checkpoint.safetensors"
            execution.checkpoint = stage_checkpoint(store, run, resume_step, staged, identity, check_stop)
            result = session.exchange(
                "restore", resume_step, {"identity": identity.model_dump(), "sha256": execution.checkpoint.receipt.sha256,
                                         "confirm_private": evidence.private}, check_stop=check_stop,
            )
            projection = read_embedded_projection(session.root, settings, evidence)
            staged.unlink()
        verify_session_inputs(result, evidence, projection, run.id, execution.step)
        execution.recheck(store, run)
        return execution
    except BaseException:
        execution.close()
        raise


def _save(ctx, execution, step, *, check_stop):
    session = execution.session
    ensure_checkpoint_space(session.root, ctx.store.checkpoint_disk(ctx.run.id))
    result = session.exchange("save", step, check_stop=check_stop)
    receipt, observation = publish_checkpoint(
        ctx.store, ctx.run, session.root, execution.evidence.identity_for(ctx.run.id, step), result, check_stop,
    )
    (session.root / "write-checkpoint.safetensors").unlink()
    (session.root / "evaluation.json").unlink()
    ctx.report({"type": "run.checkpoint", "run_id": ctx.run.id, "step": step})
    ctx.report({"type": "run.embedding_eval", "run_id": ctx.run.id, "step": step, "revision": receipt.sha256,
                "splits": {split: {key: fields[key] for key in ("examined_queries", "known_answer_queries")}
                           for split, fields in observation["splits"].items()}})


def _update(execution, step, check_stop):
    reply = execution.session.exchange("update", step, {"trace": False}, check_stop=check_stop)
    if reply.keys() != {"metrics", "trace"} or reply["trace"] is not None:
        raise _bad_update()
    try:
        measured = _MeasuredUpdate.model_validate(reply["metrics"])
    except ValidationError:
        raise _bad_update() from None
    if measured.step != step + 1 or measured.learning_rate != execution.settings.learning_rate:
        raise _bad_update()
    return measured


def drive_minilm(ctx: TrainContext, execution: MiniLMTraining,
                 check_stop: Callable[[], None] = lambda: None) -> None:
    """Commit only complete saves and let pause or a normal stop finish its update boundary."""
    step = execution.step
    last_saved = step if execution.checkpoint is not None else None
    settings = execution.settings
    ctx.wait_if_paused()
    if ctx.should_stop():
        return
    if last_saved is None:
        _save(ctx, execution, step, check_stop=check_stop)
        last_saved = step

    while step < settings.steps:
        ctx.wait_if_paused()
        check_stop()
        if ctx.should_stop():
            if step != last_saved:
                _save(ctx, execution, step, check_stop=check_stop)
            break
        update = _update(execution, step, check_stop)
        step = update.step
        if step % settings.checkpoint_interval == 0 or step == settings.steps:
            _save(ctx, execution, step, check_stop=check_stop)
            last_saved = step
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": update.loss,
                    "lr": update.learning_rate, "grad_norm": update.grad_norm, "input_tokens": update.input_tokens,
                    "tokens_per_s": update.input_tokens / max(update.duration_seconds, 1e-9)})
    execution.session.exchange("close", step, check_stop=check_stop)
