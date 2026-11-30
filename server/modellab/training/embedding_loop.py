"""Run the scratch encoder inside the lab's existing training worker."""

import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from modellab.embeddings.evaluation import evaluate_checkpoint
from modellab.errors import LabError
from modellab.kinds.base import TrainContext
from modellab.training.embedding import EmbeddingTrainingState, create_embedding_state, run_embedding_update
from modellab.training.embedding_input import INPUT_EVIDENCE, EmbeddingInputs, recorded_settings
from modellab.training.embedding_saved import checkpoint_changed, entry_version, make_checkpoint, read_embedding_path, unreadable
from modellab.training.loop import _save_tensors


@dataclass(frozen=True)
class _PublishedEvaluation:
    step: int
    file_identity: tuple[int, int]
    checksum: str


def _save(ctx: TrainContext, inputs: EmbeddingInputs, state: EmbeddingTrainingState) -> _PublishedEvaluation:
    step = state.completed
    observation = evaluate_checkpoint(state.model, inputs.data.tokeniser, inputs.bundle, step)
    payload = make_checkpoint(ctx.run, inputs, state, observation)
    identity = None

    def write(target):
        nonlocal identity
        with (target.open("wb") if isinstance(target, Path) else nullcontext(target)) as stream:
            _save_tensors(payload, stream)
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)

    ctx.store.save_step(ctx.run.id, "checkpoints", step, write)
    if identity is None:
        raise checkpoint_changed(step)
    # Keep the expected latest full step even if its file or announcement is
    # interrupted. The receipt is separate from metrics.jsonl.
    ctx.store.update_status(ctx.run.id, {"embedding_latest_checkpoint": step})
    ctx.report({"type": "run.checkpoint", "run_id": ctx.run.id, "step": step})
    return _PublishedEvaluation(step, identity, payload["embedding_evaluation_sha256"])


def _report_evaluation(ctx: TrainContext, inputs: EmbeddingInputs, receipt: _PublishedEvaluation) -> None:
    step = receipt.step

    def open_checkpoint():
        return ctx.store.open_step(ctx.run, step, full_checkpoint=True, require_settled=True)

    try:
        with open_checkpoint() as entry, entry.for_kind() as path:
            version = entry_version(entry, step)
            if version[:2] != receipt.file_identity:
                raise checkpoint_changed(step)
            verified = read_embedding_path(ctx.run, step, path, inputs=inputs, expected_version=version)
            if verified.observation_sha256 != receipt.checksum:
                raise checkpoint_changed(step)
        # The descriptor can remain readable even after its pathname changes.
        # Check the currently published file just before its refresh event.
        with open_checkpoint() as entry:
            if entry_version(entry, step) != verified.version:
                raise checkpoint_changed(step)
            ctx.report({"type": "run.embedding_eval", "run_id": ctx.run.id, "step": step, "revision": verified.revision,
                        "splits": {split: {key: values[key] for key in ("examined_queries", "known_answer_queries")}
                                   for split, values in verified.observation["splits"].items()}})
    except LabError as error:
        if error.code in {"checkpoint_not_found", "embedding_unreadable"}:
            raise checkpoint_changed(step) from error
        raise


def train_embedding(ctx: TrainContext) -> None:
    """Only commit and report complete updates and their actual saved observations."""
    inputs = ctx.embedding_inputs
    if (inputs is None or inputs.evidence != ctx.run.config.get(INPUT_EVIDENCE) or ctx.device != "cpu"
            or any(value is not None for value in (ctx.tokeniser, ctx.train_ids, ctx.val_ids))):
        raise unreadable("The worker did not supply this run's checked embedding inputs.")

    settings = recorded_settings(ctx.run.config)
    state, ctx._restored_embedding = ctx._restored_embedding, None
    last_saved = ctx.resume_step
    if (last_saved is None) != (state is None) or (state is not None and state.completed != last_saved):
        raise unreadable("The worker did not restore the selected encoder checkpoint.")
    if ctx.should_stop():
        return
    if state is None:
        if ctx.run.checkpoints:
            raise unreadable("This run already has a full saved step. Continue from its latest step.")
        state = create_embedding_state(inputs.data, settings.update_config())
        if ctx.should_stop():
            return
        ctx.wait_if_paused()
        if ctx.should_stop():
            return
        _report_evaluation(ctx, inputs, _save(ctx, inputs, state))
        last_saved = 0

    while state.completed < settings.steps:
        ctx.wait_if_paused()
        if ctx.should_stop():
            if state.completed != last_saved:
                _report_evaluation(ctx, inputs, _save(ctx, inputs, state))
            return
        update = run_embedding_update(state, inputs.data)
        scheduled = update.step % settings.checkpoint_interval == 0 or update.step == settings.steps
        receipt = _save(ctx, inputs, state) if scheduled else None
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": update.step, "loss": update.loss,
                    "lr": update.learning_rate, "grad_norm": update.grad_norm, "input_tokens": update.input_tokens,
                    "tokens_per_s": update.input_tokens / max(update.duration_seconds, 1e-9)})
        if receipt is not None:
            last_saved = update.step
            _report_evaluation(ctx, inputs, receipt)
