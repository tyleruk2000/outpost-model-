"""Versioned, verified scratch checkpoint publication and reopening."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from modellab import storage
from modellab.embeddings.corpus import canonical
from modellab.embeddings.evaluation import valid_evaluation
from modellab.embeddings.store import decode_jsonl
from modellab.errors import LabError
from modellab.training.embedding import EmbeddingTrainingState, restore_embedding_state
from modellab.training.embedding_input import (
    CHECKPOINT_LIMIT, INPUT_EVIDENCE, EmbeddingInputs, prepare_frozen_embedding_inputs, recorded_settings,
)
from modellab.training.loop import read_checkpoint_with_version, step_file_version
from modellab.training.runs import RunInfo, RunStore, require_full_checkpoint

VERSION = 1
STEP_PATH = re.compile(r"step_(\d+)\.pt")
OUTER_KEYS = {"kind", "checkpoint_version", "run_id", "step", "config", "schedule", "bundle_jsonl",
              "embedding_evaluation", "embedding_evaluation_sha256"}


def unreadable(message: str) -> LabError:
    """Report a damaged or mismatched saved encoder."""
    return LabError("embedding_unreadable", message, "Choose another complete saved encoder step.", status=409)


def require_embedding_kind(run: RunInfo) -> None:
    """Refuse non-encoder runs before looking at their files."""
    if run.kind != "embedding":
        raise LabError("ability_unavailable", "This run does not provide scratch encoder evidence.",
                       "Choose a scratch encoder run in Embeddings.")


def require_privacy(run: RunInfo, confirm_private: bool) -> None:
    """Use the frozen run record before loading weights, even if the bundle is missing."""
    record = run.config.get(INPUT_EVIDENCE)
    if (type(record) is not dict or type(record.get("version")) is not int or record["version"] != VERSION
            or type(record.get("private")) is not bool):
        raise unreadable("The saved corpus privacy record is unavailable.")
    if record["private"] and confirm_private is not True:
        raise LabError("embedding_private_confirmation", "This saved encoder contains private corpus evidence.",
                       "Confirm viewing private evidence for this run and try again.", status=409)


def checkpoint_changed(step: int) -> LabError:
    """Report a selected file that is no longer at its captured version."""
    return LabError("checkpoint_changed", f"The saved file for step {step} changed during this read.",
                    "Choose the exact saved step again.", status=409)


def embedding_revision(version: tuple[int, ...]) -> str:
    """Opaque descriptor version. Nothing from the corpus or weights is exposed here."""
    return hashlib.sha256(canonical(list(version))).hexdigest()


def _evaluation_digest(run: RunInfo, step: int, model: dict, record: dict) -> str:
    binding = {"kind": run.kind, "checkpoint_version": VERSION, "run_id": run.id,
               "step": step, "config": run.config, "observation": record}
    checksum = hashlib.sha256(canonical(binding))
    for name, tensor in sorted(model.items()):
        checksum.update(name.encode("ascii"))
        checksum.update(tensor.detach().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def make_checkpoint(run: RunInfo, inputs: EmbeddingInputs, state: EmbeddingTrainingState,
                    observation: dict) -> dict:
    """Bind observation and immutable inputs to an actual snapshot before publication."""
    snapshot = state.snapshot()
    return {
        **snapshot, "kind": "embedding", "checkpoint_version": VERSION, "run_id": run.id,
        "step": state.completed, "config": run.config, "schedule": recorded_settings(run.config).schedule(),
        "bundle_jsonl": inputs.bundle_jsonl, "embedding_evaluation": observation,
        "embedding_evaluation_sha256": _evaluation_digest(run, state.completed, snapshot["model"], observation),
    }


@dataclass(frozen=True)
class VerifiedEmbedding:
    """Restored weights, checked inputs and the evidence of the actual descriptor."""

    state: EmbeddingTrainingState
    inputs: EmbeddingInputs
    version: tuple[int, ...]
    observation: dict | None
    observation_sha256: str | None

    @property
    def revision(self) -> str:
        """Return the opaque version clients can compare for equality."""
        return embedding_revision(self.version)


def _observation(payload: dict, run: RunInfo, inputs: EmbeddingInputs, step: int) -> tuple[dict | None, str | None]:
    """Require the exact bound measurement and structure. Missing evidence stays absent."""
    record = payload.get("embedding_evaluation")
    checksum = payload.get("embedding_evaluation_sha256")
    try:
        if (type(checksum) is str and type(record) is dict
                and _evaluation_digest(run, step, payload["model"], record) == checksum
                and valid_evaluation(record, inputs.bundle, inputs.data.tokeniser, step)):
            return record, checksum
    except (TypeError, ValueError, UnicodeError, RuntimeError):
        pass
    return None, None


def read_embedding_path(run: RunInfo, step: int, path: Path, *,
                        inputs: EmbeddingInputs | None = None,
                        expected_version: tuple[int, ...] | None = None) -> VerifiedEmbedding:
    """Read the actual bounded descriptor and restore a fully validated CPU copy."""
    require_embedding_kind(run)
    try:
        payload, version = read_checkpoint_with_version(path, max_checkpoint_bytes=CHECKPOINT_LIMIT,
                                                        expected_version=expected_version)
    except FileNotFoundError as error:
        raise checkpoint_changed(step) from error
    except LabError as error:
        if error.code == "input_evidence_mismatch":
            raise checkpoint_changed(step) from error
        if error.code == "checkpoint_unreadable":
            raise unreadable("The scratch checkpoint could not be decoded.") from error
        raise
    if version is None:
        raise checkpoint_changed(step)

    try:
        settings = recorded_settings(run.config)
        if (payload.get("kind") != "embedding" or type(payload.get("checkpoint_version")) is not int
                or payload["checkpoint_version"] != VERSION or payload.get("run_id") != run.id
                or type(payload.get("step")) is not int or payload["step"] != step
                or type(payload.get("completed")) is not int or payload["completed"] != step
                or not 0 <= step <= settings.steps or settings.steps != run.total_steps
                or canonical(payload["config"]) != canonical(run.config)
                or canonical(payload.get("schedule")) != canonical(settings.schedule())
                or type(payload.get("bundle_jsonl")) is not bytes):
            raise unreadable("The saved encoder does not belong to this exact run, configuration and step.")
        raw = payload["bundle_jsonl"]
        if inputs is None:
            inputs = prepare_frozen_embedding_inputs(decode_jsonl(raw))
        if (inputs.bundle.bundle_id != settings.pair_bundle_id or raw != inputs.bundle_jsonl
                or canonical(run.config.get(INPUT_EVIDENCE)) != canonical(inputs.evidence)):
            raise unreadable("The saved encoder's immutable corpus or training evidence changed.")
    except LabError as error:
        if error.code == "embedding_unreadable":
            raise
        raise unreadable("The saved encoder's configuration or frozen corpus could not be verified.") from error
    except (TypeError, ValueError, UnicodeError, RecursionError) as error:
        raise unreadable("The saved encoder has unreadable configuration or corpus evidence.") from error

    numeric_state = {k: v for k, v in payload.items() if k not in OUTER_KEYS}
    try:
        state = restore_embedding_state(inputs.data, settings.update_config(), numeric_state)
    except LabError as error:
        if error.code == "checkpoint_unreadable":
            raise unreadable(error.message) from error
        raise
    observation, observation_sha256 = _observation(payload, run, inputs, step)
    return VerifiedEmbedding(state, inputs, version, observation, observation_sha256)


def read_embedding_step(store: RunStore, run: RunInfo, step: int, *,
                        inputs: EmbeddingInputs | None = None,
                        expected_version: tuple[int, ...] | None = None) -> VerifiedEmbedding:
    """Use the exact full file including when its weights are in a connected archive."""
    require_full_checkpoint(run, step)
    with store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry, entry.for_kind() as path:
        version = entry_version(entry, step)
        if expected_version is not None and version != expected_version:
            raise checkpoint_changed(step)
        return read_embedding_path(run, step, path, inputs=inputs, expected_version=version)


def entry_version(entry: storage.SavedStep, step: int) -> tuple[int, ...]:
    """Read the identity of an open step or a regular local step path."""
    try:
        node = entry.stat()
        storage.require_regular_step(entry.path, node.st_mode)
        return step_file_version(node)
    except FileNotFoundError as error:
        raise checkpoint_changed(step) from error
    except OSError as error:
        raise storage.checkpoint_io_error(entry.path, error) from error


def capture_versions(store: RunStore, run: RunInfo, steps: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Identify every selected file before reading either comparison arm."""
    with storage.transfer_lock:
        versions = []
        for step in steps:
            require_full_checkpoint(run, step)
            with store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry:
                versions.append(entry_version(entry, step))
        return tuple(versions)


def recheck_versions(store: RunStore, run: RunInfo, steps: tuple[int, ...],
                     versions: tuple[tuple[int, ...], ...], *, require_same_status: bool = False) -> None:
    """Refuse a source switch or replaced step during a multi-stage read."""
    with storage.transfer_lock:
        try:
            current = store.get(run.id, measure=False, recover_placed=False)
        except LabError as error:
            if error.code == "run_not_found":
                raise checkpoint_changed(steps[0]) from error
            raise
        if (current.kind != run.kind or current.config != run.config or current.created_at != run.created_at
                or current.total_steps != run.total_steps or current.archived != run.archived
                or (require_same_status and current.status != run.status)):
            raise checkpoint_changed(steps[0])
        for index, step in enumerate(steps):
            if step not in current.checkpoints:
                raise checkpoint_changed(step)
            with store.open_step(current, step, full_checkpoint=True, require_settled=True) as entry:
                if entry_version(entry, step) != versions[index]:
                    raise checkpoint_changed(step)
