"""Measure the same prompt on two full checkpoints of one guided training run."""

import math
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import Tensor

from modellab import storage
from modellab.chat.inspector import revision
from modellab.datasets.input_evidence import is_v1_evidence, mismatch
from modellab.datasets.provenance import require_private_training_confirmation
from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTAdapter, checkpoint_changed, load_verified_gpt
from modellab.model.gpt import PRESETS
from modellab.model.sampling import Candidate, adjust, candidates
from modellab.text_limits import TRAINING_LESSON_PROMPT
from modellab.tokenisers.bpe import MAX_VOCAB_SIZE
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.lesson import OBSERVATION_VERSION, is_training_lesson, lesson_evaluation_recipe
from modellab.training.loop import SAMPLE_SEED, SAMPLE_TEMPERATURE, SAMPLE_TOKENS, step_file_version
from modellab.training.runs import RunInfo, RunStore, require_full_checkpoint

MAX_PROMPT_BYTES = TRAINING_LESSON_PROMPT.bytes
# A full Tiny checkpoint holds weights and AdamW's averages. At the supported
# vocabulary ceiling these fit with room for the tokeniser and save metadata.
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
LEADING = 5
_readers = BoundedSemaphore(1)


class TrainingLessonRequest(BaseModel):
    """Two explicitly ordered saved steps and a short prompt."""

    model_config = ConfigDict(strict=True, extra="forbid")

    earlier_step: int = Field(ge=0)
    later_step: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=MAX_PROMPT_BYTES)
    confirm_private: bool = False

    @field_validator("text")
    @classmethod
    def utf8_prompt(cls, text: str) -> str:
        try:
            size = len(text.encode("utf-8"))
        except UnicodeError as error:
            raise ValueError("Use valid UTF-8 text.") from error
        if size > MAX_PROMPT_BYTES:
            raise ValueError(f"Keep the prompt to {MAX_PROMPT_BYTES} UTF-8 bytes.")
        return text

    @model_validator(mode="after")
    def ordered_steps(self):
        if self.earlier_step >= self.later_step:
            raise ValueError("Choose an earlier step below the later step.")
        return self


def _unsupported() -> LabError:
    return LabError("lesson_model_unsupported", "This comparison needs the Tiny CPU lesson and a supported vocabulary.",
                    f"Choose a Tiny CPU lesson with at most {MAX_VOCAB_SIZE:,} token IDs.", status=409)


def _check_shape(config: dict) -> None:
    if config.get("device") != "cpu" or any(type(config.get(key)) is not int or config[key] != value
                                            for key, value in PRESETS["tiny"].items()):
        raise _unsupported()


def _check_saved_config(config: dict) -> None:
    _check_shape(config)
    vocab = config.get("vocab_size")
    if type(vocab) is not int or not 1 <= vocab <= MAX_VOCAB_SIZE:
        raise _unsupported()
    if not is_training_lesson(config):
        raise mismatch("The saved checkpoint does not carry this guided lesson's training record.")


def _settled_run(store: RunStore, run_id: str, confirm_private: bool) -> RunInfo:
    run = store.get(run_id, measure=False, recover_placed=False)
    if run.kind != "gpt" or not is_training_lesson(run.config):
        raise LabError("lesson_run_required", "This run was not admitted through the guided training lesson.",
                       "Start a guided training run from Train.", status=409)
    if not confirm_private:
        require_private_training_confirmation(run.config)
    if run.status not in {"stopped", "finished", "failed", "interrupted"}:
        raise LabError("lesson_run_unsettled", "The lesson run is still queued or can still update its weights.",
                       "Wait for the run to finish or stop it, then compare two saved checkpoints.", status=409)
    storage.require_idle(store.root / run.id)
    return run


def _version(store: RunStore, run: RunInfo, step: int) -> tuple[int, ...]:
    with store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry:
        try:
            stat = entry.stat()
        except FileNotFoundError:
            raise
        except OSError as error:
            raise storage.checkpoint_io_error(entry.path, error) from error
        storage.require_regular_step(entry.path, stat.st_mode)
        return step_file_version(stat)


def _expected_versions(store: RunStore, run: RunInfo, steps: tuple[int, int]) -> tuple[tuple[int, ...], ...]:
    versions = []
    for step in steps:
        require_full_checkpoint(run, step)
        try:
            found = _version(store, run, step)
        except FileNotFoundError as error:
            raise LabError("checkpoint_not_found", f"The saved file for step {step} is missing.",
                           "Choose one of the run's saved checkpoints.", status=404) from error
        versions.append(found)
    if any(version[2] > MAX_CHECKPOINT_BYTES for version in versions):
        raise LabError("checkpoint_too_large", f"This saved step exceeds the {MAX_CHECKPOINT_BYTES}-byte limit.",
                       "Choose a smaller saved checkpoint.", status=413)
    return tuple(versions)


def _exact(found, expected) -> bool:
    """Match an expected record without accepting booleans as integers."""
    if type(found) is not type(expected):
        return False
    if isinstance(expected, dict):
        return found.keys() == expected.keys() and all(_exact(found[key], value) for key, value in expected.items())
    return found == expected


def _loss(value) -> float | None:
    # Guard coercion of an unbounded Python integer in a damaged checkpoint.
    try:
        if type(value) in (int, float) and 0 <= value and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    return None


def _loss_recipe(config: dict, evidence: dict) -> dict | None:
    seed = config.get("seed")
    if (type(seed) is int and 0 <= seed < 2**31
            and _exact(config.get("batch_size"), 4)
            and all(split["tokens"] > config["block_size"] for split in evidence["splits"].values())):
        return lesson_evaluation_recipe(config)
    return None


def _sample_settings(config: dict) -> dict:
    return {"prompt": config.get("sample_prompt"), "device": "cpu", "max_new_tokens": SAMPLE_TOKENS,
            "temperature": SAMPLE_TEMPERATURE, "seed": SAMPLE_SEED, "top_k": None, "use_cache": True}


def _evaluation(saved, config: dict, run: RunInfo, step: int, recipe: dict | None) -> tuple[dict, str | None]:
    result = dict(train_loss=None, val_loss=None, sample=None, sample_settings=None)
    if (not isinstance(saved, dict) or not _exact(saved.get("version"), OBSERVATION_VERSION)
            or not _exact(saved.get("step"), step)):
        return result, "A saved measurement is unavailable for one or both selected steps."

    result["train_loss"] = _loss(saved.get("train_loss"))
    result["val_loss"] = _loss(saved.get("val_loss"))
    sample = saved.get("sample")
    settings = _sample_settings(run.config)
    if (isinstance(sample, str) and isinstance(settings["prompt"], str)
            and _exact(config.get("sample_prompt"), settings["prompt"])
            and _exact(saved.get("sample_settings"), settings)):
        # An edited checkpoint can contain an unpaired Unicode surrogate. A
        # sample that cannot be represented in the response is unavailable.
        try:
            sample.encode("utf-8")
        except UnicodeError:
            pass
        else:
            result.update(sample=sample, sample_settings=settings)

    if (recipe is None or not _exact(saved.get("recipe"), recipe)
            or not _exact(_loss_recipe(config, run.config["input_evidence"]), recipe)):
        return result, "The saved loss recipes do not both match this lesson's recorded inputs and settings."
    if result["train_loss"] is None or result["val_loss"] is None:
        return result, "A saved loss is unavailable for one or both selected steps."
    return result, None


def _read(store: RunStore, run: RunInfo, step: int, version: tuple[int, ...], recipe: dict | None):
    evaluation = None

    def observe(config, saved):
        nonlocal evaluation
        evaluation = _evaluation(saved, config, run, step, recipe)

    try:
        adapter = load_verified_gpt(store, run, step, expected_evidence=run.config["input_evidence"],
                                    max_checkpoint_bytes=MAX_CHECKPOINT_BYTES, preflight=_check_saved_config,
                                    expected_version=version, full_checkpoint=True, observe_lesson=observe)
    except FileNotFoundError as error:
        raise checkpoint_changed(step) from error
    except OSError as error:
        raise storage.checkpoint_io_error(store.checkpoint_path(run.id, step), error) from error
    except LabError as error:
        if error.code == "checkpoint_not_found":
            raise checkpoint_changed(step) from error
        raise
    return adapter, evaluation


def _prompt(adapter: GPTAdapter, text: str) -> tuple[list[int], dict]:
    tokeniser = adapter.tokeniser
    config = adapter.model.config
    original = prompt_ids(tokeniser, config.vocab_size, text, None)
    ids = original[-config.block_size:]
    dropped = len(original) - len(ids)
    unknown_original = [i for i, token in enumerate(original) if token == tokeniser.unknown_id]
    return ids, {
        "tokens": [{"id": i, "text": tokeniser.token_text(i)} for i in ids],
        "position": len(ids) - 1,
        "original_length": len(original),
        "retained_length": len(ids),
        "dropped_prefix": dropped,
        "unknown": [i - dropped for i in unknown_original if i >= dropped],
        "unknown_original": unknown_original,
    }


@dataclass
class _Readout:
    probabilities: Tensor
    leading: list[Candidate]
    weight: float
    revision: str


def _measure(adapter: GPTAdapter, ids: list[int], step: int) -> _Readout:
    scores = adapter.forward(ids, set())["logits"][-1]
    weight = adapter.embedding_table()[ids[-1], 0].item()
    if not torch.isfinite(scores).all() or not math.isfinite(weight):
        raise LabError("checkpoint_unreadable", f"The saved weights at step {step} did not produce finite values.",
                       "Choose another saved checkpoint.", status=409)
    probabilities = adjust(scores, temperature=1.0, top_k=None)
    leading = candidates(scores, probabilities, adapter.tokeniser, k=LEADING)
    loaded_revision = revision(adapter)
    assert loaded_revision is not None  # the verified reader attaches the descriptor's version
    return _Readout(probabilities, leading, weight, loaded_revision)


def _candidates(earlier: _Readout, later: _Readout) -> list[dict]:
    early_ranks = {row["id"]: rank for rank, row in enumerate(earlier.leading, 1)}
    late_ranks = {row["id"]: rank for rank, row in enumerate(later.leading, 1)}
    union = {row["id"]: row["text"] for row in (*earlier.leading, *later.leading)}
    return [
        dict(id=i, text=text, earlier_prob=earlier.probabilities[i].item(), later_prob=later.probabilities[i].item(),
             earlier_rank=early_ranks.get(i), later_rank=late_ranks.get(i))
        for i, text in union.items()
    ]


def _recheck(store: RunStore, run: RunInfo, steps: tuple[int, int], versions, confirm_private: bool) -> None:
    with storage.transfer_lock:
        current = _settled_run(store, run.id, confirm_private)
        if current.config != run.config:
            raise mismatch("This run's recorded inputs or settings changed during the comparison.")
        for step, expected in zip(steps, versions, strict=True):
            try:
                found = _version(store, current, step)
            except FileNotFoundError as error:
                raise checkpoint_changed(step) from error
            except LabError as error:
                if error.code == "checkpoint_not_found":
                    raise checkpoint_changed(step) from error
                raise
            if found != expected:
                raise checkpoint_changed(step)


def _compare(store: RunStore, run_id: str, body: TrainingLessonRequest) -> dict:
    steps = (body.earlier_step, body.later_step)
    with storage.transfer_lock:
        run = _settled_run(store, run_id, body.confirm_private)
        _check_shape(run.config)
        evidence = run.config.get("input_evidence")
        if not is_v1_evidence(evidence):
            raise mismatch("The run has no verified record of the inputs it trained on.")
        versions = _expected_versions(store, run, steps)

    early_step, late_step = steps
    recipe = _loss_recipe(run.config, evidence)
    adapter, (early_eval, early_reason) = _read(store, run, early_step, versions[0], recipe)
    ids, prompt = _prompt(adapter, body.text)
    earlier = _measure(adapter, ids, early_step)
    del adapter

    adapter, (late_eval, late_reason) = _read(store, run, late_step, versions[1], recipe)
    later = _measure(adapter, ids, late_step)
    del adapter

    reason = early_reason or late_reason
    result = {
        "run_id": run.id,
        "inputs": {
            "dataset_id": evidence["dataset_id"],
            "tokeniser_id": evidence["tokeniser_id"],
            "tokeniser_sha256": evidence["tokeniser_sha256"],
            "split_ids_sha256": {name: data["ids_sha256"] for name, data in evidence["splits"].items()},
        },
        "earlier": {"step": early_step, "revision": earlier.revision, "evaluation": early_eval},
        "later": {"step": late_step, "revision": later.revision, "evaluation": late_eval},
        "prompt": prompt,
        "loss_windows": {"matched": reason is None, "reason": reason, "recipe": recipe if reason is None else None},
        "candidates": _candidates(earlier, later),
        "weight": {
            "name": "tok_emb.weight", "row": ids[-1], "column": 0,
            "earlier": earlier.weight, "later": later.weight, "delta": later.weight - earlier.weight,
        },
    }
    _recheck(store, run, steps, versions, body.confirm_private)
    return result


def compare(data_dir: Path, run_id: str, body: TrainingLessonRequest) -> dict:
    """Admit at most one comparison and release its slot on every outcome."""
    if not _readers.acquire(blocking=False):
        raise LabError("lesson_comparison_busy", "The lab is already comparing two saved lesson checkpoints.",
                       "Try again when that comparison finishes.", status=409)
    try:
        return _compare(RunStore(data_dir), run_id, body)
    except LabError as error:
        if error.code == "checkpoint_unreadable" and error.status != 409:
            raise LabError(error.code, error.message, error.hint, status=409) from error
        raise
    finally:
        _readers.release()
