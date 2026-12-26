"""Compare two exact CPU GPT saves on the same verified validation targets."""

import math
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import Field, model_validator

from modellab.datasets.input_evidence import token_id_sha256
from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.checkpoint import Manifest
from modellab.inspect.checkpoint_frames import SavedFormat
from modellab.inspect.checkpoint_inputs import TrainingInputs
from modellab.inspect.model_prompt_forward import check_model_limits, _encode, _piece, forward_macs, materialise_eval
from modellab.inspect.model_prompt_types import MAX_ARCHIVE_BYTES, MAX_CONTEXT, MAX_MACS, MAX_OBSERVATION_BYTES, ExactPromptSource, Strict
from modellab.inspect.model_targets import open_verified_input
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.ngram.evaluation import score_gpt_targets

MAX_MATCHED_TARGETS = 32


class MatchedSavedSource(ExactPromptSource):
    """Name the exact saved file format in addition to the revision."""

    format: SavedFormat


class ScoreMatched(Strict):
    """Request one bounded validation prefix with a history shared by both saves."""

    primary: MatchedSavedSource
    comparison: MatchedSavedSource
    history: int = Field(ge=1, le=MAX_CONTEXT)
    targets: int = Field(ge=1, le=MAX_MATCHED_TARGETS)

    @model_validator(mode="after")
    def distinct(self):
        """Require separately named saved states for both arms."""
        a, b = self.primary, self.comparison
        if (a.run_id, a.step, a.format) == (b.run_id, b.step, b.format):
            raise ValueError("Choose two distinct saved states.")
        return self


@dataclass(frozen=True)
class _SourcePlan:
    manifest: Manifest
    inputs: TrainingInputs


def _incompatible(message: str) -> LabError:
    return LabError("matched_score_incompatible", message,
                    "Choose causal GPT saves with one verified held-back split and vocabulary.", status=409)


def _plan(store, selected, check_stop) -> _SourcePlan:
    if selected.version[2] > MAX_ARCHIVE_BYTES:
        raise LabError("prompt_budget", "The selected saved file exceeds the 32 MiB CPU inspection limit.",
                       "Choose a smaller saved model.", status=413)
    check_stop()
    with checkpoint._checked_archive(store, selected) as (archive, manifest, _, frozen):
        check_model_limits(manifest)
        inputs = checkpoint._training_inputs(selected, archive, manifest, frozen, False)
    check_stop()
    return _SourcePlan(manifest, inputs)


def _compatible(a: _SourcePlan, b: _SourcePlan, history: int, target_limit: int) -> int:
    if (a.inputs.val != b.inputs.val or a.inputs.tokeniser.sha256 != b.inputs.tokeniser.sha256
            or a.manifest.tokeniser.type != b.manifest.tokeniser.type):
        raise _incompatible("The saves have different verified validation text, prepared IDs or frozen vocabularies.")
    if not a.manifest.architecture.use_causal_mask or not b.manifest.architecture.use_causal_mask:
        raise _incompatible("Both saves need a causal mask for the same earlier-token task.")
    if history > min(a.manifest.architecture.block_size, b.manifest.architecture.block_size):
        raise _incompatible("The shared history is longer than at least one selected model can read.")
    count = min(a.inputs.val.tokens - 1, target_limit)
    if count < 1:
        raise _incompatible("The validation split needs at least two verified tokens.")
    cost = sum(forward_macs(plan.manifest.architecture, min(index, history))
               for plan in (a, b) for index in range(1, count + 1))
    if cost > MAX_MACS:
        raise LabError("prompt_budget", "The matched score exceeds the shared 600 million multiply-add limit.",
                       "Choose fewer targets, a shorter history or smaller saved models.", status=413)
    return count


def _measure(store, selected, plan, ids, history, check_stop):
    check_stop()
    with checkpoint._checked_archive(store, selected) as (archive, source, schema, frozen):
        if source.revision != plan.manifest.revision:
            raise checkpoint.checkpoint_changed(selected.request.step)
        weights, _ = checkpoint._checked_cpu_weights(archive)
        adapter = GPTAdapter(materialise_eval(schema, weights), frozen.tokeniser)
    del archive, weights, frozen, schema
    check_stop()
    try:
        return score_gpt_targets(adapter, ids, history, check_stop=check_stop)
    except LabError as error:
        if error.code == "ngram_invalid_score":
            raise LabError("prompt_nonfinite", error.message, error.hint, status=error.status) from error
        raise


class MatchedScoreCalculation:
    """Use the existing prompt worker admission for one paired held-back score."""

    def __init__(self, request: ScoreMatched):
        self.request = request

    def read(self, data_dir: Path, check_stop) -> bytes:
        """Verify both source files and validation readers before any shared score."""
        request = self.request
        sources = (request.primary, request.comparison)
        with checkpoint._selected_sources(data_dir, tuple(source.source() for source in sources)) as (store, selected):
            a, b = plans = tuple(_plan(store, item, check_stop) for item in selected)
            count = _compatible(a, b, request.history, request.targets)
            with ExitStack() as readers:
                checked = tuple(readers.enter_context(open_verified_input(
                    data_dir, plan.inputs, "val", confirm_private=source.confirm_private,
                    check_stop=check_stop, exact_dataset=True,
                )) for plan, source in zip(plans, sources, strict=True))
                prefix, other = [reader[:count + 1].tolist() for reader, _ in checked]
                if len(prefix) != count + 1 or prefix != other:
                    raise _incompatible("The checked validation readers returned different target IDs.")
                scores = tuple(
                    _measure(store, item, plan, prefix, request.history, check_stop)
                    for item, plan in zip(selected, plans, strict=True)
                )
                for _, recheck in checked:
                    check_stop()
                    recheck()
                receipt = self._receipt(plans, prefix, scores, count)
            raw = _encode(receipt, MAX_OBSERVATION_BYTES, "1 MiB")
        check_stop()
        return raw

    def _receipt(self, plans, prefix, scores, count):
        a, b = plans
        losses_a, losses_b = scores
        tokeniser = a.inputs.tokeniser.tokeniser
        history = self.request.history
        def arm(plan, losses):
            return {"source": asdict(plan.inputs.source), "dataset_id": plan.inputs.dataset_id,
                    "dataset_fingerprint": plan.inputs.dataset_fingerprint,
                    "mean_nats_per_target": math.fsum(losses) / count}

        population = {"split": "validation", "text_sha256": a.inputs.val.text_sha256,
                      "ids_sha256": a.inputs.val.ids_sha256, "tokeniser_sha256": a.inputs.tokeniser.sha256,
                      "target_ids_sha256": token_id_sha256([prefix[1:]]), "first_index": 1,
                      "targets": count, "max_history": history}
        examples = [{"index": index, "target": asdict(_piece(tokeniser, token)),
                     "history": min(index, history),
                     "primary_loss": losses_a[index - 1], "comparison_loss": losses_b[index - 1]}
                    for index, token in enumerate(prefix) if index]
        return {"version": 1, "mode": "cpu_eval_uncached", "dtype": "float32", "metric": "nats_per_target",
                "population": population, "primary": arm(a, losses_a), "comparison": arm(b, losses_b),
                "prefix": [asdict(_piece(tokeniser, token)) for token in prefix], "examples": examples}
