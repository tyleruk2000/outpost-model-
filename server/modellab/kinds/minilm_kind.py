"""The pinned pretrained encoder, trained in its separate CPU interpreter."""

import math
from pathlib import Path

from modellab.errors import LabError
from modellab.kinds.base import ModelAdapter, TrainContext
from modellab.training.minilm_input import CHECKPOINT_LIMIT, MiniLMSettings, minilm_settings
from modellab.training.minilm_loop import drive_minilm, open_minilm_training

PARAMETERS = 22_713_216
TRAINABLE_PARAMETERS = 22_565_376
VOCABULARY = 30_522
ARCHITECTURE = {"n_layer": 6, "n_head": 12, "n_embd": 384, "block_size": 256, "mlp_width": 1536}
_LABELS = {
    "pair_bundle_id": "Saved pair bundle", "base_id": "Pinned model", "device": "Device", "steps": "Updates",
    "checkpoint_interval": "Checkpoint interval", "batch_queries": "Questions per update",
    "temperature": "Training temperature", "dropout": "Dropout", "learning_rate": "Learning rate",
    "seed": "Random seed", "checkpoint_location_id": "Checkpoint location",
}


def minilm_reader_required() -> LabError:
    """Point a caller of a GPT-only adapter to the separate MiniLM reader."""
    return LabError("ability_unavailable", "MiniLM uses the separate FP32 encoder reader.",
                    "Open the exact saved step from Embeddings.")


class MiniLMKind:
    """A real pretrained encoder with embed capability and its own checked observations."""

    id = "minilm"
    name = "MiniLM encoder"
    capabilities = ["embed"]
    explore_panels = ["minilm_inspect", "minilm_evaluate"]
    abilities = []

    def settings(self) -> dict:
        """Describe the fixed architecture and the small supported tuning controls."""
        props = MiniLMSettings.model_json_schema()["properties"]
        fields = [{"name": name, "label": label, "type": props[name].get("type", "string"),
                   "default": props[name].get("default"), "min": props[name].get("minimum"),
                   "max": props[name].get("maximum")} for name, label in _LABELS.items()]
        defaults = {name: props[name]["default"] for name in _LABELS if "default" in props[name]}
        return {"presets": {"pretrained": defaults}, "fields": fields, "architecture": ARCHITECTURE.copy()}

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        """Validate exact settings without looking for a lab GPT dataset or tokeniser."""
        minilm_settings(config)

    def parameter_count(self, config: dict, vocab_size: int | None) -> int:
        """Report the total parameters in the pinned pretrained model."""
        return PARAMETERS

    def disk_estimate(self, config: dict, vocab_size: int | None) -> dict:
        """Budget complete checkpoint files and a private working copy."""
        count = 1 + math.ceil(config.get("steps", 12) / config.get("checkpoint_interval", 6))
        total = count * CHECKPOINT_LIMIT
        return {"checkpoints": count, "checkpoint_bytes": total, "bytes_per_checkpoint": CHECKPOINT_LIMIT,
                "snapshots": 0, "snapshot_bytes": 0, "total_bytes": total,
                "working_copy_bytes": CHECKPOINT_LIMIT}

    def train(self, ctx: TrainContext) -> None:
        """Give the existing one-run worker an exact optional-process session."""
        def forced_stop():
            if ctx._minilm_force_stop is not None and ctx._minilm_force_stop.is_set():
                raise InterruptedError

        execution, ctx._restored_minilm = ctx._restored_minilm, None
        try:
            if ctx.should_stop():
                return
            if ctx.device != "cpu" or any(value is not None for value in (ctx.tokeniser, ctx.train_ids, ctx.val_ids)):
                raise minilm_reader_required()
            if execution is None:
                execution = open_minilm_training(ctx.data_dir, ctx.store, ctx.run, prepared=ctx.minilm_inputs,
                                                 resume_step=ctx.resume_step, check_stop=forced_stop)
            drive_minilm(ctx, execution, check_stop=forced_stop)
        except InterruptedError:
            if not ctx.should_stop():
                raise
        finally:
            if execution is not None:
                execution.close()

    def load(self, run, checkpoint: Path, data_dir: Path, device: str) -> ModelAdapter:
        """Use the typed MiniLM reader for exact saved encoder observations."""
        raise minilm_reader_required()
