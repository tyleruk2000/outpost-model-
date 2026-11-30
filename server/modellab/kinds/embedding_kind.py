"""The scratch encoder's advertised kind and CPU inference adapter."""

import math
from pathlib import Path

import torch
from torch import Tensor

from modellab.errors import LabError
from modellab.kinds.base import ArchInfo, TrainContext
from modellab.model.encoder import EncoderOutput, EncoderTokeniser, ScratchEncoder, encode_rows
from modellab.tokenisers.char import CharTokeniser
from modellab.training.embedding_input import ARCHITECTURE, EncoderSettings, encoder_settings, parameter_count
from modellab.training.embedding_loop import train_embedding
from modellab.training.embedding_saved import STEP_PATH, read_embedding_path, unreadable


class InputTokeniser:
    """Present the character table through the existing general inspector interface."""

    type = "encoder_char"

    def __init__(self, encoder: EncoderTokeniser):
        self.encoder = encoder
        self.vocab_size = encoder.vocab_size
        self.unknown_id = encoder.unknown_id
        self._characters = CharTokeniser(encoder.to_json()["chars"])

    def encode(self, text: str) -> list[int]:
        # The general inspector, unlike the dedicated encoder, chooses how to
        # cut an overlong input. Keep every initial character ID for that caller.
        return self._characters.encode(text)

    def decode(self, ids: list[int]) -> str:
        return "".join(self.token_text(token) for token in ids)

    def token_text(self, token: int) -> str:
        return self.encoder.token_text(token)

    def to_json(self) -> dict:
        return self.encoder.to_json()

    @classmethod
    def from_json(cls, data: dict) -> "InputTokeniser":
        return cls(EncoderTokeniser.from_json(data))


class ScratchEmbeddingAdapter:
    """Eagerly consumed, verified CPU weights and the saved character tokeniser."""

    def __init__(self, model: ScratchEncoder, tokeniser: EncoderTokeniser):
        self.model = model.eval()
        self.tokeniser = InputTokeniser(tokeniser)

    def describe(self) -> ArchInfo:
        return {
            "kind": "embedding", **ARCHITECTURE, "vocab_size": self.tokeniser.vocab_size,
            "parameters": parameter_count(self.tokeniser.vocab_size), "abilities": [], "unavailable": {},
            "has_mlp": True, "has_causal_mask": False, "has_position_embeddings": True,
        }

    @torch.no_grad()
    def embed(self, text: str, *, trace: bool = False) -> EncoderOutput:
        encoding = self.tokeniser.encoder.encode(text)
        return encode_rows(self.model, [encoding], trace=trace)

    @torch.no_grad()
    def forward(self, ids: list[int], want: set[str]) -> dict:
        if not ids or any(type(token) is not int or not 0 <= token < self.tokeniser.vocab_size for token in ids):
            raise LabError("invalid_embedding_input", "Supply valid token IDs for the scratch encoder.")
        tokens = torch.tensor([ids], dtype=torch.int64, device="cpu")
        trace = self.model(tokens, tokens != self.model.config.pad_id, trace=True).trace
        captures = {"tok_emb": trace.token_embeddings[0], "pos_emb": trace.position_embeddings[0],
                    "attn": [trace.attention[0]], "resid": [trace.block_input[0], trace.block_output[0]]}
        return {name: captures[name] for name in want if name in captures}

    @torch.no_grad()
    def embedding_table(self) -> Tensor:
        return self.model.tok_emb.weight.detach().clone()


_LABELS = {
    "pair_bundle_id": "Saved corpus", "preset": "Preset", "device": "Device", "steps": "Updates",
    "checkpoint_interval": "Checkpoint interval", "batch_queries": "Questions per update",
    "temperature": "Training temperature", "dropout": "Dropout", "learning_rate": "Learning rate",
    "seed": "Random seed", "checkpoint_location_id": "Checkpoint location",
}


class EmbeddingKind:
    """Train, load and describe the scratch encoder without any GPT abilities."""

    id = "embedding"
    name = "Scratch encoder"
    capabilities = ["embed"]
    explore_panels = ["embedding_inspect", "embedding_evaluate"]
    abilities = []

    def settings(self) -> dict:
        schema = EncoderSettings.model_json_schema()["properties"]
        defaults = EncoderSettings().model_dump(exclude={"pair_bundle_id"})
        fields = []
        for name, label in _LABELS.items():
            field = schema[name]
            fields.append({"name": name, "label": label, "type": field.get("type", "string"),
                           "default": field.get("default"), "min": field.get("minimum"), "max": field.get("maximum"),
                           "help": field["description"]})
        return {"presets": {"tiny": defaults}, "fields": fields, "architecture": ARCHITECTURE.copy()}

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        encoder_settings(config)

    def parameter_count(self, config: dict, vocab_size: int | None) -> int | None:
        return parameter_count(vocab_size) if vocab_size is not None else None

    def disk_estimate(self, config: dict, vocab_size: int | None, *, checkpoint_bytes: int | None = None) -> dict | None:
        if vocab_size is None or checkpoint_bytes is None:
            return None
        checkpoints = 1 + math.ceil(config["steps"] / config["checkpoint_interval"])
        total_bytes = checkpoints * checkpoint_bytes
        return {"checkpoints": checkpoints, "checkpoint_bytes": total_bytes, "bytes_per_checkpoint": checkpoint_bytes,
                "snapshots": 0, "snapshot_bytes": 0, "total_bytes": total_bytes}

    def train(self, ctx: TrainContext) -> None:
        train_embedding(ctx)

    def load(self, run, checkpoint: Path, data_dir: Path, device: str) -> ScratchEmbeddingAdapter:
        if device != "cpu":
            raise LabError("device_unavailable", "The scratch encoder runs on CPU.",
                           "Select CPU for this encoder.")
        match = STEP_PATH.fullmatch(checkpoint.name)
        if match is None:
            raise unreadable("The scratch checkpoint name has no exact step.")
        step = int(match.group(1))
        if step not in run.checkpoints:
            raise unreadable("The scratch encoder needs a full checkpoint.")
        verified = read_embedding_path(run, step, checkpoint)
        return ScratchEmbeddingAdapter(verified.state.model, verified.inputs.data.tokeniser)
