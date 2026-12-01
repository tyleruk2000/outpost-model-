"""Immutable input admission and settings for the small CPU encoder."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modellab import locations
from modellab.datasets.encoded import EncodeStopped
from modellab.embeddings.corpus import SPLITS, PairBundle, digest, inventory_digest, inventory_passage_ids, row, sha
from modellab.embeddings.store import BUNDLE_PATTERN, canonical_jsonl, load_pair_bundle
from modellab.errors import LabError
from modellab.model.encoder import CONTEXT, HEADS, MLP_WIDTH, WIDTH
from modellab.training.embedding import EmbeddingUpdateConfig, PreparedEmbeddingData, prepare_embedding_data

ARCHITECTURE = {"n_layer": 1, "n_head": HEADS, "n_embd": WIDTH, "block_size": CONTEXT, "mlp_width": MLP_WIDTH}
CHECKPOINT_LIMIT = 32 * 1024**2
INPUT_EVIDENCE = "embedding_input_evidence"
NAMED_LOCATION = re.compile(r"[a-f0-9]{32}")


class EncoderSettings(BaseModel):
    """Only the supported public settings. Evidence and architecture are server owned."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)

    pair_bundle_id: str | None = Field(default=None, description="Choose a saved corpus with eligible training questions.")
    preset: str = Field(default="tiny", description="One transformer layer, two attention heads and 32 coordinates.")
    device: str = Field(default="cpu", description="The scratch encoder trains on the CPU.")
    steps: int = Field(default=24, ge=1, le=120, description="Number of contrastive weight updates.")
    checkpoint_interval: int = Field(default=12, ge=1, le=120, description="Updates between full saved steps.")
    batch_queries: int = Field(default=2, ge=1, le=4, description="Training questions in one update.")
    temperature: float = Field(default=0.2, ge=0.05, le=1, description="Divisor applied to cosine before the contrastive loss.")
    dropout: float = Field(default=0.0, ge=0, le=0.2, description="Fraction of activations randomly dropped during training.")
    learning_rate: float = Field(default=0.003, ge=0.00001, le=0.1, description="AdamW learning rate, fixed across the run.")
    seed: int = Field(default=7, ge=0, le=2**62, description="Repeat the initial weights, question order and dropout.")
    checkpoint_location_id: str = Field(default="local", description="Folder for full saved steps.")

    def update_config(self) -> EmbeddingUpdateConfig:
        """Return the settings that go into an individual training update."""
        return EmbeddingUpdateConfig(batch_queries=self.batch_queries, temperature=self.temperature,
                                     learning_rate=self.learning_rate, seed=self.seed, dropout=self.dropout)

    def schedule(self) -> dict:
        """Describe the fixed learning rate and planned saved steps."""
        return {"version": 1, "steps": self.steps, "checkpoint_interval": self.checkpoint_interval,
                "learning_rate": self.learning_rate, "type": "constant"}


def _bad_config(message: str) -> LabError:
    return LabError("bad_config", message, "Use the scratch encoder settings on Train.", status=422)


def encoder_settings(config: dict, *, allow_missing_bundle: bool = False) -> EncoderSettings:
    """Validate an incoming config before opening any other lab catalogue."""
    try:
        settings = EncoderSettings.model_validate(config)
    except ValidationError as error:
        issue = error.errors(include_url=False, include_input=False)[0]
        field = str(issue["loc"][0]) if issue["loc"] else "settings"
        # Unknown keys are untrusted too, so omit their text from the error.
        if issue["type"] == "extra_forbidden":
            raise _bad_config("The scratch encoder does not accept extra settings.") from None
        raise _bad_config(f"Check the {field.replace('_', ' ')} setting. {issue['msg']}.") from None
    if settings.preset != "tiny" or settings.device != "cpu":
        raise _bad_config("Choose the Tiny scratch preset on CPU.")
    if settings.checkpoint_location_id != "local" and not NAMED_LOCATION.fullmatch(settings.checkpoint_location_id):
        raise _bad_config("Choose a registered checkpoint location.")
    if settings.pair_bundle_id is None:
        if not allow_missing_bundle:
            raise _bad_config("Choose a saved corpus bundle.")
    elif not BUNDLE_PATTERN.fullmatch(settings.pair_bundle_id):
        raise _bad_config("Choose a valid saved corpus bundle ID.")
    return settings


def recorded_settings(config: dict) -> EncoderSettings:
    """Read only the documented server-owned fields in addition to public settings."""
    request = {k: v for k, v in config.items() if k not in {INPUT_EVIDENCE, "checkpoint_location_name"}}
    settings = encoder_settings(request)
    location_name = config.get("checkpoint_location_name")
    if (request != settings.model_dump()
            or ("checkpoint_location_name" in config) != (settings.checkpoint_location_id != "local")
            or (settings.checkpoint_location_id != "local" and (type(location_name) is not str or not location_name))):
        raise _bad_config("The recorded scratch encoder settings are incomplete.")
    return settings


@dataclass(frozen=True)
class EmbeddingInputs:
    """Bounded verified corpus, canonical bytes and the prepared training-only rows."""

    bundle: PairBundle
    bundle_jsonl: bytes
    data: PreparedEmbeddingData
    evidence: dict

    def checkpoint_estimate(self) -> int:
        """Estimate the bytes for one full file including the frozen corpus."""
        # FP32 weights and two AdamW moment tables. The allowance covers tensor
        # headers/RNG state, string metadata, IDs and the observation record.
        return (12 * parameter_count(self.data.tokeniser.vocab_size) + len(self.bundle_jsonl)
                + 3 * len(self.data.queries) * CONTEXT * 8
                + 3 * len(self.data.passages) * CONTEXT * 8 + 256 * 1024)


def parameter_count(vocab_size: int) -> int:
    """Count the weights and biases of the fixed model for this token table."""
    token_and_position = (vocab_size + CONTEXT) * WIDTH
    attention = 4 * (WIDTH * WIDTH + WIDTH)
    mlp = 2 * WIDTH * MLP_WIDTH + MLP_WIDTH + WIDTH
    norms = 3 * 2 * WIDTH
    return token_and_position + attention + mlp + norms


def split_evidence(bundle: PairBundle, split: str) -> dict:
    """Summarise and hash the frozen records belonging to one corpus split."""
    families = [row(f) for f in bundle.families if f.split == split]
    passages = inventory_passage_ids(bundle.passages, "split", split)
    queries = {q.id: row(q) for q in bundle.queries if q.split == split}
    labels = [row(j) for j in bundle.judgements if j.query_id in queries]
    return {
        "families": len(families), "passages": len(passages), "queries": len(queries), "judgements": len(labels),
        "inventory_sha256": inventory_digest(passages),
        "evidence_sha256": digest("embedding_split", split=split, families=families, passages=list(passages),
                                  queries=list(queries.values()), judgements=labels),
    }


def prepare_frozen_embedding_inputs(bundle: PairBundle, *, should_stop: Callable[[], bool] | None = None
                                    ) -> EmbeddingInputs:
    """Derive exact admission evidence from a verified immutable PairBundle."""
    data = prepare_embedding_data(bundle, should_stop=should_stop)
    raw = canonical_jsonl(bundle)
    manifest = data.train_manifest()
    evidence = {
        "version": 1, "bundle_id": bundle.bundle_id, "corpus_id": bundle.corpus_id,
        "corpus_label": bundle.header.label, "private": bundle.header.private,
        "source_kind": bundle.header.source_kind, "source_revision": bundle.header.source_revision,
        "bundle_sha256": sha(raw),
        "judgements_sha256": digest("embedding_judgements", judgements=[row(j) for j in bundle.judgements]),
        "eligible_training_queries": len(data.queries), "used_training_passages": len(data.passages),
        "vocab_size": data.tokeniser.vocab_size, "tokeniser_sha256": data.tokeniser.sha256,
        "fit_sha256": data.fit.sha256, "encodings_sha256": manifest["encodings_sha256"],
        "candidates_sha256": manifest["candidates_sha256"], "train_manifest_sha256": manifest["sha256"],
        "splits": {split: split_evidence(bundle, split) for split in SPLITS},
    }
    if should_stop is not None and should_stop():
        raise EncodeStopped
    return EmbeddingInputs(bundle, raw, data, evidence)


def resolve_embedding_inputs(data_dir: Path, bundle_id: str, *, should_stop: Callable[[], bool] | None = None
                             ) -> EmbeddingInputs:
    """Re-read the checked catalogue copy before preparing any training tensors."""
    if should_stop is not None and should_stop():
        raise EncodeStopped
    return prepare_frozen_embedding_inputs(load_pair_bundle(data_dir, bundle_id), should_stop=should_stop)


def checkpoint_destination(data_dir: Path, location_id: str) -> dict:
    """Check an explicitly chosen placement and record its existing label."""
    if location_id == "local":
        return {}
    with locations.location_root(data_dir, location_id):
        return {"checkpoint_location_name": locations.location_name(data_dir, location_id)}
