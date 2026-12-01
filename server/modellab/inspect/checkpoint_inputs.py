"""Immutable input identity and bounded replay state for an exact saved GPT."""

from dataclasses import dataclass
from typing import Literal

from modellab.tokenisers.store import ReadyTokeniser

Split = Literal["train", "val"]
Sampling = Literal["random", "epochs"]


@dataclass(frozen=True)
class SavedInputSource:
    run_id: str
    step: int
    revision: str
    format: Literal["checkpoint", "snapshot"]


@dataclass(frozen=True)
class SplitEvidence:
    tokens: int
    text_sha256: str
    ids_sha256: str


@dataclass(frozen=True)
class BatchSettings:
    batch_size: int
    block_size: int
    steps: int
    sampling: Sampling
    seed: int
    use_causal_mask: bool


@dataclass(frozen=True)
class TrainingInputs:
    """Checked settings and inputs for an observation that uses no weights."""

    source: SavedInputSource
    tokeniser: ReadyTokeniser
    dataset_id: str
    dataset_fingerprint: str
    dataset_private: bool
    location_id: str
    train: SplitEvidence
    val: SplitEvidence
    batch: BatchSettings
    batch_rng: bytes | None

    def split(self, name: Split) -> SplitEvidence:
        return self.train if name == "train" else self.val
