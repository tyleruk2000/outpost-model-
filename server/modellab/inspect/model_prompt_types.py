"""Bounded request and evidence types for a native saved GPT prompt evaluation."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from modellab.inspect.checkpoint import Architecture, Source, StateRequest, TokeniserIdentity
from modellab.inspect.checkpoint_tensors import Histogram
from modellab.model.sampling import GREEDY_BELOW, MAX_TEMPERATURE

MAX_REQUEST_BYTES = 32 * 1024
MAX_TEXT_BYTES = 4096
MAX_SUPPLIED_IDS = 1024
MAX_STREAM_TOTAL = 2**53 - 1
MAX_CONTEXT = 128
MAX_WIDTH = 192
MAX_LAYERS = 6
MAX_HEADS = 8
MAX_VOCAB = 2048
MAX_FEATURES = 128
MAX_PARAMETERS = 2_097_152
MAX_ARCHIVE_BYTES = 32 * 1024**2
MAX_MACS = 600_000_000
MAX_OBSERVATION_BYTES = 1024**2
MAX_GENERATION_BYTES = 2 * 1024**2
MAX_NEW_STEPS = 8
TOP_ITEMS = 12

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Numbers = tuple[float, ...]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ExactPromptSource(StateRequest):
    run_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    expected_revision: Digest
    confirm_private: bool

    def source(self) -> Source:
        return Source(self.run_id, self)


class TextPrompt(Strict):
    kind: Literal["text"]
    text: str = Field(min_length=1, max_length=MAX_TEXT_BYTES)


class SuppliedWindow(Strict):
    first: int = Field(ge=0, le=MAX_STREAM_TOTAL)
    total: int = Field(ge=1, le=MAX_STREAM_TOTAL)


def _json_ids(value):
    # The HTTP parser supplies a JSON array as a list. Keep strict element
    # checks and a read-only tuple after validating the exact requested order.
    return tuple(value) if type(value) is list else value


class IDsPrompt(Strict):
    kind: Literal["ids"]
    ids: Annotated[tuple[Annotated[int, Field(ge=0, lt=MAX_VOCAB)], ...],
                   Field(min_length=1, max_length=MAX_SUPPLIED_IDS), BeforeValidator(_json_ids)]
    tokeniser_sha256: Digest
    supplied_window: SuppliedWindow | None = None


class PredictionView(Strict):
    kind: Literal["prediction"]


class AttentionView(Strict):
    kind: Literal["attention"]
    layer: int = Field(ge=0, lt=MAX_LAYERS)
    head: int = Field(ge=0, lt=MAX_HEADS)


class ActivationView(Strict):
    kind: Literal["activations"]
    layer: int = Field(ge=0, lt=MAX_LAYERS)
    feature_start: int = Field(default=0, ge=0, lt=4 * MAX_WIDTH)
    feature_count: int | None = Field(default=None, ge=1, le=MAX_FEATURES)


PromptInput = Annotated[TextPrompt | IDsPrompt, Field(discriminator="kind")]
PromptView = Annotated[PredictionView | AttentionView | ActivationView, Field(discriminator="kind")]


class ObservePrompt(Strict):
    primary: ExactPromptSource
    comparison: ExactPromptSource | None = None
    input: PromptInput
    view: PromptView
    window_policy: Literal["require_fit", "take_suffix"] = "require_fit"
    position: int | None = Field(default=None, ge=0, lt=MAX_CONTEXT)

    @model_validator(mode="after")
    def distinct_sources(self):
        a, b = self.primary, self.comparison
        if b is not None and (a.run_id, a.step) == (b.run_id, b.step):
            raise ValueError("Choose two distinct saved steps.")
        return self


class Greedy(Strict):
    mode: Literal["greedy"]
    steps: int = Field(ge=1, le=MAX_NEW_STEPS)


class Sample(Strict):
    mode: Literal["sample"]
    steps: int = Field(ge=1, le=MAX_NEW_STEPS)
    seed: str = Field(pattern=r"^[0-9]{1,19}$")
    temperature: float = Field(ge=GREEDY_BELOW, le=MAX_TEMPERATURE, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=1, le=MAX_VOCAB)

    @model_validator(mode="after")
    def check_seed(self):
        if int(self.seed) > 2**63 - 1:
            raise ValueError("Choose a seed up to 9,223,372,036,854,775,807.")
        return self


class GeneratePrompt(Strict):
    primary: ExactPromptSource
    input: PromptInput
    settings: Annotated[Greedy | Sample, Field(discriminator="mode")]
    window_policy: Literal["require_fit", "take_suffix"] = "require_fit"


@dataclass(frozen=True)
class Piece:
    id: int
    text: str
    kind: Literal["piece", "unknown", "partial_utf8"]
    bytes_hex: str | None


@dataclass(frozen=True)
class RetainedPrompt:
    kind: Literal["text", "ids"]
    ids: tuple[int, ...]
    pieces: tuple[Piece, ...]
    first: int
    total: int
    position: int
    absolute_position: int
    inspector_crop: int


@dataclass(frozen=True)
class EvidenceSource:
    run_id: str
    step: int
    revision: str
    format: Literal["checkpoint", "snapshot"]
    architecture: Architecture
    tokeniser: TokeniserIdentity


@dataclass(frozen=True)
class EmbeddingEvidence:
    token: Numbers
    position: Numbers | None
    combined: Numbers


@dataclass(frozen=True)
class PredictionEvidence:
    logits: Numbers
    probabilities: Numbers
    top: tuple[Piece, ...]
    kind: Literal["prediction"] = "prediction"


@dataclass(frozen=True)
class AttentionEvidence:
    layer: int
    head: int
    weights: tuple[Numbers, ...]
    row_sums: Numbers
    visible_counts: tuple[int, ...] | None
    kind: Literal["attention"] = "attention"


@dataclass(frozen=True)
class Vector:
    shape: tuple[int]
    first: int
    values: Numbers
    histogram: Histogram


@dataclass(frozen=True)
class ActivationEvidence:
    layer: int
    blocks: tuple[Vector, ...]
    sites: tuple[tuple[str, Vector], ...]
    final_stream: Vector
    projection_input: Vector
    kind: Literal["activations"] = "activations"


@dataclass(frozen=True)
class EvidenceArm:
    source: EvidenceSource
    embedding: EmbeddingEvidence
    evidence: PredictionEvidence | AttentionEvidence | ActivationEvidence


@dataclass(frozen=True)
class SampleInterval:
    point: float
    lower: float
    upper: float
    sampled_id: int


@dataclass(frozen=True)
class Decision:
    index: int
    ids: tuple[int, ...]
    first: int
    total: int
    token: Piece
    logits: Numbers
    probabilities: Numbers
    adjusted: Numbers
    selected_probability: float
    selected_base_probability: float
    draw: SampleInterval | None
    candidates: tuple[Piece, ...]


@dataclass(frozen=True)
class GenerationEvidence:
    source: EvidenceSource
    steps: tuple[Decision, ...]
    accumulated_ids: tuple[int, ...]
