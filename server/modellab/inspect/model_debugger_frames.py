"""Bounded immutable input and output schema for one captured native GPT update."""

import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from modellab.tokenisers.base import TokeniserType

MAX_ARCHIVE_BYTES = 8 * 1024**2
MAX_PACKET_BYTES = 24 * 1024
MAX_RECORD_BYTES = 1024 * 1024
MAX_PARAMETERS = 262_144
MAX_VOCAB = 512
MAX_BATCH = 4
MAX_CONTEXT = 64
MAX_LAYERS = 4
MAX_HEADS = 4
MAX_WIDTH = 128
MAX_AXIS = 16
MAX_WINDOW_EDGE = 8
MAX_IDS = 8 * 1024**2
MAX_RNG_BYTES = 16 * 1024

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
RunID = Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]
TokenID = Annotated[int, Field(ge=0, lt=MAX_VOCAB)]
TokenRow = Annotated[tuple[TokenID, ...], Field(min_length=1, max_length=MAX_CONTEXT)]
Numbers = tuple[FiniteFloat, ...]
SmallVector = Annotated[Numbers, Field(min_length=1, max_length=MAX_AXIS)]
ParameterValues = Annotated[Numbers, Field(min_length=1, max_length=MAX_WINDOW_EDGE**2)]
Logits = Annotated[Numbers, Field(min_length=1, max_length=MAX_VOCAB)]
BatchRows = Annotated[tuple[TokenRow, ...], Field(min_length=1, max_length=MAX_BATCH)]
Sampling = Literal["random", "epochs"]


class Frozen(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class Source(Frozen):
    run_id: RunID
    step: int = Field(ge=0, le=100_000)
    revision: Digest
    format: Literal["checkpoint"]


class Vocabulary(Frozen):
    id: RunID
    type: TokeniserType
    sha256: Digest


class VerifiedBatch(Frozen):
    """X/Y and starts already drawn by a trusted parent from one checked token split."""

    sampling: Sampling
    epoch: int | None = Field(ge=1, le=100_000)
    stream_tokens: int = Field(ge=2, le=MAX_IDS)
    ids_sha256: Digest
    starts: tuple[Annotated[int, Field(ge=0, lt=MAX_IDS)], ...] = Field(min_length=1, max_length=MAX_BATCH)
    inputs: BatchRows
    targets: BatchRows


class Probe(Frozen):
    name: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_.]*$")
    row: int = Field(ge=0, lt=MAX_VOCAB)
    column: int = Field(ge=0, lt=MAX_VOCAB)
    rows: int = Field(ge=1, le=MAX_WINDOW_EDGE)
    columns: int = Field(ge=1, le=MAX_WINDOW_EDGE)
    batch_row: int = Field(ge=0, lt=MAX_BATCH)
    position: int = Field(ge=0, lt=MAX_CONTEXT)
    layer: int = Field(ge=0, lt=MAX_LAYERS)
    head: int = Field(ge=0, lt=MAX_HEADS)


class ChosenWindow(Frozen):
    version: Literal[1] = 1
    start: int = Field(ge=0, lt=MAX_IDS)
    width: int = Field(ge=1, le=MAX_CONTEXT)


class CapturePacket(Frozen):
    source: Source
    vocabulary: Vocabulary
    batch: VerifiedBatch
    probe: Probe
    include_arithmetic: bool = False
    chosen_window: ChosenWindow | None = None


class Build(Frozen):
    vocab_size: int = Field(ge=1, le=MAX_VOCAB)
    n_layer: int = Field(ge=1, le=MAX_LAYERS)
    n_head: int = Field(ge=1, le=MAX_HEADS)
    n_embd: int = Field(ge=1, le=MAX_WIDTH)
    block_size: int = Field(ge=1, le=MAX_CONTEXT)
    dropout: float = Field(ge=0, le=1)
    use_position: bool
    use_causal_mask: bool
    use_residual: bool
    use_layer_norm: bool
    use_mlp: bool
    tie_weights: bool


class Training(Frozen):
    seed: str = Field(pattern=r"^(0|[1-9][0-9]{0,18})$")
    batch_size: int = Field(ge=1, le=MAX_BATCH)
    steps: int = Field(ge=1, le=100_000)
    learning_rate: float = Field(ge=0, le=1)
    weight_decay: float = Field(ge=0, le=1)
    warmup_steps: int = Field(ge=0, le=10_000)
    grad_clip: float = Field(ge=0, le=100)
    sampling: Sampling


class ArrayWindow(Frozen):
    name: str
    canonical_name: str
    aliases: tuple[str, ...]
    shape: tuple[int, ...] = Field(min_length=1, max_length=2)
    dtype: Literal["float32"] = "float32"
    order: Literal["row-major"] = "row-major"
    row: int
    column: int
    rows: int
    columns: int


class Preparation(Frozen):
    batch: VerifiedBatch
    tokens: tuple[int, int]
    displayed_row: int
    piece_ids: tuple[TokenID, ...] = Field(min_length=2, max_length=MAX_CONTEXT + 1)
    pieces: tuple[str, ...] = Field(min_length=2, max_length=MAX_CONTEXT + 1)
    decoded_input_and_final_target: str = Field(max_length=(MAX_CONTEXT + 1) * 256)


class Embedding(Frozen):
    token_id: TokenID
    feature_start: Literal[0] = 0
    token_values: SmallVector
    position_values: SmallVector | None
    before_dropout: SmallVector
    after_dropout: SmallVector


class Forward(Frozen):
    feature_start: Literal[0] = 0
    key_start: int
    residual_in: SmallVector
    residual_out: SmallVector
    attention_before_dropout: SmallVector
    attention_after_dropout: SmallVector


class Prediction(Frozen):
    logits: Logits
    probabilities: Logits
    target: TokenID
    target_probability: FiniteFloat


class Loss(Frozen):
    mean_nats: FiniteFloat
    positions: int = Field(ge=1, le=MAX_BATCH * MAX_CONTEXT)
    per_position: tuple[Annotated[Numbers, Field(min_length=1, max_length=MAX_CONTEXT)], ...] = Field(
        min_length=1, max_length=MAX_BATCH
    )


class Gradient(Frozen):
    norm_before: FiniteFloat
    limit: FiniteFloat
    clipped: bool
    scale: FiniteFloat
    before: ParameterValues | None
    after: ParameterValues | None


class MomentWindow(Frozen):
    step: int
    first: ParameterValues
    second: ParameterValues


class AdamWArithmetic(Frozen):
    first_bias_corrected: FiniteFloat
    second_bias_corrected: FiniteFloat
    decayed_term: FiniteFloat
    adaptive_term: FiniteFloat
    formula_value: FiniteFloat
    actual_value: FiniteFloat


class Optimiser(Frozen):
    betas: tuple[FiniteFloat, FiniteFloat]
    epsilon: FiniteFloat
    weight_decay: FiniteFloat
    learning_rate: FiniteFloat
    before: MomentWindow | None
    after: MomentWindow | None
    arithmetic: AdamWArithmetic | None


class Weights(Frozen):
    before: ParameterValues
    after: ParameterValues
    delta: ParameterValues
    changed_cells: int
    maximum_absolute_change: FiniteFloat


class Evaluation(Frozen):
    mode: Literal["evaluation_after"] = "evaluation_after"
    prediction: Prediction
    mean_nats: FiniteFloat


class NeuronArithmetic(Frozen):
    inputs: Annotated[Numbers, Field(max_length=MAX_WIDTH)]
    weights: Annotated[Numbers, Field(max_length=MAX_WIDTH)]
    bias: FiniteFloat
    before_gelu: FiniteFloat
    after_gelu: FiniteFloat


class ForwardArithmetic(Frozen):
    """One selected query/head and one real feed-forward neuron, before the update."""

    query: Annotated[Numbers, Field(max_length=MAX_WIDTH)]
    keys: tuple[Annotated[Numbers, Field(max_length=MAX_WIDTH)], ...] = Field(max_length=MAX_CONTEXT)
    values: tuple[Annotated[Numbers, Field(max_length=MAX_WIDTH)], ...] = Field(max_length=MAX_CONTEXT)
    dot_products: Annotated[Numbers, Field(max_length=MAX_CONTEXT)]
    scaled_scores: Annotated[Numbers, Field(max_length=MAX_CONTEXT)]
    excluded: tuple[bool, ...] = Field(max_length=MAX_CONTEXT)
    probabilities: Annotated[Numbers, Field(max_length=MAX_CONTEXT)]
    used_weights: Annotated[Numbers, Field(max_length=MAX_CONTEXT)]
    mixed_values: Annotated[Numbers, Field(max_length=MAX_WIDTH)]
    mlp: NeuronArithmetic | None


class CaptureRecord(Frozen):
    version: Literal[1] = 1
    source: Source
    vocabulary: Vocabulary
    build: Build
    training: Training
    update: int
    device: Literal["cpu"] = "cpu"
    torch_version: str
    intraop_threads: int
    interop_threads: int
    state_policy: Literal["saved_cpu_dropout_rng", "dropout_disabled"]
    probe: Probe
    window: ArrayWindow
    prepare: Preparation
    embedding: Embedding
    forward: Forward
    prediction: Prediction
    loss: Loss
    gradient: Gradient
    optimiser: Optimiser
    weights: Weights
    evaluation: Evaluation
    arithmetic: ForwardArithmetic | None = Field(default=None, exclude_if=lambda value: value is None)
    chosen_window: ChosenWindow | None = Field(default=None, exclude_if=lambda value: value is None)


def checksum(record: CaptureRecord) -> str:
    return hashlib.sha256(record.model_dump_json().encode("utf-8")).hexdigest()


class CapturedStep(Frozen):
    record: CaptureRecord
    checksum: Digest
