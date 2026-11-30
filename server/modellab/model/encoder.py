"""A one-block, bidirectional text encoder with explicit padding and mean pooling.

Shapes follow the GPT teaching code: B rows, T positions, C coordinates, H heads,
D coordinates per head. Both questions and passages use this exact calculation.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from modellab.errors import LabError
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import GLOBAL_RNG_LOCK

ARCHITECTURE_VERSION = 1
TOKENISER_VERSION = 1
CONTEXT = 64
WIDTH = 32
HEADS = 2
MLP_WIDTH = 128
MAX_VOCAB_SIZE = 8_192
MAX_ENCODER_ROWS = 32
MAX_TRACE_ROWS = 4
NORM_EPSILON = 1e-12
PADDING_TOLERANCE = 1e-6
UNIT_TOLERANCE = 1e-5
PAD_TEXT = "[PAD]"


def _unreadable(message: str) -> LabError:
    return LabError("embedding_unreadable", message, "Choose a readable scratch encoder checkpoint.", 409)


def _finite(*tensors: Tensor) -> None:
    if not all(torch.isfinite(value).all().item() for value in tensors):
        raise _unreadable("The encoder calculation contains non-finite values.")


def _table_hash(record: dict) -> str:
    raw = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class EncodedText:
    """The literal character prefix, its token IDs and actual omitted suffix count."""

    original_count: int
    ids: tuple[int, ...]
    texts: tuple[str, ...]
    unknown_positions: tuple[int, ...]

    @property
    def omitted_count(self) -> int:
        """Count the original characters outside the model's retained prefix."""
        return self.original_count - len(self.ids)


class EncoderTokeniser:
    """Keep the lab character IDs and reserve the last table row for padding."""

    unknown_id = CharTokeniser.unknown_id

    def __init__(self, characters: Sequence[str]):
        """Build a bounded tokeniser from sorted, unique Unicode scalar characters."""
        if (len(characters) > MAX_VOCAB_SIZE - 2
                or any(type(c) is not str or len(c) != 1 or 0xD800 <= ord(c) <= 0xDFFF for c in characters)
                or any(a >= b for a, b in zip(characters, characters[1:]))):
            raise _unreadable("The encoder character table is invalid.")
        self._tokeniser = CharTokeniser(list(characters))
        self.pad_id = self._tokeniser.vocab_size
        self.vocab_size = self.pad_id + 1
        self.sha256 = _table_hash(self._record())

    @classmethod
    def fit(cls, text: str) -> "EncoderTokeniser":
        """Fit the ordinary character rule on supplied training text, before prefix clipping."""
        tokeniser = CharTokeniser.train(text)
        if tokeniser.vocab_size + 1 > MAX_VOCAB_SIZE:
            raise LabError("embedding_vocabulary_limit", "This corpus needs more than 8,190 learned characters.",
                           "Choose a smaller training corpus for the scratch character encoder.")
        return cls(tokeniser.chars)

    def _record(self) -> dict:
        return {"version": TOKENISER_VERSION, "chars": list(self._tokeniser.chars),
                "pad_id": self.pad_id, "unknown_id": self.unknown_id}

    def to_json(self) -> dict:
        """Return the reserved IDs, sorted table, version and content hash."""
        return {**self._record(), "sha256": self.sha256}

    @classmethod
    def from_json(cls, record: dict) -> "EncoderTokeniser":
        """Validate the saved table shape, reserved IDs and hash before constructing it."""
        if (type(record) is not dict or record.keys() != {"version", "chars", "pad_id", "unknown_id", "sha256"}
                or type(record["version"]) is not int or record["version"] != TOKENISER_VERSION
                or type(record["chars"]) is not list
                or type(record["pad_id"]) is not int or record["pad_id"] != len(record["chars"]) + 1
                or type(record["unknown_id"]) is not int or record["unknown_id"] != cls.unknown_id
                or type(record["sha256"]) is not str):
            raise _unreadable("The encoder tokeniser record is invalid.")
        tokeniser = cls(record["chars"])
        if tokeniser.sha256 != record["sha256"]:
            raise _unreadable("The encoder tokeniser hash does not match the saved character table.")
        return tokeniser

    def token_text(self, token_id: int) -> str:
        """Return the visible text of a table row, including the explicit padding label."""
        if token_id == self.pad_id:
            return PAD_TEXT
        return self._tokeniser.token_text(token_id)

    def encode(self, text: str) -> EncodedText:
        """Keep the first 64 character IDs and the original count, without inserting markers."""
        ids = tuple(self._tokeniser.encode(text[:CONTEXT]))
        return EncodedText(len(text), ids, tuple(self.token_text(i) for i in ids),
                           tuple(p for p, value in enumerate(ids) if value == self.unknown_id))


def pack_encodings(encodings: Sequence[EncodedText], pad_id: int, *, pad_to: int | None = None) -> tuple[Tensor, Tensor]:
    """Return right-padded int64 IDs and a boolean content mask, both shaped (B, T)."""
    if not 1 <= len(encodings) <= MAX_ENCODER_ROWS:
        raise LabError("invalid_embedding_input", "Encode between 1 and 32 text rows at a time.")
    minimum_width = max(1, max(len(row.ids) for row in encodings))
    width = minimum_width if pad_to is None else pad_to
    if type(width) is not int or not minimum_width <= width <= CONTEXT:
        raise LabError("invalid_embedding_input", "Padding width must fit the retained text and stay within 64 slots.")
    ids = torch.full((len(encodings), width), pad_id, dtype=torch.int64, device="cpu")  # (B, T)
    mask = torch.zeros_like(ids, dtype=torch.bool)  # (B, T)
    for position, row in enumerate(encodings):
        ids[position, :len(row.ids)] = torch.tensor(row.ids, dtype=torch.int64, device="cpu")
        mask[position, :len(row.ids)] = True
    return ids, mask


@dataclass(frozen=True)
class EncoderConfig:
    """Versioned shape and dropout of the fixed scratch CPU encoder."""

    vocab_size: int
    pad_id: int
    dropout: float = 0.0
    version: int = ARCHITECTURE_VERSION
    context: int = CONTEXT
    width: int = WIDTH
    heads: int = HEADS
    mlp_width: int = MLP_WIDTH
    layers: int = 1

    def __post_init__(self):
        fixed = ((self.version, ARCHITECTURE_VERSION), (self.context, CONTEXT), (self.width, WIDTH),
                 (self.heads, HEADS), (self.mlp_width, MLP_WIDTH), (self.layers, 1))
        if (any(type(value) is not int or value != expected for value, expected in fixed)
                or type(self.vocab_size) is not int or not 2 <= self.vocab_size <= MAX_VOCAB_SIZE
                or type(self.pad_id) is not int or self.pad_id != self.vocab_size - 1
                or type(self.dropout) not in (int, float) or not 0 <= self.dropout <= 0.2):
            raise LabError("invalid_embedding_config", "The settings do not describe the supported scratch encoder.")


@dataclass(frozen=True)
class EncoderTrace:
    """Detached tensors from the real forward calculation and the selected attention axes."""

    ids: Tensor
    mask: Tensor
    token_embeddings: Tensor
    position_embeddings: Tensor
    block_input: Tensor
    attention: Tensor
    head_indices: tuple[int, ...]
    query_positions: tuple[int, ...]
    attention_residual: Tensor
    block_output: Tensor
    hidden: Tensor
    summed: Tensor
    count: Tensor
    mean: Tensor
    norm: Tensor
    vectors: Tensor
    valid: Tensor

    def to_json(self) -> dict:
        """Export the measured arrays and their explicit tensor shapes as JSON values."""
        values = {name: value.tolist() if isinstance(value, Tensor) else list(value)
                  for name, value in vars(self).items()}
        shapes = {name: list(value.shape) for name, value in vars(self).items() if isinstance(value, Tensor)}
        return {**values, "shapes": shapes}


@dataclass(frozen=True)
class EncoderOutput:
    """Unit vectors or exact zeros, with validity, content count and measured norm."""

    vectors: Tensor
    valid: Tensor
    norm: Tensor
    count: Tensor
    trace: EncoderTrace | None = None

    def reason(self, index: int) -> str | None:
        """Give the observed reason a row cannot be ranked, or None when it is valid."""
        if self.valid[index]:
            return None
        return "empty" if self.count[index] == 0 else "near_zero_norm"


class ScratchEncoder(nn.Module):
    """Learn a shared question/passage representation with one pre-norm encoder block."""

    def __init__(self, config: EncoderConfig, *, seed: int = 7):
        """Build deterministic FP32 CPU weights without advancing another model's RNG."""
        super().__init__()
        self.config = config
        options = {"dtype": torch.float32, "device": "cpu"}
        C = config.width
        with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.tok_emb = nn.Embedding(config.vocab_size, C, padding_idx=config.pad_id, **options)
            self.pos_emb = nn.Embedding(config.context, C, **options)
            self.ln_attn = nn.LayerNorm(C, **options)
            self.query = nn.Linear(C, C, **options)
            self.key = nn.Linear(C, C, **options)
            self.value = nn.Linear(C, C, **options)
            self.attn_proj = nn.Linear(C, C, **options)
            self.ln_mlp = nn.LayerNorm(C, **options)
            self.mlp_up = nn.Linear(C, config.mlp_width, **options)
            self.mlp_down = nn.Linear(config.mlp_width, C, **options)
            self.final_norm = nn.LayerNorm(C, **options)
        self.dropout = nn.Dropout(config.dropout)

    def _validate_inputs(self, ids: Tensor, mask: Tensor) -> None:
        if (ids.ndim != 2 or mask.shape != ids.shape or ids.dtype != torch.int64 or mask.dtype != torch.bool
                or ids.device.type != "cpu" or mask.device.type != "cpu"
                or not 1 <= ids.shape[0] <= MAX_ENCODER_ROWS or not 1 <= ids.shape[1] <= self.config.context):
            raise LabError("invalid_embedding_input", "The encoder needs matching CPU ID and content-mask rows.")
        if (not ((0 <= ids) & (ids < self.config.vocab_size)).all()
                or not torch.equal(ids == self.config.pad_id, ~mask)
                or ((~mask[:, :-1]) & mask[:, 1:]).any()):
            raise LabError("invalid_embedding_input", "Token IDs must be in range with padding after all content.")

    def _attention(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        B, T, C = x.shape
        H = self.config.heads
        D = C // H
        q = self.query(x).reshape(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = self.key(x).reshape(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        v = self.value(x).reshape(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (B, H, T, T)
        _finite(scores, v)
        # Both directions are visible. Padding keys have no share of the softmax.
        scores = scores.masked_fill(~mask[:, None, None, :], -torch.inf)  # (B, H, T, T)
        # An empty row has no denominator. Give softmax finite inputs, then zero
        # all padded query rows, including every row of the empty input.
        empty = ~mask.any(dim=1)  # (B,)
        scores = scores.masked_fill(empty[:, None, None, None], 0.0)  # (B, H, T, T)
        pattern = F.softmax(scores, dim=-1).masked_fill(~mask[:, None, :, None], 0.0)  # (B, H, T, T)
        gathered = (pattern @ v).transpose(1, 2).reshape(B, T, C)  # (B, T, C)
        return self.attn_proj(gathered), pattern

    def forward(self, ids: Tensor, mask: Tensor, *, trace: bool = False,
                head: int | None = None, position: int | None = None) -> EncoderOutput:
        """Compute pooled unit vectors and, if requested, a bounded real attention trace."""
        self._validate_inputs(ids, mask)
        B, T = ids.shape
        if (head is not None and (not trace or type(head) is not int or not 0 <= head < self.config.heads)
                or position is not None and (not trace or type(position) is not int or not 0 <= position < T)
                or trace and B > MAX_TRACE_ROWS):
            raise LabError("invalid_embedding_trace", "Select an available head and position in at most four rows.")

        tokens = self.tok_emb(ids)  # (B, T, C)
        positions = self.pos_emb(torch.arange(T, device="cpu")).unsqueeze(0).expand_as(tokens)  # (B, T, C)
        padded = ~mask.unsqueeze(-1)  # (B, T, 1)
        start = self.dropout(tokens + positions)  # (B, T, C)
        _finite(start)
        start = start.masked_fill(padded, 0.0)  # (B, T, C)
        attn_norm = self.ln_attn(start)  # (B, T, C)
        _finite(attn_norm)
        attn_norm = attn_norm.masked_fill(padded, 0.0)  # (B, T, C)
        attn, pattern = self._attention(attn_norm, mask)
        after_attention = start + self.dropout(attn)  # (B, T, C)
        _finite(after_attention)
        after_attention = after_attention.masked_fill(padded, 0.0)  # (B, T, C)
        mlp_norm = self.ln_mlp(after_attention)  # (B, T, C)
        _finite(mlp_norm)
        mlp_norm = mlp_norm.masked_fill(padded, 0.0)  # (B, T, C)
        expanded = F.gelu(self.mlp_up(mlp_norm))  # (B, T, 128)
        block = after_attention + self.dropout(self.mlp_down(expanded))  # (B, T, C)
        _finite(block)
        block = block.masked_fill(padded, 0.0)  # (B, T, C)
        hidden = self.final_norm(block)  # (B, T, C)
        _finite(hidden)
        hidden = hidden.masked_fill(padded, 0.0)  # (B, T, C)

        count = mask.sum(dim=1)  # (B,)
        summed = hidden.sum(dim=1)  # (B, C)
        mean = summed / count.clamp_min(1).unsqueeze(-1)  # (B, C)
        norm = torch.linalg.vector_norm(mean, dim=-1)  # (B,)
        _finite(norm)
        valid = (count > 0) & (norm > NORM_EPSILON)  # (B,)
        # Clamp before dividing so neither branch ever computes 0 / 0.
        vectors = (mean / norm.clamp_min(NORM_EPSILON).unsqueeze(-1)).masked_fill(~valid[:, None], 0.0)  # (B, C)

        observation = None
        if trace:
            if head is not None:
                pattern = pattern[:, head:head + 1, :, :]
            if position is not None:
                pattern = pattern[:, :, position:position + 1, :]
            observation = EncoderTrace(
                ids.detach().clone(), mask.detach().clone(), tokens.detach(), positions.detach(), start.detach(),
                pattern.detach().contiguous(), tuple(range(self.config.heads)) if head is None else (head,),
                tuple(range(T)) if position is None else (position,), after_attention.detach(), block.detach(),
                hidden.detach(), summed.detach(), count.detach(), mean.detach(), norm.detach(),
                vectors.detach(), valid.detach(),
            )
        return EncoderOutput(vectors, valid, norm, count, observation)


def encode_rows(model: ScratchEncoder, encodings: Sequence[EncodedText], *, pad_to: int | None = None,
                trace: bool = False, head: int | None = None, position: int | None = None) -> EncoderOutput:
    """Pack character prefixes and run them together, keeping the model's current mode."""
    ids, mask = pack_encodings(encodings, model.config.pad_id, pad_to=pad_to)
    return model(ids, mask, trace=trace, head=head, position=position)


@dataclass(frozen=True)
class PaddingMeasurement:
    """Two actual evaluation forwards and their maximum vector-coordinate difference."""

    unpadded: EncoderOutput
    padded: EncoderOutput
    max_abs_difference: float
    tolerance: float
    within_tolerance: bool


@torch.no_grad()
def measure_padding(model: ScratchEncoder, tokeniser: EncoderTokeniser, text: str, *, pad_to: int,
                    head: int | None = None, position: int | None = None) -> PaddingMeasurement:
    """Run the same text alone and right-padded in evaluation mode, then compare their vectors."""
    rows = [tokeniser.encode(text)]
    training = model.training
    model.eval()
    try:
        unpadded = encode_rows(model, rows, trace=True)
        padded = encode_rows(model, rows, pad_to=pad_to, trace=True, head=head, position=position)
    finally:
        model.train(training)
    difference = float((unpadded.vectors - padded.vectors).abs().max())
    return PaddingMeasurement(unpadded, padded, difference, PADDING_TOLERANCE, difference <= PADDING_TOLERANCE)


def _valid_unit_vector(vector: Tensor | None) -> bool:
    if vector is None:
        return False
    if vector.shape != (WIDTH,) or vector.dtype != torch.float32 or vector.device.type != "cpu":
        raise LabError("invalid_embedding_input", "Cosine needs a 32-coordinate FP32 CPU vector.")
    norm = torch.linalg.vector_norm(vector)
    _finite(vector, norm)
    if norm <= NORM_EPSILON:
        return False
    if abs(float(norm) - 1.0) > UNIT_TOLERANCE:
        raise LabError("invalid_embedding_input", "Cosine needs a normalised encoder vector.")
    return True


@dataclass(frozen=True)
class VectorComparison:
    """Cosine and one coordinate's product when both unit vectors are usable."""

    cosine: float | None
    contribution: float | None


@torch.no_grad()
def compare_vectors(first: Tensor | None, second: Tensor | None, *, coordinate: int = 0) -> VectorComparison:
    """Measure the full dot product of two unit vectors and a selected summand."""
    if type(coordinate) is not int or not 0 <= coordinate < WIDTH:
        raise LabError("invalid_embedding_trace", "Select a coordinate from 0 to 31.")
    first_valid, second_valid = _valid_unit_vector(first), _valid_unit_vector(second)
    if not first_valid or not second_valid:
        return VectorComparison(None, None)
    return VectorComparison(float(torch.dot(first, second)), float(first[coordinate] * second[coordinate]))


@dataclass(frozen=True)
class PassageScore:
    """One candidate's measured cosine and rank, or the reason it is unranked."""

    passage_id: str
    cosine: float | None
    rank: int | None
    reason: str | None


@torch.no_grad()
def rank_cosines(query: Tensor | None, candidates: Mapping[str, Tensor | None]) -> tuple[PassageScore, ...]:
    """Rank full-space cosine descending, preserving exact ties by ascending passage ID."""
    query_valid = _valid_unit_vector(query)
    scored, omitted = [], []
    for passage_id, vector in candidates.items():
        valid = _valid_unit_vector(vector)
        if query_valid and valid:
            scored.append((float(torch.dot(query, vector)), passage_id))
        else:
            omitted.append(PassageScore(passage_id, None, None,
                                        "invalid_passage" if query_valid else "invalid_query"))
    scored.sort(key=lambda item: (-item[0], item[1]))
    ranked = [PassageScore(passage_id, cosine, rank, None) for rank, (cosine, passage_id) in enumerate(scored, 1)]
    return tuple(ranked + sorted(omitted, key=lambda row: row.passage_id))
