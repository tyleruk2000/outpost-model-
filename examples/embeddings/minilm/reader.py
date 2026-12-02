"""Read the verified base model and trace real FP32 MiniLM inference."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Set before importing Transformers or anything else that could import the Hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from safetensors import SafetensorError
from safetensors.torch import load
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel

from assets import BASE, AssetError, AssetReceipt, read_verified


EXPECTED_CONFIG = {
    "architectures": ["BertModel"],
    "attention_probs_dropout_prob": 0.1,
    "gradient_checkpointing": False,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 384,
    "initializer_range": 0.02,
    "intermediate_size": 1536,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "model_type": "bert",
    "num_attention_heads": 12,
    "num_hidden_layers": 6,
    "pad_token_id": 0,
    "position_embedding_type": "absolute",
    "type_vocab_size": 2,
    "use_cache": True,
    "vocab_size": 30522,
}
SPECIAL_TOKENS = {
    "pad_token": ("[PAD]", 0),
    "unk_token": ("[UNK]", 100),
    "cls_token": ("[CLS]", 101),
    "sep_token": ("[SEP]", 102),
    "mask_token": ("[MASK]", 103),
}
PAD = SPECIAL_TOKENS["pad_token"][1]
OPENING = SPECIAL_TOKENS["cls_token"][1]
CLOSING = SPECIAL_TOKENS["sep_token"][1]
MAX_UTF16_UNITS = 50_000
STRETCH_TOKENS = 256
POLICY = "fp32-eager-rust-wordpiece-stretches-v1"


@dataclass(frozen=True)
class Architecture:
    model_type: str
    width: int
    layers: int
    heads: int
    intermediate_width: int
    vocab_size: int
    positions: int
    max_stretch_tokens: int
    parameters: int
    pooler_parameters: int
    device: str
    dtype: str
    attention: str


@dataclass(frozen=True)
class Stretch:
    ids: tuple[int, ...]
    content_start: int
    content_end: int

    @property
    def content_count(self) -> int:
        return self.content_end - self.content_start


@dataclass(frozen=True)
class Encoding:
    ids: tuple[int, ...]
    pieces: tuple[str, ...]
    opening_id: int
    closing_id: int
    content_count: int
    retained_utf16_units: int
    omitted_utf16_units: int
    stretches: tuple[Stretch, ...]


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: torch.Tensor


@dataclass(frozen=True)
class Pool:
    mean: torch.Tensor
    norm: torch.Tensor
    vector: torch.Tensor


@dataclass(frozen=True)
class TraceSelection:
    stretch: int = 0
    layer: int = 0
    head: int = 0
    position: int = 0
    coordinate: int = 0


@dataclass(frozen=True)
class Trace:
    selection: TraceSelection
    head_shape: tuple[int, int]
    hidden_shape: tuple[int, int, int]
    attention_row: tuple[float, ...]
    token_embedding: float
    position_embedding: float
    type_embedding: float
    hidden_coordinates: tuple[float, ...]


@dataclass(frozen=True)
class StretchResult:
    attention_mask: tuple[int, ...]
    token_type_ids: tuple[int, ...]
    pool: Pool


@dataclass(frozen=True)
class Embedding:
    policy: str
    encoding: Encoding
    stretches: tuple[StretchResult, ...]
    final: Pool
    weighted_sum: torch.Tensor | None
    weighted_sum_norm: torch.Tensor | None
    trace: Trace | None


def checked_config(raw: dict) -> BertConfig:
    """Accept the known absolute-position, bidirectional BERT architecture."""
    valid = {name: raw.get(name) for name in EXPECTED_CONFIG}
    allowed = {*EXPECTED_CONFIG, "_name_or_path", "transformers_version"}
    if valid != EXPECTED_CONFIG or set(raw) - allowed:
        raise AssetError("The MiniLM configuration does not match the supported pinned BERT encoder.")
    return BertConfig(**EXPECTED_CONFIG, attn_implementation="eager")


def checked_tokeniser(data: dict[str, bytes]) -> Tokenizer:
    """Read the exact WordPiece rules and verify their vocabulary and markers."""
    try:
        raw = json.loads(data["tokenizer.json"])
        settings = json.loads(data["tokenizer_config.json"])
        special = json.loads(data["special_tokens_map.json"])
        tokeniser = Tokenizer.from_str(data["tokenizer.json"].decode("utf-8"))
        vocab = {piece: index for index, piece in enumerate(data["vocab.txt"].decode("utf-8").splitlines())}
        # These pretrained JSON defaults came from an earlier 128-token export.
        # The pinned worker calls encode without truncation or padding and adds
        # model inputs for its 256-token stretches afterwards.
        tokeniser.no_truncation()
        tokeniser.no_padding()
        if (raw["model"]["type"] != "WordPiece"
                or len(vocab) != EXPECTED_CONFIG["vocab_size"]
                or tokeniser.get_vocab() != vocab
                or any(settings.get(name) != piece or special.get(name) != piece
                       or tokeniser.token_to_id(piece) != index
                       for name, (piece, index) in SPECIAL_TOKENS.items())
                or tokeniser.encode("").ids != [OPENING, CLOSING]):
            raise ValueError("Unexpected vocabulary or markers")
    except Exception as error:
        raise AssetError("The MiniLM tokeniser does not match its pinned vocabulary and markers.") from error
    return tokeniser


def checked_weights(weights: dict[str, torch.Tensor], expected: dict[str, torch.Tensor], positions: int) -> torch.Tensor:
    """Accept the current state layout and just the original legacy position buffer."""
    legacy = "embeddings.position_ids"
    if set(weights) != {*expected, legacy}:
        raise AssetError("The MiniLM safetensors file is missing tensors or contains unexpected tensors.")
    position_ids = weights[legacy]
    consecutive = torch.arange(positions, dtype=torch.long, device="cpu").unsqueeze(0)
    if position_ids.dtype != torch.long or not torch.equal(position_ids, consecutive):
        raise AssetError("The original MiniLM position ID buffer has an unexpected shape or value.")
    for name, tensor in expected.items():
        weight = weights[name]
        if weight.shape != tensor.shape or weight.dtype != torch.float32:
            raise AssetError(f"The MiniLM tensor {name} has an unexpected shape or dtype.")
    return position_ids


def load_base(path: Path) -> "MiniLM":
    """Load only checked bytes into a concrete CPU BERT model and fast tokeniser."""
    encoder, _ = load_base_for_training(path)
    return encoder


def load_base_for_training(path: Path) -> "tuple[MiniLM, dict[str, bytes]]":
    """Return the checked encoder and the original non-weight files from the same read."""
    receipt, data = read_verified(path, BASE)
    weights = data.pop("model.safetensors")
    return base_from_verified(receipt, data, weights), data


def base_from_verified(receipt: AssetReceipt, data: dict[str, bytes], payload: bytes) -> "MiniLM":
    """Construct the base model from the immutable bytes returned by read_verified."""
    try:
        weights = load(payload)
    except SafetensorError as error:
        raise AssetError("The pinned MiniLM safetensors payload could not be read.") from error
    return encoder_from_verified(data, weights, receipt)


def encoder_from_verified(data, weights, receipt, *, source="base", lineage=None):
    """Construct the encoder from already verified small files and named tensors."""
    config = checked_config(json.loads(data["config.json"]))
    sentence = json.loads(data["sentence_bert_config.json"])
    pooling = json.loads(data["1_Pooling/config.json"])
    expected_pooling = {
        "word_embedding_dimension": config.hidden_size,
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }
    if sentence.get("max_seq_length") != STRETCH_TOKENS or pooling != expected_pooling:
        raise AssetError("The MiniLM sentence length or pooling configuration differs from the pinned model.")
    tokeniser = checked_tokeniser(data)
    with torch.device("meta"):
        model = BertModel(config)
    position_ids = checked_weights(weights, model.state_dict(), config.max_position_embeddings)
    del weights["embeddings.position_ids"]
    model.load_state_dict(weights, strict=True, assign=True)
    model.embeddings.position_ids = position_ids
    model.embeddings.token_type_ids = torch.zeros_like(position_ids)
    return MiniLM(model.eval(), tokeniser, receipt, source=source, lineage=lineage)


def utf16_prefix(text: str) -> tuple[str, int, int]:
    """Match string.slice's UTF-16 limit before giving a scalar string to Rust."""
    if not isinstance(text, str):
        raise TypeError("MiniLM input must be text.")
    units = len(text) + sum(ord(char) > 0xFFFF for char in text)
    prefix = text[:MAX_UTF16_UNITS].encode("utf-16-le", errors="surrogatepass")[:2 * MAX_UTF16_UNITS]
    retained = len(prefix) // 2
    # The JS BertNormalizer removes lone surrogates on its non-special spans. U+FFFD
    # is also removed by BERT; leaving a placeholder avoids joining a special spelling
    # before the tokeniser separates the added-token spans.
    return prefix.decode("utf-16-le", errors="replace"), retained, units - retained


def make_batch(stretches: tuple[Stretch, ...]) -> Batch:
    """Right-pad only for local batches and mark real positions, including literal [PAD]."""
    if not stretches:
        raise ValueError("Choose at least one MiniLM stretch.")
    counts = tuple(len(stretch.ids) for stretch in stretches)
    if min(counts) < 2 or max(counts) > STRETCH_TOKENS:
        raise ValueError("Each MiniLM stretch must fit in 256 positions, including its markers.")
    length = max(counts)
    ids = [list(stretch.ids) + [PAD] * (length - count) for stretch, count in zip(stretches, counts, strict=True)]
    mask = [[1] * count + [0] * (length - count) for count in counts]
    input_ids = torch.tensor(ids, dtype=torch.long, device="cpu")
    return Batch(input_ids, torch.tensor(mask, dtype=torch.long, device="cpu"), torch.zeros_like(input_ids))


def _unit(vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.linalg.vector_norm(vector, dim=-1)
    denominator = torch.where(norm > 0, norm, 1.0)
    return norm, vector / denominator.unsqueeze(-1)


def masked_mean_unit(hidden: torch.Tensor, attention_mask: torch.Tensor) -> Pool:
    """A differentiable FP32 masked mean and unit vector for each batch row."""
    included = attention_mask.to(dtype=torch.bool).unsqueeze(-1)
    mean = hidden.masked_fill(~included, 0.0).sum(dim=1) / included.sum(dim=1).clamp_min(1)
    norm, vector = _unit(mean)
    return Pool(mean, norm, vector)


def forward_pool(model: BertModel, batch: Batch, *, trace: bool = False):
    """Return the differentiable FP32 pooling tensors and original BERT output."""
    with torch.autocast(device_type="cpu", enabled=False):
        output = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            token_type_ids=batch.token_type_ids,
            output_attentions=trace,
            output_hidden_states=trace,
            return_dict=True,
        )
        return masked_mean_unit(output.last_hidden_state, batch.attention_mask), output


def tokenise_text(tokeniser: Tokenizer, text: str) -> Encoding:
    """Use the same WordPiece stretches for inspection and a bounded batch."""
    prefix, retained, omitted = utf16_prefix(text)
    encoded = tokeniser.encode(prefix)
    ids = tuple(encoded.ids)
    content_count = len(ids) - 2
    opening, closing = ids[0], ids[-1]
    spans = []
    limit = STRETCH_TOKENS - 2
    for start in range(0, max(1, content_count), limit):
        end = min(start + limit, content_count)
        spans.append(Stretch((opening, *ids[start + 1:end + 1], closing), start, end))
    return Encoding(ids, tuple(encoded.tokens), opening, closing, content_count, retained, omitted, tuple(spans))


def combine_stretch_pools(encoding: Encoding, pools: tuple[Pool, ...]) -> tuple[Pool, torch.Tensor | None, torch.Tensor | None]:
    """Combine unit stretch vectors by their content token counts and normalise."""
    combined = None
    combined_norm = None
    final = pools[0]
    if len(pools) > 1:
        combined = torch.zeros_like(final.vector)
        for stretch, result in zip(encoding.stretches, pools, strict=True):
            combined.add_(result.vector * stretch.content_count)
        combined_norm, vector = _unit(combined)
        mean = combined / encoding.content_count
        final = Pool(mean, torch.linalg.vector_norm(mean), vector)
    return final, combined, combined_norm


class MiniLM:
    def __init__(self, model: BertModel, tokeniser: Tokenizer, receipt: AssetReceipt, *, source="base", lineage=None):
        self.model = model
        self._tokeniser = tokeniser
        self.receipt = receipt
        self.source = source
        self.lineage = lineage
        config = model.config
        self.architecture = Architecture(
            config.model_type, config.hidden_size, config.num_hidden_layers, config.num_attention_heads,
            config.intermediate_size, config.vocab_size, config.max_position_embeddings, STRETCH_TOKENS,
            sum(weight.numel() for weight in model.parameters()),
            sum(weight.numel() for weight in model.pooler.parameters()),
            str(model.device), str(model.dtype).removeprefix("torch."), config._attn_implementation,
        )

    def tokenise(self, text: str) -> Encoding:
        return tokenise_text(self._tokeniser, text)

    def _check_selection(self, encoding: Encoding, trace: TraceSelection) -> None:
        def check(field: str, limit: int) -> None:
            value = getattr(trace, field)
            if type(value) is not int or not 0 <= value < limit:
                raise ValueError(f"Choose a trace {field} between 0 and {limit - 1}.")

        check("stretch", len(encoding.stretches))
        check("layer", self.architecture.layers)
        check("head", self.architecture.heads)
        check("coordinate", self.architecture.width)
        check("position", len(encoding.stretches[trace.stretch].ids))

    def _trace(self, stretch: Stretch, selection: TraceSelection, output) -> Trace:
        head = output.attentions[selection.layer][0, selection.head]
        coordinate = selection.coordinate
        position = selection.position
        embeddings = self.model.embeddings
        return Trace(
            selection, tuple(head.shape),
            (len(output.hidden_states), *output.last_hidden_state.shape[1:]),
            tuple(head[position].tolist()),
            embeddings.word_embeddings.weight[stretch.ids[position], coordinate].item(),
            embeddings.position_embeddings.weight[position, coordinate].item(),
            embeddings.token_type_embeddings.weight[0, coordinate].item(),
            tuple(layer[0, position, coordinate].item() for layer in output.hidden_states),
        )

    @torch.no_grad()
    def embed(self, text: str, *, trace: TraceSelection | None = None) -> Embedding:
        """Encode with both markers in each stretch and content-weighted combination."""
        if self.model.training:
            raise ValueError("Set the MiniLM model to evaluation mode before inspecting or embedding text.")
        encoding = self.tokenise(text)
        if trace is not None:
            self._check_selection(encoding, trace)
        stretches = []
        evidence = None
        for index, stretch in enumerate(encoding.stretches):
            batch = make_batch((stretch,))
            selected = trace is not None and trace.stretch == index
            pool, output = forward_pool(self.model, batch, trace=selected)
            stretches.append(StretchResult(
                tuple(batch.attention_mask[0].tolist()), tuple(batch.token_type_ids[0].tolist()),
                Pool(pool.mean[0], pool.norm[0], pool.vector[0]),
            ))
            if selected:
                evidence = self._trace(stretch, trace, output)
            del output
        final, combined, combined_norm = combine_stretch_pools(encoding, tuple(result.pool for result in stretches))
        return Embedding(POLICY, encoding, tuple(stretches), final, combined, combined_norm, evidence)
