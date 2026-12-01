"""One real FP32 CPU update of the verified MiniLM encoder."""

import json
import platform
import re
import time
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from modellab.training.embedding_math import ContrastiveLoss, masked_contrastive_loss

from inputs import MinilmInput, PreparedTrainingInput, prepare_training_input
from reader import Architecture, Batch, MiniLM, POLICY, Stretch, forward_pool, load_base_for_training, make_batch

FORWARD_CHUNK_ROWS = 4
DROPOUT_SEED_MASK = 0x6A09E667
WEIGHT_DECAY = 0.01
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPSILON = 1e-8
CLIP_NORM = 1.0
MAX_TRACE_BYTES = 2 * 1024**2
RUN_ID = re.compile(r"[0-9a-f]{12}")
COORDINATE_PARAMETER = "encoder.layer.5.output.dense.bias"
_CPU_RNG_LOCK = Lock()
_PINNED_ARCHITECTURE = Architecture(
    model_type="bert", width=384, layers=6, heads=12, intermediate_width=1536,
    vocab_size=30522, positions=512, max_stretch_tokens=256, parameters=22_713_216,
    pooler_parameters=147_840, device="cpu", dtype="float32", attention="eager",
)
_POISONED = "The MiniLM update could not be verified. Restart from the last complete checkpoint."


class AdaptationError(ValueError):
    """The MiniLM adaptation settings or numerical state cannot be used."""


@dataclass(frozen=True)
class AdaptConfig:
    steps: int = 12
    checkpoint_interval: int = 6
    batch_queries: int = 2
    temperature: float = 0.2
    learning_rate: float = 0.00002
    dropout: float = 0.1
    seed: int = 7

    def __post_init__(self):
        integer_fields = (
            ("steps", 1, 120), ("checkpoint_interval", 1, 120),
            ("batch_queries", 1, 4), ("seed", 0, 2**62),
        )
        real_fields = (
            ("temperature", 0.05, 1), ("learning_rate", 0.000001, 0.001), ("dropout", 0, 0.2),
        )
        for name, lower, upper in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise AdaptationError(f"MiniLM {name} must be an integer from {lower} to {upper}.")
        for name, lower, upper in real_fields:
            value = getattr(self, name)
            if type(value) not in (float, int) or not lower <= value <= upper:
                raise AdaptationError(f"MiniLM {name} must be a number from {lower} to {upper}.")
            object.__setattr__(self, name, float(value))

    @property
    def schedule(self) -> dict:
        return {"version": 1, "type": "constant", "steps": self.steps,
                "checkpoint_interval": self.checkpoint_interval, "learning_rate": self.learning_rate}


@dataclass(frozen=True)
class SamplerState:
    permutation: tuple[int, ...]
    cursor: int
    epoch: int
    rng: Tensor = field(repr=False)


def _initial_sampler(count: int, seed: int) -> SamplerState:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    permutation = tuple(torch.randperm(count, generator=generator, device="cpu").tolist())
    return SamplerState(permutation, 0, 0, generator.get_state())


def _sample(sampler: SamplerState, batch_queries: int) -> tuple[tuple[int, ...], SamplerState]:
    count = len(sampler.permutation)
    if sampler.cursor == count:
        generator = torch.Generator(device="cpu").set_state(sampler.rng)
        permutation = tuple(torch.randperm(count, generator=generator, device="cpu").tolist())
        sampler = SamplerState(permutation, 0, sampler.epoch + 1, generator.get_state())
    end = min(sampler.cursor + batch_queries, count)
    return sampler.permutation[sampler.cursor:end], SamplerState(sampler.permutation, end, sampler.epoch, sampler.rng)


@dataclass(frozen=True)
class UpdateCoordinate:
    parameter: str
    index: int
    before: float
    gradient: float
    gradient_after_clip: float
    after: float


@dataclass(frozen=True)
class UpdateResult:
    step: int
    loss: float
    grad_norm: float
    learning_rate: float
    input_tokens: int
    duration_seconds: float
    query_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    gradient_parameter_tensors: int
    gradient_parameter_elements: int
    coordinate: UpdateCoordinate
    dropout_rng_before: Tensor = field(repr=False, compare=False)
    dropout_rng_after: Tensor = field(repr=False, compare=False)
    trace_json: bytes | None = field(repr=False)

    def metrics(self) -> dict:
        """Return the small, serialisable observation independently of the trace."""
        return {
            "step": self.step, "loss": self.loss, "grad_norm": self.grad_norm,
            "learning_rate": self.learning_rate, "input_tokens": self.input_tokens,
            "duration_seconds": self.duration_seconds, "query_ids": list(self.query_ids),
            "passage_ids": list(self.passage_ids), "gradient_parameter_tensors": self.gradient_parameter_tensors,
            "gradient_parameter_elements": self.gradient_parameter_elements, "coordinate": asdict(self.coordinate),
        }


@dataclass
class AdaptState:
    """One in-memory run, including the names and private streams needed on resume."""

    run_id: str
    encoder: MiniLM
    inputs: MinilmInput = field(repr=False)
    prepared: PreparedTrainingInput = field(repr=False)
    assets: dict[str, bytes] = field(repr=False)
    config: AdaptConfig
    runtime: dict
    train_recipe: dict
    optimiser: torch.optim.AdamW = field(repr=False)
    optimiser_parameter_names: tuple[tuple[str, ...], ...]
    sampler: SamplerState
    dropout_rng: Tensor = field(repr=False)
    completed: int = 0
    last_metrics: dict | None = None
    seen_passage_ids: set[str] = field(default_factory=set, repr=False)
    poisoned: bool = False

    @property
    def schedule(self) -> dict:
        return self.config.schedule


def _configure_dropout(model: nn.Module, rate: float) -> tuple[str, ...]:
    # The pinned eager BERT has embedding dropout and three dropout modules
    # inside each live encoder layer. Verify their names and original rates.
    expected = {"embeddings.dropout"}
    for layer in range(len(model.encoder.layer)):
        for suffix in ("attention.self.dropout", "attention.output.dropout", "output.dropout"):
            expected.add(f"encoder.layer.{layer}.{suffix}")
    modules = {name: module for name, module in model.named_modules() if isinstance(module, nn.Dropout)}
    if set(modules) != expected or any(module.p != 0.1 for module in modules.values()):
        raise AdaptationError("The MiniLM encoder has unexpected dropout modules or initial rates.")
    for module in modules.values():
        module.p = rate
    return tuple(modules)


def _runtime() -> dict:
    threads = torch.get_num_threads()
    if not 1 <= threads <= 8:
        raise AdaptationError("Set the MiniLM Torch thread count to an integer from 1 to 8.")
    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
        "safetensors": version("safetensors"), "system": platform.system(), "architecture": platform.machine(),
        "threads": threads, "device": "cpu", "dtype": "float32", "attention": "eager",
    }


def _train_recipe(dropout_modules: tuple[str, ...]) -> dict:
    return {
        "version": 1, "reader_policy": POLICY, "forward_chunk_rows": FORWARD_CHUNK_ROWS,
        "activation_checkpointing": {"use_reentrant": False, "preserve_rng_state": True},
        "optimiser": {"type": "AdamW", "matrix_weight_decay": WEIGHT_DECAY, "bias_scale_weight_decay": 0.0,
                      "betas": list(ADAMW_BETAS), "epsilon": ADAMW_EPSILON, "foreach": False, "fused": False,
                      "amsgrad": False, "clip_norm": CLIP_NORM},
        "dropout_modules": list(dropout_modules), "dropout_seed": {"xor": DROPOUT_SEED_MASK},
    }


def _initial_state(encoder: MiniLM, inputs: MinilmInput, prepared: PreparedTrainingInput,
                   assets: dict[str, bytes], config: AdaptConfig, *, run_id: str) -> AdaptState:
    if not prepared.queries:
        raise AdaptationError("The MiniLM input has no usable training questions after tokenisation.")
    runtime = _runtime()
    model = encoder.model
    named = dict(model.named_parameters())
    _check_weights(named.values())
    trainable = sorted(name for name in named if not name.startswith("pooler."))
    if COORDINATE_PARAMETER not in trainable or any(not named[name].requires_grad for name in trainable):
        raise AdaptationError("The MiniLM last-hidden-state path has unexpected parameters.")
    groups = (tuple(name for name in trainable if named[name].ndim >= 2),
              tuple(name for name in trainable if named[name].ndim < 2))
    dropout_modules = _configure_dropout(model, config.dropout)
    optimiser = torch.optim.AdamW(
        [{"params": [named[name] for name in names], "weight_decay": decay}
         for names, decay in zip(groups, (WEIGHT_DECAY, 0.0), strict=True)],
        lr=config.learning_rate, betas=ADAMW_BETAS, eps=ADAMW_EPSILON,
        foreach=False, fused=False, amsgrad=False,
    )
    sampler = _initial_sampler(len(prepared.queries), config.seed)
    dropout = torch.Generator(device="cpu").manual_seed(config.seed ^ DROPOUT_SEED_MASK)
    return AdaptState(run_id, encoder, inputs, prepared, assets, config, runtime, _train_recipe(dropout_modules),
                      optimiser, groups, sampler, dropout.get_state())


def create_adaptation(base_path: Path, inputs: MinilmInput, config: AdaptConfig, *, run_id: str) -> AdaptState:
    """Start an adaptation from the pinned local base and the verified projection."""
    if type(run_id) is not str or RUN_ID.fullmatch(run_id) is None:
        raise AdaptationError("A MiniLM run ID must have 12 lowercase hexadecimal characters.")
    if type(config) is not AdaptConfig:
        raise AdaptationError("Use validated MiniLM adaptation settings.")
    encoder, assets = load_base_for_training(base_path)
    if encoder.architecture != _PINNED_ARCHITECTURE:
        raise AdaptationError("The MiniLM encoder does not match the pinned CPU FP32 eager architecture.")
    prepared = prepare_training_input(inputs, encoder)
    return _initial_state(encoder, inputs, prepared, assets, config, run_id=run_id)


@dataclass(frozen=True)
class _UpdateBatch:
    query_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    query_chunks: tuple[Batch, ...]
    passage_chunks: tuple[Batch, ...]
    positive_mask: Tensor
    allowed_mask: Tensor

    @property
    def input_tokens(self) -> int:
        return sum(chunk.attention_mask.sum().item() for chunk in (*self.query_chunks, *self.passage_chunks))


def _chunks(ids: tuple[tuple[int, ...], ...]) -> tuple[Batch, ...]:
    return tuple(
        make_batch(tuple(Stretch(row, 0, len(row) - 2) for row in ids[start:start + FORWARD_CHUNK_ROWS]))
        for start in range(0, len(ids), FORWARD_CHUNK_ROWS)
    )


def _update_batch(prepared: PreparedTrainingInput, indices: tuple[int, ...]) -> _UpdateBatch:
    queries = tuple(prepared.queries[index] for index in indices)
    positives = [set(query.positive_ids) for query in queries]
    allowed = [known.union(query.negative_ids) for known, query in zip(positives, queries, strict=True)]
    passage_ids = tuple(sorted(set().union(*allowed)))
    passage_lookup = {passage.id: passage.input_ids for passage in prepared.passages}
    return _UpdateBatch(
        tuple(query.id for query in queries), passage_ids,
        _chunks(tuple(query.input_ids for query in queries)),
        _chunks(tuple(passage_lookup[pid] for pid in passage_ids)),
        torch.tensor([[pid in known for pid in passage_ids] for known in positives], dtype=torch.bool, device="cpu"),
        torch.tensor([[pid in choices for pid in passage_ids] for choices in allowed], dtype=torch.bool, device="cpu"),
    )


def _encode_chunks(model: nn.Module, chunks: tuple[Batch, ...]) -> Tensor:
    def encode(ids: Tensor, rows: Tensor, types: Tensor) -> tuple[Tensor, Tensor]:
        pool, _ = forward_pool(model, Batch(ids, rows, types))
        return pool.vector, pool.norm

    vectors = []
    for chunk in chunks:
        vector, norm = checkpoint(
            encode, chunk.input_ids, chunk.attention_mask, chunk.token_type_ids,
            use_reentrant=False, preserve_rng_state=True,
        )
        if (vector.dtype != torch.float32 or not torch.isfinite(vector).all().item()
                or not (torch.isfinite(norm) & (norm > 0)).all().item()):
            raise AdaptationError("A MiniLM question or passage has no usable FP32 vector for training.")
        vectors.append(vector)
    return torch.cat(vectors, dim=0)


def _trace_chunk(chunk: Batch) -> dict:
    attention_mask = chunk.attention_mask.tolist()
    # Every actual position is attended and pooled; the content mask also
    # identifies the WordPiece positions between the two sentence markers.
    content_mask = [
        [0] + [1] * (sum(row) - 2) + [0] * (len(row) - sum(row) + 1)
        for row in attention_mask
    ]
    return {"input_ids": chunk.input_ids.tolist(), "attention_mask": attention_mask,
            "content_mask": content_mask, "token_type_ids": chunk.token_type_ids.tolist()}


@torch.no_grad()
def _trace_bytes(batch: _UpdateBatch, cosine: Tensor, objective: ContrastiveLoss, temperature: float) -> bytes:
    raw = json.dumps({
        "version": 1, "dtype": "float32", "temperature": temperature,
        "query_ids": batch.query_ids, "passage_ids": batch.passage_ids,
        "query_chunks": [_trace_chunk(chunk) for chunk in batch.query_chunks],
        "passage_chunks": [_trace_chunk(chunk) for chunk in batch.passage_chunks],
        "positive_mask": batch.positive_mask.tolist(), "allowed_mask": batch.allowed_mask.tolist(),
        "cosine": cosine.tolist(), "logits": (cosine / temperature).tolist(),
        "positive_mass": objective.positive_mass.tolist(), "per_query_loss": objective.per_query.tolist(),
    }, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
    if len(raw) > MAX_TRACE_BYTES:
        raise AdaptationError("The MiniLM update trace exceeds 2 MiB.")
    return raw


def _finite_fp32(value: Tensor) -> bool:
    return (value.device.type == "cpu" and value.dtype == torch.float32
            and torch.isfinite(value).all().item())


@torch.no_grad()
def _check_weights(parameters) -> None:
    if not all(_finite_fp32(weight) for weight in parameters):
        raise AdaptationError("The MiniLM encoder contains invalid weights for CPU FP32 training.")


@torch.no_grad()
def _check_moments(optimiser: torch.optim.AdamW, parameters: tuple[nn.Parameter, ...], step: int) -> None:
    if len(optimiser.state) != (len(parameters) if step else 0):
        raise AdaptationError("The MiniLM optimiser has an incomplete set of AdamW moments.")
    if not step:
        return
    for parameter in parameters:
        values = optimiser.state.get(parameter)
        if values is None or values.keys() != {"step", "exp_avg", "exp_avg_sq"}:
            raise AdaptationError("The MiniLM optimiser has an incomplete set of AdamW moments.")
        counter, first, second = values["step"], values["exp_avg"], values["exp_avg_sq"]
        if (counter.shape != () or not _finite_fp32(counter) or counter.item() != step
                or first.shape != parameter.shape or second.shape != parameter.shape
                or not _finite_fp32(first) or not _finite_fp32(second) or (second < 0).any().item()):
            raise AdaptationError("The MiniLM optimiser contains invalid AdamW moments.")


def _forward_backward(state: AdaptState, batch: _UpdateBatch) -> tuple[Tensor, ContrastiveLoss, Tensor]:
    model = state.encoder.model
    modes = tuple((module, module.training) for module in model.modules())
    try:
        with torch.random.fork_rng(devices=[]):
            model.train()
            torch.set_rng_state(state.dropout_rng)
            query_vectors = _encode_chunks(model, batch.query_chunks)
            passage_vectors = _encode_chunks(model, batch.passage_chunks)
            cosine = query_vectors @ passage_vectors.T
            objective = masked_contrastive_loss(cosine, batch.positive_mask, batch.allowed_mask,
                                                temperature=state.config.temperature)
            # Keep train mode and the same CPU RNG context active during each
            # checkpoint's recomputation. Recomputations restore their own draws.
            objective.mean.backward()
            dropout_rng = torch.get_rng_state()
    finally:
        for module, training in modes:
            module.training = training
    return cosine, objective, dropout_rng


def _step_optimiser(state: AdaptState, parameters: tuple[nn.Parameter, ...], weights) -> None:
    if state.completed == 0:
        for parameter in parameters:
            state.optimiser.state[parameter] = {
                "step": torch.zeros((), dtype=torch.float32, device="cpu"),
                "exp_avg": torch.zeros_like(parameter), "exp_avg_sq": torch.zeros_like(parameter),
            }
    state.optimiser.step()
    _check_weights(weights)
    _check_moments(state.optimiser, parameters, state.completed + 1)


def _run_locked(state: AdaptState, trace: bool) -> UpdateResult:
    if state.poisoned:
        raise AdaptationError(_POISONED)
    if state.completed >= state.config.steps:
        raise AdaptationError("The MiniLM run reached its configured update limit.")
    if torch.get_num_threads() != state.runtime["threads"]:
        raise AdaptationError("Restore the recorded MiniLM Torch thread count before continuing.")
    started = time.perf_counter()
    indices, sampler = _sample(state.sampler, state.config.batch_queries)
    batch = _update_batch(state.prepared, indices)
    named = dict(state.encoder.model.named_parameters())
    parameters = tuple(named[name] for group in state.optimiser_parameter_names for name in group)
    _check_weights(named.values())
    _check_moments(state.optimiser, parameters, state.completed)
    state.encoder.model.zero_grad(set_to_none=True)
    cosine, objective, dropout_rng = _forward_backward(state, batch)

    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if len(gradients) != len(parameters) or not all(_finite_fp32(grad) for grad in gradients):
        raise AdaptationError("The MiniLM last-hidden-state path has missing or non-finite training gradients.")
    if any(weight.grad is not None for weight in state.encoder.model.pooler.parameters()):
        raise AdaptationError("The disconnected MiniLM pooler unexpectedly received a training gradient.")
    coordinate_parameter = named[COORDINATE_PARAMETER]
    before = coordinate_parameter[0].item()
    gradient = coordinate_parameter.grad[0].item()
    try:
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM, error_if_nonfinite=True, foreach=False).item()
    except RuntimeError as error:
        raise AdaptationError("The MiniLM encoder produced an invalid training gradient norm.") from error
    gradient_after_clip = coordinate_parameter.grad[0].item()
    trace_json = _trace_bytes(batch, cosine, objective, state.config.temperature) if trace else None
    input_tokens = batch.input_tokens
    dropout_before = state.dropout_rng.clone()
    seen_passage_ids = state.seen_passage_ids.union(batch.passage_ids)
    previous_progress = (state.completed, state.sampler, state.dropout_rng, state.seen_passage_ids, state.last_metrics)

    try:
        _step_optimiser(state, parameters, named.values())
        coordinate = UpdateCoordinate(COORDINATE_PARAMETER, 0, before, gradient, gradient_after_clip,
                                      coordinate_parameter[0].item())
        result = UpdateResult(
            state.completed + 1, objective.mean.item(), grad_norm, state.config.learning_rate, input_tokens,
            time.perf_counter() - started, batch.query_ids, batch.passage_ids,
            len(gradients), sum(grad.numel() for grad in gradients), coordinate,
            dropout_before, dropout_rng.clone(), trace_json,
        )
        last_metrics = result.metrics()
        state.completed, state.sampler, state.dropout_rng = result.step, sampler, dropout_rng
        state.seen_passage_ids, state.last_metrics = seen_passage_ids, last_metrics
        return result
    except BaseException as error:
        # Weights or moments may already have changed. Restore the previous
        # progress even if publication was interrupted, and require a fresh load.
        state.poisoned = True
        (state.completed, state.sampler, state.dropout_rng, state.seen_passage_ids,
         state.last_metrics) = previous_progress
        if isinstance(error, Exception):
            raise AdaptationError(_POISONED) from error
        raise


def run_adaptation_update(state: AdaptState, *, trace: bool = False) -> UpdateResult:
    """Apply exactly one admitted update and retain its measured observation."""
    # A single optional process owns training. Serialise calls because Torch
    # dropout temporarily uses the process's default CPU generator.
    with _CPU_RNG_LOCK, torch.autocast(device_type="cpu", enabled=False), torch.enable_grad():
        return _run_locked(state, trace)
