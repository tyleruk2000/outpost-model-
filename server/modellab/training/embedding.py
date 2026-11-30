"""Prepare frozen training pairs and run one real contrastive CPU update.

B is the number of questions, P the distinct passage count, T the retained
character limit and C the encoder width. Each row may use different passages
as positives or negatives, even when the encoder has calculated them together.
"""

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor

from modellab.datasets.encoded import EncodeStopped
from modellab.embeddings import PairBundle, eligible_candidates
from modellab.embeddings.corpus import MAX_PASSAGES, canonical, digest, sha
from modellab.errors import LabError
from modellab.model.encoder import CONTEXT, MAX_ENCODER_ROWS, EncodedText, EncoderConfig, EncoderTokeniser, ScratchEncoder, pack_encodings
from modellab.training.loop import GLOBAL_RNG_LOCK, clip_gradients, make_optimiser

MANIFEST_VERSION = 1
ARITHMETIC_STATE_VERSION = 1
TRACE_VERSION = 1
FIT_RULE = "train-passage-and-query-characters-v1"
DEFAULT_TEMPERATURE = 0.2
WEIGHT_DECAY = 0.01
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPSILON = 1e-8
CLIP_NORM = 1.0
MAX_BATCH_QUERIES = 4
MAX_UPDATES = 120
MIN_LEARNING_RATE = 1e-5
MAX_LEARNING_RATE = 1e-1
MAX_SEED = 2**62
# Different seeds for the two private streams, without using the global generator.
DROPOUT_SEED_MASK = 0x6A09E667


@dataclass(frozen=True)
class TrainingQuery:
    """A selected training question and all its explicitly eligible candidate IDs."""

    id: str
    version: int
    encoding: EncodedText
    positive_ids: tuple[str, ...]
    negative_ids: tuple[str, ...]


@dataclass(frozen=True)
class TrainingPassage:
    """An encoded passage which at least one selected question can use."""

    id: str
    encoding: EncodedText


@dataclass(frozen=True)
class FitEvidence:
    """IDs and an exact-text digest of everything the character rule used."""

    passage_ids: tuple[str, ...]
    query_ids: tuple[tuple[str, int], ...]
    sha256: str

    def to_json(self) -> dict:
        """Return primitive fit evidence with the frozen rule and canonical source order."""
        return {"rule": FIT_RULE, "passage_ids": list(self.passage_ids),
                "query_ids": [list(key) for key in self.query_ids], "sha256": self.sha256}


def _encoding_record(encoding: EncodedText) -> dict:
    return {"ids": list(encoding.ids), "original_count": encoding.original_count,
            "kept_count": len(encoding.ids), "omitted_count": encoding.omitted_count,
            "unknown_positions": list(encoding.unknown_positions)}


@dataclass(frozen=True)
class PreparedEmbeddingData:
    """The training-only input and tokeniser derived from an already verified bundle."""

    bundle_id: str
    corpus_id: str
    tokeniser: EncoderTokeniser
    fit: FitEvidence
    queries: tuple[TrainingQuery, ...]
    passages: tuple[TrainingPassage, ...]

    def train_manifest(self) -> dict:
        """Freeze exact labels, retained IDs, prefix counts and identities for restart."""
        candidates = [{"id": q.id, "version": q.version, "positive_ids": list(q.positive_ids),
                       "negative_ids": list(q.negative_ids)} for q in self.queries]
        query_encodings = [{"id": q.id, "version": q.version, **_encoding_record(q.encoding)} for q in self.queries]
        passage_encodings = [{"id": p.id, **_encoding_record(p.encoding)} for p in self.passages]
        manifest = {
            "version": MANIFEST_VERSION,
            "bundle_id": self.bundle_id,
            "corpus_id": self.corpus_id,
            "fit": self.fit.to_json(),
            "tokeniser_sha256": self.tokeniser.sha256,
            "candidates_sha256": digest("embedding_candidates", rows=candidates),
            "encodings_sha256": digest("embedding_encodings", query_rows=query_encodings,
                                       passage_rows=passage_encodings, context=CONTEXT,
                                       pad_id=self.tokeniser.pad_id),
            "context": CONTEXT,
            "pad_id": self.tokeniser.pad_id,
            "queries": [{**labels, "encoding": _encoding_record(q.encoding)}
                        for labels, q in zip(candidates, self.queries)],
            "passages": passage_encodings,
        }
        return {**manifest, "sha256": digest("embedding_train_manifest", manifest=manifest)}


def prepare_embedding_data(bundle: PairBundle, *, should_stop: Callable[[], bool] | None = None) -> PreparedEmbeddingData:
    """Select eligible train questions, fit on full train text and retain their inputs.

    The caller is responsible for reading and verifying the immutable PairBundle.
    No validation or final text is fitted, encoded or returned here.
    """
    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise EncodeStopped

    check_stop()
    passages = sorted((p for p in bundle.passages if p.split == "train"), key=lambda p: p.id)
    questions = sorted((q for q in bundle.queries if q.use == "train_example" and q.split == "train"),
                       key=lambda q: q.id)
    selected = []
    for q in questions:
        check_stop()
        candidates = eligible_candidates(bundle, q.id)
        if candidates.positive_ids and candidates.negative_ids:
            selected.append((q, candidates))
    if not selected:
        raise LabError("embedding_training_ineligible", "This corpus has no eligible training questions.",
                       "Choose a bundle with a training question, a known positive and a reviewed grade-0 passage.")

    # Fit on whole texts in canonical ID order even if a passage is unused or
    # a character occurs beyond the prefix kept by the model.
    texts = [p.text for p in passages] + [q.text for q, _ in selected]
    fit = FitEvidence(
        tuple(p.id for p in passages), tuple((q.id, q.version) for q, _ in selected),
        digest("embedding_fit_sources", rule=FIT_RULE,
               passages=[[p.id, sha(p.text.encode("utf-8"))] for p in passages],
               queries=[[q.id, q.version, sha(q.text.encode("utf-8"))] for q, _ in selected]),
    )
    check_stop()
    tokeniser = EncoderTokeniser.fit("".join(texts))
    check_stop()
    train_queries, used_ids = [], set()
    for q, candidates in selected:
        check_stop()
        train_queries.append(TrainingQuery(q.id, q.version, tokeniser.encode(q.text),
                                           candidates.positive_ids, candidates.negative_ids))
        used_ids.update(candidates.positive_ids)
        used_ids.update(candidates.negative_ids)
    train_passages = []
    for p in passages:
        if p.id in used_ids:
            check_stop()
            train_passages.append(TrainingPassage(p.id, tokeniser.encode(p.text)))
    check_stop()
    return PreparedEmbeddingData(bundle.bundle_id, bundle.corpus_id, tokeniser, fit,
                                 tuple(train_queries), tuple(train_passages))


@dataclass(frozen=True)
class TrainingBatch:
    """Exact padded IDs, content masks and independent positive/allowed score masks."""

    query_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    query_input_ids: Tensor
    query_input_mask: Tensor
    passage_input_ids: Tensor
    passage_input_mask: Tensor
    positive_mask: Tensor
    allowed_mask: Tensor

    def to_json(self) -> dict:
        """Export the exact inputs and masks used for the observed update."""
        return {name: value.tolist() if isinstance(value, Tensor) else list(value)
                for name, value in vars(self).items()}


def build_training_batch(data: PreparedEmbeddingData, indices: Sequence[int]) -> TrainingBatch:
    """Pack the selected questions and each distinct eligible passage exactly once."""
    if (not 1 <= len(indices) <= MAX_BATCH_QUERIES
            or any(type(i) is not int or not 0 <= i < len(data.queries) for i in indices)
            or len(set(indices)) != len(indices)):
        raise LabError("invalid_embedding_batch", "Select one to four different training questions.")
    rows = [data.queries[index] for index in indices]
    positives = [set(row.positive_ids) for row in rows]
    allowed = [known.union(row.negative_ids) for known, row in zip(positives, rows)]
    passage_ids = tuple(sorted(set().union(*allowed)))

    passage_lookup = {row.id: row.encoding for row in data.passages}
    passage_encodings = [passage_lookup[p] for p in passage_ids]
    query_ids, query_mask = pack_encodings([row.encoding for row in rows], data.tokeniser.pad_id, pad_to=CONTEXT)
    passage_chunks = [
        pack_encodings(passage_encodings[start:start + MAX_ENCODER_ROWS], data.tokeniser.pad_id, pad_to=CONTEXT)
        for start in range(0, len(passage_ids), MAX_ENCODER_ROWS)
    ]
    passage_tokens = torch.cat([ids for ids, _ in passage_chunks], dim=0)  # (P, T)
    passage_mask = torch.cat([mask for _, mask in passage_chunks], dim=0)  # (P, T)
    positive_mask = torch.tensor([[p in row for p in passage_ids] for row in positives], dtype=torch.bool, device="cpu")
    allowed_mask = torch.tensor([[p in row for p in passage_ids] for row in allowed], dtype=torch.bool, device="cpu")
    return TrainingBatch(tuple(row.id for row in rows), passage_ids, query_ids, query_mask,
                         passage_tokens, passage_mask, positive_mask, allowed_mask)


def _temperature(value) -> None:
    if type(value) not in (float, int) or not 0.05 <= value <= 1:
        raise LabError("invalid_embedding_config", "Temperature must be between 0.05 and 1.")


@dataclass(frozen=True)
class ContrastiveLoss:
    """Measured loss and probabilities over the same masked score rows."""

    allowed_logsumexp: Tensor
    positive_logsumexp: Tensor
    probabilities: Tensor
    positive_mass: Tensor
    per_query: Tensor
    mean: Tensor


def contrastive_loss(cosine: Tensor, positive_mask: Tensor, allowed_mask: Tensor, *,
                     temperature: float = DEFAULT_TEMPERATURE) -> ContrastiveLoss:
    """Measure the negative log probability mass on all known positives in each row."""
    _temperature(temperature)
    if (cosine.ndim != 2 or not all(cosine.shape)
            or positive_mask.shape != cosine.shape or allowed_mask.shape != cosine.shape
            or positive_mask.dtype != torch.bool or allowed_mask.dtype != torch.bool
            or cosine.dtype != torch.float32 or any(t.device.type != "cpu" for t in (cosine, positive_mask, allowed_mask))
            or (positive_mask & ~allowed_mask).any()
            or not positive_mask.any(dim=1).all()
            or not (allowed_mask & ~positive_mask).any(dim=1).all()):
        raise LabError("invalid_embedding_batch", "Every score row needs a known positive and a reviewed negative.")

    logits = cosine / temperature  # (B, P)
    allowed_logits = logits.masked_fill(~allowed_mask, -torch.inf)  # (B, P)
    positive_logits = logits.masked_fill(~positive_mask, -torch.inf)  # (B, P)
    if not torch.isfinite(logits).all():
        raise LabError("embedding_unreadable", "The training score matrix contains non-finite values.", status=409)
    # Excluded scores contribute neither probability nor gradient. A known
    # positive counts in both sums, so lowering the loss favours the whole set.
    allowed = torch.logsumexp(allowed_logits, dim=1)  # (B,)
    known = torch.logsumexp(positive_logits, dim=1)  # (B,)
    per_query = allowed - known  # (B,)
    probabilities = torch.softmax(allowed_logits, dim=1)  # (B, P)
    positive_mass = probabilities.masked_fill(~positive_mask, 0.0).sum(dim=1)  # (B,)
    return ContrastiveLoss(allowed, known, probabilities, positive_mass, per_query, per_query.mean())


@dataclass(frozen=True)
class EmbeddingUpdateConfig:
    """Arithmetic settings shared by the live update, continuation and replay."""

    batch_queries: int = 2
    temperature: float = DEFAULT_TEMPERATURE
    learning_rate: float = 0.003
    seed: int = 7
    dropout: float = 0.0

    def __post_init__(self):
        _temperature(self.temperature)
        if (type(self.batch_queries) is not int or not 1 <= self.batch_queries <= MAX_BATCH_QUERIES
                or type(self.seed) is not int or not 0 <= self.seed <= MAX_SEED
                or type(self.learning_rate) not in (float, int) or not MIN_LEARNING_RATE <= self.learning_rate <= MAX_LEARNING_RATE
                or type(self.dropout) not in (float, int) or not 0 <= self.dropout <= 0.2):
            raise LabError("invalid_embedding_config", "The settings do not describe a supported scratch update.")


@dataclass(frozen=True)
class SamplerState:
    """A private CPU epoch permutation, next cursor, epoch number and generator state."""

    permutation: tuple[int, ...]
    cursor: int
    epoch: int
    rng: Tensor

    def snapshot(self) -> dict:
        """Copy the position and private RNG state as tensor-and-primitive values."""
        return {"permutation": list(self.permutation), "cursor": self.cursor,
                "epoch": self.epoch, "rng": self.rng.clone()}


def _new_sampler(count: int, seed: int) -> SamplerState:
    random = torch.Generator(device="cpu").manual_seed(seed)
    permutation = tuple(torch.randperm(count, generator=random, device="cpu").tolist())
    return SamplerState(permutation, 0, 0, random.get_state())


def _sample(sampler: SamplerState, batch_queries: int) -> tuple[tuple[int, ...], SamplerState]:
    count = len(sampler.permutation)
    if sampler.cursor == count:
        random = torch.Generator(device="cpu").set_state(sampler.rng)
        permutation = tuple(torch.randperm(count, generator=random, device="cpu").tolist())
        sampler = SamplerState(permutation, 0, sampler.epoch + 1, random.get_state())
    end = min(sampler.cursor + batch_queries, count)
    return sampler.permutation[sampler.cursor:end], SamplerState(sampler.permutation, end, sampler.epoch, sampler.rng)


@dataclass
class EmbeddingTrainingState:
    """Live model, AdamW and the independent random streams at an update boundary."""

    model: ScratchEncoder
    optimiser: torch.optim.AdamW
    config: EmbeddingUpdateConfig
    data: PreparedEmbeddingData
    sampler: SamplerState
    dropout_rng: Tensor
    completed: int = 0
    seen_passage_ids: set[str] = field(default_factory=set)
    last_metrics: dict | None = None

    def optimiser_parameter_names(self) -> list[list[str]]:
        """Return the exact stable parameter order of the decayed and non-decayed groups."""
        names = {id(weight): name for name, weight in self.model.named_parameters()}
        return [[names[id(weight)] for weight in group["params"]] for group in self.optimiser.param_groups]

    def snapshot(self) -> dict:
        """Copy a complete numerical state for a full checkpoint or an isolated replay."""
        return {"version": ARITHMETIC_STATE_VERSION, "completed": self.completed,
                "architecture": asdict(self.model.config), "update_config": asdict(self.config),
                "tokeniser": self.data.tokeniser.to_json(), "train_manifest": self.data.train_manifest(),
                "model": {name: value.detach().clone() for name, value in self.model.state_dict().items()},
                "optimiser_parameter_names": self.optimiser_parameter_names(),
                "optimiser": copy.deepcopy(self.optimiser.state_dict()), "sampler": self.sampler.snapshot(),
                "dropout_rng": self.dropout_rng.clone(), "seen_passage_ids": sorted(self.seen_passage_ids),
                "last_metrics": copy.deepcopy(self.last_metrics)}


def create_embedding_state(data: PreparedEmbeddingData, config: EmbeddingUpdateConfig) -> EmbeddingTrainingState:
    """Start from seeded FP32 CPU weights and independent sampler and dropout states."""
    tokeniser = data.tokeniser
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id, config.dropout), seed=config.seed)
    optimiser = make_optimiser(model, config.learning_rate, WEIGHT_DECAY)
    for group in optimiser.param_groups:
        group.update(betas=ADAMW_BETAS, eps=ADAMW_EPSILON, amsgrad=False, foreach=False, fused=False)
    sampler = _new_sampler(len(data.queries), config.seed)
    dropout = torch.Generator(device="cpu").manual_seed(config.seed ^ DROPOUT_SEED_MASK)
    return EmbeddingTrainingState(model, optimiser, config, data, sampler, dropout.get_state())


def _bad_checkpoint(message: str) -> LabError:
    return LabError("checkpoint_unreadable", message, "Choose a readable full scratch encoder checkpoint.", 409)


def _saved_tokeniser(record: dict) -> EncoderTokeniser:
    try:
        return EncoderTokeniser.from_json(record)
    except LabError as error:
        raise _bad_checkpoint("The saved encoder tokeniser is invalid.") from error


def _verified_tensor(value, reference: Tensor) -> bool:
    return (type(value) is Tensor and value.shape == reference.shape and value.dtype == reference.dtype
            and value.device.type == "cpu" and value.layout == torch.strided and torch.isfinite(value).all().item())


def _load_weights(model: ScratchEncoder, weights: dict) -> None:
    reference = model.state_dict()
    if (type(weights) is not dict or weights.keys() != reference.keys()
            or any(not _verified_tensor(weights[name], value) for name, value in reference.items())
            or weights["tok_emb.weight"][model.config.pad_id].count_nonzero() != 0):
        raise _bad_checkpoint("The saved encoder tensors or padding row are invalid.")
    model.load_state_dict(weights, strict=True)


def load_embedding_encoder(architecture: dict, tokeniser_record: dict,
                           weights: dict) -> tuple[ScratchEncoder, EncoderTokeniser]:
    """Rebuild an exact saved FP32 CPU encoder for manual text, without its corpus.

    The caller verifies the outer checkpoint and the provenance of these fields.
    """
    tokeniser = _saved_tokeniser(tokeniser_record)
    try:
        config = EncoderConfig(**architecture)
    except (LabError, TypeError) as error:
        raise _bad_checkpoint("The saved encoder architecture is invalid.") from error
    if (type(architecture) is not dict or architecture.keys() != asdict(config).keys()
            or config.vocab_size != tokeniser.vocab_size or config.pad_id != tokeniser.pad_id):
        raise _bad_checkpoint("The saved encoder architecture does not fit its tokeniser.")
    model = ScratchEncoder(config)
    _load_weights(model, weights)
    return model.eval(), tokeniser


def _verified_random_state(value) -> Tensor:
    default_state = torch.Generator(device="cpu").get_state()
    if not _verified_tensor(value, default_state):
        raise _bad_checkpoint("The encoder's saved CPU random state has the wrong shape or type.")
    # set_state also validates the internal format. Return a separate tensor.
    return torch.Generator(device="cpu").set_state(value).get_state()


def _restore_sampler(state: EmbeddingTrainingState, record: dict, seen: list[str], completed: int) -> SamplerState:
    selected_ids = set()
    sampler = state.sampler
    for _ in range(completed):
        indices, sampler = _sample(sampler, state.config.batch_queries)
        for index in indices:
            row = state.data.queries[index]
            selected_ids.update(row.positive_ids)
            selected_ids.update(row.negative_ids)
    expected = sampler.snapshot()
    if (type(record) is not dict or record.keys() != expected.keys()
            or canonical({k: value for k, value in record.items() if k != "rng"})
            != canonical({k: value for k, value in expected.items() if k != "rng"})
            or not torch.equal(_verified_random_state(record["rng"]), sampler.rng)
            or type(seen) is not list or seen != sorted(selected_ids)):
        raise _bad_checkpoint("The saved question order, cursor or passages seen do not match the run.")
    return sampler


def _restore_optimiser(state: EmbeddingTrainingState, record: dict, completed: int) -> None:
    expected_groups = state.optimiser.state_dict()["param_groups"]
    if (type(record) is not dict or record.keys() != {"state", "param_groups"}
            or canonical(record["param_groups"]) != canonical(expected_groups)
            or type(record["state"]) is not dict):
        raise _bad_checkpoint("The saved AdamW configuration or parameter order does not match.")
    by_id = {index: weight for group, expected in zip(state.optimiser.param_groups, expected_groups)
             for index, weight in zip(expected["params"], group["params"])}
    moments = record["state"]
    if (any(type(key) is not int for key in moments)
            or (moments.keys() != by_id.keys() if completed else bool(moments))):
        raise _bad_checkpoint("The saved AdamW state does not cover the trained parameters.")
    step = torch.tensor(float(completed), dtype=torch.float32, device="cpu")
    for index, entry in moments.items():
        weight = by_id[index]
        if (type(entry) is not dict or entry.keys() != {"step", "exp_avg", "exp_avg_sq"}
                or not _verified_tensor(entry["step"], step) or entry["step"].item() != completed
                or not _verified_tensor(entry["exp_avg"], weight) or not _verified_tensor(entry["exp_avg_sq"], weight)
                or (entry["exp_avg_sq"] < 0).any()):
            raise _bad_checkpoint("A saved AdamW step or moment is invalid.")
    state.optimiser.load_state_dict(copy.deepcopy(record))


def _restore_metrics(metrics: dict | None, completed: int, learning_rate: float) -> dict | None:
    expected = {"step", "loss", "grad_norm", "learning_rate", "input_tokens", "duration_seconds"}
    if ((completed == 0 and metrics is not None)
            or (completed and (type(metrics) is not dict or metrics.keys() != expected
                or type(metrics["step"]) is not int or metrics["step"] != completed
                or type(metrics["input_tokens"]) is not int
                or not 1 <= metrics["input_tokens"] <= (MAX_PASSAGES + MAX_BATCH_QUERIES) * CONTEXT
                or any(type(metrics[key]) not in (int, float) or not math.isfinite(metrics[key]) or metrics[key] < 0
                       for key in ("loss", "grad_norm", "learning_rate", "duration_seconds"))
                or metrics["learning_rate"] != learning_rate))):
        raise _bad_checkpoint("The saved last-update measurements do not match the run.")
    return copy.deepcopy(metrics)


def restore_embedding_state(data: PreparedEmbeddingData, config: EmbeddingUpdateConfig,
                            saved: dict) -> EmbeddingTrainingState:
    """Validate and copy a full numerical snapshot against freshly prepared inputs.

    The caller checks the outer checkpoint and immutable bundle provenance before
    calling this function. It never changes a saved file or a live run.
    """
    keys = {"version", "completed", "architecture", "update_config", "tokeniser", "train_manifest", "model",
            "optimiser_parameter_names", "optimiser", "sampler", "dropout_rng", "seen_passage_ids", "last_metrics"}
    try:
        if (type(saved) is not dict or saved.keys() != keys
                or type(saved["version"]) is not int or saved["version"] != ARITHMETIC_STATE_VERSION
                or type(saved["completed"]) is not int or not 0 <= saved["completed"] <= MAX_UPDATES):
            raise _bad_checkpoint("The encoder's saved arithmetic state has an unsupported version or step.")
        tokeniser = data.tokeniser
        architecture = EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id, config.dropout)
        if (canonical(saved["update_config"]) != canonical(asdict(config))
                or canonical(saved["architecture"]) != canonical(asdict(architecture))
                or _saved_tokeniser(saved["tokeniser"]).to_json() != tokeniser.to_json()
                or canonical(saved["train_manifest"]) != canonical(data.train_manifest())):
            raise _bad_checkpoint("The saved tokeniser, training inputs or settings differ from this corpus.")
        state = create_embedding_state(data, config)
        if canonical(saved["optimiser_parameter_names"]) != canonical(state.optimiser_parameter_names()):
            raise _bad_checkpoint("The saved AdamW parameter names differ from the scratch encoder.")
        _load_weights(state.model, saved["model"])

        completed = saved["completed"]
        state.sampler = _restore_sampler(state, saved["sampler"], saved["seen_passage_ids"], completed)
        state.dropout_rng = _verified_random_state(saved["dropout_rng"])
        state.last_metrics = _restore_metrics(saved["last_metrics"], completed, config.learning_rate)
        _restore_optimiser(state, saved["optimiser"], completed)
        state.completed = completed
        state.seen_passage_ids = set(saved["seen_passage_ids"])
        return state
    except torch.OutOfMemoryError:
        raise
    except (TypeError, ValueError, RuntimeError, IndexError, KeyError, OverflowError) as error:
        raise _bad_checkpoint("The encoder's saved weights or random state could not be read.") from error


@dataclass(frozen=True)
class UpdateCoordinate:
    """The true first-question token-table gradient and one AdamW coordinate change."""

    token_id: int
    column: int
    gradient: float
    gradient_after_clip: float
    before: float
    after: float
    change: float


@dataclass(frozen=True)
class UpdateTrace:
    """Exact vectors, scores, masks and measurements for one update."""

    batch: TrainingBatch
    temperature: float
    query_vectors: Tensor
    passage_vectors: Tensor
    cosine: Tensor
    objective: ContrastiveLoss
    coordinate: UpdateCoordinate

    def to_json(self) -> dict:
        """Export a measured update so NumPy can repeat the scoring and masked objective."""
        return {"version": TRACE_VERSION, "batch": self.batch.to_json(), "temperature": self.temperature,
                "query_vectors": self.query_vectors.tolist(), "passage_vectors": self.passage_vectors.tolist(),
                "cosine": self.cosine.tolist(), "coordinate": asdict(self.coordinate),
                "objective": {name: value.tolist() for name, value in vars(self.objective).items()}}


@dataclass(frozen=True)
class EmbeddingUpdate:
    """Measurements for the completed update, with an optional bounded trace."""

    step: int
    loss: float
    input_tokens: int
    grad_norm: float
    learning_rate: float
    duration_seconds: float
    trace: UpdateTrace | None

    def metrics(self) -> dict:
        """Return small measured update values without IDs, arrays or text."""
        return {"step": self.step, "loss": self.loss, "input_tokens": self.input_tokens,
                "grad_norm": self.grad_norm, "learning_rate": self.learning_rate,
                "duration_seconds": self.duration_seconds}


def _usable_vectors(model: ScratchEncoder, ids: Tensor, mask: Tensor) -> Tensor:
    vectors = []
    # Splitting on rows only leaves the query/candidate order and every
    # denominator unchanged. Both sides still send gradients to the same model.
    for token_ids, rows in zip(ids.split(MAX_ENCODER_ROWS), mask.split(MAX_ENCODER_ROWS)):
        result = model(token_ids, rows)
        if not result.valid.all():
            raise LabError("embedding_invalid_vector", "A question or passage has no usable vector for training.",
                           "Check for empty inputs or choose a readable earlier checkpoint.", status=409)
        vectors.append(result.vectors)
    return torch.cat(vectors, dim=0)


@torch.no_grad()
def _checked_adamw_step(parameters: tuple[Tensor, ...], optimiser: torch.optim.AdamW) -> None:
    # Keep the last completed weights and moments until the proposed result is
    # checked. Finite gradients alone do not bound a restored AdamW denominator.
    previous_weights = [weight.clone() for weight in parameters]
    previous_optimiser = copy.deepcopy(optimiser.state_dict())
    try:
        for weight in parameters:
            if weight.grad is not None and not optimiser.state.get(weight):
                # AdamW otherwise lazily chooses its scalar dtype from the
                # caller's global default. Keep this checkpoint format FP32.
                optimiser.state[weight] = {
                    "step": torch.zeros((), dtype=torch.float32, device="cpu"),
                    "exp_avg": torch.zeros_like(weight),
                    "exp_avg_sq": torch.zeros_like(weight),
                }
        optimiser.step()
        for weight in parameters:
            updated = (weight, *optimiser.state.get(weight, {}).values())
            if not all(torch.isfinite(value).all().item() for value in updated):
                raise LabError("embedding_unreadable", "AdamW produced non-finite encoder weights or state.",
                               "Choose an earlier readable checkpoint.", status=409)
    except Exception:
        for weight, previous in zip(parameters, previous_weights):
            weight.copy_(previous)
        optimiser.load_state_dict(previous_optimiser)
        raise


def _run_update(state: EmbeddingTrainingState, data: PreparedEmbeddingData, *, temperature: float,
                trace: bool) -> EmbeddingUpdate:
    if data is not state.data:
        raise LabError("invalid_embedding_input", "Use the frozen training inputs bound to this encoder state.")
    if state.completed >= MAX_UPDATES:
        raise LabError("embedding_update_limit", "The scratch encoder has reached 120 updates.")
    started = time.perf_counter()
    indices, sampler = _sample(state.sampler, state.config.batch_queries)
    batch = build_training_batch(data, indices)
    model = state.model
    previous_mode = model.training
    model.train()
    # nn.Dropout draws from the CPU default generator. Install the private
    # stream for the real forward only, then restore the shared stream.
    try:
        with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
            torch.set_rng_state(state.dropout_rng)
            queries = _usable_vectors(model, batch.query_input_ids, batch.query_input_mask)  # (B, C)
            passages = _usable_vectors(model, batch.passage_input_ids, batch.passage_input_mask)  # (P, C)
            dropout_rng = torch.get_rng_state()
    finally:
        model.train(previous_mode)
    cosine = queries @ passages.T  # (B, P), dot product of unit vectors
    objective = contrastive_loss(cosine, batch.positive_mask, batch.allowed_mask, temperature=temperature)

    parameters = tuple(model.parameters())
    previous_gradients = tuple(weight.grad for weight in parameters)
    try:
        state.optimiser.zero_grad(set_to_none=True)
        objective.mean.backward()
        if trace:
            last_position = int(batch.query_input_mask[0].sum()) - 1
            token_id = int(batch.query_input_ids[0, last_position])
            parameter = model.tok_emb.weight
            grad = parameter.grad
            before, gradient = float(parameter[token_id, 0].detach()), float(grad[token_id, 0])
        grad_norm = clip_gradients(model, CLIP_NORM)
        if not math.isfinite(grad_norm):
            raise LabError("embedding_unreadable", "The encoder produced non-finite training gradients.", status=409)
        _checked_adamw_step(parameters, state.optimiser)
    except Exception:
        for weight, previous in zip(parameters, previous_gradients):
            weight.grad = previous
        raise

    # Only a finite, completed update consumes the question and dropout draws.
    state.sampler = sampler
    state.dropout_rng = dropout_rng
    state.completed += 1
    state.seen_passage_ids.update(batch.passage_ids)
    observation = None
    if trace:
        after = float(parameter[token_id, 0].detach())
        coordinate = UpdateCoordinate(token_id, 0, gradient, float(grad[token_id, 0]), before, after, after - before)
        detached_objective = ContrastiveLoss(*(value.detach() for value in vars(objective).values()))
        observation = UpdateTrace(batch, temperature, queries.detach(), passages.detach(),
                                  cosine.detach(), detached_objective, coordinate)
    input_tokens = int(batch.query_input_mask.sum() + batch.passage_input_mask.sum())
    result = EmbeddingUpdate(state.completed, float(objective.mean.detach()), input_tokens, grad_norm,
                             state.config.learning_rate, time.perf_counter() - started, observation)
    state.last_metrics = result.metrics()
    return result


def run_embedding_update(state: EmbeddingTrainingState, data: PreparedEmbeddingData, *,
                         trace: bool = False) -> EmbeddingUpdate:
    """Advance the exact saved numerical state by one real clipped AdamW update."""
    return _run_update(state, data, temperature=state.config.temperature, trace=trace)


def replay_embedding_update(state: EmbeddingTrainingState, data: PreparedEmbeddingData, *,
                            alternate_temperature: float | None = None) -> tuple[EmbeddingUpdate, EmbeddingUpdate | None]:
    """Observe the next update on one or two clones of the same verified numerical state."""
    if alternate_temperature is not None:
        _temperature(alternate_temperature)
    saved = state.snapshot()
    standard = run_embedding_update(restore_embedding_state(data, state.config, saved), data, trace=True)
    alternate = None
    if alternate_temperature is not None:
        alternate = _run_update(restore_embedding_state(data, state.config, saved), data,
                                temperature=alternate_temperature, trace=True)
    return standard, alternate
