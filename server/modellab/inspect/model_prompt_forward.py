"""A scoped read-only evaluation of one prompt against exact saved GPT weights."""

import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace

import torch
from torch import Tensor

from modellab.errors import LabError
from modellab.text_limits import utf8_length
from modellab.inspect.checkpoint import Architecture, Manifest, Source
from modellab.inspect.checkpoint_tensors import _statistics
from modellab.inspect.model_prompt_operation import OperationReader, validate_operation
from modellab.inspect.model_prompt_types import (
    MAX_ARCHIVE_BYTES, MAX_CONTEXT, MAX_FEATURES, MAX_HEADS, MAX_LAYERS, MAX_MACS,
    MAX_OBSERVATION_BYTES, MAX_PARAMETERS, MAX_TEXT_BYTES, MAX_VOCAB, MAX_WIDTH, TOP_ITEMS,
    ActivationEvidence, ActivationView, AttentionEvidence, AttentionView, EmbeddingEvidence,
    EvidenceArm, EvidenceSource, IDsPrompt, ObservePrompt, OperationView, Piece, PredictionEvidence, PromptView,
    RetainedPrompt, Vector,
)
from modellab.kinds.gpt_kind import for_assign
from modellab.model.gpt import GPT
from modellab.model.sampling import candidates
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.prompt import prompt_ids
from modellab.tokenisers.store import ReadyTokeniser


def _problem(code: str, message: str, hint: str, *, status: int = 422) -> LabError:
    return LabError(code, message, hint, status=status)


def _limit(message: str) -> LabError:
    return _problem("prompt_budget", message, "Choose a smaller saved model or a shorter input.", status=413)


def _context_limit(count: int, limit: int) -> LabError:
    return _problem("prompt_context_limit", f"This input holds {count} tokens. The inspection can read {limit}.",
                    "Use a shorter input or explicitly take the last tokens.", status=413)


def _source_incomplete() -> LabError:
    return _problem("prompt_source_incomplete", "The complete saved selection could not be verified.",
                    "Reopen the selected saved steps and calculate again.", status=409)


def _same_build(a: Architecture, b: Architecture) -> bool:
    # The saved dropout rate is inactive on both temporary eval models.
    return replace(a, dropout=0.0) == replace(b, dropout=0.0)


def _piece(tokeniser: Tokeniser, token: int) -> Piece:
    text = tokeniser.token_text(token)
    if isinstance(tokeniser, BPETokeniser):
        raw = tokeniser._token_bytes(token)
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return Piece(token, text, "partial_utf8", raw.hex(" "))
        return Piece(token, text, "piece", None)
    return Piece(token, text, "unknown" if token == tokeniser.unknown_id else "piece", None)


def forward_macs(build: Architecture, length: int, cached: int = 0) -> int:
    """The estimated multiply-adds of one GPT forward pass that reads `length` positions.

    The lab's one estimate of a GPT's work, behind its 600 million multiply-add limit
    (`MAX_MACS`). `cached` of those positions come from the key-value cache, so only
    the other `length - cached` run through the layers and the unembedding; each of them
    attends to all `length`. `build` is an `Architecture` or a `GPTConfig`.
    """
    c = build.n_embd
    new = length - cached
    block = (12 if build.use_mlp else 4) * new * c**2 + 2 * new * length * c
    return build.n_layer * block + new * c * build.vocab_size


def step_macs(build: Architecture, input_length: int, steps: int, *, use_cache: bool):
    """Each step's `forward_macs` when the GPT sampler writes `steps` tokens after an
    input of `input_length`, following `model/sampling.py _next_logits`: without the
    cache, or once the text is longer than the context, the whole window (at most
    `block_size` tokens) runs every step; with the cache, the first step runs the input
    and each later one only its new token, reading the cached positions."""
    cached = 0
    for index in range(steps):
        length = input_length + index
        if not use_cache or length > build.block_size:
            cached = 0
            yield forward_macs(build, min(length, build.block_size))
        else:
            yield forward_macs(build, length, cached)
            cached = length


def generation_macs(build: Architecture, input_length: int, steps: int, *, use_cache: bool) -> int:
    """The estimated multiply-adds of writing `steps` tokens: the sum of `step_macs`."""
    return sum(step_macs(build, input_length, steps, use_cache=use_cache))


def check_model_limits(manifest: Manifest) -> None:
    """Refuse a saved model larger than a prompt may read: its file, parameters, vocabulary,
    layers, heads or features."""
    a = manifest.architecture
    for name, size, limit in (
        ("saved file bytes", manifest.file_bytes, MAX_ARCHIVE_BYTES),
        ("parameters", a.parameter_count, MAX_PARAMETERS), ("vocabulary tokens", a.vocab_size, MAX_VOCAB),
        ("layers", a.n_layer, MAX_LAYERS), ("attention heads", a.n_head, MAX_HEADS),
        ("features", a.n_embd, MAX_WIDTH),
    ):
        if size > limit:
            raise _limit(f"This model uses {size:,} {name}. The prompt limit is {limit:,}.")


def materialise_eval(schema: GPT, weights: dict[str, Tensor]) -> GPT:
    """Install already validated CPU weights in the exact reader's native meta schema."""
    schema.load_state_dict(for_assign(weights), strict=True, assign=True)  # `weights` left as given
    if schema.config.tie_weights:
        # Assigning a state dict preserves storage aliases, not necessarily
        # Python Parameter identity. The native GPT ties the parameters.
        schema.head.weight = schema.tok_emb.weight
    return schema.requires_grad_(False).eval()


@dataclass(frozen=True)
class PreparedPrompt:
    source: EvidenceSource
    retained: RetainedPrompt
    tokeniser: Tokeniser
    view: PromptView
    features: slice


def _retained(body: ObservePrompt, tokeniser: Tokeniser, source: EvidenceSource) -> RetainedPrompt:
    input = body.input
    limit = min(source.architecture.block_size, MAX_CONTEXT)
    first = 0
    if isinstance(input, IDsPrompt):
        if input.tokeniser_sha256 != source.tokeniser.sha256:
            raise _problem("prompt_tokeniser_mismatch", "These IDs name a different frozen vocabulary.",
                           "Choose IDs from this saved vocabulary.", status=409)
        ids = prompt_ids(tokeniser, source.architecture.vocab_size, None, list(input.ids))
        if input.supplied_window is not None:
            first = input.supplied_window.first
            if first + len(ids) != input.supplied_window.total:
                raise _problem("prompt_window_invalid", "The supplied token range does not match its IDs.",
                               "Supply the exact start and total for this retained input.")
    else:
        try:
            size = utf8_length(input.text)
        except UnicodeError as error:
            raise _problem("prompt_bad_text", "The input cannot be read as UTF-8.", "Choose valid text.") from error
        if size > MAX_TEXT_BYTES:
            raise _limit(f"The input exceeds the {MAX_TEXT_BYTES:,}-byte text limit.")
        ids = prompt_ids(tokeniser, source.architecture.vocab_size, input.text, None)
    total = first + len(ids)
    crop = max(0, len(ids) - limit)
    if crop and body.window_policy != "take_suffix":
        raise _context_limit(len(ids), limit)
    ids = tuple(ids[crop:])
    first += crop
    position = len(ids) - 1 if body.position is None else body.position
    if position >= len(ids):
        raise _problem("prompt_position_invalid", "The selected position is outside the retained tokens.",
                       "Choose a position inside this input.")
    return RetainedPrompt(input.kind, ids, tuple(_piece(tokeniser, token) for token in ids), first, total,
                          position, first + position, crop)


def _features(view: PromptView, build: Architecture) -> slice:
    if isinstance(view, (AttentionView, ActivationView)) and view.layer >= build.n_layer:
        raise _problem("prompt_layer_invalid", "The selected layer is outside this model.", "Choose a layer in the saved build.")
    if isinstance(view, AttentionView) and view.head >= build.n_head:
        raise _problem("prompt_head_invalid", "The selected head is outside this model.", "Choose a head in the saved build.")
    if not isinstance(view, ActivationView):
        return slice(0, 0)
    width = 4 * build.n_embd if build.use_mlp else 0
    if not width and not view.feature_start and view.feature_count is None:
        return slice(0, 0)
    stop = view.feature_start + (view.feature_count or min(MAX_FEATURES, width - view.feature_start))
    if view.feature_start >= width or stop > width:
        raise _problem("prompt_feature_invalid", "The requested MLP features are outside this saved build.",
                       "Choose a feature window that fits the selected layer.")
    return slice(view.feature_start, stop)


def _finite(tensor: Tensor) -> None:
    if not bool(tensor.isfinite().all()):
        raise _problem("prompt_nonfinite", "The saved model produced a non-finite value in this readout.",
                       "Choose another saved step or another bounded input.", status=409)


def _values(tensor: Tensor) -> tuple[float, ...]:
    _finite(tensor)
    return tuple(tensor.tolist())


def _vector(tensor: Tensor, selected: slice = slice(None)) -> Vector:
    subset = tensor[selected]
    return Vector(tuple(tensor.shape), selected.start or 0, _values(subset), _statistics(subset).histogram)


def _prediction(logits: Tensor, tokeniser: Tokeniser) -> PredictionEvidence:
    raw = _values(logits)
    probs = logits.softmax(dim=-1)
    top = tuple(_piece(tokeniser, item["id"]) for item in candidates(logits, probs, tokeniser, TOP_ITEMS))
    return PredictionEvidence(raw, _values(probs), top)


def _attention(plan: PreparedPrompt, weights: Tensor) -> AttentionEvidence:
    _finite(weights)
    length = len(plan.retained.ids)
    counts = tuple(range(1, length + 1)) if plan.source.architecture.use_causal_mask else None
    return AttentionEvidence(plan.view.layer, plan.view.head, tuple(map(tuple, weights.tolist())),
                             tuple(weights.double().sum(dim=1).tolist()), counts)


def _measure(model: GPT, plan: PreparedPrompt, check_stop: Callable[[], None]) -> EvidenceArm:
    p = plan.retained.position
    saved = {}
    blocks = []
    sites = {}
    view = plan.view
    check_stop()
    with ExitStack() as hooks, torch.inference_mode():
        def output(module, action):
            handle = module.register_forward_hook(lambda _module, _args, result: action(result))
            hooks.callback(handle.remove)

        def before(module, action):
            handle = module.register_forward_pre_hook(lambda _module, inputs: action(inputs[0]))
            hooks.callback(handle.remove)

        def read_vector(name, value):
            sites[name] = _vector(value[0, p])

        def norm(module, name):
            before(module, lambda value: read_vector(name + "_in", value))
            output(module, lambda value: read_vector(name + "_out", value))

        output(model.tok_emb, lambda value: saved.__setitem__("token", _values(value[0, p])))
        output(model.dropout, lambda value: saved.__setitem__("combined", _values(value[0, p])))
        if model.pos_emb is not None:
            output(model.pos_emb, lambda value: saved.__setitem__("position", _values(value[p])))
        for block in model.blocks:
            before(block, lambda _: check_stop())
        if isinstance(view, AttentionView):
            def capture_pattern(result):
                saved["attention"] = _attention(plan, result[1][0, view.head])

            output(model.blocks[view.layer].attn, capture_pattern)
        elif isinstance(view, ActivationView):
            for block in model.blocks:
                output(block, lambda result: blocks.append(_vector(result[0][0, p])))
            block = model.blocks[view.layer]
            if model.config.use_layer_norm:
                norm(block.ln_1, "attention_norm")
            if block.mlp is not None:
                if model.config.use_layer_norm:
                    norm(block.ln_2, "mlp_norm")
                output(block.mlp.fc, lambda value: sites.__setitem__("before_gelu", _vector(value[0, p], plan.features)))
                before(block.mlp.proj, lambda value: sites.__setitem__("after_gelu", _vector(value[0, p], plan.features)))
            before(model.ln_f, lambda value: saved.__setitem__("final_stream", _vector(value[0, p])))
            output(model.ln_f, lambda value: saved.__setitem__("projection_input", _vector(value[0, p])))
        operation = OperationReader(model, view, plan.retained, hooks) if isinstance(view, OperationView) else None
        logits, _ = model(torch.tensor([plan.retained.ids], dtype=torch.long, device="cpu"))
        check_stop()
        if isinstance(view, AttentionView):
            evidence = saved["attention"]
        elif isinstance(view, ActivationView):
            evidence = ActivationEvidence(view.layer, tuple(blocks), tuple(sites.items()),
                                          saved["final_stream"], saved["projection_input"])
        elif operation is not None:
            evidence = operation.finish(saved["token"], saved.get("position"), saved["combined"])
        else:
            evidence = _prediction(logits[0, p], plan.tokeniser)
        check_stop()
    return EvidenceArm(plan.source, EmbeddingEvidence(saved["token"], saved.get("position"), saved["combined"]), evidence)


def _candidate_comparison(arms: tuple[EvidenceArm, ...]):
    distributions = tuple(arm.evidence for arm in arms)
    if not all(isinstance(row, PredictionEvidence) for row in distributions):
        return None
    labels = {piece.id: piece for row in distributions for piece in row.top}
    ids = tuple(sorted(labels, key=lambda token: (
        -max(row.probabilities[token] for row in distributions),
        -max(row.logits[token] for row in distributions),
        token,
    )))

    def omitted(row):
        return math.fsum(value for token, value in enumerate(row.probabilities) if token not in labels)

    return {"ids": ids, "pieces": tuple(asdict(labels[token]) for token in ids),
            "primary_omitted_mass": omitted(distributions[0]),
            "comparison_omitted_mass": omitted(distributions[1]) if len(distributions) == 2 else None}


def _wire(arm: EvidenceArm):
    data = asdict(arm)
    if isinstance(arm.evidence, ActivationEvidence):
        data["evidence"]["sites"] = dict(data["evidence"]["sites"])
    return data


def _encode(result, limit: int, limit_label: str) -> bytes:
    raw = json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > limit:
        raise _limit(f"This result exceeds the {limit_label} response limit.")
    return raw


class PromptCalculation:
    """One immutable request and the bounded typed results of its authorised arms."""

    def __init__(self, request: ObservePrompt) -> None:
        self.request = request
        self._sources = tuple(source for source in (request.primary, request.comparison) if source is not None)
        self._prepared: list[PreparedPrompt] = []
        self._macs = 0

    @property
    def sources(self) -> tuple[Source, ...]:
        return tuple(source.source() for source in self._sources)

    def prepare(self, manifest: Manifest, frozen: ReadyTokeniser) -> PreparedPrompt:
        index = len(self._prepared)
        if index >= len(self._sources):
            raise _source_incomplete()
        expected = self._sources[index]
        if (manifest.run_id, manifest.step, manifest.revision) != (expected.run_id, expected.step, expected.expected_revision):
            raise _source_incomplete()
        check_model_limits(manifest)
        source = EvidenceSource(manifest.run_id, manifest.step, manifest.revision, manifest.format,
                                manifest.architecture, manifest.tokeniser)
        if index:
            primary = self._prepared[0]
            a, b = primary.source.tokeniser, source.tokeniser
            if (a.type, a.sha256) != (b.type, b.sha256) or not _same_build(primary.source.architecture, source.architecture):
                raise _problem("prompt_sources_incompatible", "These saves do not share the same build and frozen vocabulary.",
                               "Choose compatible saved steps or explicitly clear the comparison.", status=409)
            retained = primary.retained
        else:
            retained = _retained(self.request, frozen.tokeniser, source)
        if isinstance(self.request.view, OperationView):
            validate_operation(self.request.view, source.architecture, retained)
        features = _features(self.request.view, source.architecture)
        estimate = forward_macs(source.architecture, len(retained.ids))
        if self._macs + estimate > MAX_MACS:
            raise _limit("This observation exceeds 600 million estimated multiply-adds.")
        plan = PreparedPrompt(source, retained, frozen.tokeniser, self.request.view, features)
        self._prepared.append(plan)
        self._macs += estimate
        return plan

    def evaluate(self, model: GPT, plan: PreparedPrompt, check_stop: Callable[[], None]) -> EvidenceArm:
        return _measure(model, plan, check_stop)

    def finish(self, arms: tuple[EvidenceArm, ...]) -> bytes:
        if len(arms) != len(self._sources) or tuple(arm.source for arm in arms) != tuple(plan.source for plan in self._prepared):
            raise _source_incomplete()
        result = {"version": 1, "mode": "cpu_eval_uncached", "dtype": "float32",
                  "input": asdict(self._prepared[0].retained), "primary": _wire(arms[0]),
                  "comparison": _wire(arms[1]) if len(arms) == 2 else None,
                  "candidates": _candidate_comparison(arms)}
        return _encode(result, MAX_OBSERVATION_BYTES, "1 MiB")
