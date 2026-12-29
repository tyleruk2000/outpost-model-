"""What a model kind is, and what it is given to train with.

A model kind is one sort of model the lab can train: the scratch GPT is the first.
Runs, checkpoints, datasets, tokenisers, live events and the Train screen are shared
by every kind; a kind supplies its settings form, its training loop and a way to load
what it trained. A second kind can be added without changing the first.

A kind may use the lab's datasets and tokenisers (the GPT does) or bring its own (an
open model comes with its own tokeniser); it may generate text, or only embed it.

Beyond the panels every kind can fill, a kind lists the optional views it can offer
(its *abilities*, from `ABILITIES`), and each loaded model says which of them its own
build allows: a GPT built without MLPs has no neurons to show.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, overload

from torch import Tensor

from modellab.datasets.shards import TokenSource
from modellab.errors import LabError
from modellab.model.edits import Ablation
from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.training.runs import RunInfo, RunStore

if TYPE_CHECKING:
    from modellab.model.encoder import EncoderOutput
    from modellab.training.embedding import EmbeddingTrainingState
    from modellab.training.embedding_input import EmbeddingInputs
    from modellab.training.loop import GPTTrainingState
    from modellab.training.minilm_input import MiniLMInputs
    from modellab.training.minilm_loop import MiniLMTraining
    from modellab.tuning.chat_run import ChatInputs, ChatRunService
    from threading import Event
    from modellab.tiny.journal import Operation

# The optional views a kind may offer, and what each is, as a refusal names it.
# Surprise, components, neurons and the timeline go through the adapter, so any kind
# can offer them; the walkthrough and one step follow the lines of the hand-written
# GPT, so only it offers those.
ABILITIES: dict[str, str] = {
    "surprise": "how surprised the model is by each token of a text",
    "components": "how much each part of the model added to an answer, or what happens when parts are switched off",
    "neurons": "what the MLP neurons respond to",
    "timeline": "how the model changed over its run",
    "walkthrough": "the walkthrough of one token through the code",
    "one_step": "one training step in slow motion",
}


@dataclass
class TrainContext:
    """Everything a kind's `train` needs, built by the training worker for one run.

    `tokeniser`, `train_ids` and `val_ids` are the lab tokeniser and dataset splits
    named in the run's config, each split's ids a `datasets.shards.TokenSource`
    reading them from their shards (or, in tests, a tensor: both slice the same way).
    They are None for a kind that brings its own tokeniser and data, which it finds
    from `run.config` and `data_dir` itself.
    """

    run: RunInfo
    store: RunStore
    data_dir: Path  # the lab's data directory, for a kind that loads its own inputs
    tokeniser: Tokeniser | None
    train_ids: Tensor | TokenSource | None  # (N_train,): the training split, as token ids
    val_ids: Tensor | TokenSource | None  # (N_val,): the validation split, as token ids
    device: str  # where to compute: "cpu", "mps" or "cuda"
    report: Callable[[dict], None]  # writes the row to metrics.jsonl and publishes it on the bus
    wait_if_paused: Callable[[], None]  # returns at once, or when a paused run is resumed
    should_stop: Callable[[], bool]  # true once the person has asked the run to stop
    resume_step: int | None  # the checkpoint to carry on from, or None to start afresh
    report_phases: Callable[[dict], None] | None = None  # hardware.jsonl, apart from training metrics
    token_location_name: str = "Lab data folder"
    tokeniser_bytes: bytes | None = None
    input_evidence: dict | None = None
    # Consumed once by the fresh context the worker creates for this launch.
    _worker_prepared_inputs: bool = False
    _restored_gpt: "GPTTrainingState | None" = None
    embedding_inputs: "EmbeddingInputs | None" = None
    _restored_embedding: "EmbeddingTrainingState | None" = None
    minilm_inputs: "MiniLMInputs | None" = None
    _restored_minilm: "MiniLMTraining | None" = None
    _minilm_force_stop: "Event | None" = None
    pause_health: Callable[[], None] | None = None
    chat_inputs: "ChatInputs | None" = None
    chat_service: "ChatRunService | None" = None
    _chat_force_stop: "Event | None" = None
    tiny_operation: "Operation | None" = None
    tiny_boundary_reached: bool = False
    gpt2_inputs: object | None = None
    _restored_gpt2: object | None = None
    gpt2_service: object | None = None
    gpt2_lease: object | None = None
    _gpt2_force_stop: "Event | None" = None


class WeightsBacking(TypedDict):
    """Where a loaded GPT's weights are read from (`GPTAdapter.weights_backing`)."""

    mapped: bool
    reason: str | None
    file_bytes: int


class ArchInfo(TypedDict):
    """A trained model's shape, as Explore shows it."""

    kind: str  # the id of the model kind
    n_layer: int
    n_head: int  # H
    n_embd: int  # C
    block_size: int  # the longest sequence the model can read at once
    vocab_size: int  # V
    parameters: int  # how many numbers the model learnt
    # The optional views (`ABILITIES`) this model offers: its kind's, less any its
    # build rules out.
    abilities: list[str]
    # Each of the kind's abilities this model does not offer, with why, as a full
    # sentence to show where the view would be.
    unavailable: dict[str, str]
    # Whether each block has an MLP (a GPT can be built without), so what can be
    # switched off or attributed is read from here, not guessed from `unavailable`.
    has_mlp: bool
    has_causal_mask: NotRequired[bool]
    has_position_embeddings: NotRequired[bool]
    mlp_width: NotRequired[int]  # neurons per layer when this kind reports a common width
    # For a GPT opened by Explore and Chat: whether its weights are read from the saved
    # step file (`mapped`), and if not why (`reason`, a sentence), and the file's size in
    # bytes (`file_bytes`). See `kinds/mapped_weights.py`.
    weights_backing: NotRequired[WeightsBacking]


class ModelAdapter(Protocol):
    """How Explore and Chat talk to a trained model, whatever kind it is.

    Every adapter can describe itself, tokenise, run a forward pass and show its
    embedding table. One that can also write text is a `GeneratingAdapter`.

    Every tensor an adapter returns is on the CPU, detached from autograd, and has no
    batch dimension: one prompt in, one set of answers out. T is the prompt's length,
    C the model's width, H its head count and V its vocabulary size.
    """

    tokeniser: Tokeniser  # tokenises and detokenises for this model, whoever made it

    def describe(self) -> ArchInfo:
        """The model's kind, depth, width, context, vocabulary, parameter count and abilities."""
        ...

    def forward(self, ids: list[int], want: set[str]) -> dict:
        """Run one forward pass over `ids` and return what was asked for.

        `"logits"` (T, V), always for a `GeneratingAdapter`; a model that does not
        predict tokens may leave it out. On request: `"tok_emb"` (T, C) and
        `"pos_emb"` (T, C), the token and position embeddings; `"attn"`, one
        (H, T, T) attention pattern per layer; `"resid"`, the residual stream (T, C)
        after the embeddings and after each layer.
        """
        ...

    def embedding_table(self) -> Tensor:
        """The token embedding table (V, C): one row per token id."""
        ...


class EmbeddingAdapter(ModelAdapter, Protocol):
    """An adapter that embeds new text in its saved encoder's vector space."""

    def embed(self, text: str, *, trace: bool = False) -> "EncoderOutput":
        """Return the pooled vector and its validity, optionally with a measured trace."""
        ...


class GeneratingAdapter(ModelAdapter, Protocol):
    """An adapter for a model that predicts the next token, so it can write text.

    A kind whose `capabilities` include "generate" must return one from `load`. Its
    `forward` always returns `"logits"`.
    """

    def unembed(self, resid: Tensor) -> Tensor:
        """The final norm and output projection: residual vectors (..., C) to scores (..., V)."""
        ...

    def generate(self, ids: list[int], **options) -> Iterator[GenStep]:
        """Continue `ids` one token at a time, with the options of `sampling.generate`."""
        ...


class BatchingAdapter(ModelAdapter, Protocol):
    """An adapter that can also read several prompts in one call: optional, for
    speed, and each method on its own. Surprise reads a long text's windows a batch at
    a time with `forward_logits_batch`, and the neuron index its sample of the training
    text with `mlp_activations_batch`; each falls back to one window at a time for an
    adapter without the method."""

    def forward_logits_batch(self, batch: list[list[int]]) -> list[Tensor]:
        """The logits (T_i, V) of each prompt in `batch`, as `forward(ids, set())`
        would give them one at a time."""
        ...

    def mlp_activations_batch(self, batch: Tensor) -> Tensor:
        """`mlp_activations` of each row of `batch` (B, T), prompts of one length,
        together: (B, L, T, 4C)."""
        ...


def require_generating(adapter: ModelAdapter) -> GeneratingAdapter:
    """`adapter` itself if it can generate; otherwise raise `not_a_generator`.

    For routes that need next-token scores or text (the logit lens, Chat).
    """
    if not (callable(getattr(adapter, "generate", None)) and callable(getattr(adapter, "unembed", None))):
        raise LabError(
            "not_a_generator",
            f"This {adapter.describe()['kind']} model does not predict the next token, so it cannot write text.",
            "Open a model of a kind that can generate text.",
        )
    return adapter  # type: ignore[return-value]


class ComponentAdapter(GeneratingAdapter, Protocol):
    """A generating adapter that can split its answer into the parts that produced it
    (the "components" ability) and show its MLP activations ("neurons").

    L is the number of layers. A component is the token and position embeddings, one
    attention head, one layer's attention bias, or one MLP.
    """

    def forward(self, ids: list[int], want: set[str], ablation: Ablation | None = None) -> dict:
        """As `ModelAdapter.forward`, with the components `ablation` names switched off
        (`{"components": [{"kind", "layer", "head"}], "mode"}`, see `model/edits.py`).
        Raises `bad_ablation` for one the model cannot apply."""
        ...

    def generate(self, ids: list[int], ablation: Ablation | None = None, **options) -> Iterator[GenStep]:
        """As `GeneratingAdapter.generate`, from the model with `ablation` switched off."""
        ...

    def components(self, ids: list[int]) -> dict:
        """Each component's own addition to the residual stream for `ids`, so that
        `embed + heads.sum((0, 1)) + attn_bias.sum(0) + mlps.sum(0)` is the final stream:
        `"embed"` (T, C), `"heads"` (L, H, T, C), `"attn_bias"` (L, T, C), `"mlps"`
        (L, T, C), `"final_scale"`, `"final_bias_logits"` (V,) and `"unembedding"`
        (V, C), the output projection's weight. See the GPT's for the final scale."""
        ...

    def mlp_activations(self, ids: list[int]) -> Tensor:
        """Every MLP neuron's activation for `ids`, after GELU: (L, T, 4C)."""
        ...

    def neuron_readout(self, layer: int) -> dict:
        """What one layer's neurons write and how it is read out as scores:
        `"output_weights"` (C, 4C), the MLP's output projection (neuron n writes its
        activation times column n into the stream); `"norm_weight"` (C,) and
        `"mean_removed"`, the final norm's weight and whether it takes away the mean
        (weight 1 and False for a model without one); `"unembedding"` (V, C).
        Optional `"direct_path"` says whether the output can reach the final stream
        along a direct additive path."""
        ...


# What an adapter must have, besides listing the ability, for each ability that needs
# more than `ModelAdapter` and `GeneratingAdapter` give.
_ABILITY_NEEDS: dict[str, list[str]] = {
    "components": ["components", "forward_ablation"],
    "neurons": ["mlp_activations", "neuron_readout"],
}


def _has(adapter: ModelAdapter, need: str) -> bool:
    """Whether `adapter` has the method `need`, or a `forward` that takes an `ablation`."""
    if need == "forward_ablation":
        import inspect  # only needed here

        try:
            return "ablation" in inspect.signature(adapter.forward).parameters
        except (TypeError, ValueError):
            return False
    return callable(getattr(adapter, need, None))


def _kind_name(kind_id: str) -> str:
    """The kind's name as a person sees it, or its id if it is not registered."""
    from modellab.kinds import registry  # imported here: the registry imports this file

    try:
        return registry.get(kind_id).name
    except LabError:
        return kind_id


@overload
def require_ability(adapter: ModelAdapter, name: Literal["components", "neurons"]) -> ComponentAdapter: ...
@overload
def require_ability(adapter: ModelAdapter, name: str) -> ModelAdapter: ...
def require_ability(adapter: ModelAdapter, name: str) -> ModelAdapter:
    """`adapter` itself if its model offers the ability `name` and has what it needs
    (for `components` and `neurons`, a `ComponentAdapter`); otherwise raise
    `ability_unavailable`.

    The message is the model's own reason when it gives one (`describe()["unavailable"]`),
    else a plain sentence naming the kind; the hint says which models offer the view.
    An adapter whose `describe()` lists no abilities (one written before they existed)
    offers none.
    """
    from modellab.kinds import registry  # imported here: the registry imports this file

    arch = adapter.describe()
    listed = name in arch.get("abilities", [])
    if listed and all(_has(adapter, need) for need in _ABILITY_NEEDS.get(name, [])):
        return adapter
    kind = _kind_name(arch["kind"])
    what = ABILITIES.get(name, name)
    reason = arch.get("unavailable", {}).get(name)
    if reason is None:
        reason = f"Models of kind “{kind}” cannot show {what}."
    offering = [other.name for other in registry.all() if name in getattr(other, "abilities", [])]
    hint = (
        f"Open a model that offers this view. Kinds that can offer it include {', '.join(offering)}."
        if offering
        else "No kind of model in this lab offers this view yet."
    )
    raise LabError("ability_unavailable", reason, hint)


class ModelKind(Protocol):
    """One sort of model the lab can train: its settings, its training loop and its loader."""

    id: str  # stored with each run, to find the kind again
    name: str  # as shown to a person
    capabilities: list[str]  # what a trained model can do, such as "generate"
    explore_panels: list[str]  # which Explore panels apply to it
    # The optional views (`ABILITIES`) the kind can offer at best; a loaded model's
    # `describe()` lists the ones its own build allows.
    abilities: list[str]

    def settings(self) -> dict:
        """The settings form: `{"presets": {...}, "fields": [{"name", "label", "type",
        "default", "min", "max", "help", "too_low", "too_high"}]}`.

        A switch that removes a model part has `removes`, `group`, `look_for`
        and `why` in place of `too_low` and `too_high`; see the GPT's break-it switches."""
        ...

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        """Raise a `LabError` if a run with `config` could not train on splits of these sizes."""
        ...

    def train(self, ctx: TrainContext) -> None:
        """Train `ctx.run`, reporting as it goes, until it finishes or is asked to stop."""
        ...

    def load(self, run: RunInfo, checkpoint: Path, data_dir: Path, device: str) -> ModelAdapter:
        """Load `run`'s saved `checkpoint` onto `device` as an adapter for Explore and Chat.

        The kind finds its own tokeniser (the lab's, from `run.config`, or its own),
        and returns a `GeneratingAdapter` if its capabilities include "generate".
        """
        ...
