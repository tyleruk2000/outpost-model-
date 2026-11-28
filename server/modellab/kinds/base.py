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
from typing import Protocol, TypedDict

from torch import Tensor

from modellab.errors import LabError
from modellab.model.edits import Ablation
from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.training.runs import RunInfo, RunStore

# The optional views a kind may offer, and what each is, as a refusal names it.
# Surprise, components, neurons and the timeline go through the adapter, so any kind
# can offer them; the walkthrough and one step follow the lines of the hand-written
# GPT, so only it offers those.
ABILITIES: dict[str, str] = {
    "surprise": "how surprised the model is by each token of a text",
    "components": "which part of the model produced an answer, and switching parts off",
    "neurons": "what the MLP neurons respond to",
    "timeline": "how the model changed over its run",
    "walkthrough": "the walkthrough of one token through the code",
    "one_step": "one training step in slow motion",
}


@dataclass
class TrainContext:
    """Everything a kind's `train` needs, built by the training worker for one run.

    `tokeniser`, `train_ids` and `val_ids` are the lab tokeniser and dataset splits
    named in the run's config. They are None for a kind that brings its own
    tokeniser and data, which it finds from `run.config` and `data_dir` itself.
    """

    run: RunInfo
    store: RunStore
    data_dir: Path  # the lab's data directory, for a kind that loads its own inputs
    tokeniser: Tokeniser | None
    train_ids: Tensor | None  # (N_train,): the training split, as token ids
    val_ids: Tensor | None  # (N_val,): the validation split, as token ids
    device: str  # where to compute: "cpu", "mps" or "cuda"
    report: Callable[[dict], None]  # writes the row to metrics.jsonl and publishes it on the bus
    wait_if_paused: Callable[[], None]  # returns at once, or when a paused run is resumed
    should_stop: Callable[[], bool]  # true once the person has asked the run to stop
    resume_step: int | None  # the checkpoint to carry on from, or None to start afresh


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
        (L, T, C), `"final_scale"` and `"final_bias_logits"` (V,). See the GPT's for
        the final scale."""
        ...

    def mlp_activations(self, ids: list[int]) -> Tensor:
        """Every MLP neuron's activation for `ids`, after GELU: (L, T, 4C)."""
        ...


def require_ability(adapter: ModelAdapter, name: str) -> ModelAdapter:
    """`adapter` itself if its model offers the ability `name`; otherwise raise
    `ability_unavailable`, saying what the view is and that this model cannot offer it.

    An adapter whose `describe()` lists no abilities (one written before they existed)
    offers none.
    """
    arch = adapter.describe()
    if name not in arch.get("abilities", []):
        what = ABILITIES.get(name, name)
        raise LabError(
            "ability_unavailable",
            f"This {arch['kind']} model cannot show {what}.",
            "Open a model that offers this view.",
        )
    return adapter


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

        A field of type "switch" (true or false) has `removes`, `group`, `look_for`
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
