"""What a model kind is, and what it is given to train with.

A model kind is one sort of model the lab can train: the scratch GPT is the first.
Runs, checkpoints, datasets, tokenisers, live events and the Train screen are shared
by every kind; a kind supplies its settings form, its training loop and a way to load
what it trained. A second kind can be added without changing the first.

A kind may use the lab's datasets and tokenisers (the GPT does) or bring its own (an
open model comes with its own tokeniser); it may generate text, or only embed it.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from torch import Tensor

from modellab.errors import LabError
from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.training.runs import RunInfo, RunStore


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
        """The model's kind, depth, width, context, vocabulary and parameter count."""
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


class ModelKind(Protocol):
    """One sort of model the lab can train: its settings, its training loop and its loader."""

    id: str  # stored with each run, to find the kind again
    name: str  # as shown to a person
    capabilities: list[str]  # what a trained model can do, such as "generate"
    explore_panels: list[str]  # which Explore panels apply to it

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
