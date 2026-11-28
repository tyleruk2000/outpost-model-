"""What a model kind is, and what it is given to train with.

A model kind is one sort of model the lab can train: the scratch GPT is the first.
Runs, checkpoints, datasets, tokenisers, live events and the Train screen are shared
by every kind; a kind supplies its settings form, its training loop and a way to load
what it trained. A second kind can be added without changing the first.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

from torch import Tensor

from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.training.runs import RunInfo, RunStore


@dataclass
class TrainContext:
    """Everything a kind's `train` needs, built by the training worker for one run."""

    run: RunInfo
    store: RunStore
    tokeniser: Tokeniser
    train_ids: Tensor  # (N_train,): the training split, as token ids
    val_ids: Tensor  # (N_val,): the validation split, as token ids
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

    Every tensor an adapter returns is on the CPU, detached from autograd, and has no
    batch dimension: one prompt in, one set of answers out. T is the prompt's length,
    C the model's width, H its head count and V its vocabulary size.
    """

    tokeniser: Tokeniser  # tokenises and detokenises for this model

    def describe(self) -> ArchInfo:
        """The model's kind, depth, width, context, vocabulary and parameter count."""
        ...

    def forward(self, ids: list[int], want: set[str]) -> dict:
        """Run one forward pass over `ids` and return what was asked for.

        Always `"logits"` (T, V). On request: `"tok_emb"` (T, C) and `"pos_emb"`
        (T, C), the token and position embeddings; `"attn"`, one (H, T, T) attention
        pattern per layer; `"resid"`, the residual stream (T, C) after the embeddings
        and after each layer.
        """
        ...

    def embedding_table(self) -> Tensor:
        """The token embedding table (V, C): one row per token id."""
        ...

    def unembed(self, resid: Tensor) -> Tensor:
        """The final norm and output projection: residual vectors (..., C) to scores (..., V)."""
        ...

    def generate(self, ids: list[int], **options) -> Iterator[GenStep]:
        """Continue `ids` one token at a time, with the options of `sampling.generate`."""
        ...


class ModelKind(Protocol):
    """One sort of model the lab can train: its settings, its training loop and its loader."""

    id: str  # stored with each run, to find the kind again
    name: str  # as shown to a person
    capabilities: list[str]  # what a trained model can do, such as "generate"
    explore_panels: list[str]  # which Explore panels apply to it

    def settings(self) -> dict:
        """The settings form: `{"presets": {...}, "fields": [{"name", "label", "type",
        "default", "min", "max", "help", "too_low", "too_high"}]}`."""
        ...

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        """Raise a `LabError` if a run with `config` could not train on splits of these sizes."""
        ...

    def train(self, ctx: TrainContext) -> None:
        """Train `ctx.run`, reporting as it goes, until it finishes or is asked to stop."""
        ...

    def load(self, checkpoint: Path, tokeniser: Tokeniser, device: str) -> ModelAdapter:
        """Load a saved checkpoint as an adapter, ready for Explore and Chat."""
        ...
