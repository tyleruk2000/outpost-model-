"""What a model kind is, and what it is given to train with.

A model kind is one sort of model the lab can train: the scratch GPT is the first.
Runs, checkpoints, datasets, tokenisers, live events and the Train screen are shared
by every kind; a kind supplies its settings form, its training loop and a way to load
what it trained. A second kind can be added without changing the first.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from torch import Tensor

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


class ModelAdapter(Protocol):
    """How Explore and Chat talk to a trained model, whatever kind it is.

    Its methods (tokenise and detokenise, describe the architecture, a forward pass
    that can return embeddings, attention and residual streams, the embedding table,
    the final norm and output projection, and generation) are defined with the first
    kind's adapter.
    """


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
