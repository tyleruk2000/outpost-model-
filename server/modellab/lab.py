"""Use a model trained in the lab from your own Python, outside the app.

Start Python in the repository's `server` folder (`uv run python`, or a notebook
there) and open the lab's data directory. A run is loaded on the CPU with its own
tokeniser, and its forward pass gives the logits and a `Capture` of what happened
inside: embeddings, every attention pattern and the residual stream after each block.

    from modellab.lab import open_lab

    lab = open_lab()                      # MODELLAB_DATA, or the repository's data folder
    run = lab.runs()[0]                   # the newest run
    model = lab.load(run.id)              # its latest checkpoint; step=... for another
    ids = model.encode("To be, or not")
    logits, capture = model.forward(ids)  # logits (1, T, V)
    next_id = int(logits[0, -1].argmax())
    print(model.decode([next_id]))        # the model's best guess at the next token
    print(capture.attn[0][0, 0])          # layer 0, head 0: (T, T)

Importing this module starts no server, no thread and no process, and reads nothing:
the data directory is read only when runs are listed or loaded.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from modellab.config import default_data_dir
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.model.gpt import GPT, Capture, GPTConfig
from modellab.tokenisers.base import Tokeniser
from modellab.training.runs import RunInfo, RunStore

# Everything here runs on the CPU, as Explore does, so it gives the numbers Explore shows.
DEVICE = "cpu"


@dataclass
class Loaded:
    """One checkpoint (or snapshot) of a GPT run, on the CPU and in evaluation mode.

    `model` is shared with the lab's memory of loaded checkpoints: do not modify it in
    place; use `copy.deepcopy(loaded.model)` to experiment.
    """

    run: RunInfo
    step: int  # the step loaded: the one asked for, or the latest
    # The hand-written model in `model/gpt.py`. It is the same object the lab keeps in
    # its memory of loaded checkpoints, so loading this step again returns it as it is:
    # do not change its weights in place; experiment on `copy.deepcopy(loaded.model)`.
    model: GPT
    tokeniser: Tokeniser
    adapter: GPTAdapter  # what Explore and Chat use: `components`, `mlp_activations`...

    @property
    def config(self) -> GPTConfig:
        """The model's shape and switches: `n_layer`, `n_head`, `n_embd`, `vocab_size`..."""
        return self.model.config

    def encode(self, text: str) -> list[int]:
        """`text` as the model's token ids."""
        return self.tokeniser.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Token `ids` back to text."""
        return self.tokeniser.decode(ids)

    def forward(self, ids: list[int] | Tensor, capture: bool = True) -> tuple[Tensor, Capture | None]:
        """Run `ids` through the model, with no gradients.

        `ids` is a list of T token ids, or a (B, T) tensor of them. Returns the logits
        (B, T, V) and, with `capture`, the filled `Capture` (else None), with every
        tensor as the model gives it, batch dimension included.
        """
        idx = torch.as_tensor(ids, dtype=torch.long)
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)  # (1, T): a batch of one
        recorded = Capture() if capture else None
        with torch.no_grad():
            logits, _ = self.model(idx, capture=recorded)  # (B, T, V)
        return logits, recorded


class Lab:
    """The runs in one data directory."""

    def __init__(self, data_dir: Path):
        """Open `data_dir`; nothing is read until runs are listed or loaded."""
        self.data_dir = Path(data_dir)

    def runs(self) -> list[RunInfo]:
        """Every run, newest first."""
        return RunStore(self.data_dir).list()

    def load(self, run_id: str, step: int | None = None) -> Loaded:
        """The checkpoint or snapshot of `run_id` at `step` (the latest if None), on the CPU.

        Raises `run_not_found` or `checkpoint_not_found`, and `not_a_gpt` for a run of
        another kind of model.
        """

        run = RunStore(self.data_dir).get(run_id, measure=False)
        # The latest step is fixed first, so the step reported is the one loaded even
        # if a training run saves another meanwhile.
        if step is None and run.steps_available:
            step = run.steps_available[-1]
        adapter = registry.load_adapter(self.data_dir, run_id, step, device=DEVICE)
        if not isinstance(adapter, GPTAdapter):
            raise LabError(
                "not_a_gpt",
                f"The run {run_id} is a {registry.get(run.kind).name} model, not the lab's own GPT.",
                "Load a run of the GPT kind.",
            )
        return Loaded(run=run, step=step, model=adapter.model, tokeniser=adapter.tokeniser, adapter=adapter)


def open_lab(data_dir: Path | str | None = None) -> Lab:
    """The lab's runs in `data_dir`, or by default in `MODELLAB_DATA` (if set) or the
    repository's `data` folder: the same place the app keeps them."""
    # Registered here rather than on import; registering again only replaces the entry.
    if not any(kind.id == "gpt" for kind in registry.all()):
        registry.register_builtin()
    return Lab(Path(data_dir) if data_dir is not None else default_data_dir())
