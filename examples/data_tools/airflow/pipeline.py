"""The lab's training pipeline as four plain Python tasks and the order they depend on.

Build a dataset, fit a tokeniser, train a Tiny model, evaluate it on held-back text.
Each task is an ordinary function. It takes the small results of the tasks before it
(paths and numbers, never large data), reads and writes files in one work folder, and
returns a small dictionary for the tasks after it. That is the shape an orchestrator
such as Apache Airflow expects: in `dags/modellab_pipeline.py` the same four functions
become Airflow tasks, and Airflow passes each return value to the next task.

Nothing here imports Airflow, so the pipeline runs and is tested without it. The tasks
call the lab's own code: its sample text, its character tokeniser, its GPT with the Tiny
preset's shape, its batch cutting, optimiser, training step and loss estimate.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "server") not in sys.path:
    sys.path.insert(0, str(REPO / "server"))  # The lab's own package, from this checkout.

import torch  # noqa: E402

from modellab.model.gpt import GPT, PRESETS, GPTConfig  # noqa: E402
from modellab.tokenisers.char import CharTokeniser  # noqa: E402
from modellab.training.loop import estimate_loss, get_batch, make_optimiser, training_step  # noqa: E402

HELD_BACK = 0.1  # The last tenth of the text is never trained on.
SEED = 24
BATCH_SIZE = 8
LEARNING_RATE = 3e-3  # The lab's learning rate for the Tiny preset (server/modellab/kinds/gpt_kind.py).
GRAD_CLIP = 1.0
SAMPLE_PATH = REPO / "server" / "modellab" / "datasets" / "sample.txt"  # The lab's built-in sample text.


def build_dataset(work: str, text: str | None = None) -> dict:
    """Task 1: write the text's training part and its held-back part into the work folder."""
    text = SAMPLE_PATH.read_text(encoding="utf-8") if text is None else text
    cut = int(len(text) * (1 - HELD_BACK))
    folder = Path(work) / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.txt").write_text(text[:cut], encoding="utf-8")
    (folder / "held_back.txt").write_text(text[cut:], encoding="utf-8")
    return {"train": str(folder / "train.txt"), "held_back": str(folder / "held_back.txt"),
            "train_characters": cut, "held_back_characters": len(text) - cut}


def fit_tokeniser(dataset: dict) -> dict:
    """Task 2: fit the lab's character tokeniser on the training part only, and save it."""
    tokeniser = CharTokeniser.train(Path(dataset["train"]).read_text(encoding="utf-8"))
    path = Path(dataset["train"]).parent.parent / "tokeniser.json"
    path.write_text(json.dumps({"type": "char", "chars": tokeniser.chars}, ensure_ascii=False), encoding="utf-8")
    return {"tokeniser": str(path), "vocab_size": tokeniser.vocab_size}


def _load(tokeniser: dict) -> CharTokeniser:
    return CharTokeniser(json.loads(Path(tokeniser["tokeniser"]).read_text(encoding="utf-8"))["chars"])


def _ids(path: str, tokeniser: CharTokeniser) -> torch.Tensor:
    return torch.tensor(tokeniser.encode(Path(path).read_text(encoding="utf-8")), dtype=torch.long)


def _config(vocab_size: int, block_size: int) -> GPTConfig:
    return GPTConfig(vocab_size=vocab_size, **{**PRESETS["tiny"], "block_size": block_size})


def train_tiny(dataset: dict, tokeniser: dict, steps: int = 40, block_size: int = PRESETS["tiny"]["block_size"]) -> dict:
    """Task 3: train a GPT with the Tiny preset's shape on the training part, on the CPU, and save it."""
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    chars = _load(tokeniser)
    ids = _ids(dataset["train"], chars)
    model = GPT(_config(chars.vocab_size, block_size))
    optimiser = make_optimiser(model, learning_rate=LEARNING_RATE, weight_decay=0.1)
    losses = []
    for _ in range(steps):
        inputs, targets = get_batch(ids, BATCH_SIZE, block_size, generator)  # (B, T) each
        loss, _ = training_step(model, optimiser, inputs, targets, LEARNING_RATE, GRAD_CLIP)
        losses.append(loss)
    path = Path(tokeniser["tokeniser"]).parent / "model.pt"
    torch.save({"state": model.state_dict(), "block_size": block_size, "vocab_size": chars.vocab_size}, path)
    return {"model": str(path), "steps": steps, "first_loss": losses[0], "last_loss": losses[-1]}


def evaluate(dataset: dict, tokeniser: dict, model: dict) -> dict:
    """Task 4: the trained model's average loss on the held-back text and on the training text."""
    chars = _load(tokeniser)
    saved = torch.load(model["model"], weights_only=True)
    gpt = GPT(_config(saved["vocab_size"], saved["block_size"]))
    gpt.load_state_dict(saved["state"])
    out = {}
    for split in ("train", "held_back"):
        ids = _ids(dataset[split], chars)
        out[f"{split}_loss"] = estimate_loss(gpt, ids, BATCH_SIZE, saved["block_size"], SEED, "cpu")
    return out


# The pipeline's graph: each task and the tasks whose results it needs. No task needs a
# task after it, so there is no cycle: a directed acyclic graph, which Airflow calls a Dag.
TASKS = {"build_dataset": build_dataset, "fit_tokeniser": fit_tokeniser, "train_tiny": train_tiny, "evaluate": evaluate}
UPSTREAM = {
    "build_dataset": [],
    "fit_tokeniser": ["build_dataset"],
    "train_tiny": ["build_dataset", "fit_tokeniser"],
    "evaluate": ["build_dataset", "fit_tokeniser", "train_tiny"],
}
