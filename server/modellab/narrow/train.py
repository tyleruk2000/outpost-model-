"""The GPT arm's trainer: the lab's GPT, trained from nothing on `slip>word.` lines, the loss on the answer only.

Each line is the typed word, `>`, the answer and `.` (`examples.line`). The model is given
the line up to `>` and writes until `.`, so the loss is the mean cross-entropy over the
answer's characters and the closing `.` (the design's call: as `distil/train.py` counts
only its answer position); the typed word's own characters carry no loss, so the model is
not trained to write slips.

Reused, not written again: the GPT and its presets (`model/gpt.py`), the character
tokeniser with the distillation lesson's alphabet of 43 characters and the padding id 0
(so Tiny has 107,008 parameters), AdamW with decay on the matrices only and one clipped
update (`training/loop.py`'s `make_optimiser`, `update_weights`), the warm-up and cosine
schedule (`training/schedule.py`'s `lr_at`), and the Train form's Tiny defaults
(`thinking/steps.py`'s `train_settings`). Lines are padded at the end with id 0; the causal
mask means a position never reads the ones after it.

**Seed n** fixes the starting weights (built under the lab's lock on a fork of PyTorch's
generator, as `distil/train.py` does) and the order of the batches. On the CPU the same
seed gives the same result with the same number of threads (the record keeps the count).

**Bounds**: at most `MAX_STEPS` updates and `max_seconds` of wall time a seed (then it
stops with the reason); a line must fit the model's positions.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.distil import task as distil_task
from modellab.model.gpt import GPT, GPTConfig
from modellab.thinking.steps import train_settings as tiny_settings
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import GLOBAL_RNG_LOCK, make_optimiser, update_weights
from modellab.training.schedule import lr_at

from .examples import SEPARATOR

PAD = 0
IGNORE = -100
ALPHABET = distil_task.ALPHABET
TOKENISER = CharTokeniser(list(ALPHABET))
VOCAB_SIZE = TOKENISER.vocab_size
CHECK_EVERY = 250  # the curve's loss and development rate, every this many updates
LOSS_WINDOW = 50
MAX_STEPS = 8_000
# A seed's time limit, set from measured runs. Phase 2 (tests/fixtures/narrow/development.json,
# 28 December 2026, 8 threads, load average 12 to 50 on 12 cores, checks included): 2,000 updates
# took 74 to 127 s and 8,000 took 156 to 310 s. The slowest rate this repository records for the
# same model is the distillation lesson's, 398 s for 2,000 updates on 4 threads at load 54 to 57
# (0.2 s an update), which gives about 1,590 s for the largest run allowed (8,000 updates); the
# limit is above that.
MAX_SECONDS = 30 * 60


class Stopped(Exception):
    """Raised by a `check_stop` callable to end training between updates."""


def settings(**overrides) -> dict:
    """The Train form's Tiny defaults (batch 32, learning rate 0.003, warm-up 50, decay 0.1, clipping 1.0,
    dropout 0), with `overrides` applied and `steps` (default 2,000)."""
    chosen = tiny_settings()
    unknown = set(overrides) - set(chosen) - {"steps"}
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    chosen.update(overrides)
    chosen.setdefault("steps", 2000)
    return chosen


def encode(text: str) -> list[int]:
    return TOKENISER.encode(text)


def batch(lines: list[str]) -> tuple[Tensor, Tensor]:
    """Inputs (B, T) and targets (B, T): each line's ids but the last, and the next ids, with every target before
    the answer (up to and including the typed word's last character) set to `IGNORE`."""
    encoded = [encode(text) for text in lines]
    width = max(len(ids) for ids in encoded) - 1
    idx = torch.full((len(lines), width), PAD, dtype=torch.long)
    targets = torch.full((len(lines), width), IGNORE, dtype=torch.long)
    for row, (text, ids) in enumerate(zip(lines, encoded)):
        sep = text.index(SEPARATOR)
        idx[row, :len(ids) - 1] = torch.tensor(ids[:-1], dtype=torch.long)
        # Position t predicts id t + 1; the answer starts after ">", which is at `sep`.
        targets[row, sep:len(ids) - 1] = torch.tensor(ids[sep + 1:], dtype=torch.long)
    return idx, targets


def loss_of(model: GPT, idx: Tensor, targets: Tensor) -> Tensor:
    """The mean cross-entropy over the answer characters and the closing "." of the batch."""
    logits, _ = model(idx)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE)


def make_model(chosen: dict, seed: int) -> GPT:
    """A model with the starting weights `seed` gives, built on a fork of PyTorch's generator under the lab's lock."""
    shape = {key: chosen[key] for key in ("n_layer", "n_head", "n_embd", "block_size")}
    with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GPT(GPTConfig(vocab_size=VOCAB_SIZE, dropout=chosen["dropout"], **shape))


def parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@dataclass
class Trained:
    """A trained model with its seed and settings, its curve, time taken, updates done and how it ended."""

    model: GPT
    seed: int
    settings: dict
    curve: list = field(default_factory=list)
    seconds: float = 0.0
    steps_done: int = 0
    ended: str = "complete"  # or "stopped", "time limit"
    threads: int = 0

    def record(self) -> dict:
        return {"seed": self.seed, "settings": self.settings, "curve": self.curve, "seconds": round(self.seconds, 2),
                "steps_done": self.steps_done, "ended": self.ended, "threads": self.threads,
                "parameters": parameters(self.model), "weight_bytes": parameters(self.model) * 4}


def train(lines: list[str], seed: int, chosen: dict, *, check: Callable[[GPT], dict] | None = None,
          check_stop: Callable[[], None] = lambda: None, max_seconds: float = MAX_SECONDS,
          progress: Callable[[int, list], None] = lambda step, curve: None,
          clock: Callable[[], float] = time.perf_counter) -> Trained:
    """Train one seed on `lines` for `chosen["steps"]` updates, recording the loss and `check(model)` every
    `CHECK_EVERY` updates and at the last; `check_stop` raises `Stopped` to end between updates."""
    steps = chosen["steps"]
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"updates must be 1 to {MAX_STEPS}")
    if not lines:
        raise ValueError("no training lines")
    longest = max(len(encode(text)) for text in lines)
    if longest > chosen["block_size"]:
        raise ValueError(f"a line of {longest} positions does not fit the model's {chosen['block_size']}")
    if chosen["dropout"]:
        raise ValueError("this trainer takes no dropout")
    model = make_model(chosen, seed)
    optimiser = make_optimiser(model, chosen["learning_rate"], chosen["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    trained = Trained(model=model, seed=seed, settings=dict(chosen), threads=torch.get_num_threads())
    started = clock()
    recent: list[float] = []

    def point(step: int) -> None:
        entry = {"step": step, "loss": round(sum(recent) / len(recent), 5) if recent else None,
                 "seconds": round(clock() - started, 2)}
        if check is not None:
            entry.update(check(model))
            model.train()
        trained.curve.append(entry)
        progress(step, trained.curve)

    point(0)
    model.train()
    for step in range(1, steps + 1):
        try:
            check_stop()
        except Stopped:
            trained.ended = "stopped"
            break
        if clock() - started > max_seconds:
            trained.ended = "time limit"
            break
        chosen_rows = torch.randint(len(lines), (chosen["batch_size"],), generator=generator)
        idx, targets = batch([lines[i] for i in chosen_rows.tolist()])
        loss = loss_of(model, idx, targets)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        lr = lr_at(step, base_lr=chosen["learning_rate"], warmup_steps=chosen["warmup_steps"], total_steps=steps)
        update_weights(model, optimiser, lr, chosen["grad_clip"])
        recent = (recent + [float(loss.detach())])[-LOSS_WINDOW:]
        trained.steps_done = step
        if step % CHECK_EVERY == 0 or step == steps:
            point(step)
    trained.seconds = clock() - started
    model.eval()
    return trained
