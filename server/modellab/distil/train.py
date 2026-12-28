"""The GPT student: the lab's own GPT, trained from nothing on the teacher's labels, loss at the answer only.

Each training line is a query, then ">", then the label: `boil water notice how long>water`.
The student is asked only for the character after ">": the first letter of the label,
which is unique to it (w, f, p, m, h, c, o). So the loss is taken at one position per
line (the glossary's answer-only labels), over the student's whole next-character
distribution of 44 characters:

- **hard**: cross-entropy against the teacher's label's initial (one-hot);
- **soft**: cross-entropy -sum(p log q) against the teacher's distribution over the seven
  labels, placed on the seven initials; every other character gets a target of zero, so
  the loss still pushes them down (design review, 28 December 2026).

Lines are padded at the end with id 0 (the character tokeniser's "unknown", which no line
contains after the parse step). The GPT's causal mask means a position never reads the
ones after it, so the padding cannot change the scores at ">" (a test checks).

Reused, not written again: the GPT and its presets (`model/gpt.py`), the character
tokeniser, AdamW with decay on the matrices only and one clipped update
(`training/loop.py`'s `make_optimiser` and `update_weights`), the warm-up and cosine
schedule (`training/schedule.py`'s `lr_at`), and the Train form's defaults for the preset
(`thinking/steps.py`'s `train_settings` for Tiny). The forward pass and the loss are here
(`GPT.forward`'s own loss scores every position, which would train the student to write
queries).

**Seed n** fixes the starting weights and the order of the batches; only the target
differs between the two arms, so arms are matched by seed. On the CPU the same seed gives
the same result with the same number of threads (the record keeps the count).

**Bounds**: at most `MAX_STEPS` updates, `MAX_SECONDS` of wall time a student (then it
stops with the reason), and the tokeniser's 64 positions a line.

**Reading the answer** ("held to the labels"): the student's scores at ">" restricted to
the seven initials, passed through a softmax; its answer is the highest. Its free greedy
character (the highest over all 44) is recorded too, to show how often it would write
something that is not a label's initial.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.kinds.gpt_kind import GPTKind
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.thinking.steps import train_settings as tiny_settings
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import GLOBAL_RNG_LOCK, make_optimiser, update_weights
from modellab.training.schedule import lr_at

from . import task

ARMS = ("hard", "soft")
PRESET_NAMES = ("tiny", "small")
PAD = 0  # the tokeniser's "unknown": no line holds such a character
CHECKS = 8  # checks during training, evenly spaced, besides the one at update 0
LOSS_WINDOW = 50  # the curve's loss is averaged over this many updates
MAX_STEPS = 20_000
# One student (one arm, one seed). Set from phase 3's development runs (28 December 2026,
# load average 46 to 66 on 12 cores, 4 threads): the slowest, a Small student of 1,000
# updates, took 758 s; four times that, rounded up, is 50 minutes.
MAX_SECONDS = 50 * 60

TOKENISER = CharTokeniser(list(task.ALPHABET))
INITIALS = tuple(label[0] for label in task.LABELS)
INITIAL_IDS = tuple(TOKENISER.encode(initial)[0] for initial in INITIALS)
assert TOKENISER.vocab_size == task.VOCAB_SIZE and len(set(INITIALS)) == len(task.LABELS)


class Stopped(Exception):
    """Raised by a `check_stop` callable to end training between updates."""


def settings(preset: str = "tiny", **overrides) -> dict:
    """The Train form's defaults for `preset` (Tiny: batch 32, learning rate 0.003, warm-up 50,
    decay 0.1, clipping 1.0, dropout 0), with `overrides` applied."""
    if preset not in PRESET_NAMES:
        raise ValueError(f"unknown preset {preset!r}")
    chosen = tiny_settings()
    if preset != "tiny":
        chosen.update(PRESETS[preset])
        chosen["learning_rate"] = GPTKind().settings()["presets"][preset].get("learning_rate", chosen["learning_rate"])
        chosen["preset"] = preset
    unknown = set(overrides) - set(chosen) - {"steps"}
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    chosen.update(overrides)
    chosen.setdefault("steps", 2000)
    return chosen


def encode(query: str) -> list[int]:
    """A query and the separator, as ids: the student's prompt."""
    return TOKENISER.encode(query + task.SEPARATOR)


def batch(queries: list[str]) -> tuple[Tensor, Tensor]:
    """Ids padded at the end with `PAD` (B, T) and each line's answer position, the index of ">" (B,)."""
    encoded = [encode(query) for query in queries]
    width = max(len(ids) for ids in encoded)
    idx = torch.full((len(encoded), width), PAD, dtype=torch.long)
    for row, ids in enumerate(encoded):
        idx[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return idx, torch.tensor([len(ids) - 1 for ids in encoded], dtype=torch.long)


def answer_logits(model: GPT, idx: Tensor, positions: Tensor) -> Tensor:
    """The scores for the next character at each line's answer position (B, V)."""
    logits, _ = model(idx)  # (B, T, V)
    return logits[torch.arange(idx.shape[0]), positions]


# [excerpt: distil_soft_loss]
def hard_targets(labels: list[str]) -> Tensor:
    """One-hot rows (B, V) on each label's initial."""
    target = torch.zeros(len(labels), task.VOCAB_SIZE)
    for row, label in enumerate(labels):
        target[row, INITIAL_IDS[task.LABELS.index(label)]] = 1.0
    return target


def soft_targets(distributions: list[dict]) -> Tensor:
    """Rows (B, V): each label's probability on its initial, zero on the 37 other characters."""
    target = torch.zeros(len(distributions), task.VOCAB_SIZE)
    for row, distribution in enumerate(distributions):
        for label, initial_id in zip(task.LABELS, INITIAL_IDS):
            target[row, initial_id] = float(distribution.get(label, 0.0))
    return target


def loss_of(logits: Tensor, target: Tensor) -> Tensor:
    """Cross-entropy -sum(target * log softmax(logits)) over all V characters, averaged over the batch."""
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()
# [/excerpt: distil_soft_loss]


@dataclass(frozen=True)
class Answer:
    """One query's answer: the label, its probabilities, and the free character and whether it is a label."""

    label: str  # held to the labels
    probabilities: dict  # over the seven labels, from the softmax over the seven initials
    free: str  # the greedy character over all 44 ("" for the padding id)
    free_is_label: bool


def predict(model: GPT, queries: list[str], *, chunk: int = 256) -> list[Answer]:
    """The student's answers, held to the labels, in eval mode with no gradient."""
    was_training = model.training
    model.eval()
    answers = []
    with torch.no_grad():
        for start in range(0, len(queries), chunk):
            idx, positions = batch(queries[start:start + chunk])
            logits = answer_logits(model, idx, positions)  # (B, V)
            held = torch.softmax(logits[:, list(INITIAL_IDS)], dim=-1)  # (B, 7)
            free = logits.argmax(-1).tolist()
            for row in range(held.shape[0]):
                probabilities = {label: float(held[row, i]) for i, label in enumerate(task.LABELS)}
                top = task.LABELS[int(held[row].argmax())]
                character = TOKENISER.decode([free[row]]) if free[row] != PAD else ""
                answers.append(Answer(label=top, probabilities=probabilities, free=character,
                                      free_is_label=free[row] in INITIAL_IDS))
    model.train(was_training)
    return answers


def make_model(chosen: dict, seed: int) -> GPT:
    """A student with the starting weights `seed` gives (the dropout stream is `_seeded`'s)."""
    return _seeded(chosen, seed)[0]


def _seeded(chosen: dict, seed: int) -> tuple[GPT, Tensor]:
    """A student built from `seed`, and the generator's state just after, from which its dropout draws.

    PyTorch's generator is shared by every thread of the server, so the student is built
    under the lab's lock on a fork of it (`training/loop.py` GLOBAL_RNG_LOCK): another
    thread's stream is left where it was, and the student's draws are the ones its seed
    gives, as when phase 3 trained it alone."""
    shape = {key: chosen[key] for key in ("n_layer", "n_head", "n_embd", "block_size")}
    with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(GPTConfig(vocab_size=task.VOCAB_SIZE, dropout=chosen["dropout"], **shape))
        return model, torch.get_rng_state()


def parameters(model: torch.nn.Module) -> int:
    """How many numbers the model's parameters hold."""
    return sum(p.numel() for p in model.parameters())


@dataclass
class Trained:
    """A trained student with its arm, seed and settings, its curve, time taken, updates done and how it ended."""

    model: GPT
    arm: str
    seed: int
    settings: dict
    curve: list = field(default_factory=list)
    seconds: float = 0.0
    steps_done: int = 0
    ended: str = "complete"  # or "stopped", "time limit"
    threads: int = 0

    def record(self) -> dict:
        """Everything but the model itself, with its parameter count and their bytes as 4-byte numbers."""
        return {"arm": self.arm, "seed": self.seed, "settings": self.settings, "curve": self.curve,
                "seconds": round(self.seconds, 2), "steps_done": self.steps_done, "ended": self.ended,
                "threads": self.threads, "parameters": parameters(self.model),
                "weight_bytes": parameters(self.model) * 4}


def train(rows: list[dict], arm: str, seed: int, chosen: dict, *,
          check: Callable[[GPT], dict] | None = None, check_stop: Callable[[], None] = lambda: None,
          max_seconds: float = MAX_SECONDS, progress: Callable[[int, list], None] = lambda step, curve: None) -> Trained:
    """Train one student on `rows` (each with `text`, `label` and `distribution`) for `chosen["steps"]` updates.

    `check(model)` returns figures (for example accuracy on the development split) recorded
    at update 0 and at `CHECKS` evenly spaced updates; `check_stop` raises `Stopped` to end
    between updates. Batches are drawn with replacement by a generator seeded with `seed`."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    steps = chosen["steps"]
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"updates must be 1 to {MAX_STEPS}")
    if not rows:
        raise ValueError("no training lines")
    longest = max(len(encode(row["text"])) for row in rows)
    if longest > chosen["block_size"]:
        raise ValueError(f"a line of {longest} positions does not fit the model's {chosen['block_size']}")
    model, dropout_stream = _seeded(chosen, seed)
    optimiser = make_optimiser(model, chosen["learning_rate"], chosen["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    queries = [row["text"] for row in rows]
    targets = hard_targets([row["label"] for row in rows]) if arm == "hard" else \
        soft_targets([row["distribution"] for row in rows])
    trained = Trained(model=model, arm=arm, seed=seed, settings=dict(chosen), threads=torch.get_num_threads())
    started = time.perf_counter()
    every = max(1, steps // CHECKS)
    recent: list[float] = []

    def point(step: int) -> None:
        entry = {"step": step, "loss": round(sum(recent) / len(recent), 5) if recent else None}
        if check is not None:
            entry.update(check(model))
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
        if time.perf_counter() - started > max_seconds:
            trained.ended = "time limit"
            break
        chosen_rows = torch.randint(len(rows), (chosen["batch_size"],), generator=generator)
        idx, positions = batch([queries[i] for i in chosen_rows.tolist()])
        if chosen["dropout"]:
            # Dropout draws from the student's own stream, under the lab's lock, so neither
            # it nor work beside it in the server moves the other's draws.
            with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
                torch.set_rng_state(dropout_stream)
                logits = answer_logits(model, idx, positions)
                dropout_stream = torch.get_rng_state()
        else:
            logits = answer_logits(model, idx, positions)
        loss = loss_of(logits, targets[chosen_rows])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        lr = lr_at(step, base_lr=chosen["learning_rate"], warmup_steps=chosen["warmup_steps"], total_steps=steps)
        update_weights(model, optimiser, lr, chosen["grad_clip"])
        recent = (recent + [float(loss.detach())])[-LOSS_WINDOW:]
        trained.steps_done = step
        if step % every == 0 or step == steps:
            point(step)
    trained.seconds = time.perf_counter() - started
    model.eval()
    return trained
