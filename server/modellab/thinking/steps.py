"""Can a small model learn to write its working first? The lab's own Tiny GPT, trained three ways.

The Thinking lesson shows a local Ollama model writing a reasoning section before its
answer. This exercise asks the follow-up on a model small enough to train here in a few
minutes: if the training text shows the working before the answer, does the model learn
to write it, and are its answers to problems it never saw more often right?

One task family, checkable by code: adding two numbers from 10 to 99. Three training
texts hold the same problems, one per line, written three ways:

- ``direct``: ``47+38: so 85`` (question, then answer).
- ``steps``: ``47+38: 7+8=15, 4+3+1=8 so 85`` (question, worked steps, answer). The steps
  are the column addition taught at school, units first: the units digits and their sum,
  then the tens digits plus the carry. Nye and others (2021) call such text a
  "scratchpad" and trained models on it for long addition.
- ``filler``: ``47+38: ............... so 85``, with exactly as many dots as the steps
  line has characters of working. The control: as long as the steps, with no working in it
  (only the number of dots varies, 14 to 16: one more when the units carry, one more when
  the sum reaches 100), so a difference between ``steps`` and ``filler`` comes from what the steps say, not
  from the model having more positions to work in.

Every arm trains the same model for the same number of updates on batches of the same
size, so each sees the same number of tokens (the token budget). A longer line means
fewer problems in that budget: the record says how many each arm saw.

Held back: 300 unordered pairs (both orders) are never in any training text. Answers are
checked on 200 of them, by greedy decoding (always the most likely next character) and
reading the number after ``so``. For the steps arm the code also checks the written
steps against the true ones, and whether the answer is the one its own steps give.

Reused from Train, not written again: the GPT and its Tiny preset (``model/gpt.py``),
the character tokeniser, batch cutting, AdamW and one training step
(``training/loop.py``), the warm-up and cosine schedule (``training/schedule.py``), and
the Train form's defaults for the Tiny preset (learning rate, batch, warm-up, weight
decay, clipping, dropout). Train's queue is not used: it trains one dataset per run and
scores loss on held-back text, while this needs three texts, repeat seeds and an answer
check by generation. Runs on the CPU, so a seed gives the same result each time on the
same computer with the same number of CPU threads. Another thread count adds the same
numbers in another order, and the small rounding differences grow during training: seed 0's
steps model, 1,000 updates, gave 169 of 200 right with one thread and 174 with eight
(measured on the lab's Mac, 6 December 2026). So each record keeps its thread count.

Sources (opened 6 December 2026): Nye and others, "Show Your Work: Scratchpads for
Intermediate Computation with Language Models", https://arxiv.org/abs/2112.00114.
"""

import random
import time
from collections.abc import Callable

import torch

from modellab.kinds.gpt_kind import GPTKind
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import get_batch, make_optimiser, training_step
from modellab.training.schedule import lr_at

FORMS = ("direct", "steps", "filler")
LOW, HIGH = 10, 99  # both numbers, inclusive
HOLD_SEED = 7  # which pairs are held back: fixed, so every run is checked on the same problems
HELD_PAIRS = 300  # unordered pairs never trained on
CHECKED = 200  # held-back problems each model answers
CHECKS = 8  # held-back checks during training, evenly spaced, besides the one before it starts
MAX_NEW = 40  # characters a model may write after the question
STEP_CHOICES = (1000, 2000, 4000)
MAX_SEEDS = 3
PRESET = "tiny"
CHARACTERS = sorted(set("0123456789+=:,. so\n"))


# [excerpt: steps_text]
def working(a: int, b: int) -> str:
    """Column addition, units first: '7+8=15, 4+3+1=8' for 47 + 38."""
    units = a % 10 + b % 10
    carry = units // 10
    tens = a // 10 + b // 10 + carry
    return f"{a % 10}+{b % 10}={units}, {a // 10}+{b // 10}+{carry}={tens}"


def line(a: int, b: int, form: str) -> str:
    """One training line. Only the middle differs between the three forms."""
    middle = {"direct": "", "steps": working(a, b) + " ", "filler": "." * len(working(a, b)) + " "}[form]
    return f"{a}+{b}: {middle}so {a + b}\n"
# [/excerpt: steps_text]


def prompt(a: int, b: int) -> str:
    """What a model is given when it is checked: the question, up to the space after the colon."""
    return f"{a}+{b}: "


def split() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The training pairs and the checked held-back pairs. A held-back pair is held back in both orders."""
    unordered = sorted({(min(a, b), max(a, b)) for a in range(LOW, HIGH + 1) for b in range(LOW, HIGH + 1)})
    rng = random.Random(HOLD_SEED)
    rng.shuffle(unordered)
    held = set(unordered[:HELD_PAIRS])
    train = [(a, b) for a in range(LOW, HIGH + 1) for b in range(LOW, HIGH + 1) if (min(a, b), max(a, b)) not in held]
    # Each checked problem is one held-back pair, in an order chosen by the same fixed seed.
    checked = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in unordered[:CHECKED]]
    return train, checked


def training_text(form: str, seed: int) -> str:
    """Every training pair once, in an order set by the seed, written in `form`."""
    train, _ = split()
    random.Random(seed).shuffle(train)
    return "".join(line(a, b, form) for a, b in train)


def read(a: int, b: int, text: str) -> dict:
    """What the model wrote after the question: its answer and, if it wrote any, its steps, checked."""
    first = text.split("\n", 1)[0]
    head, found, tail = first.rpartition("so ")
    answer = int(tail) if found and tail.isdigit() and len(tail) <= 4 else None
    middle = head.strip() if found else first.strip()
    out = {"text": first, "answer": answer, "right": answer == a + b, "followed": answer is not None}
    if middle and not set(middle) <= {"."}:
        out["steps_right"] = middle == working(a, b)
        out["steps_answer"] = _answer_from(middle)
        out["agrees"] = answer is not None and out["steps_answer"] == answer
    return out


def _answer_from(middle: str) -> int | None:
    """The sum the written steps give: the tens line's result, then the units line's last digit."""
    try:
        units, tens = (part.strip() for part in middle.split(","))
        return int(tens.split("=")[1] + units.split("=")[1][-1])
    except (ValueError, IndexError):
        return None


def train_settings() -> dict:
    """The Train form's defaults for the Tiny preset, as this exercise uses them."""
    settings = GPTKind().settings()  # the Train form's fields and presets
    defaults = {field["name"]: field["default"] for field in settings["fields"]}
    tiny = settings["presets"][PRESET]
    keep = ("batch_size", "learning_rate", "warmup_steps", "weight_decay", "grad_clip", "dropout")
    return {"preset": PRESET, **{k: v for k, v in PRESETS[PRESET].items()},
            **{k: tiny.get(k, defaults.get(k)) for k in keep}}


def _answers(model: GPT, tokeniser: CharTokeniser, checked: list[tuple[int, int]]) -> list[str]:
    """Greedy answers for every checked problem at once. Every prompt has the same length."""
    model.eval()
    with torch.no_grad():
        seq = torch.tensor([tokeniser.encode(prompt(a, b)) for a, b in checked])  # (N, T)
        start = seq.shape[1]
        for _ in range(MAX_NEW):
            logits, _ = model(seq[:, -model.config.block_size:])  # (N, T, V)
            seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], 1)
    model.train()
    return [tokeniser.decode(row[start:]) for row in seq.tolist()]


def score(rows: list[dict]) -> dict:
    """Shares of the checked problems: right, answer in the expected place, and for steps, steps right and agreeing."""
    n = len(rows)
    with_steps = [r for r in rows if "steps_right" in r]
    return {"checked": n, "right": sum(r["right"] for r in rows), "followed": sum(r["followed"] for r in rows),
            "wrote_steps": len(with_steps), "steps_right": sum(r["steps_right"] for r in with_steps),
            "agrees": sum(r["agrees"] for r in with_steps)}


# [excerpt: steps_train]
def train_arm(form: str, seed: int, steps: int, *, progress: Callable[[int, list], None] = lambda step, curve: None,
              check_stop: Callable[[], None] = lambda: None) -> dict:
    """Train a fresh Tiny GPT on `form` text for `steps` updates, checking held-back answers as it goes."""
    settings = train_settings()
    tokeniser = CharTokeniser(CHARACTERS)
    text = training_text(form, seed)
    ids = torch.tensor(tokeniser.encode(text), dtype=torch.long)  # (N,)
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=tokeniser.vocab_size, dropout=settings["dropout"], **PRESETS[PRESET]))
    optimiser = make_optimiser(model, settings["learning_rate"], settings["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    _, checked = split()
    curve, started = [], time.perf_counter()

    def check(step: int, loss: float | None) -> list[dict]:
        rows = [{"a": a, "b": b, **read(a, b, out)} for (a, b), out in zip(checked, _answers(model, tokeniser, checked))]
        curve.append({"step": step, "loss": loss, **score(rows)})
        progress(step, curve)
        return rows

    rows, loss = check(0, None), None
    for step in range(1, steps + 1):
        check_stop()
        # The same calls as a Train run's step: cut a batch, one update at the scheduled rate.
        # Update `step` uses lr_at(step), as Train does, so the first update already moves a little.
        inputs, targets = get_batch(ids, settings["batch_size"], model.config.block_size, generator)  # (B, T) each
        lr = lr_at(step, base_lr=settings["learning_rate"], warmup_steps=settings["warmup_steps"], total_steps=steps)
        loss, _ = training_step(model, optimiser, inputs, targets, lr, settings["grad_clip"])
        if step % max(1, steps // CHECKS) == 0 or step == steps:
            rows = check(step, round(loss, 4))
    tokens = steps * settings["batch_size"] * model.config.block_size
    per_line = len(text) / text.count("\n")
    return {"form": form, "seed": seed, "steps": steps, "curve": curve, "final": curve[-1], "answers": rows,
            "tokens_seen": tokens, "characters_per_problem": round(per_line, 2),
            "problems_seen": round(tokens / per_line), "train_seconds": round(time.perf_counter() - started, 1),
            "parameters": sum(p.numel() for p in model.parameters()), "example": line(*checked[0], form)}
# [/excerpt: steps_train]
