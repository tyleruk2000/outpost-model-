"""The training loop: how a GPT learns from text.

"Training" is one small move repeated many times:

1. Take a batch of random windows of the training text. For each window the inputs
   are its tokens and the targets are the same tokens shifted one place left, so
   every position's target is the token that really came next.
2. Run the inputs through the model and measure how wrong its guesses were (the
   loss: cross-entropy, at the end of `GPT.forward`).
3. Backpropagation (`loss.backward()`) works out, for every weight, which way and
   how strongly it should change to make the loss a little smaller: its gradient.
4. The optimiser (AdamW) moves every weight a small step against its gradient, the
   way that lowers the loss. The learning rate sets how big that step is.

Every so often the loop stops to evaluate: it measures the loss on text the model
never trains on (the validation split), writes a short sample, and records how big
the weights and gradients are, layer by layer. Now and then it saves a checkpoint,
so a run can be explored, compared or carried on later, and, if asked, snapshots in
between: the weights alone, for watching the model change over the run.

Shapes in the comments use the letters from `gpt.py`: B is the batch size, T the
window length (`block_size`), V the vocabulary size.
"""

import math
import os
import pickle
import struct
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor, nn

from modellab import storage
from modellab.datasets.shards import EpochOrder, TokenSource
from modellab.errors import LabError
from modellab.kinds.base import TrainContext
from modellab.model.gpt import GPT, GPTConfig
from modellab.model.sampling import generate
from modellab.training.schedule import lr_at
from modellab.training.timing import Measure, PhaseTiming, untimed

# How many batches each evaluation averages its losses over. One batch is a noisy
# measure; twenty give a steadier curve at a modest cost.
EVAL_BATCHES = 20
# The evaluation sample: how long, how adventurous, and from which seed. A fixed seed
# means samples from different steps differ only because the model has changed.
SAMPLE_TOKENS = 200
SAMPLE_TEMPERATURE = 0.8
SAMPLE_SEED = 0
# How many buckets each weight and gradient histogram has.
HIST_BUCKETS = 30

# PyTorch's global random generator (on the CPU) is shared by every thread: building a
# model draws its starting weights from it, and `torch.manual_seed` resets it. Whoever
# seeds it or builds a model holds this lock (a run starting, a checkpoint loading, the
# "One step" view), so each gets the weights its seed promises and nobody else's
# stream is disturbed. CPU dropout holds the same lock during the forward pass.
GLOBAL_RNG_LOCK = threading.RLock()


# [excerpt: get_batch]
def get_batch(
    ids: Tensor | TokenSource,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Cut `batch_size` random windows of `block_size` tokens out of `ids` (N,).

    `ids` is the split's token ids: a tensor, or the `TokenSource` that reads them from
    their shards on disk (`datasets/shards.py`), which slices the same way. Returns the
    inputs (B, T) and the targets (B, T): each target is the token one place after its
    input, so the model learns to predict what comes next at every position of every
    window at once. `starts` (B,), if given, says where the windows start instead.
    """
    # A window starts anywhere that leaves room for its T inputs and one more token
    # for the last target. Random starts mean the model sees the text in a different
    # order every time, rather than memorising one fixed sequence of batches.
    if starts is None:
        starts = torch.randint(0, len(ids) - block_size, (batch_size,), generator=generator)  # (B,)
    inputs = torch.stack([ids[start : start + block_size] for start in starts])  # (B, T)
    targets = torch.stack([ids[start + 1 : start + 1 + block_size] for start in starts])  # (B, T)
    return inputs, targets


# [/excerpt]


def model_config(config: dict, vocab_size: int) -> GPTConfig:
    """The model a run's settings `config` describe, for a vocabulary of `vocab_size`.

    A run made before the break-it switches existed has none of them in its settings;
    it is built with every part, as it was then.
    """
    return GPTConfig(
        vocab_size=vocab_size,
        n_layer=config["n_layer"],
        n_head=config["n_head"],
        n_embd=config["n_embd"],
        block_size=config["block_size"],
        dropout=config["dropout"],
        use_position=config.get("use_position", True),
        use_causal_mask=config.get("use_causal_mask", True),
        use_residual=config.get("use_residual", True),
        use_layer_norm=config.get("use_layer_norm", True),
        use_mlp=config.get("use_mlp", True),
        tie_weights=config.get("tie_weights", True),
    )


# [excerpt: optimiser]
def make_optimiser(model: nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW, with weight decay on the matrices (and embedding tables) only.

    PyTorch multiplies each decayed parameter by 1 - learning_rate * weight_decay
    separately from the adaptive update. Here the decay applies to tensors with
    at least two dimensions. Biases and layer-norm scales and shifts get zero decay.
    """
    decayed = [p for p in model.parameters() if p.dim() >= 2]
    not_decayed = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": not_decayed, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate)


# [/excerpt]


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Shrink all the gradients together if their combined size is over `max_norm`.

    Clipping preserves the direction of the combined gradient and bounds the
    gradient values entering AdamW's running averages. The weight update also
    depends on earlier gradients and weight decay. Returns the norm before
    clipping. A `max_norm` of 0 switches clipping off and still measures the norm.
    """
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    # The norm of all the gradients as if they were one long vector: the square root
    # of the sum of every gradient number squared. The sum is kept as a tensor on the
    # model's device and turned into a Python number once: each `float()` makes the
    # CPU wait for a GPU to finish, and once per parameter would be dozens of waits.
    squares = torch.zeros((), device=grads[0].device) if grads else torch.zeros(())
    for grad in grads:
        squares = squares + grad.pow(2).sum()
    total_norm = math.sqrt(float(squares))
    # Break it: with clipping off (0), a rare huge gradient goes to AdamW as it is,
    # to see what clipping protects against.
    if max_norm > 0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for grad in grads:
            grad.mul_(scale)
    return total_norm


# [excerpt: training_step]
def training_step(
    model: GPT,
    optimiser: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    lr: float,
    grad_clip: float,
    measure: Measure = untimed,
) -> tuple[float, float]:
    """One optimiser update on one batch: inputs (B, T), targets (B, T).

    Returns the loss and the combined size of the gradients before clipping. The step
    has two halves, below: work out every weight's gradient, then move the weights.
    (The lab's "One step" view stops between the two to look at the gradients.)
    """
    _, loss = compute_gradients(model, optimiser, inputs, targets, measure)  # loss: a single number
    with measure("optimiser"):
        grad_norm = update_weights(model, optimiser, lr, grad_clip)
    return loss.item(), grad_norm


@contextmanager
def _dropout_stream(model: Callable, inputs: Tensor, generator: torch.Generator | None):
    """Only CPU dropout draws from the shared stream. One step brings its own
    saved position and returns the training stream to where it was."""
    if inputs.device.type != "cpu" or not isinstance(model, GPT) or not model.training or not model.config.dropout:
        yield
        return
    with GLOBAL_RNG_LOCK:
        if generator is None:
            yield  # ordinary training advances the shared generator
        else:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(generator.get_state())
                yield
                generator.set_state(torch.get_rng_state())


def compute_gradients(
    model: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]], optimiser: torch.optim.Optimizer, inputs: Tensor, targets: Tensor, measure: Measure = untimed,
    dropout_rng: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """The first half of a training step: the forward pass, then backpropagation.

    Returns the logits (B, T, V) and the loss; afterwards every weight's `.grad`
    holds its gradient for this batch.
    """
    # Forget the previous step's gradients: `backward` adds to whatever is there.
    optimiser.zero_grad(set_to_none=True)

    # Forward: the model's guesses and how wrong they were.
    with _dropout_stream(model, inputs, dropout_rng), measure("forward"):
        logits, loss = model(inputs, targets)  # (B, T, V) and a single number

    # Backward: the gradient of the loss with respect to every weight.
    with measure("backward"):
        loss.backward()
    return logits, loss


def update_weights(model: GPT, optimiser: torch.optim.Optimizer, lr: float, grad_clip: float) -> float:
    """The second half: cap the size of the gradients, then let the optimiser move
    every weight at this step's learning rate `lr`. Returns the combined size of the
    gradients before clipping."""
    # `clip_gradients` scales every `.grad` in place, so the optimiser sees the capped ones.
    grad_norm = clip_gradients(model, grad_clip)
    for group in optimiser.param_groups:
        group["lr"] = lr
    optimiser.step()
    return grad_norm


# [/excerpt]


# [excerpt: evaluate]
def estimate_loss(
    model: GPT, ids: Tensor | TokenSource, batch_size: int, block_size: int, seed: int, device: str
) -> float:
    """The model's average loss over `EVAL_BATCHES` random batches of `ids`, without learning."""
    # Its own generator, seeded the same at every evaluation: every evaluation
    # measures the same windows, so losses from different steps can be compared
    # fairly, and the training batches are not disturbed.
    generator = torch.Generator().manual_seed(seed)
    losses = []
    # Evaluation mode turns dropout off, and `no_grad` skips the bookkeeping that
    # backpropagation would need: here the model is only being measured.
    model.eval()
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            inputs, targets = get_batch(ids, batch_size, block_size, generator)  # (B, T) each
            _, loss = model(inputs.to(device), targets.to(device))  # a single number
            losses.append(loss.item())
    # Back to training mode, so dropout is on again for the next training step.
    model.train()
    return sum(losses) / len(losses)


def evaluate(ctx: TrainContext, model: GPT, step: int) -> dict:
    """The `run.eval` row for `step`: losses on both splits, a sample and layer statistics."""
    config = ctx.run.config
    batch_size, block_size = config["batch_size"], config["block_size"]
    # A different seed from the training batches only means different random windows
    # of the same text: the training loss is still measured on text the model trains
    # on. Only the validation loss measures text it has never seen.
    eval_seed = config["seed"] + 1
    train_loss = estimate_loss(model, ctx.train_ids, batch_size, block_size, eval_seed, ctx.device)
    val_loss = estimate_loss(model, ctx.val_ids, batch_size, block_size, eval_seed, ctx.device)

    prompt = ctx.tokeniser.encode(config["sample_prompt"])
    sample_options = {"max_new_tokens": SAMPLE_TOKENS, "temperature": SAMPLE_TEMPERATURE,
                      "seed": SAMPLE_SEED, "top_k": None, "use_cache": True}
    picked = [draw["token"]["id"] for draw in generate(model, ctx.tokeniser, prompt, **sample_options)]
    # `generate` leaves the model in evaluation mode; put dropout back on for training.
    model.train()

    return {
        "type": "run.eval",
        "run_id": ctx.run.id,
        "step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "sample": ctx.tokeniser.decode(picked),
        "sample_settings": {"prompt": config["sample_prompt"], "device": str(ctx.device), **sample_options},
        "layers": layer_stats(model),
    }


# [/excerpt]


def histogram(values: Tensor) -> dict:
    """Count how many of `values` fall in each of `HIST_BUCKETS` equal buckets from min to max."""
    values = values.detach().float().cpu().flatten()  # (n,)
    low, high = values.min().item(), values.max().item()
    if high > low:
        # Which bucket each number falls in: 0 for the minimum, HIST_BUCKETS - 1 for
        # the maximum (which would otherwise land just past the last bucket).
        position = (values - low) / (high - low) * HIST_BUCKETS  # (n,), from 0 to HIST_BUCKETS
        buckets = position.long().clamp(max=HIST_BUCKETS - 1)  # (n,)
    else:
        # Every number is the same (a bias that is still all zeros, say): one bucket.
        buckets = torch.zeros(len(values), dtype=torch.long)
    counts = torch.bincount(buckets, minlength=HIST_BUCKETS)  # (HIST_BUCKETS,)
    return {"min": low, "max": high, "counts": counts.tolist()}


def layer_stats(model: GPT) -> list[dict]:
    """The size and spread of every parameter tensor and of its latest gradient.

    Watching these shows training's health: weights that grow without limit, or
    gradients that vanish to nothing or explode, mean something is wrong. The
    gradients are as the optimiser used them, after clipping; the size before
    clipping is in each `run.step` row as `grad_norm`.
    """
    stats = []
    # The tied output projection is the token embedding itself, so it is listed once.
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        stats.append(
            {
                "name": name,
                "weight_norm": parameter.detach().norm().item(),
                "grad_norm": grad.norm().item() if grad is not None else None,
                "weight_hist": histogram(parameter),
                "grad_hist": histogram(grad) if grad is not None else None,
            }
        )
    return stats


def _save_tensors(saved: dict, target) -> None:
    """Pass a Python file to torch.save so a failed write keeps the system's
    error (including a user's disk quota on a volume with free space)."""
    if isinstance(target, Path):
        with target.open("wb") as stream:
            torch.save(saved, stream)
    else:
        torch.save(saved, target)  # the storage location already opened and pinned it


def save_checkpoint(
    ctx: TrainContext, model: GPT, optimiser: torch.optim.Optimizer, generator: torch.Generator, step: int
) -> None:
    """Save everything needed to explore the model at `step` or carry training on from it."""
    checkpoint = {
        "model": model.state_dict(),
        # The optimiser keeps a running average of each weight's gradients; carrying on
        # without it would make the next steps behave as if training had just begun.
        "optimiser": optimiser.state_dict(),
        "step": step,
        "config": {**ctx.run.config, "vocab_size": model.config.vocab_size},
        # Where the random batches had got to, so a resumed run draws the same batches
        # an uninterrupted run would have.
        "batch_rng": generator.get_state(),
    }
    # Save under a temporary name and rename, so a half-written file is never listed.
    ctx.store.save_step(ctx.run.id, "checkpoints", step, lambda target: _save_tensors(checkpoint, target))
    # A run stopped just after a snapshot saves a checkpoint at the same step; the
    # snapshot's weights are in the checkpoint too, so the snapshot is not kept as well.
    ctx.store.discard_snapshot(ctx.run.id, step)
    ctx.report({"type": "run.checkpoint", "run_id": ctx.run.id, "step": step})


def save_snapshot(ctx: TrainContext, model: GPT, step: int) -> None:
    """Save the model's weights alone at `step`: enough to explore, not to carry on from.

    A full checkpoint is about three times the weights, because AdamW keeps two running
    averages for every weight. A snapshot leaves those (and the batch generator) out,
    so many of them fit where a few checkpoints would, for watching the model learn.
    """
    snapshot = {
        "model": model.state_dict(),
        "step": step,
        "config": {**ctx.run.config, "vocab_size": model.config.vocab_size},
    }
    # Under a temporary name and renamed, as a checkpoint is.
    ctx.store.save_step(ctx.run.id, "snapshots", step, lambda target: _save_tensors(snapshot, target))
    ctx.report({"type": "run.snapshot", "run_id": ctx.run.id, "step": step})


def read_checkpoint(path: Path) -> dict:
    """The dictionary `save_checkpoint` (or `save_snapshot`) stored at `path`, loaded onto the CPU.

    A file cut short (the disk filled, the machine lost power) or not a checkpoint at
    all is a LabError saying so, rather than a crash deep inside PyTorch.
    """
    path = Path(path)

    try:
        storage.require_regular_step(path, path.stat().st_mode)
        # A step can be replaced after selection. Check the descriptor that Torch will
        # actually read; opening a replacement pipe must never wait for its writer.
        with open(path, "rb", opener=storage.open_nonblocking) as stream:
            storage.require_regular_step(path, os.fstat(stream.fileno()).st_mode)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except (MemoryError, torch.OutOfMemoryError) as error:
        raise storage.checkpoint_memory_error(path) from error
    except OSError as error:
        raise storage.checkpoint_io_error(path, error) from error
    except (EOFError, pickle.UnpicklingError, struct.error, RuntimeError, ValueError, IndexError, KeyError) as error:
        if isinstance(error, RuntimeError) and any(message in str(error).lower()
                for message in ("out of memory", "can't allocate memory", "cannot allocate memory")):
            raise storage.checkpoint_memory_error(path) from error
        raise LabError(
            "checkpoint_unreadable",
            f"The lab could not decode {path.name} ({type(error).__name__}).",
            "Open another checkpoint",
        ) from error
    if not isinstance(saved, dict) or not {"model", "config"} <= saved.keys():
        raise LabError(
            "checkpoint_unreadable",
            f"The file {path.name} is not a checkpoint this lab saved.",
            "Open another checkpoint",
        )
    return saved


def restore_checkpoint(
    path: Path, model: GPT, optimiser: torch.optim.Optimizer, generator: torch.Generator
) -> int:
    """Load a checkpoint saved by `save_checkpoint` into the model, optimiser and batch
    generator, wherever the model is; returns the step it was saved after."""
    # Everything is loaded onto the CPU first. The batch generator lives on the CPU and
    # only takes a CPU state; the model and optimiser copy their tensors across to
    # whichever device the model's parameters are on as they load them.
    saved = read_checkpoint(path)
    model.load_state_dict(saved["model"])
    optimiser.load_state_dict(saved["optimiser"])
    generator.set_state(saved["batch_rng"])
    return saved["step"]


def check_finite(loss: float, grad_norm: float, step: int) -> None:
    """Stop the run if the loss or the gradients are no longer ordinary numbers.

    When steps are too big the weights can overshoot so far that the arithmetic
    overflows to infinity, and from then on it is NaN ("not a number") everywhere.
    Nothing useful can be learnt after that, so the run stops instead of carrying on.
    """
    if math.isfinite(loss) and math.isfinite(grad_norm):
        return
    raise LabError(
        "loss_not_finite",
        f"Training broke down at step {step}: the loss ({loss}) or the size of the "
        f"gradients ({grad_norm}) is no longer a finite number.",
        "Lower the learning rate, or raise the warm-up steps, and start the run again.",
    )


def train_gpt(ctx: TrainContext) -> None:
    """Train a GPT for the run in `ctx`, from scratch or from `ctx.resume_step`.

    Reports a `run.step` row after every step, a `run.eval` row every `eval_interval`
    steps and at the end, a `run.checkpoint` row whenever it saves a checkpoint and a
    `run.snapshot` row whenever it saves a snapshot. Between steps
    it waits while the run is paused, and on a stop it saves a checkpoint and returns.
    """
    config = ctx.run.config
    steps = config["steps"]
    batch_size, block_size = config["batch_size"], config["block_size"]
    # 0 (or a run from before snapshots existed) saves none.
    snapshot_interval = config.get("snapshot_interval", 0)

    # The seed fixes the starting weights and the order of the batches, so the same
    # settings always train the same model.
    with GLOBAL_RNG_LOCK:  # the shared generator: see GLOBAL_RNG_LOCK
        torch.manual_seed(config["seed"])
        model = GPT(model_config(config, ctx.tokeniser.vocab_size)).to(ctx.device)
        optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
    # The batches are drawn on the CPU whatever the device, so a seed means the same
    # batches everywhere.
    generator = torch.Generator().manual_seed(config["seed"])
    # Random windows, the lab's default: each starts anywhere, so in a short run some
    # text is seen many times and some never. A run that samples in epochs reads the
    # text as pretraining does instead: cut into sequences that do not overlap, each
    # used once per pass, in a shuffled order (see `EpochOrder`).
    epochs = None
    if config.get("sampling") == "epochs":
        epochs = EpochOrder(len(ctx.train_ids), block_size, batch_size, config["seed"])

    completed = 0  # how many optimiser updates have been made
    if ctx.resume_step is not None:
        with ctx.store.open_step(ctx.run, ctx.resume_step, full_checkpoint=True) as saved, saved.for_kind() as checkpoint:
            completed = restore_checkpoint(checkpoint, model, optimiser, generator)
    # The step the latest checkpoint holds. A fresh run has nothing to save until it
    # has taken a step, and a resumed run's starting point is already saved.
    last_saved = completed
    timing = PhaseTiming(ctx, completed) if config.get("measure_phases") and ctx.report_phases else None
    measure = timing.measure if timing else untimed

    model.train()
    while completed < steps:
        # Pause and stop are honoured here, between steps, never half-way through one.
        ctx.wait_if_paused()
        if ctx.should_stop():
            if last_saved != completed:
                with timing.active() if timing else untimed("step"):
                    with measure("checkpoint"):
                        save_checkpoint(ctx, model, optimiser, generator, completed)
            if timing:
                timing.flush(completed, force=True)
            return

        if timing:
            timing.flush(completed)
        step = completed + 1
        with timing.active() if timing else untimed("step"):
            started = time.perf_counter()
            with measure("data"):
                starts = None if epochs is None else epochs.starts(step)  # (B,), or None for random ones
                inputs, targets = get_batch(ctx.train_ids, batch_size, block_size, generator, starts)  # (B, T) each
            # The learning rate for this step: still warming up, or decaying. The warm-up
            # reaches the full rate at step `warmup_steps`, and step 1 already moves a little.
            lr = lr_at(step, base_lr=config["learning_rate"], warmup_steps=config["warmup_steps"], total_steps=steps)
            with measure("transfer"):
                inputs, targets = inputs.to(ctx.device), targets.to(ctx.device)
            loss, grad_norm = training_step(model, optimiser, inputs, targets, lr, config["grad_clip"], measure)
            seconds = time.perf_counter() - started
            # Checked before anything is reported, so no NaN ever reaches the charts or disk.
            check_finite(loss, grad_norm, step)
            completed = step

            row = {
                "type": "run.step",
                "run_id": ctx.run.id,
                "step": step,
                "loss": loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "tokens_per_s": batch_size * block_size / seconds,
            }
            if epochs is not None:
                row["epoch"] = epochs.epoch(step)  # which pass over the text, from 1
                row["epochs_done"] = epochs.epochs_done(step)  # passes so far, as a fraction
            ctx.report(row)
            is_last = step == steps
            if step % config["eval_interval"] == 0 or is_last:
                with measure("evaluation"):
                    evaluation = evaluate(ctx, model, step)
                ctx.report(evaluation)
            if step % config["checkpoint_interval"] == 0 or is_last:
                with measure("checkpoint"):
                    save_checkpoint(ctx, model, optimiser, generator, step)
                last_saved = step
            # A step with a full checkpoint needs no snapshot: the checkpoint holds the same weights.
            elif snapshot_interval > 0 and step % snapshot_interval == 0:
                with measure("snapshot"):
                    save_snapshot(ctx, model, step)
        if timing and last_saved == completed:
            timing.flush(completed, force=True)
