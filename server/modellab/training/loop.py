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

import hashlib
import math
import os
import pickle
import struct
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from modellab import storage
from modellab.datasets.input_evidence import capture_evidence, is_v1_evidence, mismatch
from modellab.datasets.shards import EpochOrder, TokenSource
from modellab.errors import LabError
from modellab.fine_tuning import NATIVE_MARKER, NATIVE_TOKENISER_FILE, NATIVE_WEIGHT_FILE
from modellab.kinds.base import TrainContext
from modellab.model.gpt import GPT, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.store import read_ready_tokeniser
from modellab.training.gpt_rng import SavedDropoutStateError, checked_cpu_rng_state, training_rng_device, training_rng_record
from modellab.training.lesson import (
    EVAL_BATCHES,
    EVAL_SEED_OFFSET,
    OBSERVATION_VERSION,
    is_training_lesson,
    lesson_evaluation_recipe,
)
from modellab.training.schedule import lr_at
from modellab.training.timing import Measure, PhaseTiming, untimed
from modellab.training.weight_updates import WeightUpdateMeasurement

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
def batch_starts(tokens: int, batch_size: int, block_size: int, generator: torch.Generator) -> Tensor:
    """Draw the random split offsets for a batch with room for every final target."""
    return torch.randint(0, tokens - block_size, (batch_size,), generator=generator)  # (B,)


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
        starts = batch_starts(len(ids), batch_size, block_size, generator)  # (B,)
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


def saves_initial_checkpoint(config: dict) -> bool:
    """The guided lesson always saves zero. Ordinary runs must opt in explicitly."""
    return is_training_lesson(config) or config.get("save_initial") is True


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
    *,
    weight_measurement: WeightUpdateMeasurement | None = None,
) -> tuple[float, float]:
    """One optimiser update on one batch: inputs (B, T), targets (B, T).

    Returns the loss and the combined size of the gradients before clipping. The step
    has two halves, below: work out every weight's gradient, then move the weights.
    (The lab's "One step" view stops between the two to look at the gradients.)
    """
    _, loss = compute_gradients(model, optimiser, inputs, targets, measure)  # loss: a single number
    with measure("optimiser"):
        grad_norm = update_weights(model, optimiser, lr, grad_clip, weight_measurement=weight_measurement)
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


def update_weights(model: GPT, optimiser: torch.optim.Optimizer, lr: float, grad_clip: float,
                   *, weight_measurement: WeightUpdateMeasurement | None = None) -> float:
    """The second half: cap the size of the gradients, then let the optimiser move
    every weight at this step's learning rate `lr`. Returns the combined size of the
    gradients before clipping."""
    # `clip_gradients` scales every `.grad` in place, so the optimiser sees the capped ones.
    grad_norm = clip_gradients(model, grad_clip)
    for group in optimiser.param_groups:
        group["lr"] = lr
    if weight_measurement is not None:
        weight_measurement.before_update()
    optimiser.step()
    if weight_measurement is not None:
        weight_measurement.after_update()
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
    eval_seed = config["seed"] + EVAL_SEED_OFFSET
    train_loss = estimate_loss(model, ctx.train_ids, batch_size, block_size, eval_seed, ctx.device)
    val_loss = estimate_loss(model, ctx.val_ids, batch_size, block_size, eval_seed, ctx.device)

    sample = ""
    sample_record = {}
    # Metrics and their live events are readable without a model-use confirmation.
    if NATIVE_MARKER not in config or not config["trained_on"]["dataset_private"]:
        prompt = ctx.tokeniser.encode(config["sample_prompt"])
        sample_options = {"max_new_tokens": SAMPLE_TOKENS, "temperature": SAMPLE_TEMPERATURE,
                          "seed": SAMPLE_SEED, "top_k": None, "use_cache": True}
        picked = [draw["token"]["id"] for draw in generate(model, ctx.tokeniser, prompt, **sample_options)]
        # `generate` leaves the model in evaluation mode; put dropout back on for training.
        model.train()
        sample = ctx.tokeniser.decode(picked)
        sample_record = {"sample_settings": {"prompt": config["sample_prompt"], "device": str(ctx.device), **sample_options}}

    return {
        "type": "run.eval", "run_id": ctx.run.id, "step": step, "train_loss": train_loss,
        "val_loss": val_loss, "sample": sample, **sample_record, "layers": layer_stats(model),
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


def layer_gradient_norms(model: GPT) -> dict[str, float]:
    """The size of the latest gradients in each part of the model, by layer.

    For each part (the embeddings, each block, the final layer norm, and "output" when
    the head's weights are untied; tied, the head's gradient is summed into
    `tok_emb.weight`, so it counts in the embeddings), the square root of
    the sum of every gradient number squared, the same sum `clip_gradients` takes for
    the whole model. Read after the update, so these are the gradients as the optimiser
    used them: after clipping. A part whose layers vanish from the gradient (very small
    numbers) or explode shows here step by step, instead of only at each evaluation.
    """
    squares: dict[str, Tensor] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        # "blocks.2.attn.qkv.weight" belongs to block 3; "tok_emb.weight" to the embeddings.
        parts = name.split(".")
        group = (f"block {int(parts[1]) + 1}" if parts[0] == "blocks"
                 else "embeddings" if parts[0] in ("tok_emb", "pos_emb")
                 else "final layer norm" if parts[0] == "ln_f" else "output")
        squares[group] = squares.get(group, 0) + parameter.grad.pow(2).sum()
    # One trip to read the sums: each `.item()` would make the CPU wait for a GPU.
    values = torch.stack(list(squares.values())).sqrt().tolist() if squares else []
    return dict(zip(squares, values))


def _save_tensors(saved: dict, target) -> None:
    """Pass a Python file to torch.save so a failed write keeps the system's
    error (including a user's disk quota on a volume with free space)."""
    if isinstance(target, Path):
        with target.open("wb") as stream:
            torch.save(saved, stream)
    else:
        torch.save(saved, target)  # the storage location already opened and pinned it


def _saved_inputs(ctx: TrainContext) -> dict:
    """Old chains cannot acquire a verified training history by saving a new step."""
    if "input_evidence" not in ctx.run.config:
        return {}
    return {"run_id": ctx.run.id, "input_evidence": ctx.input_evidence,
            "tokeniser_bytes": ctx.tokeniser_bytes}


class StepEvidenceMismatch(LabError):
    """The selected file fails its run or input check. Other frames may still open."""

    def __init__(self, detail: str):
        super().__init__("input_evidence_mismatch", detail, "Choose another saved step.", status=409)


def verify_step_inputs(saved, run, step, expected_evidence) -> bytes:
    """Check the evidence and tokeniser in the payload whose weights will be used."""
    if "input_evidence" not in run.config:
        raise LabError("input_evidence_mismatch", "This run has no record of the IDs it actually trained on.",
                       "Train a new GPT reference on the baseline's dataset and tokeniser.", status=409)
    recorded = run.config["input_evidence"]
    if (run.kind != "gpt" or not is_v1_evidence(recorded) or not is_v1_evidence(expected_evidence)
            or expected_evidence != recorded
            or any(run.config.get(key) != recorded[key] for key in ("dataset_id", "tokeniser_id"))):
        raise mismatch("The selected run does not have the expected training evidence.")
    if saved.get("run_id") != run.id or type(saved.get("step")) is not int or saved["step"] != step:
        raise StepEvidenceMismatch("The saved file belongs to a different run or step.")

    config = saved.get("config")
    file_records = (saved.get("input_evidence"), config.get("input_evidence") if isinstance(config, dict) else None)
    if not all(is_v1_evidence(record) and record == expected_evidence for record in file_records):
        raise StepEvidenceMismatch("The saved step does not share the selected run's training evidence.")
    if any(config.get(key) != recorded[key] for key in ("dataset_id", "tokeniser_id")):
        raise StepEvidenceMismatch("The saved step names different training inputs.")
    if config.get(NATIVE_MARKER) != run.config.get(NATIVE_MARKER):
        raise StepEvidenceMismatch("The saved step and run do not share the same fine-tuning lineage.")

    raw = saved.get("tokeniser_bytes")
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != recorded["tokeniser_sha256"]:
        raise StepEvidenceMismatch("The saved tokeniser bytes differ from the training evidence.")
    return raw


def save_checkpoint(
    ctx: TrainContext, model: GPT, optimiser: torch.optim.Optimizer, generator: torch.Generator, step: int,
    *, lesson_evaluation: dict | None = None,
) -> None:
    """Save everything needed to explore the model at `step` or carry training on from it."""
    checkpoint = {
        **_saved_inputs(ctx),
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
    keep_cpu_state = (ctx.tiny_operation is not None or lesson_evaluation is not None
                      or (step == 0 and saves_initial_checkpoint(ctx.run.config)))
    if not keep_cpu_state and step > 0:
        device = str(next(model.parameters()).device)
        checkpoint["training_rng"] = training_rng_record(device, model.config.dropout)
        keep_cpu_state = device == "cpu" and bool(model.config.dropout)
    if keep_cpu_state:
        with GLOBAL_RNG_LOCK:
            checkpoint["cpu_rng"] = torch.get_rng_state()
    if lesson_evaluation is not None:
        checkpoint["lesson_evaluation"] = lesson_evaluation
    # Save under a temporary name and rename, so a half-written file is never listed.
    if ctx.tiny_operation is not None:
        # The native payload and serializer, with an exclusive bounded publication.
        import io
        from modellab.tiny import journal
        checkpoint["tiny_operation"] = ctx.tiny_operation.stamp(step)
        stream = io.BytesIO()
        _save_tensors(checkpoint, stream)
        if stream.tell() > journal.CHECKPOINT_LIMIT:
            raise journal.problem("The checkpoint exceeds the tiny run’s reserved size.")
        with journal.folder(ctx.store, ctx.run.id, child="checkpoints") as directory:
            journal.publish(directory, f"step_{step}.pt", stream.getvalue())
    else:
        ctx.store.publish_gpt_step(
            ctx.run, "checkpoint", step, lambda target: _save_tensors(checkpoint, target),
            retrain_finished=ctx.resume_step is None and ctx.run.status == "finished",
        )
    # A run stopped just after a snapshot saves a checkpoint at the same step; the
    # snapshot's weights are in the checkpoint too, so the snapshot is not kept as well.
    ctx.report({"type": "run.checkpoint", "run_id": ctx.run.id, "step": step})
    ctx.store.discard_snapshot(ctx.run.id, step, defer_when_protected=True)


def save_snapshot(ctx: TrainContext, model: GPT, step: int) -> None:
    """Save the model's weights alone at `step`: enough to explore, not to carry on from.

    A full checkpoint is about three times the weights, because AdamW keeps two running
    averages for every weight. A snapshot leaves those (and the batch generator) out,
    so many of them fit where a few checkpoints would, for watching the model learn.
    """
    snapshot = {
        **_saved_inputs(ctx),
        "model": model.state_dict(),
        "step": step,
        "config": {**ctx.run.config, "vocab_size": model.config.vocab_size},
    }
    # Under a temporary name and renamed, as a checkpoint is.
    ctx.store.publish_gpt_step(
        ctx.run, "snapshot", step, lambda target: _save_tensors(snapshot, target),
        retrain_finished=ctx.resume_step is None and ctx.run.status == "finished",
    )
    ctx.report({"type": "run.snapshot", "run_id": ctx.run.id, "step": step})


def step_file_version(node: os.stat_result) -> tuple[int, ...]:
    """Identify the selected file and detect writes while a checkpoint is being prepared."""
    return node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns


def read_checkpoint(path: Path, *, max_checkpoint_bytes: int | None = None,
                    expected_version: tuple[int, ...] | None = None) -> dict:
    """The dictionary `save_checkpoint` (or `save_snapshot`) stored at `path`, loaded onto the CPU.

    A file cut short (the disk filled, the machine lost power) or not a checkpoint at
    all is a LabError saying so, rather than a crash deep inside PyTorch.
    """
    saved, _ = read_checkpoint_with_version(path, max_checkpoint_bytes=max_checkpoint_bytes,
                                            expected_version=expected_version)
    return saved


def _memory_message(error: BaseException) -> bool:
    return isinstance(error, RuntimeError) and any(message in str(error).lower()
        for message in ("out of memory", "can't allocate memory", "cannot allocate memory"))


def _read_mapped(stream, on_map_failed: Callable[[Exception], None] | None) -> dict:
    """The open step read through a private mapping of its own descriptor (lab-xtv).

    `/dev/fd/N` names the open file, not the path, so a step renamed or replaced after the
    checks is still the checked one. Opening it on macOS duplicates the descriptor and
    shares its offset, which an earlier read may have moved: it is set back to 0 first.
    A mapped read that fails for any reason but memory is read again from the same
    descriptor into memory, and `on_map_failed` is told why.
    """
    fd = stream.fileno()
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        return torch.load(f"/dev/fd/{fd}", map_location="cpu", weights_only=True, mmap=True)
    except (RuntimeError, ValueError) as error:
        if _memory_message(error):
            raise
        if on_map_failed is not None:
            on_map_failed(error)
    stream.seek(0)
    return torch.load(stream, map_location="cpu", weights_only=True)


def read_checkpoint_with_version(path: Path, *, max_checkpoint_bytes: int | None = None,
                                 expected_version: tuple[int, ...] | None = None,
                                 map_if: Callable[[os.stat_result, int], bool] | None = None,
                                 on_map_failed: Callable[[Exception], None] | None = None,
                                 ) -> tuple[dict, tuple[int, ...] | None]:
    """The saved dictionary and the stable identity of the very descriptor read by Torch.

    `map_if(node, fd)`, when given, is asked once after the checks with the descriptor's
    `fstat` and number; if it answers true the descriptor is mapped (`_read_mapped`) rather
    than read into memory. Left out, as by every caller but `GPTKind.load` (the training
    worker among them), the reader runs exactly as it did before mappings existed.
    """
    path = Path(path)

    try:
        storage.require_regular_step(path, path.stat().st_mode)
        # A step can be replaced after selection. Check the descriptor that Torch will
        # actually read; opening a replacement pipe must never wait for its writer.
        with open(path, "rb", opener=storage.open_nonblocking) as stream:
            node = os.fstat(stream.fileno())
            storage.require_regular_step(path, node.st_mode)
            opened_version = step_file_version(node)
            if expected_version is not None and opened_version != expected_version:
                raise mismatch("The selected checkpoint changed before it was opened.")
            if max_checkpoint_bytes is not None and node.st_size > max_checkpoint_bytes:
                raise LabError("checkpoint_too_large", f"This saved step exceeds the {max_checkpoint_bytes}-byte limit.",
                               "Choose a smaller saved step.", status=413)
            if map_if is not None and map_if(node, stream.fileno()):
                saved = _read_mapped(stream, on_map_failed)
            else:
                saved = torch.load(stream, map_location="cpu", weights_only=True)
            finished_version = step_file_version(os.fstat(stream.fileno()))
            if expected_version is not None and finished_version != expected_version:
                raise mismatch("The selected checkpoint changed while it was being read.")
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
    return saved, opened_version if opened_version == finished_version else None


def restore_checkpoint(
    path: Path, model: GPT, optimiser: torch.optim.Optimizer, generator: torch.Generator,
    *, expected_version: tuple[int, ...] | None = None,
) -> int:
    """Load a checkpoint saved by `save_checkpoint` into the model, optimiser and batch
    generator, wherever the model is; returns the step it was saved after."""
    # Everything is loaded onto the CPU first. The batch generator lives on the CPU and
    # only takes a CPU state; the model and optimiser copy their tensors across to
    # whichever device the model's parameters are on as they load them.
    return _restore(read_checkpoint(path, expected_version=expected_version), model, optimiser, generator)


def _restore(saved: dict, model: GPT, optimiser: torch.optim.Optimizer, generator: torch.Generator) -> int:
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


def _check_context_inputs(ctx: TrainContext) -> None:
    """The worker has already measured these readers. Check direct callers' readers here."""
    if "input_evidence" not in ctx.run.config:
        return
    expected = ctx.run.config["input_evidence"]
    prepared, ctx._worker_prepared_inputs = ctx._worker_prepared_inputs, False
    if not prepared:
        ready = read_ready_tokeniser(ctx.data_dir, ctx.run.config["tokeniser_id"])
        if ctx.tokeniser.to_json() != ready.tokeniser.to_json():
            raise mismatch("The supplied tokeniser differs from the training tokeniser.")
        ctx.tokeniser_bytes = ready.raw
        ctx.input_evidence = capture_evidence(ctx.data_dir, ctx.run.config, ready.raw, ctx.train_ids, ctx.val_ids,
                                              should_stop=ctx.should_stop, vocab_size=ready.tokeniser.vocab_size)
    if (not is_v1_evidence(expected) or ctx.input_evidence != expected or not isinstance(ctx.tokeniser_bytes, bytes)
            or hashlib.sha256(ctx.tokeniser_bytes).hexdigest() != expected["tokeniser_sha256"]):
        raise mismatch("The prepared inputs differ from the recorded training evidence.")


@dataclass
class GPTTrainingState:
    """The live model, optimiser and batch generator used by the next training update."""

    model: GPT
    optimiser: torch.optim.AdamW
    generator: torch.Generator
    completed: int
    cpu_rng_at_start: Tensor
    saved_evaluation: dict | None = None


def prepare_gpt_state(config: dict, vocab_size: int, device: str, *, saved: dict | None = None,
                      initialise: Callable[[GPT], None] | None = None) -> GPTTrainingState:
    """Build the training objects and, for a continuation, load the actual saved state."""
    recorded_cpu_rng = None
    if saved is not None:
        try:
            source_device = training_rng_device(saved, config["dropout"])
            if source_device is not None:
                requested = config.get("device", "auto")
                if requested not in {None, "auto", torch.device(source_device).type}:
                    raise SavedDropoutStateError("The saved device differs from the configured device.")
                if "cpu_rng" in saved:
                    recorded_cpu_rng = checked_cpu_rng_state(saved["cpu_rng"])
        except SavedDropoutStateError as error:
            raise LabError("dropout_state_unreadable", "The checkpoint's saved training dropout state cannot be restored.",
                           "Restore a verified copy of this full checkpoint.", status=409) from error
    # A Continue request can race with another launch. Building its temporary model must
    # not advance a running model's generator. Install the training seed only at launch.
    with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["seed"])
        model = GPT(model_config(config, vocab_size)).to(device)
        cpu_rng = torch.get_rng_state()
    if initialise is not None:
        initialise(model)
    optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    completed = 0
    saved_evaluation = None
    if saved is not None:
        try:
            completed = _restore(saved, model, optimiser, generator)
            lesson = is_training_lesson(config)
            if "tiny_operation" in saved or lesson or (completed == 0 and saves_initial_checkpoint(config)):
                cpu_rng = torch.Generator().set_state(saved["cpu_rng"]).get_state()
            elif recorded_cpu_rng is not None and torch.device(device).type == "cpu":
                cpu_rng = recorded_cpu_rng
            if lesson:
                saved_evaluation = saved.get("lesson_evaluation")
        except torch.OutOfMemoryError:
            raise
        except (KeyError, TypeError, ValueError, RuntimeError, IndexError, AttributeError) as error:
            raise LabError("checkpoint_unreadable", "The saved weights, optimiser or batch generator could not be restored.",
                           "Choose a run with a readable full checkpoint.", status=409) from error
    return GPTTrainingState(model, optimiser, generator, completed, cpu_rng, saved_evaluation)


_EVALUATION_FIELDS = ("step", "train_loss", "val_loss", "sample", "sample_settings")


def _save_training_checkpoint(ctx: TrainContext, state: GPTTrainingState, step: int, measure: Measure,
                              recipe: dict | None) -> None:
    """Save a checkpoint with its lesson measurement before publishing that row."""
    evaluation = observation = None
    if recipe is not None:
        with measure("evaluation"):
            evaluation = evaluate(ctx, state.model, step)
        if not all(math.isfinite(evaluation[field]) for field in ("train_loss", "val_loss")):
            raise LabError("loss_not_finite", f"The measured loss at step {step} is not a finite number.",
                           "Check the training inputs or start a new run.")
        observation = {"version": OBSERVATION_VERSION, "recipe": recipe,
                       **{field: evaluation[field] for field in _EVALUATION_FIELDS}}
    with measure("checkpoint"):
        save_checkpoint(ctx, state.model, state.optimiser, state.generator, step, lesson_evaluation=observation)
    if evaluation is not None:
        ctx.report(evaluation)


def _recover_initial_evaluation(ctx: TrainContext, state: GPTTrainingState) -> None:
    """Restore the missing public row when step 0 was saved before publication stopped."""
    if any(row.get("type") == "run.eval" and row.get("step") == 0 for row in ctx.store.read_metrics(ctx.run.id)):
        return
    record = state.saved_evaluation
    if (not isinstance(record, dict) or record.get("version") != OBSERVATION_VERSION or record.get("step") != 0
            or not all(field in record for field in _EVALUATION_FIELDS)):
        raise LabError("checkpoint_unreadable", "The initial checkpoint has no readable lesson measurement.",
                       "Start a new guided training lesson.", status=409)
    ctx.report({"type": "run.eval", "run_id": ctx.run.id, "layers": layer_stats(state.model),
                **{field: record[field] for field in _EVALUATION_FIELDS}})


def train_gpt(ctx: TrainContext) -> None:
    """Train a GPT for the run in `ctx`, from scratch or from `ctx.resume_step`.

    Reports a `run.step` row after every step, a `run.eval` row every `eval_interval`
    steps and at the end, a `run.checkpoint` row whenever it saves a checkpoint and a
    `run.snapshot` row whenever it saves a snapshot. A fresh run may save its initial
    weights, which the guided lesson also measures. Between steps
    it waits while the run is paused, and on a stop it saves a checkpoint and returns.
    """
    _check_context_inputs(ctx)
    config = ctx.run.config
    steps = config["steps"]
    batch_size, block_size = config["batch_size"], config["block_size"]
    # 0 (or a run from before snapshots existed) saves none.
    snapshot_interval = config.get("snapshot_interval", 0)
    recipe = lesson_evaluation_recipe(config) if is_training_lesson(config) else None

    state, ctx._restored_gpt = ctx._restored_gpt, None
    if state is None:
        payload = None
        if ctx.resume_step is not None:
            with ctx.store.open_step(ctx.run, ctx.resume_step, full_checkpoint=True) as saved, saved.for_kind() as checkpoint:
                payload = read_checkpoint(checkpoint)
            if "input_evidence" in config:
                verify_step_inputs(payload, ctx.run, ctx.resume_step, config["input_evidence"])
        initialise = None
        if ctx.resume_step is None:
            if NATIVE_MARKER in config:
                from modellab.fine_tuning.native import initialise_model
                initialise = lambda model: initialise_model(ctx, model)
            elif any(os.path.lexists(ctx.store.root / ctx.run.id / name)
                     for name in (NATIVE_WEIGHT_FILE, NATIVE_TOKENISER_FILE)):
                raise LabError("native_seed_changed", "The run's starting evidence has lost its fine-tuning record.",
                               "Restore the original run record or create a new fine-tuning run.", status=409)
        state = prepare_gpt_state(config, ctx.tokeniser.vocab_size, ctx.device, saved=payload, initialise=initialise)
        del payload
    model, optimiser, generator = state.model, state.optimiser, state.generator
    completed = state.completed
    timing = PhaseTiming(ctx, completed) if config.get("measure_phases") and ctx.report_phases else None
    measure = timing.measure if timing else untimed
    # The measurement times itself inside `measure("weight_measurement")`: `update_weights`
    # stays as the One step page shows it.
    weight_measurement = (WeightUpdateMeasurement(optimiser, ctx.device, measure=measure)
                          if config.get("measure_weight_updates") is True else None)
    with GLOBAL_RNG_LOCK:
        torch.manual_seed(config["seed"])
        torch.set_rng_state(state.cpu_rng_at_start)
    if ctx.tiny_operation is not None:
        from modellab.tiny.runner import train
        train(ctx, state)
        return
    # Random windows, the lab's default: each starts anywhere, so in a short run some
    # text is seen many times and some never. A run that samples in epochs reads the
    # text as pretraining does instead: cut into sequences that do not overlap, each
    # used once per pass, in a shuffled order (see `EpochOrder`).
    epochs = None
    if config.get("sampling") == "epochs":
        epochs = EpochOrder(len(ctx.train_ids), block_size, batch_size, config["seed"])

    # A resumed run's starting point is already saved. Fresh runs that save their
    # starting weights do so below, before drawing a batch or making an update.
    last_saved = completed

    model.train()
    if ctx.resume_step is None and saves_initial_checkpoint(config):
        ctx.wait_if_paused()
        if ctx.should_stop():
            return
        with timing.active() if timing else untimed("step"):
            _save_training_checkpoint(ctx, state, 0, measure, recipe)
    elif ctx.resume_step == 0 and recipe is not None:
        _recover_initial_evaluation(ctx, state)
    while completed < steps:
        # Pause and stop are honoured here, between steps, never half-way through one.
        ctx.wait_if_paused()
        if ctx.should_stop():
            if last_saved != completed:
                with timing.active() if timing else untimed("step"):
                    _save_training_checkpoint(ctx, state, completed, measure, recipe)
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
            if weight_measurement is None:
                loss, grad_norm = training_step(model, optimiser, inputs, targets, lr, config["grad_clip"], measure)
            else:
                loss, grad_norm = training_step(model, optimiser, inputs, targets, lr, config["grad_clip"], measure,
                                                weight_measurement=weight_measurement)
            seconds = time.perf_counter() - started
            # Checked before anything is reported, so no NaN ever reaches the charts or disk.
            check_finite(loss, grad_norm, step)
            completed = step

            input_tokens = inputs.numel()
            row = {
                "type": "run.step",
                "run_id": ctx.run.id,
                "step": step,
                "loss": loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "grad_clip": config["grad_clip"],
                "input_tokens": input_tokens,
                "step_duration_s": seconds,
                "tokens_per_s": input_tokens / seconds,
            }
            if weight_measurement is not None:
                row["weight_update_measure_s"] = weight_measurement.seconds
                row["weight_update_copy_s"] = weight_measurement.copy_seconds
                row["weight_update_compare_s"] = weight_measurement.compare_seconds
                row["weight_update_device"] = weight_measurement.device
                if weight_measurement.norm is None:
                    row["weight_update_unavailable"] = "non_finite"
                else:
                    row["weight_update_norm"] = weight_measurement.norm
            if config.get("record_layer_gradients") is True:
                row["layer_grad_norms"] = layer_gradient_norms(model)
            if epochs is not None:
                row["epoch"] = epochs.epoch(step)  # which pass over the text, from 1
                row["epochs_done"] = epochs.epochs_done(step)  # passes so far, as a fraction
            ctx.report(row)
            is_last = step == steps
            if recipe is None and (step % config["eval_interval"] == 0 or is_last):
                with measure("evaluation"):
                    evaluation = evaluate(ctx, model, step)
                ctx.report(evaluation)
            if step % config["checkpoint_interval"] == 0 or is_last:
                _save_training_checkpoint(ctx, state, step, measure, recipe)
                last_saved = step
            # A step with a full checkpoint needs no snapshot: the checkpoint holds the same weights.
            elif snapshot_interval > 0 and step % snapshot_interval == 0:
                with measure("snapshot"):
                    save_snapshot(ctx, model, step)
        if timing and last_saved == completed:
            timing.flush(completed, force=True)
