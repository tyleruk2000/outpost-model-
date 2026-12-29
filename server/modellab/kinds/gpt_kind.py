"""The first model kind: the hand-written GPT, a text generator trained from scratch.

The kind is the GPT's entry in the lab: its settings form (with what each setting
does and what goes wrong when it is set too low or too high), the checks a run's
settings must pass, its training loop (`training/loop.py`), and an adapter through
which Explore and Chat talk to a trained checkpoint.

The adapter also splits an answer into the parts that produced it (`components`),
reads the MLP neurons (`mlp_activations`), and runs the model with parts switched off
(an `ablation`). It does these with forward hooks on the model's own modules, so
`gpt.py` stays as it is to read.
"""

import copy
import math
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
from pathlib import Path
from typing import ClassVar, Self

import torch
from torch import Tensor, nn

from modellab.datasets.input_evidence import mismatch
from modellab.errors import LabError
from modellab.kinds import mapped_weights
from modellab.kinds.base import ArchInfo, TrainContext, WeightsBacking
from modellab.kinds.memory import FLOAT32_BYTES
from modellab.model.edits import Ablation, Edits
from modellab.model.gpt import GPT, PRESETS, Capture, GPTConfig
from modellab.model.sampling import GenStep, generate
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import load_tokeniser, tokeniser_from_bytes
from modellab.training.lesson import is_training_lesson
from modellab.training.loop import (
    GLOBAL_RNG_LOCK, model_config, read_checkpoint, read_checkpoint_with_version, saves_initial_checkpoint,
    step_file_version, train_gpt, verify_step_inputs,
)
from modellab.training.runs import RunInfo, RunStore, require_full_checkpoint

# The step size suits the model's size: a bigger model is knocked off course by a
# step that a small one takes in its stride, so it learns with a smaller one.
LEARNING_RATES = {"tiny": 3e-3, "small": 1e-3, "medium": 6e-4}

# What saving costs on disk beyond the numbers themselves, measured once with
# `torch.save` on the tiny, small and medium presets (float32 weights, 65- and
# 2000-token vocabularies, tied and untied): each entry of the model's state dict adds
# about 340 bytes to a snapshot (its record in the file and its name), and about 1,150
# to a full checkpoint (the same for the weight, its two AdamW averages and AdamW's
# step count). A checkpoint also holds the batch generator's state, 5,056 bytes. With
# these, the estimate came within 0.2% of the real files for every shape measured.
SNAPSHOT_BYTES_PER_ENTRY = 340
CHECKPOINT_BYTES_PER_ENTRY = 1_150
CHECKPOINT_FIXED_BYTES = 5_056
# Allow for additional metadata. The RNG states and the frozen tokeniser payload
# are counted separately.
INPUT_EVIDENCE_BYTES = 2_500
INITIAL_OPTIMISER_BYTES = 1_000
LESSON_EVALUATION_BYTES = 2_500
TRAINING_RNG_RECEIPT_BYTES = 256
CPU_RNG_SERIALISATION_BYTES = 512


@dataclass(frozen=True)
class GPTStepBytes:
    """Approximate file sizes for the three types of saved state."""

    checkpoint: int
    snapshot: int
    initial: int


def mature_rng_overhead(config: dict) -> int:
    """Allowance for the new receipt and CPU member of an ordinary full save."""
    if is_training_lesson(config) or config.get("tiny_laboratory") == 1:
        return 0
    may_record_cpu = config.get("dropout", 0) and config.get("device", "auto") in (None, "auto", "cpu")
    member = CHECKPOINT_FIXED_BYTES + CPU_RNG_SERIALISATION_BYTES if may_record_cpu else 0
    return TRAINING_RNG_RECEIPT_BYTES + member


def _step_bytes(model: GPT, parameters: int, config: dict, tokeniser_bytes: int) -> GPTStepBytes:
    # A tied output projection shares the embedding's numbers, which are saved once.
    weights = parameters * FLOAT32_BYTES
    entries = len(model.state_dict())
    evidence = tokeniser_bytes + INPUT_EVIDENCE_BYTES if tokeniser_bytes else 0
    snapshot = weights + SNAPSHOT_BYTES_PER_ENTRY * entries + evidence
    # AdamW holds two running averages per updated weight, plus its step counters.
    checkpoint = 3 * weights + CHECKPOINT_BYTES_PER_ENTRY * entries + CHECKPOINT_FIXED_BYTES + evidence
    lesson = is_training_lesson(config)
    evaluation = LESSON_EVALUATION_BYTES if lesson else 0
    lesson_bytes = CHECKPOINT_FIXED_BYTES + evaluation if lesson else 0
    # Before the first update there are no AdamW averages. A full zero still holds
    # the optimiser settings, the batch RNG and the CPU RNG for the next update.
    initial = (snapshot + 2 * CHECKPOINT_FIXED_BYTES + INITIAL_OPTIMISER_BYTES + evaluation
               if saves_initial_checkpoint(config) else 0)
    return GPTStepBytes(checkpoint + lesson_bytes + mature_rng_overhead(config), snapshot, initial)


def checkpoint_count(steps: int, checkpoint_interval: int) -> int:
    """How many full checkpoints a run of `steps` saves: one at every multiple of the
    interval, and one at the last step if that is not a multiple."""
    return math.ceil(steps / checkpoint_interval)


def snapshot_count(steps: int, checkpoint_interval: int, snapshot_interval: int) -> int:
    """How many snapshots a run of `steps` saves: one at every multiple of the snapshot
    interval, except where a full checkpoint is saved (a multiple of the checkpoint
    interval, or the last step). An interval of 0 saves none."""
    if snapshot_interval <= 0:
        return 0
    multiples = steps // snapshot_interval
    # Steps that are multiples of both intervals have a checkpoint instead.
    both = steps // math.lcm(snapshot_interval, checkpoint_interval)
    # So does the last step, if it is a snapshot multiple not already counted in `both`.
    last = 1 if steps % snapshot_interval == 0 and steps % checkpoint_interval != 0 else 0
    return multiples - both - last


# The extra things `forward` can be asked for, besides the logits it always returns.
FORWARD_EXTRAS = {"tok_emb", "pos_emb", "attn", "resid"}

DEVICES = ["auto", "cpu", "mps", "cuda"]
SAMPLING_MODES = ["random", "epochs"]  # as `datasets/shards.SAMPLING_MODES`

# The optional views (`ABILITIES` in `kinds/base.py`) the GPT offers when every part is built.
GPT_ABILITIES = ["surprise", "components", "neurons", "timeline", "walkthrough", "one_step"]

# Why a GPT built without a part cannot offer a view, as a full sentence for the
# person: `GPTAdapter.describe` lists it under `unavailable`, and the view's own
# method refuses with it.
NO_RESIDUAL = (
    "This model was trained without residual connections: each block replaces the stream "
    "instead of adding to it, so there is no running sum to split between its parts."
)
NO_MLP = "This model was trained without MLP layers, so it has no neurons to show."
NO_CAUSAL_MASK = (
    "This model was trained without the causal mask, so it can see the very token it is "
    "asked to predict. Its score on that text cannot measure prediction from earlier tokens alone."
)


def _field(name, label, type, default, min, max, help, too_low, too_high, **extra) -> dict:
    return {
        "name": name,
        "label": label,
        "type": type,
        "default": default,
        "min": min,
        "max": max,
        "help": help,
        "too_low": too_low,
        "too_high": too_high,
        **extra,
    }


def _switch(name, label, help, look_for, why) -> dict:
    return {
        "name": name,
        "label": label,
        "type": "switch",
        "default": True,
        "min": None,
        "max": None,
        "removes": True,
        "group": "Break it",
        "help": help,
        "look_for": look_for,
        "why": why,
    }


# Every setting of a GPT run, in the order the form shows them. The architecture
# defaults are the tiny preset, so a first run finishes in about a minute on a CPU.
FIELDS: list[dict] = [
    _field(
        "dataset_id", "Dataset", "text", None, None, None,
        "The text the model learns from. Its training split is what it trains on; its "
        "validation split is held back to show how well it does on text it has not seen.",
        "A small dataset is soon learnt by heart: the training loss keeps falling while "
        "the validation loss stops falling and starts to rise.",
        "A large dataset has more to learn than a small model can hold; it takes many "
        "more steps before the samples read like the text.",
    ),
    _field(
        "tokeniser_id", "Tokeniser", "text", None, None, None,
        "How the text is cut into tokens, which the model reads and predicts one at "
        "a time. Its vocabulary size is the number of different tokens.",
        "A character tokeniser has a tiny vocabulary: each token says little, so a word "
        "takes many tokens and fills up the context quickly.",
        "A very large byte-pair vocabulary makes many tokens rare: the model sees too few "
        "examples of each to learn them, and the embedding table grows large.",
    ),
    _field(
        "n_layer", "Layers", "int", PRESETS["tiny"]["n_layer"], 1, 12,
        "How many blocks are stacked. Each block lets every token gather information "
        "from earlier tokens (attention) and then work on it (the feed-forward layer).",
        "With one or two layers the model can only learn simple patterns, such as which "
        "letter tends to follow which.",
        "Many layers make each step slower and training less steady; on a small dataset "
        "the extra depth mostly learns the text by heart.",
    ),
    _field(
        "n_head", "Attention heads", "int", PRESETS["tiny"]["n_head"], 1, 16,
        "How many attention heads each block has. Each head looks for its own pattern, "
        "such as the previous letter or the start of the word. The width must divide "
        "evenly between them.",
        "With one head, each block can follow only one pattern at a time.",
        "Many heads share out the same width, so each head is narrow and can hold "
        "little; past a point more heads stop helping.",
    ),
    _field(
        "n_embd", "Width", "int", PRESETS["tiny"]["n_embd"], 8, 1024,
        "How many numbers describe each token as it passes through the model (the "
        "residual stream). Most of the model's parameters grow with the square of it.",
        "A narrow model has too little room to keep what it has gathered, and the loss "
        "stops falling early.",
        "A wide model is slow to train on a CPU and learns a small dataset by heart.",
    ),
    _field(
        "block_size", "Context length", "int", PRESETS["tiny"]["block_size"], 8, 1024,
        "The longest stretch of tokens the model can read at once. Training cuts the "
        "text into windows of this length, and generation forgets anything earlier.",
        "A short context means the model cannot see far back. At Tiny size on the "
        "built-in sample a context of 8 cost nothing measurable (with the same tokens a "
        "step, 1.86 for a context of 8 against 1.89 for 64); the usual expectation is that with more text, "
        "a bigger model or longer training, samples then lose track of a sentence "
        "half-way through it.",
        "A long context makes each step slower (attention compares every pair of tokens) "
        "and needs a dataset longer than one window in both splits.",
    ),
    _field(
        "dropout", "Dropout", "float", 0.0, 0.0, 0.5,
        "The fraction of values zeroed at random during training, so the model cannot "
        "lean on any single one. It is off when generating.",
        "With none, a model trained for long on a small dataset learns it by heart: the "
        "validation loss rises while the training loss falls.",
        "Too much leaves too little of each signal to learn from; both losses stay high.",
    ),
    _field(
        "batch_size", "Batch size", "int", 32, 1, 512,
        "How many windows of text each step learns from at once. The step follows their "
        "average, so a bigger batch gives a steadier direction.",
        "A small batch gives a noisy loss curve that jumps about from step to step.",
        "A big batch makes every step slower, and past a point steadies the curve no further.",
    ),
    _field(
        "steps", "Training steps", "int", 500, 1, 100_000,
        "How many times the model looks at a batch and adjusts its weights.",
        "Stopped too early, the loss is still falling and the samples are still noise.",
        "Run too long on a small dataset, the model learns it by heart: the validation "
        "loss turns and rises.",
    ),
    _field(
        "learning_rate", "Learning rate", "float", LEARNING_RATES["tiny"], 1e-5, 1e-1,
        "How big a step the optimiser takes each time it adjusts the weights. It warms "
        "up from zero, then falls to a tenth of this by the last step.",
        "Too small a step and the loss falls very slowly; the run ends before the model "
        "has learnt much.",
        "Too big a step overshoots: the loss jumps about, stops falling, or shoots up.",
    ),
    _field(
        "warmup_steps", "Warm-up steps", "int", 50, 0, 10_000,
        "For how many steps the learning rate climbs from zero to its full size, so the "
        "first big, untrained-model gradients do not throw the weights off. 0 switches "
        "warm-up off.",
        "With no warm-up the first few steps can be wild, and the loss may spike at the start.",
        "A long warm-up spends much of the run taking tiny steps, and the loss falls late.",
    ),
    _field(
        "weight_decay", "Weight decay", "float", 0.1, 0.0, 1.0,
        "AdamW shrinks weight matrices and embedding tables a little on each update. "
        "The learning rate and this setting determine the amount. Biases and layer-norm "
        "parameters are left out.",
        "At 0, AdamW leaves out this shrinkage. Compare validation loss on the same "
        "held-out text to see what changes.",
        "Stronger decay shrinks weights faster and can make the training text harder to fit. "
        "Its effect on validation loss depends on the run.",
    ),
    _field(
        "grad_clip", "Gradient clipping", "float", 1.0, 0.0, 100.0,
        "Caps the combined size of the gradients before AdamW updates its running averages. "
        "Gradients above the limit are scaled together. 0 switches clipping off.",
        "A lower limit can make clipping act more often and change later updates through "
        "AdamW's running averages. At the default of 1.0, Tiny runs on the built-in sample "
        "were clipped on about three steps in four. Lower limits were not measured.",
        "A higher limit lets more large gradients reach AdamW unchanged. On the built-in "
        "sample, Tiny runs with clipping off ended with validation loss about 0.2 higher in "
        "two of three seeds. The other seed was about the same.",
    ),
    _field(
        "seed", "Seed", "int", 0, 0, 2**31 - 1,
        "Fixes the starting weights and the order of the batches, so the same settings "
        "always train the same model. Change it to see how much is luck.",
        "Any number is as good as any other; 0 is simply the default.",
        "Any number is as good as any other; very large numbers are refused.",
    ),
    _field(
        "sampling", "Sampling", "choice", "random", None, None,
        "How the lab chooses training windows. Random windows start at independently "
        "chosen positions. Epochs use non-overlapping sequences in a shuffled order and "
        "draw a starting offset for each pass.",
        "Random windows can overlap. A short run may repeatedly see some passages and miss others.",
        "Epochs use full batches, so leftover sequences are skipped for that pass. "
        "The number of steps in each pass is fixed.",
        choices=SAMPLING_MODES,
        group="Training",  # the Train form's group, beside the seed and batch size
        look_for="The estimate shows the number of passes for epochs, or the amount "
        "of text sampled with possible repeats for random windows. Rising validation loss "
        "while training loss falls can suggest overfitting.",
        why="The choice changes which sequences the model sees and their order. "
        "Compare training and validation loss to see how those differences affect each run.",
    ),
    _field(
        "eval_interval", "Evaluate every", "int", 50, 1, 100_000,
        "How many steps between evaluations, when the lab measures the validation loss, "
        "writes a sample and records the size of every layer's weights and gradients.",
        "Evaluating very often slows training down, since each evaluation runs 40 extra "
        "batches and writes a sample.",
        "Evaluating rarely leaves few points on the validation curve and few samples to compare.",
    ),
    _field(
        "checkpoint_interval", "Save every", "int", 250, 1, 100_000,
        "How many steps between checkpoints, the saved copies of the model that Explore "
        "and Chat open and that a stopped run carries on from.",
        "Saving very often fills the disk with checkpoints and slows training down.",
        "Saving rarely leaves few points in the run to explore or compare.",
    ),
    _field(
        "save_initial", "Save starting weights", "switch", True, None, None,
        "Save a checkpoint at step 0 before the first training update so you can inspect "
        "what the same model starts with and see what changes. The tokeniser is already "
        "fitted. Saving the starting weights takes extra disk space.",
        "Turn off to save only after training updates.",
        "Leave on to keep a starting point for comparison.",
        group="Evaluations, checkpoints and snapshots",
    ),
    _field(
        "snapshot_interval", "Snapshot every", "int", 0, 0, 100_000,
        "How many steps between snapshots, 0 for none. A snapshot saves the model's "
        "weights for inspection. It is about a third of the size of a checkpoint after "
        "an update. Explore, Chat and the timeline open snapshots. Continue uses a full "
        "checkpoint. A step that saves a checkpoint saves no snapshot.",
        "Snapshots very often fill the disk quickly and slow training down a little.",
        "Few snapshots leave few frames for watching the model change over the run.",
    ),
    _field(
        "sample_prompt", "Sample prompt", "text", "\n", None, None,
        "The text each evaluation's sample starts from. The model writes what it thinks "
        "comes next.",
        "An empty prompt gives the model nothing to continue from, so it is refused.",
        "A prompt longer than the context length is cut to its last tokens.",
    ),
    _field(
        "device", "Device", "choice", "auto", None, None,
        "Where the sums are done: the CPU, or a graphics processor if this computer has "
        "one (\"mps\" on a Mac, \"cuda\" with an NVIDIA card). Auto uses the CPU for a model "
        "of under 1,000,000 parameters, where a graphics processor usually gains nothing, and "
        "the graphics processor for bigger ones.",
        "On the CPU a medium model trains slowly.",
        "A graphics processor helps little with a tiny model: copying the data to it "
        "takes about as long as the sums.",
        choices=DEVICES,
    ),
    _field(
        "measure_phases", "Measure training phases", "switch", False, None, None,
        "Record where each step spends time, from preparing the text to saving the model.",
        "Leave off for ordinary training.", "Timing waits for GPU work to finish at each mark, which can slow the run.",
        group="Where it runs",
    ),
    _field(
        "measure_weight_updates", "Measure weight updates", "switch", False, None, None,
        "Record how far the model's weights move in each update.",
        "Choose the CPU or Apple's graphics processor (MPS) and a model whose extra measurement arrays fit within 64 MiB.",
        "The lab holds a copy of the weights and compares every value after each update.",
        group="Where it runs",
    ),
    _field(
        "record_layer_gradients", "Record gradients by layer", "switch", False, None, None,
        "After each update, record the size (norm) of the gradients in each part of the model: the "
        "embeddings (with tied weights, the default, this includes the output layer's gradient), each "
        "block, the final layer norm, and the output layer when its weights are untied, as the "
        "optimiser used them after clipping, so the run's page can draw them live beside the loss.",
        "Leave off for ordinary training; the layer table still shows them at each evaluation.",
        "Each step reads every gradient once more: measured on the lab's M2 Max on the CPU, about "
        "2 per cent or less of a Tiny or a Small step. The run page's step time leaves it out.",
        group="Where it runs",
    ),
    _field(
        "token_location_id", "Training token files", "text", "local", None, None,
        "Where to keep this run's encoded training and validation text.",
        "The lab data folder is the default.", "Reconnect the chosen folder to read its saved token files.",
        group="Where it runs",
    ),
    _field(
        "token_read_mode", "Training data loading", "choice", "auto", None, None,
        "Automatic loads each split into memory up to 16 MiB and reads larger splits as needed. "
        "Read token windows from disk uses read-only memory mapping for both splits, even small ones. "
        "The system can keep recently read pages in RAM. Both modes prepare token files if needed "
        "and keep the working model and optimiser in memory.",
        "Choose Automatic to keep small splits ready in memory.",
        "Choose Read token windows from disk to avoid loading whole splits before training.",
        choices=["auto", "mapped"],
        group="Where it runs",
    ),
    _field(
        "checkpoint_location_id", "Checkpoints and snapshots", "text", "local", None, None,
        "Where this run saves the weights it learns and the information needed to carry on.",
        "The lab data folder is the default.", "Reconnect the chosen folder to open or continue the saved model.",
        group="Where it runs",
    ),
    # The break-it switches. Each value is the `GPTConfig` field of the same name:
    # True (the default) keeps the part. The form shows each as a switch that is on
    # when the part is removed (`"removes": True`), under the group "Break it".
    # `look_for` is what happened when each was measured on real runs (the guided
    # experiments in `training/experiments.py`, at Tiny size on the built-in sample;
    # the numbers are in `docs/experiments.md`).
    _switch(
        "use_position", "No position embeddings",
        "Leaves out the table of position vectors, so each token enters the model as "
        "its embedding alone, with nothing to say where it is.",
        "The loss levels off well short of the full model's, and the samples are mostly "
        "not words (at Tiny size on the built-in sample, a validation loss of 2.26 "
        "without position embeddings against 1.89 with them).",
        "Attention compares tokens with each other but ignores where they are, so "
        "without position vectors, from the letters alone, attention cannot tell "
        "\"spot\" from \"post\" when the model chooses what follows the t: the same "
        "letters come before it. The causal mask "
        "still gives it indirect hints of order (a token's place changes what it can "
        "see), which is the usual explanation of why it still learns a good deal.",
    ),
    _switch(
        "use_causal_mask", "No causal mask",
        "Lets every token attend to the tokens after it as well as before it.",
        "Both the training and the validation loss fall to almost nothing, yet the "
        "samples are poor: at Tiny size on the built-in sample, a page of blank lines.",
        "Each target is the next token, so a model that can see the next token learns "
        "to copy it instead of predicting it. The validation loss is measured the same "
        "way, so it can copy there too. When it writes, there is no next token to copy.",
    ),
    _switch(
        "use_residual", "No residual connections",
        "Each layer's output replaces the residual stream instead of being added to it.",
        "With several layers the loss may hardly fall: with six, at Tiny width on the "
        "built-in sample, it stayed near 3.0 against 1.92 with them, and the first "
        "layers' gradients shrank to almost nothing.",
        "With the connections, every layer only adds a correction, and the gradient has "
        "a direct path back to the first layers. Without them two things go wrong: going "
        "forwards, each attention layer averages positions together, and stacked "
        "without the connections they blur every position towards the same vector, so the output stops depending on the input (known "
        "as rank collapse; not measured here); going backwards, the gradient shrinks at "
        "each layer, so the first layers hardly learn (measured). The run cannot tell "
        "how much each matters.",
    ),
    _switch(
        "use_layer_norm", "No layer norm",
        "Leaves out all the layer norms: the two in each block and the final one.",
        "Learning is slower and the loss ends higher (at Tiny size on the built-in "
        "sample, at twice Tiny's learning rate, 2.23 without layer norm against 1.78 "
        "with it). A model this small "
        "did not break down without it.",
        "Layer norm keeps each token's vector at a steady size, so every layer sees "
        "inputs it is used to. Without it the sizes drift as the weights change, and "
        "each layer must keep adjusting to them.",
    ),
    _switch(
        "use_mlp", "No MLP",
        "Builds every block with attention alone, without its feed-forward layer.",
        "It still learns, but its loss ends higher, with far fewer parameters (at Tiny "
        "size on the built-in sample, 2.34 without the MLP against 1.89 with it, and "
        "42,000 parameters against 108,000).",
        "Attention moves information between tokens; the feed-forward layer is where "
        "each token works on what it has gathered.",
    ),
    _switch(
        "tie_weights", "No weight tying",
        "Gives the output projection its own weights instead of reusing the token "
        "embedding table.",
        "More parameters, and little change in the loss at this size (at Tiny size on "
        "the built-in sample, 1.90 untied against 1.89 tied: no more than the seed "
        "changes it).",
        "Tying lets a token's embedding serve both to read it and to score it as the "
        "next token. It saves a vocabulary's worth of weights; at this scale that is "
        "a modest share of the model.",
    ),
]


def _refuse(message: str) -> LabError:
    return LabError("bad_config", message, "Change the setting named and start the run again.")


def _written(value: int | float) -> str:
    """A number as a refusal writes it: a plain decimal, never an exponent (0.00001, not 1e-05)."""
    return str(value) if isinstance(value, int) else format(Decimal(repr(value)), "f")


def _check_field(field: dict, value) -> None:
    """Raise `bad_config` naming the field if `value` is the wrong type or out of range."""
    name, type = field["name"], field["type"]
    # `True` is an int to Python, but never a sensible number of layers.
    if type == "int" and (isinstance(value, bool) or not isinstance(value, int)):
        raise _refuse(f"{name} must be a whole number, not {value!r}.")
    if type == "float" and (isinstance(value, bool) or not isinstance(value, int | float)):
        raise _refuse(f"{name} must be a number, not {value!r}.")
    # NaN compares false with every limit, so it would slip past the range check.
    if type == "float" and not math.isfinite(value):
        raise _refuse(f"{name} must be a finite number, not {value!r}.")
    if type == "switch" and not isinstance(value, bool):
        raise _refuse(f"{name} must be true or false, not {value!r}.")
    if type in ("text", "choice") and not isinstance(value, str):
        raise _refuse(f"{name} must be text, not {value!r}.")
    if type == "choice" and value not in field["choices"]:
        raise _refuse(f"{name} must be one of {', '.join(field['choices'])}, not {value!r}.")
    if name in {"token_location_id", "checkpoint_location_id"} and value != "local" and not re.fullmatch(r"[0-9a-f]{32}", value):
        raise _refuse(f"{name} must name the lab data folder or a registered storage location.")
    if type == "text" and value == "":
        raise _refuse(f"{name} must not be empty.")
    if field["min"] is not None and value < field["min"]:
        raise _refuse(f"{name} must be at least {_written(field['min'])}, not {_written(value)}.")
    if field["max"] is not None and value > field["max"]:
        raise _refuse(f"{name} must be at most {_written(field['max'])}, not {_written(value)}.")


def _unavailable(reason: str) -> LabError:
    return LabError("ability_unavailable", reason, "Open a Text generator (GPT) model trained with every part switched on.")


class _Recorder:
    """Forward hooks that keep what some of the model's modules read or return, for
    one forward pass, and are removed afterwards (use it in a `with`).

    A loaded adapter is shared by every request, so another request may run the same
    model at the same time on another thread: each hook keeps only what passes through
    on the thread that made the recorder.
    """

    def __init__(self, inputs: list[nn.Module], outputs: list[nn.Module]):
        """Record the input of each module in `inputs`, and the output of each in `outputs`."""
        self.inputs: dict[nn.Module, Tensor] = {}
        self.outputs: dict[nn.Module, Tensor] = {}
        self._watch_inputs, self._watch_outputs = inputs, outputs
        self._handles: list = []
        self._thread = threading.get_ident()

    def __enter__(self) -> Self:
        def keep_input(module, args):
            if threading.get_ident() == self._thread:
                self.inputs[module] = args[0].detach().cpu()

        def keep_output(module, args, output):
            if threading.get_ident() == self._thread:
                self.outputs[module] = output.detach().cpu()

        self._handles = [module.register_forward_pre_hook(keep_input) for module in self._watch_inputs]
        self._handles += [module.register_forward_hook(keep_output) for module in self._watch_outputs]
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()


class _AblatedGPT(nn.Module):
    """The GPT with `edits` applied on every call, for `sampling.generate`, which knows
    nothing of edits. It holds the same model (no copy of the weights)."""

    def __init__(self, model: GPT, edits: Edits):
        """Wrap `model`, to be run with `edits`."""
        super().__init__()
        self.model = model
        self.edits = edits
        self.config = model.config

    def forward(self, idx: Tensor, cache=None) -> tuple[Tensor, Tensor | None]:
        """The logits (B, T, V) of `idx` (B, T) with the edits; generation runs it uncached."""
        return self.model(idx, edits=self.edits)


MAX_EVALUATION_WINDOWS = 8
MAX_EVALUATION_ELEMENTS = 2_000_000


def evaluation_batch_capacity(config, length):
    """How many windows of this length fit both logit and per-layer attention budgets."""
    return min(MAX_EVALUATION_WINDOWS, MAX_EVALUATION_ELEMENTS // (length * config.vocab_size),
               MAX_EVALUATION_ELEMENTS // (config.n_head * length * length))


class GPTAdapter:
    """Explore's and Chat's way into one loaded GPT checkpoint: a `ComponentAdapter`."""

    def __init__(self, model: GPT, tokeniser: Tokeniser):
        """Wrap `model`, already on its device and in evaluation mode, with its tokeniser."""
        self.model = model
        self.tokeniser = tokeniser
        # Set by `GPTKind.load`: whether the weights are read from their step file
        # (mapped), and if not why. A mapped model's `_backing` checks the file's version.
        self.weights_backing: WeightsBacking | None = None
        self._backing: mapped_weights.Backing | None = None

    def check_backing(self) -> None:
        """Raise `checkpoint_changed`, and forget this run's adapters, if this model's
        weights are read from a step file whose version changed since it was verified.

        Every module call of a mapped model checks before and after itself; the methods
        that read weights without a module call, and each caller that uses `model`
        directly, call this after the read and before the result leaves. For a model
        held in memory it does nothing (no system call)."""
        backing = self._backing
        if backing is not None:
            backing.check()

    def _own(self, tensor: Tensor) -> Tensor:
        """`tensor`, a weight, as a result may hold it: for a mapped model a copy, so the
        numbers checked are the numbers returned (a later change to the file cannot reach
        them); for a model in memory the weight itself, as always."""
        return tensor.clone() if self._backing is not None else tensor

    def _ruled_out(self) -> dict[str, str]:
        """The kind's abilities this model's build rules out, each with the reason."""
        config = self.model.config
        reasons = {}
        if not config.use_causal_mask:
            reasons["surprise"] = NO_CAUSAL_MASK
        if not config.use_residual:
            reasons["components"] = NO_RESIDUAL
        if not config.use_mlp:
            reasons["neurons"] = NO_MLP
        return reasons

    def describe(self) -> ArchInfo:
        """The model's shape, parameter count and abilities, and, under `unavailable`,
        why each of the kind's abilities this model lacks is missing.

        A model built without the causal mask offers no `surprise`; one without
        residual connections has no running sum to split (no `components`); one
        without MLPs has no `neurons`.
        """
        config = self.model.config
        unavailable = self._ruled_out()
        return ArchInfo(
            kind="gpt",
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_embd=config.n_embd,
            block_size=config.block_size,
            vocab_size=config.vocab_size,
            parameters=self.model.parameter_count(),
            abilities=[ability for ability in GPT_ABILITIES if ability not in unavailable],
            unavailable=unavailable,
            has_mlp=config.use_mlp,
            has_causal_mask=config.use_causal_mask,
            has_position_embeddings=config.use_position,
            **({"mlp_width": self.model.blocks[0].mlp.fc.out_features} if config.use_mlp else {}),
            **({"weights_backing": dict(self.weights_backing)} if self.weights_backing is not None else {}),
        )

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _check_eval(self) -> None:
        """Require evaluation mode so dropout is off during inspection."""
        if self.model.training:
            raise ValueError("The model must be in evaluation mode (`model.eval()`) before inspection.")

    def _check_ids(self, ids: list[int]) -> None:
        """Refuse an empty prompt, or one longer than the context, as `bad_prompt`."""
        block_size = self.model.config.block_size
        if not ids or len(ids) > block_size:
            raise LabError(
                "bad_prompt",
                f"The prompt is {len(ids)} tokens, but this model reads between 1 and {block_size}.",
                "Shorten the prompt, or write one if it is empty.",
            )

    def _edits(self, ablation: Ablation | None) -> Edits | None:
        """`ablation` checked against this model, or None for no ablation; raises `bad_ablation`."""
        if ablation is None:
            return None
        try:
            return Edits(ablation, self.model.config)
        except ValueError as error:
            raise LabError("bad_ablation", str(error), "Choose heads and MLPs this model has.") from error

    def forward(self, ids: list[int], want: set[str], ablation: Ablation | None = None) -> dict:
        """One forward pass over `ids`: always `"logits"` (T, V), and the extras in
        `want`, with the components `ablation` names switched off (see `model/edits.py`)."""
        unknown = set(want) - FORWARD_EXTRAS
        if unknown:
            raise ValueError(f"Cannot return {sorted(unknown)}; choose from {sorted(FORWARD_EXTRAS)}.")
        self._check_ids(ids)
        edits = self._edits(ablation)

        capture = Capture() if want else None
        idx = torch.tensor([ids], device=self._device())  # (1, T)
        with torch.no_grad():
            logits, _ = self.model(idx, capture=capture, edits=edits)  # (1, T, V)

        # Drop the batch of one: everything the adapter returns is about one prompt.
        out: dict = {"logits": logits[0].detach().cpu()}  # (T, V)
        if "tok_emb" in want:
            out["tok_emb"] = capture.tok_emb[0]  # (T, C); a Capture is already on the CPU
        # A model built without a position table has no position vectors to give.
        if "pos_emb" in want and capture.pos_emb is not None:
            out["pos_emb"] = capture.pos_emb  # (T, C): positions have no batch dimension
        if "attn" in want:
            out["attn"] = [pattern[0] for pattern in capture.attn]  # n_layer of (H, T, T)
        if "resid" in want:
            out["resid"] = [stream[0] for stream in capture.resid]  # n_layer + 1 of (T, C)
        return out

    def forward_logits_batch(self, batch: list[list[int]], *, bounded_cpu: bool = False) -> list[Tensor]:
        """The logits (T_i, V) of each prompt in `batch`, as `forward(ids, set())`
        gives them, with prompts of one length run through the model together.

        Surprise reads a long text as many windows; one call for many of them lets
        the matrix products work on a whole batch at a time, which on a CPU is about
        a fifth faster than one window after another (a Medium model, 20,000 tokens).
        Raises `bad_prompt` for an empty prompt or one longer than the context.
        """
        if bounded_cpu:
            self._check_eval()
            if self._device().type != "cpu" or not self.model.config.use_causal_mask:
                raise ValueError("The held-back comparison requires a causal CPU GPT.")
            if not batch or len(batch) > MAX_EVALUATION_WINDOWS:
                raise ValueError("The number of evaluation windows is outside the batch limit.")
        for ids in batch:
            self._check_ids(ids)
        if bounded_cpu and len(batch) > evaluation_batch_capacity(self.model.config, max(map(len, batch))):
            raise ValueError("The evaluation batch exceeds the logit or attention size limit.")
        by_length: dict[int, list[int]] = {}  # length -> indexes into `batch`
        for index, ids in enumerate(batch):
            by_length.setdefault(len(ids), []).append(index)
        out: list[Tensor] = [torch.empty(0)] * len(batch)
        for indexes in by_length.values():
            idx = torch.tensor([batch[index] for index in indexes], device=self._device())  # (B, T)
            with torch.no_grad():
                logits, _ = self.model(idx)  # (B, T, V)
            logits = logits.detach().cpu()
            for row, index in enumerate(indexes):
                out[index] = logits[row]  # (T, V)
        return out

    def components(self, ids: list[int]) -> dict:
        """What each part of the model adds to the residual stream for `ids`, and what is
        needed to follow one part through to the next-token scores.

        Returns, with L layers, H heads, T tokens, C the width and V the vocabulary:

        - `"embed"` (T, C): the token embedding plus the position embedding, if any;
        - `"heads"` (L, H, T, C): each head's own addition. The output projection is
          linear, so the attention's output is the sum over heads of (that head's mixed
          values, zeros in every other head's slice) through the projection's weight,
          plus its bias once: head h adds z_h @ W[:, hD:(h+1)D].T, with z_h (T, D);
        - `"attn_bias"` (L, T, C): each layer's projection bias, the same at every
          position, kept apart from the heads;
        - `"mlps"` (L, T, C): each MLP's output; zeros for a model built without MLPs.

        So `embed + heads.sum((0, 1)) + attn_bias.sum(0) + mlps.sum(0)` is the final
        residual stream x (T, C). Dropout is off in evaluation mode.

        To score one part on its own, the final norm is held at the scale it had for x:

        - `"final_scale"`: `{"mean_removed", "std" (T, 1), "weight" (C,), "bias" (C,)}`.
          The final layer norm computes (x - mean(x)) / std * weight + bias, the mean
          and variance taken over its C numbers at each position, with
          std = sqrt(var(x) + eps) (T, 1). Taking the mean is linear, so
          with std fixed the norm of x is the sum over parts p of
          (p - mean(p)) / std * weight, plus bias once. Without layer norm it is the
          identity: `mean_removed` False, std 1, weight 1, bias 0.
        - `"final_bias_logits"` (V,): that bias through the output projection,
          head.weight @ bias.
        - `"unembedding"` (V, C): the output projection's weight, head.weight.

        The logits (T, V) are then exactly
        sum over parts p of ((p - mean(p)) / std * weight) @ unembedding.T
        plus `final_bias_logits` (subtract the mean only when `mean_removed`).

        Raises `ability_unavailable` for a model built without residual connections:
        each block replaces the stream instead of adding to it, so there is no running
        sum to split. Raises `bad_prompt` for an empty prompt or one longer than the
        context, and ValueError for a model in training mode (dropout on).
        """
        config = self.model.config
        if not config.use_residual:
            raise _unavailable(NO_RESIDUAL)
        self._check_eval()
        self._check_ids(ids)
        blocks = list(self.model.blocks)
        mlps = [block.mlp for block in blocks if block.mlp is not None]
        capture = Capture()
        idx = torch.tensor([ids], device=self._device())  # (1, T)
        # The heads' mixed values, side by side, are what the output projection reads;
        # each MLP's output is what it adds to the stream.
        with torch.no_grad(), _Recorder([block.attn.proj for block in blocks], mlps) as seen:
            self.model(idx, capture=capture)

        H, C = config.n_head, config.n_embd
        D = C // H
        T = len(ids)
        heads, biases, mlp_outputs = [], [], []
        for block in blocks:
            proj = block.attn.proj
            z = seen.inputs[proj][0].view(T, H, D)  # (T, H, D): each head's mixed values
            W = proj.weight.detach().cpu().view(C, H, D)  # (C, H, D): each head's slice of the weight
            heads.append(torch.einsum("thd,chd->htc", z, W))  # (H, T, C)
            biases.append(self._own(proj.bias.detach().cpu()).expand(T, C))  # (T, C): the same at every position
            if block.mlp is not None:
                mlp_outputs.append(seen.outputs[block.mlp][0])  # (T, C)
            else:
                mlp_outputs.append(torch.zeros(T, C))  # (T, C): an attention-only block

        final = capture.resid[-1][0]  # (T, C): the stream the final norm reads
        ln_f = self.model.ln_f
        if isinstance(ln_f, nn.LayerNorm):
            # The same sums `nn.LayerNorm` does: the spread over the C numbers of each
            # position, without Bessel's correction, plus the norm's eps.
            variance = final.var(dim=-1, keepdim=True, unbiased=False)  # (T, 1)
            scale = {
                "mean_removed": True,
                "std": torch.sqrt(variance + ln_f.eps),  # (T, 1)
                "weight": self._own(ln_f.weight.detach().cpu()),  # (C,)
                "bias": self._own(ln_f.bias.detach().cpu()),  # (C,)
            }
        else:
            scale = {"mean_removed": False, "std": torch.ones(T, 1), "weight": torch.ones(C), "bias": torch.zeros(C)}
        head_weight = self._own(self.model.head.weight.detach().cpu())  # (V, C)
        parts = {
            "embed": capture.resid[0][0],  # (T, C)
            "heads": torch.stack(heads),  # (L, H, T, C)
            "attn_bias": torch.stack(biases),  # (L, T, C)
            "mlps": torch.stack(mlp_outputs),  # (L, T, C)
            "final_scale": scale,
            "final_bias_logits": head_weight @ scale["bias"],  # (V,)
            "unembedding": head_weight,  # (V, C)
        }
        self.check_backing()  # the weights above were read without a module call
        return parts

    def mlp_activations(self, ids: list[int]) -> Tensor:
        """Every MLP neuron's activation for `ids`, after GELU: (L, T, 4C), what each
        MLP's second layer reads. Raises `ability_unavailable` for a model built without
        MLPs, `bad_prompt` for an empty prompt or one longer than the context, and
        ValueError for a model in training mode."""
        # A batch of one; `torch.long` so that an empty prompt reaches the check as ids.
        return self.mlp_activations_batch(torch.tensor([ids], dtype=torch.long))[0]  # (L, T, 4C)

    def mlp_activations_batch(self, batch: Tensor) -> Tensor:
        """`mlp_activations` of each row of `batch` (B, T) in one forward pass:
        (B, L, T, 4C). The neuron index reads a sample of the training text this way,
        a batch of windows at a time. Raises as `mlp_activations` does."""
        if not self.model.config.use_mlp:
            raise _unavailable(NO_MLP)
        self._check_eval()
        for ids in batch.tolist():
            self._check_ids(ids)
        projections = [block.mlp.proj for block in self.model.blocks]
        # What each output projection reads is the MLP's activations after GELU.
        with torch.no_grad(), _Recorder(projections, []) as seen:
            self.model(batch.to(self._device()))
        return torch.stack([seen.inputs[proj] for proj in projections], dim=1)  # (B, L, T, 4C)

    def neuron_readout(self, layer: int) -> dict:
        """Layer `layer`'s MLP output projection, `"output_weights"` (C, 4C), and the
        final norm's `"norm_weight"` (C,) and `"mean_removed"` with the output
        projection `"unembedding"` (V, C): what a neuron writes, and how the stream is
        read out as scores. Raises `ability_unavailable` for a model without MLPs and
        IndexError for a layer it does not have."""
        if not self.model.config.use_mlp:
            raise _unavailable(NO_MLP)
        if not 0 <= layer < self.model.config.n_layer:  # -1 would quietly be the last
            raise IndexError(f"There is no layer {layer}.")
        proj = self.model.blocks[layer].mlp.proj
        ln_f = self.model.ln_f
        C = self.model.config.n_embd
        layer_norm = isinstance(ln_f, nn.LayerNorm)
        readout = {
            "direct_path": self.model.config.use_residual or layer == self.model.config.n_layer - 1,
            "output_weights": self._own(proj.weight.detach().cpu()),  # (C, 4C)
            "norm_weight": self._own(ln_f.weight.detach().cpu()) if layer_norm else torch.ones(C),  # (C,)
            "mean_removed": layer_norm,
            "unembedding": self._own(self.model.head.weight.detach().cpu()),  # (V, C)
        }
        self.check_backing()
        return readout

    def embedding_table(self) -> Tensor:
        """The token embedding table (V, C)."""
        table = self._own(self.model.tok_emb.weight.detach().cpu())
        self.check_backing()
        return table

    def unembed(self, resid: Tensor) -> Tensor:
        """The final layer norm and output projection: (..., C) to (..., V)."""
        with torch.no_grad():
            scores = self.model.unembed(resid.to(self._device())).detach().cpu()
        self.check_backing()  # `GPT.unembed` is a method, not a module call
        return scores

    def generate(self, ids: list[int], ablation: Ablation | None = None, **options) -> Iterator[GenStep]:
        """Continue `ids`; `options` are those of `sampling.generate`.

        With an `ablation`, the text comes from the model with those components switched
        off. It runs without the key-value cache (each step's `cache_used` is False): a
        mean replacement needs every position, which the model refuses to combine with
        the cache. Raises `bad_ablation` at once for one the model cannot apply.
        """
        edits = self._edits(ablation)
        if edits is None:
            return generate(self.model, self.tokeniser, ids, **options)
        return generate(_AblatedGPT(self.model, edits), self.tokeniser, ids, **{**options, "use_cache": False})


class GPTKind:
    """The hand-written GPT, trained from scratch on a dataset."""

    id = "gpt"
    name = "Text generator (GPT)"
    capabilities = ["generate"]
    explore_panels = ["tokens", "embeddings", "attention", "layers", "odds", "step", "compare"]
    abilities: ClassVar[list[str]] = list(GPT_ABILITIES)

    def settings(self) -> dict:
        """The presets (shape and learning rate for each size) and every setting's field."""
        presets = {
            name: {**shape, "learning_rate": LEARNING_RATES[name]} for name, shape in PRESETS.items()
        }
        # Deep copies, so a caller changing what it was given (a field's choices, say)
        # cannot change what the next caller gets.
        return {"presets": presets, "fields": copy.deepcopy(FIELDS)}

    def parameter_count(self, config: dict, vocab_size: int | None) -> int | None:
        """How many parameters the GPT that `config` describes has, with `vocab_size`
        tokens, counted on a model built on PyTorch's "meta" device (shapes only, no
        memory), so the count is exactly `GPT.parameter_count()`. None without a size."""
        if vocab_size is None:
            return None
        with torch.device("meta"):
            model = GPT(model_config(config, vocab_size))
        return model.parameter_count()

    def disk_estimate(self, config: dict, vocab_size: int | None, *, tokeniser_bytes: int = 0) -> dict | None:
        """What a run with `config` will write in checkpoints and snapshots, with
        `vocab_size` tokens: `{"checkpoint_bytes", "snapshot_bytes", "total_bytes"}`
        for all of each together, and how many of each (`"checkpoints"`,
        `"snapshots"`). Metrics are left out: they are small beside the model files.
        None without a vocabulary size."""
        return self.parameter_and_disk_estimate(config, vocab_size, tokeniser_bytes=tokeniser_bytes)[1]

    def step_bytes(self, config: dict, vocab_size: int, *, tokeniser_bytes: int = 0) -> GPTStepBytes:
        """Estimate file sizes individually so disk guards budget for a mature checkpoint."""
        with torch.device("meta"):
            model = GPT(model_config(config, vocab_size))
        return _step_bytes(model, model.parameter_count(), config, tokeniser_bytes)

    def parameter_and_disk_estimate(self, config: dict, vocab_size: int | None, *,
                                    tokeniser_bytes: int = 0) -> tuple[int | None, dict | None]:
        """Count parameters and estimate saved bytes on the same shape-only model."""
        if vocab_size is None:
            return None, None
        with torch.device("meta"):
            model = GPT(model_config(config, vocab_size))
        parameters = model.parameter_count()
        sizes = _step_bytes(model, parameters, config, tokeniser_bytes)
        steps, checkpoint_interval = config["steps"], config["checkpoint_interval"]
        checkpoints = checkpoint_count(steps, checkpoint_interval)
        snapshots = snapshot_count(steps, checkpoint_interval, config.get("snapshot_interval", 0))
        checkpoint_bytes = checkpoints * sizes.checkpoint + sizes.initial
        snapshot_bytes = snapshots * sizes.snapshot
        return parameters, {
            "checkpoint_bytes": checkpoint_bytes,
            "snapshot_bytes": snapshot_bytes,
            "total_bytes": checkpoint_bytes + snapshot_bytes,
            "checkpoints": checkpoints + int(sizes.initial > 0),
            "snapshots": snapshots,
        }

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        """Refuse settings that are missing, of the wrong type or out of range, a width
        that does not split evenly between the heads, and splits shorter than a window."""
        for field in FIELDS:
            # A switch left out keeps its part, as in a run made before switches existed,
            # and a run without a snapshot interval saves no snapshots.
            if field["name"] not in config and (
                field["type"] == "switch" or field["name"] in (
                    "snapshot_interval", "sampling", "token_location_id", "token_read_mode", "checkpoint_location_id",
                )
            ):
                continue
            if field["name"] not in config:
                raise _refuse(f"The setting {field['name']} is missing.")
            _check_field(field, config[field["name"]])

        if config["n_embd"] % config["n_head"] != 0:
            raise _refuse(
                f"n_embd ({config['n_embd']}) must divide evenly between n_head "
                f"({config['n_head']}) attention heads."
            )

        # Every training window is block_size inputs plus one more token for the last
        # target, so each split needs at least that many tokens.
        needed = config["block_size"] + 1
        for split, tokens in (("training", train_tokens), ("validation", val_tokens)):
            if tokens < needed:
                raise LabError(
                    "dataset_too_small",
                    f"The {split} split has {tokens} tokens, but a context length of "
                    f"{config['block_size']} needs at least {needed}.",
                    "Use a shorter context length, or a dataset with more text.",
                )
        # In epochs a pass cuts the text into sequences of block_size, and must hold one batch.
        sequences = (train_tokens - config["block_size"]) // config["block_size"]
        if config.get("sampling") == "epochs" and sequences < config["batch_size"]:
            raise LabError(
                "dataset_too_small",
                f"In epochs the training split holds {sequences} sequences of {config['block_size']} tokens, "
                f"fewer than one batch of {config['batch_size']}.",
                "Use a smaller batch or a shorter context length, random windows, or a dataset with more text.",
            )

    def train(self, ctx: TrainContext) -> None:
        """Train with the GPT training loop."""
        train_gpt(ctx)

    def load(self, run: RunInfo, checkpoint: Path, data_dir: Path, device: str) -> GPTAdapter:
        """Load the step's model and frozen tokeniser. Older steps use their lab tokeniser.

        Where `mapped_weights.eligibility` allows it (this Mac's CPU, the internal disk the
        lab's PyTorch is read from, a disk that passed the probe), the weights are read
        straight from the verified step file through a private mapping, and the model
        checks the file's version around every use (see `GPTAdapter.check_backing`).
        Otherwise they are read into memory, as before; `weights_backing` says which.
        """
        decider = mapped_weights.Decider(device, data_dir)
        backing = None
        try:
            saved, version = read_checkpoint_with_version(checkpoint, map_if=decider,
                                                          on_map_failed=decider.on_map_failed)
            kept = decider.take()
            if kept is not None:
                backing = mapped_weights.Backing(kept, decider.node, lambda: _forget(run.id))
            if "input_evidence" in run.config:
                match = re.fullmatch(r"step_(\d+)\.pt", checkpoint.name)
                step = int(match[1]) if match else saved.get("step")
                raw = verify_step_inputs(saved, run, step, run.config["input_evidence"])
                tokeniser = _saved_tokeniser(saved, raw)
            else:
                tokeniser = load_tokeniser(data_dir, run.config["tokeniser_id"])
            adapter = None
            if backing is not None:
                if not mapped_weights.private_mappings():
                    decider.refuse("mmap_option")  # changed by other code since the decision
                else:
                    adapter = _rebuild(saved, tokeniser, device, checkpoint, need_adopted=True)
                    if adapter is None:
                        decider.refuse("adopt")
            if adapter is None:
                # A mapped read given up is copied into memory the ordinary way.
                adapter = _rebuild(saved, tokeniser, device, checkpoint, adopt=backing is None)
                if backing is not None:
                    backing.check()  # the copy was read from the mapping
                    backing.close()
                    backing = None
            else:
                adapter._backing = backing
                backing.watch(adapter.model)
                weakref.finalize(adapter.model, backing.close)
                backing = None  # the model's now
            adapter.weights_backing = {"mapped": adapter._backing is not None, "reason": decider.decision.reason,
                                       "file_bytes": decider.node.st_size}
            adapter.checkpoint_version = version
            marker = re.fullmatch(r"step_(\d+)\.pt", checkpoint.name)
            adapter.checkpoint_step = int(marker[1]) if marker else saved.get("step")
            adapter.check_backing()  # everything read during the load came from the verified file
            return adapter
        finally:
            decider.close()
            if backing is not None:
                backing.close()


def _saved_tokeniser(saved, raw):
    try:
        tokeniser = tokeniser_from_bytes(raw)
        if tokeniser.vocab_size != saved["config"]["vocab_size"]:
            raise ValueError("Different vocabulary sizes.")
        return tokeniser
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LabError("checkpoint_unreadable", "The step's saved tokeniser could not be rebuilt.",
                       "Open another checkpoint.") from error


def checkpoint_changed(step: int) -> LabError:
    """A file selected for a comparison has since been replaced or removed."""
    return LabError("checkpoint_changed", f"The saved file for step {step} changed during the comparison.",
                    "Check the saved steps and compare them again.", status=409)


def load_verified_gpt(store: RunStore, run: RunInfo, step: int, *, expected_evidence: dict,
                      max_checkpoint_bytes: int, preflight=None, expected_version: tuple[int, ...] | None = None,
                      full_checkpoint: bool = False, observe_lesson: Callable[[dict, object], None] | None = None
                      ) -> GPTAdapter:
    """Open one causal GPT step on the CPU, bound to the comparison's exact inputs."""
    if run.kind != "gpt" or type(step) is not int or step not in run.steps_available:
        raise LabError("checkpoint_not_found", "Choose a saved step of a GPT run.", status=404)
    if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes < 1:
        raise ValueError("The checkpoint byte limit must be a positive integer.")
    if full_checkpoint:
        require_full_checkpoint(run, step)
    with store.open_step(run, step, full_checkpoint=full_checkpoint, require_settled=True) as entry, entry.for_kind() as path:
        version = step_file_version(entry.stat())
        if expected_version is not None and version != expected_version:
            raise checkpoint_changed(step)
        try:
            saved = read_checkpoint(path, max_checkpoint_bytes=max_checkpoint_bytes, expected_version=version)
        except LabError as error:
            if expected_version is not None and error.code == "input_evidence_mismatch":
                raise checkpoint_changed(step) from error
            raise
        if full_checkpoint and (not isinstance(saved.get("optimiser"), dict)
                                or not isinstance(saved.get("batch_rng"), Tensor)):
            raise LabError("checkpoint_unreadable", f"The file at step {step} does not hold a full checkpoint.",
                           "Choose another full checkpoint.", status=409)
        raw = verify_step_inputs(saved, run, step, expected_evidence)
        if saved["config"].get("use_causal_mask", True) is not True:
            raise _unavailable(NO_CAUSAL_MASK)
        if preflight is not None:
            preflight(saved["config"])
        tokeniser = _saved_tokeniser(saved, raw)
        # A new head count, residual switch or mask can change the computation
        # without changing any saved tensor's shape. Compare effective settings
        # using the same defaults as reconstruction, including older switches.
        try:
            catalogue = model_config(run.config, run.config.get("vocab_size", tokeniser.vocab_size))
            checkpoint = model_config(saved["config"], saved["config"]["vocab_size"])
        except (KeyError, TypeError) as exc:
            raise mismatch("The run or checkpoint is missing a GPT architecture setting.") from exc
        for field, value in vars(checkpoint).items():
            recorded = getattr(catalogue, field)
            if field == "dropout":
                # JSON permits both 0 and 0.0 for this continuous rate.
                compatible_types = type(recorded) in (int, float) and type(value) in (int, float)
            else:
                compatible_types = type(recorded) is type(value)
            if not compatible_types or recorded != value:
                raise mismatch(f"The GPT architecture setting {field} differs between the run and its saved step.")
        adapter = _rebuild(saved, tokeniser, "cpu", path)
        # The reader checked this version against the actual descriptor before and after Torch read it.
        adapter.checkpoint_version = version
        adapter.checkpoint_step = step
        if observe_lesson is not None:
            observe_lesson(saved["config"], saved.get("lesson_evaluation"))
        return adapter


def for_assign(state: dict) -> OrderedDict:
    """`state` to pass to `load_state_dict(assign=True)`, which records "assign" in the
    dictionary's `_metadata` (PyTorch 2.15.0): a later ordinary load of the same
    dictionary would then assign too, sharing its tensors and untying a tied model. So
    the load gets a copy with a copy of the metadata, and `state` is left as it was.
    """
    copied = OrderedDict(state)
    metadata = getattr(state, "_metadata", None)
    if metadata is not None:
        copied._metadata = OrderedDict((key, dict(value)) for key, value in metadata.items())
    return copied


def _adoptable(saved_model: dict, tie_weights: bool) -> bool:
    """Whether the tensors read from a step file can become the model's own as they are.

    The ordinary path copies each saved tensor into a float32 weight of its own, so it
    turns any other type into float32, any layout into a plain one, and a tied file's
    two tables into one (the later key's values win). Adopted, a tensor keeps its type,
    layout and storage, so only a file the lab saved in the ordinary way is adopted:
    every tensor float32, contiguous and the whole of its own storage, and no two
    sharing a storage except a tied model's embedding table and output layer, which
    `torch.save` keeps as one.
    """
    if not isinstance(saved_model, dict) or not all(isinstance(t, Tensor) for t in saved_model.values()):
        return False
    owners: dict[int, list[str]] = {}
    for name, tensor in saved_model.items():
        if (tensor.dtype != torch.float32 or tensor.layout != torch.strided or tensor.is_meta
                or tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != tensor.nbytes):
            return False
        owners.setdefault(tensor.untyped_storage().data_ptr(), []).append(name)
    shared = [sorted(names) for names in owners.values() if len(names) > 1]
    if not tie_weights:
        return not shared
    return (shared == [["head.weight", "tok_emb.weight"]]
            and saved_model["head.weight"].shape == saved_model["tok_emb.weight"].shape)


def _adopt(saved_model: dict, config: GPTConfig) -> GPT | None:
    """The model for `config` holding the tensors read from its step file, or None when
    the file must be rebuilt the ordinary way (see `_adoptable`).

    The ordinary way draws random starting weights and then copies the saved ones over
    them, so for a moment the weights are held twice. Here the shape is built on
    PyTorch's meta device, which gives tensors a shape and no numbers, and the saved
    tensors are put in their place (`assign=True`): no second copy is made.
    """
    if not _adoptable(saved_model, config.tie_weights):
        return None
    # Building on the meta device draws nothing, but the generator is left exactly as
    # the ordinary build leaves it all the same (see GLOBAL_RNG_LOCK).
    with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]), torch.device("meta"):
        model = GPT(config)
    model.load_state_dict(for_assign(saved_model), strict=True, assign=True)
    if config.tie_weights:
        # `assign` gives the output layer its own parameter over the same storage;
        # make it the embedding table itself again, as `GPT.__init__` ties them.
        model.head.weight = model.tok_emb.weight
    left = [name for name, tensor in chain(model.named_parameters(), model.named_buffers()) if tensor.is_meta]
    if left:
        raise RuntimeError(f"The step file holds no numbers for {', '.join(left)}.")
    return model


def _forget(run_id: str) -> None:
    """Forget every adapter of `run_id`: one of its mapped step files changed."""
    from modellab.kinds import registry

    registry.forget_adapters(run_id)


def _rebuild(saved: dict, tokeniser: Tokeniser, device: str, checkpoint: Path, *, adopt: bool = True,
             need_adopted: bool = False) -> GPTAdapter | None:
    """The adapter for the model `saved` holds. With `adopt` the saved tensors become the
    model's own where they can (`_adopt`); with `need_adopted`, None where they cannot.
    Without `adopt` they are copied into a model of its own (a mapped read given up)."""
    try:
        config = saved["config"]
        shape = model_config(config, config["vocab_size"])
        model = _adopt(saved["model"], shape) if adopt else None
        if model is None and need_adopted:
            return None
        if model is None:
            # Building draws starting weights (overwritten below) from the shared
            # generator, so it waits for anyone seeding it (see GLOBAL_RNG_LOCK).
            with GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
                model = GPT(shape)
            model.load_state_dict(saved["model"])
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        # Readable, but its settings or weights do not make a model (edited, or from
        # another version of the lab).
        raise LabError(
            "checkpoint_unreadable",
            f"The checkpoint {checkpoint.name} does not hold a model this lab can rebuild ({type(error).__name__}).",
            "Open another checkpoint",
        ) from error
    model.to(device).eval()  # evaluation mode: dropout is for training only
    return GPTAdapter(model, tokeniser)
