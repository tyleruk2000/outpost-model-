"""The first model kind: the hand-written GPT, a text generator trained from scratch.

The kind is the GPT's entry in the lab: its settings form (with what each setting
does and what goes wrong when it is set too low or too high), the checks a run's
settings must pass, its training loop (`training/loop.py`), and an adapter through
which Explore and Chat talk to a trained checkpoint.
"""

import copy
import math
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

from modellab.errors import LabError
from modellab.kinds.base import ArchInfo, TrainContext
from modellab.model.gpt import GPT, PRESETS, Capture
from modellab.model.sampling import GenStep, generate
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import load_tokeniser
from modellab.training.loop import model_config, read_checkpoint, train_gpt
from modellab.training.runs import RunInfo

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
FLOAT32_BYTES = 4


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
        "How the text is cut into tokens, the pieces the model reads and predicts one at "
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
        "A short context means the model cannot see far back: samples lose track of a "
        "sentence half-way through it.",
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
        "How strongly every weight is pulled towards zero at each step, so the model "
        "keeps only the weights it really needs.",
        "With none, the weights can grow large to fit the training text exactly, and the "
        "validation loss suffers.",
        "Too strong a pull stops the weights from growing enough to learn; the loss stays high.",
    ),
    _field(
        "grad_clip", "Gradient clipping", "float", 1.0, 0.0, 100.0,
        "The largest a step's combined gradient may be. A bigger one is scaled down to "
        "this size before the optimiser sees it, so one unusual batch cannot swamp "
        "AdamW's running averages and throw the weights off. 0 switches clipping off.",
        "Clipping almost every step does not make the steps smaller (AdamW scales its "
        "step to the learning rate's size either way), but it hides which batches were "
        "unusual, so a real spike is treated like any other step.",
        "Set high, clipping never happens: a rare huge gradient dominates AdamW's "
        "running averages for a while, and shows as a spike in the loss.",
    ),
    _field(
        "seed", "Seed", "int", 0, 0, 2**31 - 1,
        "Fixes the starting weights and the order of the batches, so the same settings "
        "always train the same model. Change it to see how much is luck.",
        "Any number is as good as any other; 0 is simply the default.",
        "Any number is as good as any other; very large numbers are refused.",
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
        "snapshot_interval", "Snapshot every", "int", 0, 0, 100_000,
        "How many steps between snapshots, 0 for none. A snapshot is the model's weights "
        "alone, without the optimiser's running averages: about a third of the size of a "
        "checkpoint. Explore, Chat and the timeline open it like a checkpoint, but a run "
        "cannot carry on from it. A step that saves a checkpoint saves no snapshot.",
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
    # The break-it switches. Each value is the `GPTConfig` field of the same name:
    # True (the default) keeps the part. The form shows each as a switch that is on
    # when the part is removed (`"removes": True`), under the group "Break it".
    # `look_for` is what is expected to happen; it is rewritten once each effect has
    # been measured on real runs.
    _switch(
        "use_position", "No position embeddings",
        "Leaves out the table of position vectors, so each token enters the model as "
        "its embedding alone, with nothing to say where it is.",
        "The loss stops falling well short of the full model's.",
        "Attention compares tokens with each other but ignores where they are, so "
        "without position vectors the model cannot tell \"dog bites man\" from "
        "\"man bites dog\".",
    ),
    _switch(
        "use_causal_mask", "No causal mask",
        "Lets every token attend to the tokens after it as well as before it.",
        "The loss falls much lower than usual, yet the samples are poor.",
        "Each target is the next token, so a model that can see the next token learns "
        "to copy it instead of predicting it. When it writes, there is no next token "
        "to copy.",
    ),
    _switch(
        "use_residual", "No residual connections",
        "Each layer's output replaces the residual stream instead of being added to it.",
        "The loss falls more slowly than with them, more so the more layers there are.",
        "With the connections, every layer only adds a correction, and the gradient has "
        "a direct path back to the first layers. Without them, everything must pass "
        "through every layer, both ways.",
    ),
    _switch(
        "use_layer_norm", "No layer norm",
        "Leaves out all the layer norms: the two in each block and the final one.",
        "Training is less steady: the loss may jump about, and a learning rate that "
        "suits the full model may make it break down.",
        "Layer norm keeps each token's vector at a steady size, so every layer sees "
        "inputs it is used to. Without it the sizes drift as the weights change.",
    ),
    _switch(
        "use_mlp", "No MLP",
        "Builds every block with attention alone, without its feed-forward layer.",
        "It still learns, but its loss ends higher, with far fewer parameters.",
        "Attention moves information between tokens; the feed-forward layer is where "
        "each token works on what it has gathered.",
    ),
    _switch(
        "tie_weights", "No weight tying",
        "Gives the output projection its own weights instead of reusing the token "
        "embedding table.",
        "More parameters, and little change in the loss at this size.",
        "Tying lets a token's embedding serve both to read it and to score it as the "
        "next token. It saves a vocabulary's worth of weights; at this scale that is "
        "a modest share of the model.",
    ),
]


def _refuse(message: str) -> LabError:
    return LabError("bad_config", message, "Change the setting named and start the run again.")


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
    if type == "text" and value == "":
        raise _refuse(f"{name} must not be empty.")
    if field["min"] is not None and value < field["min"]:
        raise _refuse(f"{name} must be at least {field['min']}, not {value}.")
    if field["max"] is not None and value > field["max"]:
        raise _refuse(f"{name} must be at most {field['max']}, not {value}.")


class GPTAdapter:
    """Explore's and Chat's way into one loaded GPT checkpoint: a `GeneratingAdapter`."""

    def __init__(self, model: GPT, tokeniser: Tokeniser):
        """Wrap `model`, already on its device and in evaluation mode, with its tokeniser."""
        self.model = model
        self.tokeniser = tokeniser

    def describe(self) -> ArchInfo:
        """The model's shape and parameter count."""
        config = self.model.config
        return ArchInfo(
            kind="gpt",
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_embd=config.n_embd,
            block_size=config.block_size,
            vocab_size=config.vocab_size,
            parameters=self.model.parameter_count(),
        )

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(self, ids: list[int], want: set[str]) -> dict:
        """One forward pass over `ids`: always `"logits"` (T, V), and the extras in `want`."""
        unknown = set(want) - FORWARD_EXTRAS
        if unknown:
            raise ValueError(f"Cannot return {sorted(unknown)}; choose from {sorted(FORWARD_EXTRAS)}.")
        block_size = self.model.config.block_size
        if not ids or len(ids) > block_size:
            raise LabError(
                "bad_prompt",
                f"The prompt is {len(ids)} tokens, but this model reads between 1 and {block_size}.",
                "Shorten the prompt, or write one if it is empty.",
            )

        capture = Capture() if want else None
        idx = torch.tensor([ids], device=self._device())  # (1, T)
        with torch.no_grad():
            logits, _ = self.model(idx, capture=capture)  # (1, T, V)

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

    def embedding_table(self) -> Tensor:
        """The token embedding table (V, C)."""
        return self.model.tok_emb.weight.detach().cpu()

    def unembed(self, resid: Tensor) -> Tensor:
        """The final layer norm and output projection: (..., C) to (..., V)."""
        with torch.no_grad():
            return self.model.unembed(resid.to(self._device())).detach().cpu()

    def generate(self, ids: list[int], **options) -> Iterator[GenStep]:
        """Continue `ids`; `options` are those of `sampling.generate`."""
        return generate(self.model, self.tokeniser, ids, **options)


class GPTKind:
    """The hand-written GPT, trained from scratch on a dataset."""

    id = "gpt"
    name = "Text generator (GPT)"
    capabilities = ["generate"]
    explore_panels = ["tokens", "embeddings", "attention", "layers", "odds", "step", "compare"]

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

    def disk_estimate(self, config: dict, vocab_size: int | None) -> dict | None:
        """What a run with `config` will write in checkpoints and snapshots, with
        `vocab_size` tokens: `{"checkpoint_bytes", "snapshot_bytes", "total_bytes"}`
        for all of each together, and how many of each (`"checkpoints"`,
        `"snapshots"`). Metrics are left out: they are small beside the model files.
        None without a vocabulary size."""
        if vocab_size is None:
            return None
        with torch.device("meta"):
            model = GPT(model_config(config, vocab_size))
        parameters = model.parameter_count()
        entries = len(model.state_dict())
        # A tied output projection shares the embedding's numbers, which are saved once.
        weights = parameters * FLOAT32_BYTES
        # A snapshot is the weights; a checkpoint adds AdamW's two running averages of
        # every weight (each the same size as the weights).
        per_snapshot = weights + SNAPSHOT_BYTES_PER_ENTRY * entries
        per_checkpoint = 3 * weights + CHECKPOINT_BYTES_PER_ENTRY * entries + CHECKPOINT_FIXED_BYTES
        steps, checkpoint_interval = config["steps"], config["checkpoint_interval"]
        checkpoints = checkpoint_count(steps, checkpoint_interval)
        snapshots = snapshot_count(steps, checkpoint_interval, config.get("snapshot_interval", 0))
        checkpoint_bytes, snapshot_bytes = checkpoints * per_checkpoint, snapshots * per_snapshot
        return {
            "checkpoint_bytes": checkpoint_bytes,
            "snapshot_bytes": snapshot_bytes,
            "total_bytes": checkpoint_bytes + snapshot_bytes,
            "checkpoints": checkpoints,
            "snapshots": snapshots,
        }

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        """Refuse settings that are missing, of the wrong type or out of range, a width
        that does not split evenly between the heads, and splits shorter than a window."""
        for field in FIELDS:
            # A switch left out keeps its part, as in a run made before switches existed,
            # and a run without a snapshot interval saves no snapshots.
            if field["name"] not in config and (field["type"] == "switch" or field["name"] == "snapshot_interval"):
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

    def train(self, ctx: TrainContext) -> None:
        """Train with the GPT training loop."""
        train_gpt(ctx)

    def load(self, run: RunInfo, checkpoint: Path, data_dir: Path, device: str) -> GPTAdapter:
        """Rebuild the model from the checkpoint's own config, load its weights and
        the run's lab tokeniser. `checkpoint` may be a full checkpoint or a snapshot:
        only the weights and the config are read, which both hold."""
        tokeniser = load_tokeniser(data_dir, run.config["tokeniser_id"])
        # Loaded onto the CPU first, then moved: a checkpoint saved on one device then
        # opens on any other.
        saved = read_checkpoint(checkpoint)
        try:
            config = saved["config"]
            model = GPT(model_config(config, config["vocab_size"]))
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
