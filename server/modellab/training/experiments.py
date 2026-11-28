"""Guided experiments: a baseline run and a variant with one thing changed, to compare.

The catalogue below lists each experiment the Train screen offers: the question it
asks, what to look for and why, where in the lab to look, and the settings of its two
runs as changes to the Tiny preset. Starting one creates both runs at once, tagged
with the experiment and queued in order (the baseline first), and records it under
`<data>/experiments/<id>.json` with a copy of the entry's wording as it was then.

`look_for` and `why` say what is expected; they are rewritten to what was actually
observed once every experiment has been run on the built-in sample text, and the
numbers measured then go in `measured`.
"""

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict

from modellab.errors import LabError
from modellab.kinds import registry

# Every experiment trains the hand-written GPT.
KIND = "gpt"

# The settings an experiment's request may not change: the request names them itself.
OWN_SETTINGS = {"dataset_id", "tokeniser_id"}

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# Where a comparison of the two runs is read. The Compare view arrives with the web
# screens; its name here is what the experiment page links to.
COMPARE_LOSS = "Runs → Compare: the loss chart (training and validation)"
COMPARE_SAMPLES = "Runs → Compare: the samples side by side"


class Experiment(TypedDict):
    """One guided experiment in the catalogue."""

    id: str
    title: str
    question: str  # what the experiment asks, in a sentence
    look_for: str  # what to compare between the two runs
    why: str  # why the difference happens
    where: str  # the screen and panel to open
    base: dict  # changes to the Tiny preset for the baseline run
    variant: dict  # changes to the Tiny preset for the variant run
    needs: list[Literal["variant_tokeniser"]]  # what the request must bring besides a dataset and tokeniser
    measured: dict | None  # what real runs showed, once measured; None until then


def _entry(id, title, question, look_for, why, where, base, variant, needs=()) -> Experiment:
    return Experiment(
        id=id,
        title=title,
        question=question,
        look_for=look_for,
        why=why,
        where=where,
        base=base,
        variant=variant,
        needs=list(needs),
        measured=None,
    )


CATALOGUE: list[Experiment] = [
    # The break-it switches: the variant removes one part, everything else as the baseline.
    _entry(
        "no_position", "No position embeddings",
        "How much does the model rely on knowing where each token is?",
        "The variant's validation loss is expected to level off above the baseline's.",
        "Attention compares tokens with each other but not their places, so without "
        "position vectors the model has only indirect hints of order.",
        COMPARE_LOSS,
        {}, {"use_position": False},
    ),
    _entry(
        "no_causal_mask", "No causal mask",
        "What happens if every token can see the tokens after it while training?",
        "The variant's training loss is expected to fall well below the baseline's, while "
        "its samples are worse.",
        "Each target is the next token, so a model that can see the next token can copy it "
        "instead of predicting it. When it writes, there is no next token to copy.",
        COMPARE_SAMPLES,
        {}, {"use_causal_mask": False},
    ),
    _entry(
        "no_residual", "No residual connections",
        "What do the residual connections do for a deeper model?",
        "The variant's loss is expected to fall more slowly than the baseline's. Both runs "
        "use six layers, because with Tiny's two there is little depth for the connections "
        "to help with.",
        "With the connections each layer adds a correction, and the gradient has a direct "
        "path back to the first layers. Without them everything must pass through every "
        "layer, both ways.",
        COMPARE_LOSS,
        {"n_layer": 6}, {"n_layer": 6, "use_residual": False},
    ),
    _entry(
        "no_layer_norm", "No layer norm",
        "Does the model still train steadily without layer norm?",
        "The variant's loss is expected to be less steady, and it may break down. Both runs "
        "use twice Tiny's learning rate, where steadiness matters more.",
        "Layer norm keeps each token's vector at a steady size, so every layer sees inputs "
        "it is used to; without it the sizes drift as the weights change.",
        COMPARE_LOSS,
        {"learning_rate": 6e-3}, {"learning_rate": 6e-3, "use_layer_norm": False},
    ),
    _entry(
        "no_mlp", "Attention only (no MLP)",
        "What does the feed-forward layer in each block add?",
        "The variant is expected to still learn, with a higher final loss and far fewer "
        "parameters.",
        "Attention moves information between tokens; the feed-forward layer is where each "
        "token works on what it has gathered.",
        COMPARE_LOSS,
        {}, {"use_mlp": False},
    ),
    _entry(
        "no_weight_tying", "No weight tying",
        "Does sharing the embedding table with the output layer matter at this size?",
        "The variant has more parameters; its loss is expected to differ little from the "
        "baseline's.",
        "Tying lets one table both read a token and score it as the next token. It saves a "
        "vocabulary's worth of weights, a modest share of a small model.",
        COMPARE_LOSS,
        {}, {"tie_weights": False},
    ),
    _entry(
        "no_warmup", "No learning-rate warm-up",
        "Why does the learning rate start small?",
        "The variant may show a bump in the loss in its first steps that the baseline does "
        "not. Both runs use twice Tiny's learning rate, where the start matters more.",
        "An untrained model's first gradients are large and point in unreliable directions; "
        "a full-size step on them can throw the weights off before training settles.",
        COMPARE_LOSS,
        {"learning_rate": 6e-3}, {"learning_rate": 6e-3, "warmup_steps": 0},
    ),
    _entry(
        "no_grad_clip", "No gradient clipping",
        "What does clipping the gradient protect against?",
        "The variant may show occasional jumps in the loss that the baseline does not; at "
        "this size clipping may seldom act, and then the two runs look alike.",
        "A rare, unusually large gradient can swamp the optimiser's running averages for a "
        "while; clipping scales such a gradient down before the optimiser sees it.",
        COMPARE_LOSS,
        {}, {"grad_clip": 0.0},
    ),
    # The classic settings.
    _entry(
        "learning_rate_too_high", "Learning rate too high",
        "What happens when each step is far too big?",
        "The variant's loss is expected to jump about and stay well above the baseline's, "
        "or to break down.",
        "Too big a step overshoots the low ground the gradient points to, so each step can "
        "undo the last.",
        COMPARE_LOSS,
        {}, {"learning_rate": 0.05},
    ),
    _entry(
        "learning_rate_too_low", "Learning rate too low",
        "What happens when each step is far too small?",
        "The variant's loss is expected to fall smoothly but slowly, ending well above the "
        "baseline's.",
        "Each step moves the weights only a little, so the run ends before they have got far.",
        COMPARE_LOSS,
        {}, {"learning_rate": 1e-4},
    ),
    _entry(
        "one_head_or_four", "One head against four",
        "Do several narrow attention heads beat one wide one?",
        "The two losses are expected to be close; the four-head baseline may end a little "
        "lower.",
        "Every head shares out the same width. Several heads can each follow a different "
        "pattern at once, but each is narrower.",
        COMPARE_LOSS,
        {"n_head": 4}, {"n_head": 1},
    ),
    _entry(
        "wide_or_deep", "Wide and shallow against narrow and deep",
        "With about the same number of parameters, is it better to be wide or deep?",
        "The baseline (one layer, width 128) and the variant (eight layers, width 48) have "
        "similar sizes; compare how fast and how far each loss falls, and how long each step "
        "takes.",
        "Width gives each token more room to carry information; depth gives more rounds of "
        "gathering and working on it. A deep narrow model also takes more, smaller sums per "
        "step.",
        COMPARE_LOSS,
        {"n_layer": 1, "n_embd": 128, "n_head": 4}, {"n_layer": 8, "n_embd": 48, "n_head": 4},
    ),
    _entry(
        "tiny_context", "A tiny context",
        "What does a model lose when it can only see eight tokens back?",
        "The variant's loss is expected to end higher, and its samples to lose the thread "
        "sooner.",
        "A model can only use what is in its window. With eight characters it sees part of a "
        "word or two, so it can learn spelling but little beyond.",
        COMPARE_SAMPLES,
        {}, {"block_size": 8},
    ),
    _entry(
        "characters_or_byte_pairs", "Characters against byte-pair tokens",
        "How does the way the text is cut into tokens change what the model learns?",
        "Compare the samples rather than the loss numbers: a loss per byte-pair token and a "
        "loss per character are not on the same scale. The byte-pair run sees more text per "
        "step, in the same window.",
        "A byte-pair token is often a whole word or part of one, so each prediction covers "
        "more text; but there are many more tokens to learn, each seen less often.",
        COMPARE_SAMPLES,
        {}, {},
        needs=["variant_tokeniser"],
    ),
    _entry(
        "overfitting", "Overfitting a tiny dataset",
        "What happens when a model trains too long on too little text, and does dropout help?",
        "Choose a small dataset (a few paragraphs). The baseline's training loss is expected "
        "to keep falling while its validation loss turns and rises; the variant, with "
        "dropout, is expected to turn later or less.",
        "A model with more room than the text needs can learn the training text by heart, "
        "which does not help with text it has not seen. Dropout makes learning it by heart "
        "harder.",
        COMPARE_LOSS,
        {"steps": 1500, "dropout": 0.0}, {"steps": 1500, "dropout": 0.2},
    ),
]


def find(catalogue_id: str) -> Experiment:
    """The catalogue entry with this id; raises `experiment_not_in_catalogue`."""
    for entry in CATALOGUE:
        if entry["id"] == catalogue_id:
            return entry
    raise LabError(
        "experiment_not_in_catalogue",
        f"There is no guided experiment {catalogue_id!r}.",
        "Choose one of the experiments the lab lists.",
        status=404,
    )


def _check_overrides(entry: Experiment, overrides: dict) -> None:
    """Refuse a change to a setting the GPT does not have, to the dataset or tokeniser
    (which the request names on its own), or to a setting the experiment sets itself
    (changing it would undo what the experiment compares). Values are checked with the
    whole config."""
    names = {field["name"] for field in registry.get(KIND).settings()["fields"]}
    for name in overrides:
        if name in entry["base"] or name in entry["variant"]:
            raise LabError(
                "bad_config",
                f"The experiment {entry['title']!r} sets {name} itself: it is part of what the experiment compares.",
                f"Leave {name} out of the changes, or start a run of your own instead.",
            )
        if name in OWN_SETTINGS:
            raise LabError(
                "bad_config",
                f"The setting {name} is given on its own, not among the changes.",
                "Name the dataset and tokenisers in the request itself.",
            )
        if name not in names:
            raise LabError("bad_config", f"There is no setting {name!r}.", "Change only settings the form lists.")


def build_configs(
    entry: Experiment, dataset_id: str, tokeniser_id: str, variant_tokeniser_id: str | None, overrides: dict
) -> tuple[dict, dict]:
    """The baseline's and the variant's settings: the GPT's defaults, then the Tiny
    preset, then the entry's changes for that run, then the request's `overrides`
    (the same for both, such as a number of steps). The variant uses
    `variant_tokeniser_id` when the entry needs one. Not yet checked."""
    _check_overrides(entry, overrides)
    settings = registry.get(KIND).settings()
    defaults = {field["name"]: field["default"] for field in settings["fields"]}
    tiny = settings["presets"]["tiny"]

    def config(changes: dict, tokeniser: str) -> dict:
        return {**defaults, **tiny, **changes, **overrides, "dataset_id": dataset_id, "tokeniser_id": tokeniser}

    variant_tokeniser = variant_tokeniser_id if "variant_tokeniser" in entry["needs"] else tokeniser_id
    return config(entry["base"], tokeniser_id), config(entry["variant"], variant_tokeniser)


class ExperimentStore:
    """The experiments started, one JSON file each under `<data_dir>/experiments/`."""

    def __init__(self, data_dir: Path):
        """A store over `data_dir`; nothing is written until an experiment is recorded."""
        self.root = Path(data_dir) / "experiments"

    @staticmethod
    def new_id() -> str:
        """An id for an experiment about to be started (its runs are tagged with it first)."""
        return uuid.uuid4().hex[:12]

    def record(self, experiment_id: str, entry: Experiment, run_ids: list[str]) -> dict:
        """Store the experiment `experiment_id`, started from `entry`, with its runs, and
        a copy of the entry's wording as it is now (the catalogue's may change later)."""
        record = {
            "id": experiment_id,
            "catalogue_id": entry["id"],
            "title": entry["title"],
            "created_at": datetime.now(UTC).isoformat(timespec="microseconds"),
            "run_ids": run_ids,
            "question": entry["question"],
            "look_for": entry["look_for"],
            "why": entry["why"],
            "where": entry["where"],
        }
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{experiment_id}.json"
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)
        return record

    def remove(self, experiment_id: str) -> None:
        """Forget a record whose runs could not be made after all."""
        (self.root / f"{experiment_id}.json").unlink(missing_ok=True)

    def get(self, experiment_id: str) -> dict:
        """The experiment with this id; raises `experiment_not_found`."""
        path = self.root / f"{experiment_id}.json"
        if not _ID_PATTERN.fullmatch(experiment_id) or not path.is_file():
            raise LabError(
                "experiment_not_found",
                f"There is no experiment with the id {experiment_id!r}.",
                "Choose an experiment from the list, or start a new one.",
                status=404,
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise LabError(
                "experiment_unreadable",
                f"The experiment {experiment_id}'s file cannot be read ({type(error).__name__}).",
                f"Delete experiments/{experiment_id}.json from the data folder; its runs are not affected.",
                status=500,
            ) from error

    def list(self) -> list[dict]:
        """Every experiment started, newest first; one whose file cannot be read is left out."""
        if not self.root.is_dir():
            return []
        found = []
        for path in self.root.glob("*.json"):
            try:
                found.append(self.get(path.stem))
            except LabError:
                continue
        return sorted(found, key=lambda record: (record["created_at"], record["id"]), reverse=True)
