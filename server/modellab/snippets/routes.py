"""HTTP routes for the snippets: `GET /api/snippets` lists them, `POST /api/snippets/{name}`
writes one with a panel's own values filled in.

Every value is checked here before a template sees it, as the panel's own route would
check it (a layer the model has, a token in its vocabulary, a part it can switch off),
so a program is never written for a question the panel would refuse. The request's
fields are strict: whole numbers must be whole numbers (not `true`, not `"3"`), a run
id is twelve hex digits, a parameter name is letters, digits, dots and underscores.
"""

from pathlib import Path
from typing import Annotated, Literal

import torch
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, Strict

from modellab.errors import LabError
from modellab.inspect import surprise, timeline
from modellab.inspect.service import resolve_prompt, switch_off
from modellab.kinds import registry
from modellab.kinds.base import require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.lab import Lab, trainer_checkpoint
from modellab.model.gpt import GPT
from modellab.generation_limits import GPT_LIMITS
from modellab.snippets.templates import (
    BLOCK_OPERATIONS,
    EMBEDDING_OPERATIONS,
    MAX_TEXT_CHARS,
    OPERATIONS,
    TEMPLATES,
    Filled,
    saved_sample,
)
from modellab.tokenisers.prompt import prompt_ids
from modellab.tokenisers.store import load_tokeniser
from modellab.training import loop
from modellab.training import one_step as stepping
from modellab.training.runs import RunInfo, RunStore

router = APIRouter()

Whole = Annotated[int, Strict()]
MAX_IDS = 4_096  # the most token ids a program writes out
MAX_TEXT = 100_000  # the longest text a request may send (a longer one would be refused anyway)
# As generation takes them (`generation_limits.py GPT_LIMITS`): a panel's settings reproduce here.
MAX_NEW_TOKENS = GPT_LIMITS.max_new_tokens.maximum
MAX_SEED = GPT_LIMITS.seed.maximum


class Part(BaseModel):
    """One part to switch off, as Explore names it."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["head", "mlp", "block"]
    layer: Whole = Field(ge=0)
    head: Whole | None = Field(default=None, ge=0)


class SwitchedOff(BaseModel):
    """The parts switched off, and what replaces them."""

    model_config = ConfigDict(extra="forbid")
    components: list[Part] = Field(max_length=200)
    mode: Literal["zero", "mean"]


class Weight(BaseModel):
    """One weight of the model: a parameter's name and its index in it."""

    model_config = ConfigDict(extra="forbid")
    parameter: str = Field(pattern=r"^[A-Za-z0-9_.]{1,100}$")
    index: list[Whole] = Field(min_length=1, max_length=4)


PATCH_POSITIONS = 32  # "Swap one activation" patches prompts of at most 32 tokens (`interventions/pairs.py`)


class PatchSite(BaseModel):
    """One cell of a patching map: the corrupted prompt, the two answers and where to copy."""

    model_config = ConfigDict(extra="forbid")
    corrupted_ids: list[Whole] = Field(min_length=2, max_length=PATCH_POSITIONS)
    answers: list[Whole] = Field(min_length=2, max_length=2)
    kind: Literal["resid", "attn", "mlp", "head"]
    positions: list[Whole] = Field(min_length=1, max_length=PATCH_POSITIONS)


class SnippetRequest(BaseModel):
    """A panel's current state: which checkpoint, which prompt, and its own settings.

    Only the fields a snippet uses matter to it; the rest are checked and left alone.
    """

    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    step: Whole | None = Field(default=None, ge=0)  # None: the latest (for one_step: fresh weights)
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    ids: list[Whole] | None = Field(default=None, max_length=MAX_TEXT)
    position: Whole | None = Field(default=None, ge=0)  # None: the last token
    layer: Whole = Field(default=0, ge=0)
    head: Whole = Field(default=0, ge=0)
    temperature: float = GPT_LIMITS.temperature.field()
    top_k: Whole | None = GPT_LIMITS.top_k.field()
    candidate: Whole | None = Field(default=None, ge=0)  # None: the likeliest next token
    measure: Literal["logit", "logit_minus_mean"] = "logit"
    selected: Whole | None = Field(default=None, ge=0)  # Surprise's token in the whole passage
    run2: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$")
    step2: Whole | None = Field(default=None, ge=0)
    ablation: SwitchedOff | None = None
    seed: Whole | None = GPT_LIMITS.seed.field(None)
    operation: Literal[OPERATIONS] | None = None  # the Walkthrough's step
    neuron: Whole | None = Field(default=None, ge=0)
    new_tokens: Whole = GPT_LIMITS.max_new_tokens.field(20)
    # JSON keys are strings: a step's number arrives as one, and is read as a whole number.
    forced: dict[int, Whole] = Field(default_factory=dict, max_length=MAX_NEW_TOKENS)
    train_steps: Whole = Field(default=1, ge=1, le=stepping.MAX_STEPS)
    weight: Weight | None = None
    reference_step: Whole | None = Field(default=None, ge=0)
    use_cache: Annotated[bool, Strict()] = True
    steps: list[Whole] | None = Field(default=None, max_length=timeline.STEPS_PER_REQUEST)
    patch: PatchSite | None = None  # "Swap one activation": the clean prompt is `ids`


def _refuse(code: str, message: str, hint: str, status: int = 400) -> LabError:
    return LabError(code, message, hint, status=status)


@router.get("/api/snippets")
def names() -> list[str]:
    """The snippets there are, one per kind of panel."""
    return [*TEMPLATES, "saved_sample"]


@router.post("/api/snippets/{name}")
def snippet(name: str, body: SnippetRequest, request: Request) -> dict:
    """`{"name", "code", "expects"}`: a program that prints what the panel `name` shows
    for the state in `body`, and what it prints."""
    if name not in names():
        raise _refuse(
            "snippet_not_found",
            f"There is no snippet called {name!r}.",
            f"Ask for one of: {', '.join(names())}.",
            status=404,
        )
    data_dir = Path(request.app.state.data_dir)
    if name == "saved_sample":
        run = RunStore(data_dir).get(body.run_id, measure=False)
        row = Lab(data_dir).evaluation(run.id, body.step)
        can_generate = (run.kind == "gpt" and row["step"] in run.steps_available
                        and run.archive_connected is not False and row.get("sample_settings") is not None)
        if can_generate:
            try:
                _gpt(data_dir, run, row["step"])
            except LabError:
                # The saved evaluation remains readable if its weights or tokeniser cannot be opened.
                can_generate = False
        code, expects = saved_sample(str(data_dir.resolve()), run.id, row["step"], can_generate)
    else:
        filled = fill(data_dir, name, body)
        code, expects = TEMPLATES[name](filled)
    return {"name": name, "code": code, "expects": expects}


def _gpt(data_dir: Path, run: RunInfo, step: int) -> GPTAdapter:
    adapter = registry.load_adapter(data_dir, run.id, step, device="cpu", host_owned=True)
    if not isinstance(adapter, GPTAdapter):
        raise _refuse(
            "not_a_gpt",
            f"The run {run.id} is a {registry.get(run.kind).name} model; snippets are written for the lab's own GPT.",
            "Open a run of the hand-written GPT.",
        )
    return adapter


def _check_range(what: str, value: int, count: int, hint: str, code: str = "bad_layer") -> None:
    if not 0 <= value < count:
        raise _refuse(code, f"There is no {what} {value}; they are numbered 0 to {count - 1}.", hint)


def _saved_step(run: RunInfo, step: int | None) -> tuple[int, str]:
    """The step meant (the latest for None) and whether it is a checkpoint or a snapshot."""
    if step is None:
        if not run.steps_available:
            raise _refuse("checkpoint_not_found", f"The run {run.id} has saved nothing yet.", "Wait for its first checkpoint.", 404)
        step = run.steps_available[-1]
    if step in run.checkpoints:
        return step, "checkpoint"
    if step in run.snapshots:
        return step, "snapshot"
    raise _refuse(
        "checkpoint_not_found",
        f"The run {run.id} has no checkpoint or snapshot at step {step}.",
        "Choose one of the run's saved steps.",
        404,
    )


def fill(data_dir: Path, name: str, body: SnippetRequest) -> Filled:
    """Everything the template `name` writes into its program, each value checked."""
    run = RunStore(data_dir).get(body.run_id, measure=False)
    config = run.config
    common = {"data_dir": str(data_dir.resolve()), "run_id": run.id, "batch_size": config.get("batch_size", 0),
              "run_seed": config.get("seed", 0), "eval_batches": loop.EVAL_BATCHES}

    if name == "one_step":
        return _fill_one_step(data_dir, run, body, common)

    step, saved = _saved_step(run, body.step)
    adapter = _gpt(data_dir, run, step)
    gpt_config = adapter.model.config
    arch = adapter.describe()
    vocab = arch["vocab_size"]
    shape = {
        "n_layer": gpt_config.n_layer, "n_head": gpt_config.n_head, "n_embd": gpt_config.n_embd,
        "block_size": gpt_config.block_size, "vocab_size": vocab,
        "use_position": gpt_config.use_position, "use_causal_mask": gpt_config.use_causal_mask,
        "use_residual": gpt_config.use_residual, "use_layer_norm": gpt_config.use_layer_norm,
        "use_mlp": gpt_config.use_mlp,
    }
    adapter.check_backing()  # `adapter.model` was read directly
    values: dict = {**common, **shape, "step": step, "saved": saved}

    if name == "timeline_map":
        require_ability(adapter, "timeline")
        if body.reference_step not in run.steps_available:
            raise _refuse("bad_reference_step", "The timeline map needs its saved reference step.",
                          "Ask for the reference step shown with the map.")
        values["reference_step"] = body.reference_step
        values["map_tokens"] = len(timeline.shown_ids(vocab)[0])
    if name == "loss_curve":
        Lab(data_dir).evaluation(run.id, step)  # only a recorded evaluation is a chart point
    if name in ("loss_curve", "timeline_map"):
        return Filled(**values, text=None, ids=[], whole_ids=[], position=0)

    # The prompt: written out as text when it is short, else as its ids.
    if (body.text is None) == (body.ids is None):
        raise _refuse("bad_prompt", "Give the prompt either as text or as token ids, not both or neither.",
                      "Send `text` with the words, or `ids` with the tokens.")
    if body.text == "" and body.ids is None:
        raise _refuse("empty_prompt", "The prompt is empty.", "Type some text to run through the model.")
    whole = prompt_ids(adapter.tokeniser, vocab, body.text, body.ids)
    if name in ("surprise", "generate"):
        ids, position = whole, len(whole) - 1  # read whole: in windows, or as generation reads it
    else:
        ids, _, position = resolve_prompt(adapter, body.text, body.ids, body.position)
    written_as_text = body.text is not None and len(body.text) <= MAX_TEXT_CHARS
    if name == "generate" and len(whole) > gpt_config.block_size:
        # Once the window has slid, every draw recomputes it. Earlier tokens cannot affect a draw.
        ids = whole[-gpt_config.block_size:]
        written_as_text = False
    if name not in ("surprise", "generate") and not written_as_text and len(ids) > MAX_IDS:
        raise _refuse(
            "snippet_too_long",
            f"The text is {len(whole):,} tokens, too long to write out in a snippet (at most {MAX_IDS:,}).",
            "Use a shorter text to get its snippet.",
        )
    values.update(text=body.text if written_as_text else None, ids=ids, whole_ids=whole, position=position,
                  layer=body.layer, head=body.head)

    if name in ("attention_row", "timeline") or (name == "trace_step" and body.operation in BLOCK_OPERATIONS):
        _check_range("layer", body.layer, gpt_config.n_layer, "Choose one of the model's layers.")
        _check_range("head", body.head, gpt_config.n_head, "Choose one of the layer's heads.")
    if name == "surprise":
        require_ability(adapter, "surprise")
        comparing = body.step2 is not None or body.run2 is not None
        limit = surprise.MAX_TOKENS_COMPARED if comparing else surprise.MAX_TOKENS
        if len(ids) > limit:
            raise _refuse("text_too_long", f"This passage has {len(ids):,} tokens. The limit is {limit:,}.",
                          "Choose a shorter passage.")
        if body.selected is not None:
            _check_range("position", body.selected, len(ids), "Choose a token in this passage.", "bad_position")
        values["selected"] = body.selected
        if comparing:
            other = RunStore(data_dir).get(body.run2 or run.id, measure=False)
            other_step, _ = _saved_step(other, body.step2)
            other_adapter = require_ability(_gpt(data_dir, other, other_step), "surprise")
            surprise.compare_tokenisers(config, vocab, other.config, other_adapter.describe()["vocab_size"])
            values.update(run2=other.id, step2=other_step)
        if len(ids) < 2:
            raise _refuse("bad_prompt", "A text of one token has nothing to score.", "Use a text of two tokens or more.")
    if name == "attribution":
        require_ability(adapter, "components")
        if body.candidate is not None:
            _check_range("token", body.candidate, vocab, "Choose a candidate from the vocabulary.", "bad_token")
        values.update(candidate=body.candidate, measure=body.measure)
    if name in ("neuron", "neuron_calculation"):
        require_ability(adapter, "neurons")
        _check_range("layer", body.layer, gpt_config.n_layer, "Choose one of the model's layers.", "bad_neuron")
        if name == "neuron_calculation" and body.neuron is None:
            raise _refuse("bad_neuron", "Choose one neuron for this calculation.", "Send its index as neuron.")
        if body.neuron is not None:
            _check_range("neuron", body.neuron, 4 * gpt_config.n_embd, "Choose one of the layer's neurons.", "bad_neuron")
        values["neuron"] = body.neuron
    if name in ("odds", "ablation", "generate"):
        values.update(temperature=body.temperature, top_k=body.top_k)
    if name == "ablation" and body.ablation is None:
        raise _refuse("bad_ablation", "Say which parts are switched off.", "Switch at least one part off.")
    if name in ("odds", "ablation", "generate") and body.ablation is not None:
        requested = body.ablation.model_dump()
        _, understood = switch_off(require_ability(adapter, "components"), requested)  # raises bad_ablation
        if understood["count"] > 0:
            values["ablation"] = requested
        elif name == "ablation":
            raise _refuse("bad_ablation", "Nothing is switched off.", "Switch at least one part off.")
    if name == "generate":
        for index, token in body.forced.items():
            _check_range("step", index, body.new_tokens, "Force a token at one of the steps written.", "bad_position")
            _check_range("token", token, vocab, "Choose a token from the vocabulary.", "bad_token")
        values.update(whole_ids=ids, use_cache=body.use_cache and len(whole) <= gpt_config.block_size, seed=body.seed or 0, new_tokens=body.new_tokens, forced=dict(body.forced))
    if name == "patch":
        values.update(ids=whole, patch=_check_patch(body, whole, gpt_config, vocab))
    if name == "trace_step":
        values["operation"] = _check_operation(body.operation, gpt_config)
    if name == "timeline":
        values["steps"] = _timeline_steps(run, body.steps)
    return Filled(**values)


def _check_patch(body: SnippetRequest, clean: list[int], config, vocab: int) -> dict:
    """One map cell, checked as `interventions/hooks.py` checks a patch."""
    site = body.patch
    if site is None:
        raise _refuse("bad_patch", "Say which cell of the map to reproduce.", "Send the corrupted prompt, the "
                      "two answers, the site and its positions.")
    limit = min(config.block_size, PATCH_POSITIONS)
    if len(clean) != len(site.corrupted_ids) or not 2 <= len(clean) <= limit:
        raise _refuse("bad_patch", f"The two prompts must be the same length, from 2 to {limit} tokens; they are "
                      f"{len(clean)} and {len(site.corrupted_ids)}.", "Send the pair the map was drawn for.")
    for token in [*site.corrupted_ids, *site.answers]:
        _check_range("token", token, vocab, "Choose tokens from the vocabulary.", "bad_token")
    if site.answers[0] == site.answers[1]:
        raise _refuse("bad_patch", "The two answers are the same token, so there is no margin to restore.",
                      "Send the map's two answers.")
    layers = config.n_layer + 1 if site.kind == "resid" else config.n_layer
    _check_range("layer", body.layer, layers, "Choose a layer of this map.")
    if site.kind == "mlp" and not config.use_mlp:
        raise _refuse("bad_patch", "This model was built without MLP layers.", "Choose another site.")
    if site.kind == "head":
        _check_range("head", body.head, config.n_head, "Choose one of the layer's heads.")
    if len(set(site.positions)) != len(site.positions):
        raise _refuse("bad_position", "A position is named twice.", "Name each position once.")
    for position in site.positions:
        _check_range("position", position, len(clean), "Choose positions in the prompt.", "bad_position")
    return site.model_dump()


def _check_operation(operation: str | None, config) -> str:
    """The Walkthrough step asked for, if this model takes it."""
    if operation is None:
        raise _refuse("bad_operation", "Say which step of the walkthrough to reproduce.", "Choose a step of the walkthrough.")
    missing = (
        (operation in ("pos_emb", "add_emb") and not config.use_position)
        or (operation == "mask" and not config.use_causal_mask)
        or (operation in ("ln1", "ln2", "ln_f") and not config.use_layer_norm)
        or (operation in ("ln2", "mlp_up", "gelu", "mlp_down", "add_mlp", "replace_mlp") and not config.use_mlp)
        or (operation in ("add_attn", "add_mlp") and not config.use_residual)
        or (operation in ("replace_attn", "replace_mlp") and config.use_residual)
    )
    if missing:
        raise _refuse("bad_operation", f"This model's forward pass has no step {operation!r}.",
                      "Choose a step the walkthrough shows for this model.")
    assert operation in EMBEDDING_OPERATIONS or operation in BLOCK_OPERATIONS or operation in ("ln_f", "unembed", "softmax_out")
    return operation


def _timeline_steps(run: RunInfo, steps: list[int] | None) -> list[int]:
    """The saved steps asked for (by default the timeline's first ones), each checked."""
    if steps is None:
        steps = timeline.thin(run.steps_available)[: timeline.STEPS_PER_REQUEST]
    for step in steps:
        if step not in run.steps_available:
            raise _refuse("bad_steps", f"The run {run.id} has nothing saved at step {step}.", "Choose the run's saved steps.")
    if not steps:
        raise _refuse("bad_steps", "Say which steps to follow.", "Choose one or more of the run's saved steps.")
    return sorted(set(steps))


def _fill_one_step(data_dir: Path, run: RunInfo, body: SnippetRequest, common: dict) -> Filled:
    """One step from a full checkpoint or fresh weights, on the run's batches or a seed's."""
    RunStore(data_dir).require_local(run.id)
    stepping.require_one_step(run)
    checkpoint = trainer_checkpoint(run, body.step)
    config = run.config
    tokeniser = load_tokeniser(data_dir, config["tokeniser_id"])
    gpt_config = loop.model_config(config, tokeniser.vocab_size)
    weight = None
    if body.weight is not None:
        weight = body.weight.model_dump()
        # The model's shapes alone, to check the weight is one of its own.
        with torch.device("meta"):
            stepping.check_weight(GPT(gpt_config), weight)
    return Filled(
        **common,
        step=0 if checkpoint is None else checkpoint,
        saved="fresh" if checkpoint is None else "checkpoint",
        n_layer=gpt_config.n_layer, n_head=gpt_config.n_head, n_embd=gpt_config.n_embd,
        block_size=gpt_config.block_size, vocab_size=gpt_config.vocab_size,
        use_position=gpt_config.use_position, use_causal_mask=gpt_config.use_causal_mask,
        use_residual=gpt_config.use_residual, use_layer_norm=gpt_config.use_layer_norm, use_mlp=gpt_config.use_mlp,
        text=None, ids=[], whole_ids=[], position=0,
        seed=body.seed, train_steps=body.train_steps, weight=weight,
    )

