"""One training step, taken apart: what `training_step` does to one batch, with every
number shown.

From one of a run's full checkpoints (or from the fresh weights a new run starts
with), `one_step` takes a few real training steps in memory and reports the last one
stage by stage:

1. the batch: the windows of text, inputs beside targets, shifted by one;
2. forward: the loss, and the loss at every position of the windows shown;
3. backward: the size of the gradient arriving at each parameter tensor, from the
   output back to the embeddings, and their combined size against the clipping limit;
4. the update: for one weight, its value, its gradient before and after clipping,
   AdamW's two running averages, the learning rate, the weight decay, and the new
   value, with the arithmetic written out with the numbers in it;
5. after: the loss on the same batch once the weights have moved.

It is the loop's own step, not a copy of it: the batch comes from `get_batch`, the
model and optimiser are built and restored with the loop's functions, and the step
is `training_step`'s two halves, `compute_gradients` and `update_weights`, with a
look at the gradients and the optimiser in between. A test checks that one step from
checkpoint N is the step N + 1 the loop took. Nothing is written to the run: the
stepped model is kept in memory only, one session at a time, so "Step again" takes one
more step rather than all of them again, and it is forgotten when its run's files
change or the lab shuts down. While it steps it holds PyTorch's shared generator
(`GLOBAL_RNG_LOCK`), and puts it back as it found it afterwards.

The model runs on the CPU, in training mode as the loop's does, so dropout (if the
run has any) is on during the step; the response says how much (`dropout`), since
with it on a step depends on which numbers it happened to drop. The model is built
and seeded as `train_gpt` builds a run it carries on, so the step, dropout and all,
is the one that run would take; a run never interrupted has drawn more random
numbers by then (for its earlier dropout), so with dropout on its step differs a
little.
"""

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from modellab.datasets.shards import EpochOrder, TokenSource
from modellab.datasets.store import get_dataset
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.base import ABILITIES, require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.model.gpt import GPT
from modellab.tokenisers.base import Token, Tokeniser
from modellab.tokenisers.store import get_tokeniser
from modellab.training.loop import (
    GLOBAL_RNG_LOCK,
    check_finite,
    compute_gradients,
    get_batch,
    make_optimiser,
    model_config,
    restore_checkpoint,
    update_weights,
)
from modellab.training.runs import RunInfo, RunStore, require_full_checkpoint
from modellab.training.schedule import lr_at
from modellab.training.worker import TrainInputs, prepare_inputs

MAX_STEPS = 20  # the most steps one request may take
WINDOWS_SHOWN = 4  # how many of the batch's windows the report shows
# A model this big takes seconds a step on a laptop's CPU, so one request may take at
# most this many steps of it; stepping up one at a time continues the kept session.
BIG_MODEL = 2_000_000  # parameters
BIG_MODEL_STEPS = 5

# Encoding a large dataset takes seconds, and a person stepping through one run asks
# again and again: the inputs prepared most recently are kept (one entry, keyed by the
# dataset and tokeniser, which never change once made).
_inputs_lock = threading.Lock()
_kept_inputs: tuple[tuple[str, str, str, str], TrainInputs] | None = None

# One request at a time: each works on the one kept session (below) and holds
# PyTorch's shared generator while it steps.
_step_lock = threading.Lock()

NOT_REPEATABLE = (
    "A training run with dropout is using the same random generator on the CPU, so this "
    "step's dropout may not repeat exactly."
)


class Line(TypedDict):
    """One line of a written-out sum: what it works out, the sum with its numbers in,
    and the result."""

    label: str
    expression: str
    value: float


WeightChoice = Literal["largest"] | dict  # or {"parameter": str, "index": list[int]}


def number(value: float) -> str:
    """`value` to four significant figures, with a true minus sign, as the written-out
    sums show it."""
    return f"{value:.4g}".replace("-", "−")


def largest_gradient(model: nn.Module) -> tuple[str, list[int]]:
    """The parameter name and index of the single weight whose gradient is largest in
    size, across every parameter of `model`."""
    best: tuple[float, str, list[int]] | None = None
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        sizes = parameter.grad.detach().abs()  # the parameter's own shape
        flat_index = int(sizes.argmax())  # argmax counts through the tensor as if it were flat
        size = sizes.flatten()[flat_index].item()
        if best is None or size > best[0]:
            index = [int(i) for i in torch.unravel_index(torch.tensor(flat_index), sizes.shape)]
            best = (size, name, index)
    if best is None:
        raise ValueError("The model has no gradients yet.")
    return best[1], best[2]


def _check_weight(model: GPT, weight: WeightChoice) -> None:
    """Raise `bad_weight` unless `weight` is "largest" or names one of the weights of
    `model` (which may be a shapes-only model on the "meta" device)."""
    if weight == "largest":
        return
    parameters = dict(model.named_parameters())
    name, index = weight["parameter"], list(weight["index"])
    if name not in parameters:
        raise LabError(
            "bad_weight",
            f"The model has no parameter called {name!r}.",
            "Choose one of the parameters the step lists, or the weight with the largest gradient.",
        )
    shape = list(parameters[name].shape)
    if len(index) != len(shape) or not all(0 <= i < size for i, size in zip(index, shape, strict=True)):
        raise LabError(
            "bad_weight",
            f"{name} has the shape {shape}, so {index} is not one of its weights.",
            f"Give {len(shape)} whole numbers, each from 0 to one less than that dimension's size.",
        )


def _ability(run: RunInfo) -> None:
    """Raise `ability_unavailable` unless the run's kind offers this view (only the
    hand-written GPT does: the step follows its own training loop)."""
    kind = registry.get(run.kind)
    if "one_step" in getattr(kind, "abilities", []):
        return
    raise LabError(
        "ability_unavailable",
        f"A {kind.name} model cannot show {ABILITIES['one_step']}.",
        "Open a run of the hand-written GPT: its training loop is the one this view follows.",
    )


def _gone(run: RunInfo, error: LabError) -> LabError:
    """`error`, reworded to say which of the run's inputs is missing, if one is."""
    config = run.config
    if error.code == "dataset_not_found":
        what = f"the dataset it trained on ({config['dataset_id']})"
    elif error.code == "tokeniser_not_found":
        what = f"its tokeniser ({config['tokeniser_id']})"
    else:
        return error
    return LabError(
        error.code,
        f"The run {run.id} needs {what}, which is no longer in the lab, so its batches cannot be drawn.",
        "Open one step on a run whose dataset and tokeniser are still here.",
        status=404,
    )


def _inputs(data_dir: Path, run: RunInfo) -> TrainInputs:
    """The run's tokeniser and encoded splits, prepared as the worker prepares them,
    or the ones kept from the last request on the same dataset and tokeniser."""
    global _kept_inputs
    config = run.config
    lid = config.get("token_location_id", "local")
    key = (str(data_dir), config["dataset_id"], config["tokeniser_id"], lid)
    try:
        # Checked every time, kept or not, so a dataset or tokeniser removed since is noticed.
        get_dataset(data_dir, config["dataset_id"])
        get_tokeniser(data_dir, config["tokeniser_id"])
        with _inputs_lock:
            if _kept_inputs is not None and _kept_inputs[0] == key:
                if lid != "local":
                    from modellab.datasets.token_location import split_inventory, unavailable
                    for split in ("train", "validation"):
                        if split_inventory(data_dir, config["dataset_id"], config["tokeniser_id"], lid, split) is None:
                            raise unavailable()
                return _kept_inputs[1]
        inputs = prepare_inputs(data_dir, config)
    except LabError as error:
        raise _gone(run, error) from error
    with _inputs_lock:
        _kept_inputs = (key, inputs)
    return inputs


def _window(tokeniser: Tokeniser, ids: Tensor) -> list[Token]:
    """One window's ids (T,) as tokens."""
    return [Token(id=token, text=tokeniser.token_text(token)) for token in ids.tolist()]


def _measure_loss(model: GPT, inputs: Tensor, targets: Tensor) -> float:
    """The loss on a batch with dropout off and nothing learnt, as an evaluation does."""
    model.eval()
    with torch.no_grad():
        _, loss = model(inputs, targets)  # a single number
    model.train()
    return loss.item()


def _backward_order(model: GPT) -> list[tuple[str, nn.Parameter, str | None]]:
    """Every parameter tensor from the output end of the network back to the
    embeddings, with a note for the one the output shares with the input."""
    # Parameters are registered in the order the forward pass uses them (embeddings,
    # then each block, then the final norm and the output projection), so backwards,
    # where the gradient arrives first at the output, is the reverse.
    ordered = [(name, parameter, None) for name, parameter in reversed(list(model.named_parameters()))]
    if model.config.tie_weights:
        # The output projection is the token embedding table itself, so it is listed
        # once, at the output end where the gradient reaches it first. Its gradient is
        # the sum of both uses: scoring the next token, and reading each input token in.
        position = next(i for i, (name, _, _) in enumerate(ordered) if name == "tok_emb.weight")
        name, parameter, _ = ordered.pop(position)
        note = "shared: the output projection is this same table, so its gradient adds up both uses"
        ordered.insert(0, (name, parameter, note))
    return ordered


def _arithmetic(update: dict, total_norm: float, clip_at: float, clipped: bool) -> list[Line]:
    """AdamW's update of one weight as a short list of sums with the numbers in.

    The sums are PyTorch's AdamW for one weight w with gradient g (after clipping):
    m = β1·m + (1 − β1)·g and v = β2·v + (1 − β2)·g², corrected to m̂ = m / (1 − β1^t)
    and v̂ = v / (1 − β2^t); then w shrinks by w·lr·λ (the weight decay) and moves by
    lr·m̂ / (√v̂ + ε). Each line's value is the real result, not the rounded sum's.
    """
    n = number
    g, clipped_g, w = update["grad"], update["grad_after_clip"], update["value"]
    lr, decay = update["lr"], update["weight_decay"]
    beta1, beta2, t = update["beta1"], update["beta2"], update["t"]
    m, v, m_hat, v_hat = update["m"], update["v"], update["m_hat"], update["v_hat"]
    if clipped:
        # `clip_gradients` also adds 1e-6 to the total, so it never divides by zero;
        # that does not show at four figures, so it is left out of the sum.
        clipping = f"{n(g)} × {n(clip_at)} / {n(total_norm)}"
    elif clip_at <= 0:
        clipping = f"{n(g)} (clipping is switched off, so the gradient is used as it is)"
    else:
        clipping = f"{n(g)} (the total, {n(total_norm)}, is within the limit of {n(clip_at)})"
    decay_term = w * lr * decay
    lines = [
        ("gradient after clipping", clipping, clipped_g),
        ("first moment", f"{n(beta1)} × {n(update['m_before'])} + {n(1 - beta1)} × {n(clipped_g)}", m),
        ("second moment", f"{n(beta2)} × {n(update['v_before'])} + {n(1 - beta2)} × ({n(clipped_g)})²", v),
        ("first moment, bias-corrected", f"{n(m)} / (1 − {n(beta1)}^{t})", m_hat),
        ("second moment, bias-corrected", f"{n(v)} / (1 − {n(beta2)}^{t})", v_hat),
        ("step", f"{n(lr)} × {n(m_hat)} / (√{n(v_hat)} + {n(update['eps'])})", update["step_size"]),
        ("weight decay", f"{n(w)} × {n(lr)} × {n(decay)}", decay_term),
        ("new value", f"{n(w)} − {_bracketed(decay_term)} − {_bracketed(update['step_size'])}", update["new_value"]),
    ]
    return [Line(label=label, expression=expression, value=value) for label, expression, value in lines]


def _bracketed(value: float) -> str:
    """`number(value)`, in brackets if it is negative, for after a minus sign."""
    return f"({number(value)})" if value < 0 else number(value)


@dataclass
class _Taken:
    """What one step left behind that its report needs: everything about the step, and
    copies of what the update then changed (the weights, their gradients before
    clipping and AdamW's averages before the step), so any weight's update can be
    written out afterwards without taking the step again."""

    number: int  # the step's number in the run: the checkpoint's step plus one, and so on
    lr: float
    inputs: Tensor  # (≤4, T): the windows shown
    targets: Tensor  # (≤4, T)
    loss: float
    per_position: Tensor  # (≤4, T)
    layers: list[dict]
    total_norm: float
    clipped: bool
    largest: tuple[str, list[int]]
    values: dict[str, Tensor]  # each parameter before the update
    grads: dict[str, Tensor]  # each gradient before clipping
    m_before: dict[str, Tensor | None]  # AdamW's first average before the step (None before its first)
    v_before: dict[str, Tensor | None]  # and its second


@dataclass
class _Session:
    """The model being stepped in memory, kept between requests so "Step again" takes
    one more step instead of all of them again. Never written anywhere."""

    key: tuple[str, str, int | None, int | None]  # (data folder, run id, from step, seed)
    model: GPT
    optimiser: torch.optim.AdamW
    groups: dict[int, dict]  # each parameter's optimiser group, by the parameter's id
    tokeniser: Tokeniser
    train_ids: Tensor | TokenSource  # (N_train,)
    batches: torch.Generator  # the run's own batch generator, for `seed` None
    epochs: EpochOrder | None  # the run's order of windows, for `seed` None, if it samples in epochs
    rng_state: Tensor  # the global generator's state where this session left it
    completed: int  # the checkpoint's step (0 from fresh weights)
    taken: int = 0  # how many steps the session has taken
    history: list[dict] = field(default_factory=list)
    last: _Taken | None = None
    deterministic: bool = True  # False once a training run may have drawn from its stream


# The one session kept, and how many times sessions have been forgotten (a request
# that started before a forget does not keep its session afterwards).
_session_lock = threading.Lock()
_session: _Session | None = None
_forgets = 0


def forget_session(run_id: str | None = None) -> None:
    """Drop the kept session if it is `run_id`'s (any run's if None): for when the
    run's files are deleted or rewritten, and when the lab shuts down."""
    global _session, _forgets
    with _session_lock:
        _forgets += 1
        if _session is not None and (run_id is None or _session.key[1] == run_id):
            _session = None


# Forgotten wherever the run's loaded models are (deleted, carried on or rewound).
registry.on_forget(forget_session)


def _take_step(
    session: _Session, inputs: Tensor, targets: Tensor, lr: float, grad_clip: float, number_of_step: int, keep: bool
) -> None:
    """One real training step on `inputs` (B, T) and `targets` (B, T); appends its
    losses to the session's history and, with `keep`, keeps it as the session's `last`."""
    model, optimiser = session.model, session.optimiser

    # The first half of `training_step`: forward and backward.
    logits, loss = compute_gradients(model, optimiser, inputs, targets)  # (B, T, V), a single number

    taken = None
    if keep:
        B, T, V = logits.shape
        # The loss at each position: the same cross-entropy, not yet averaged.
        per_position = F.cross_entropy(
            logits.detach().view(B * T, V), targets.view(B * T), reduction="none"
        ).view(B, T)  # (B, T)
        # Before the update: the gradients as backpropagation left them, and copies of
        # what the update is about to change.
        layers = [
            {"name": name, "grad_norm": p.grad.norm().item() if p.grad is not None else None, "note": note}
            for name, p, note in _backward_order(model)
        ]
        named = list(model.named_parameters())
        states = {name: optimiser.state.get(p) for name, p in named}  # None until AdamW's first step
        taken = _Taken(
            number=number_of_step,
            lr=lr,
            inputs=inputs[:WINDOWS_SHOWN].clone(),
            targets=targets[:WINDOWS_SHOWN].clone(),
            loss=loss.item(),
            per_position=per_position[:WINDOWS_SHOWN],
            layers=layers,
            total_norm=0.0,
            clipped=False,
            largest=largest_gradient(model),
            values={name: p.detach().clone() for name, p in named},
            grads={name: p.grad.detach().clone() for name, p in named if p.grad is not None},
            m_before={name: state["exp_avg"].clone() if state else None for name, state in states.items()},
            v_before={name: state["exp_avg_sq"].clone() if state else None for name, state in states.items()},
        )
    # Dropout makes the step's own loss depend on which numbers it dropped. With dropout
    # on, the loss before the update is measured again with it off, so the fall shown
    # is the update's doing, not a different set of dropped numbers.
    if model.config.dropout > 0:
        loss_before = _measure_loss(model, inputs, targets)
    else:
        loss_before = loss.item()

    # The second half of `training_step`: clip, then AdamW moves every weight.
    total_norm = update_weights(model, optimiser, lr, grad_clip)
    check_finite(loss.item(), total_norm, number_of_step)

    session.history.append({"loss_before": loss_before, "loss_after": _measure_loss(model, inputs, targets)})
    session.taken += 1
    if taken is not None:
        taken.total_norm = total_norm
        taken.clipped = grad_clip > 0 and total_norm > grad_clip
        session.last = taken


def _update(session: _Session, taken: _Taken, name: str, index: list[int], grad_clip: float) -> dict:
    """AdamW's update of the weight `name`[`index`] at the session's last step, from
    the copies taken before it and the optimiser's own state after it."""
    parameter = dict(session.model.named_parameters())[name]
    at = tuple(index)
    state = session.optimiser.state[parameter]
    group = session.groups[id(parameter)]
    beta1, beta2 = group["betas"]
    eps, decay, lr = group["eps"], group["weight_decay"], taken.lr
    t = int(state["step"])  # how many updates this weight has had, the last one included
    m, v = state["exp_avg"][at].item(), state["exp_avg_sq"][at].item()
    # Early on the averages start from zero and are too small; dividing by 1 − β^t
    # undoes that (the bias correction), and matters less as t grows.
    m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
    m_before, v_before = taken.m_before[name], taken.v_before[name]
    update = {
        "parameter": name,
        "index": index,
        "value": taken.values[name][at].item(),
        "grad": taken.grads[name][at].item(),
        # The step's `.grad`, untouched since `update_weights` clipped it.
        "grad_after_clip": parameter.grad[at].item(),
        "m_before": m_before[at].item() if m_before is not None else 0.0,
        "v_before": v_before[at].item() if v_before is not None else 0.0,
        "m": m,
        "v": v,
        "m_hat": m_hat,
        "v_hat": v_hat,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "t": t,
        "lr": lr,
        "weight_decay": decay,
        "decayed": decay > 0,
        # How far AdamW moves the weight, besides the decay: about the learning rate,
        # whatever the size of the gradient, because m̂ is divided by about its own size.
        "step_size": lr * m_hat / (math.sqrt(v_hat) + eps),
        "new_value": parameter[at].item(),
    }
    update["arithmetic"] = _arithmetic(update, taken.total_norm, grad_clip, taken.clipped)
    return update


def _new_session(key: tuple, run: RunInfo, store: RunStore, inputs: TrainInputs, step: int | None) -> _Session:
    """Build the model, optimiser and batch generator as `train_gpt` builds a run it
    carries on from `step` (or a new run, for None). Call with `GLOBAL_RNG_LOCK` held."""
    config = run.config
    # Seeded as `train_gpt` seeds a run, so fresh weights are the run's own first
    # weights and dropout repeats exactly. Only the CPU's generator: the model is made
    # on the CPU, and a run training on a GPU keeps its own generator undisturbed.
    torch.default_generator.manual_seed(config["seed"])
    model = GPT(model_config(config, inputs.tokeniser.vocab_size))
    optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
    batches = torch.Generator().manual_seed(config["seed"])
    completed = 0
    if step is not None:
        try:
            with store.open_step(run, step, full_checkpoint=True) as saved, saved.for_kind() as path:
                completed = restore_checkpoint(path, model, optimiser, batches)
        except FileNotFoundError as error:
            raise LabError(
                "checkpoint_not_found",
                f"The checkpoint of run {run.id} at step {step} was removed while it was being opened.",
                "Choose one of the run's saved checkpoints.",
                status=404,
            ) from error
    require_ability(GPTAdapter(model, inputs.tokeniser), "one_step")
    model.train()  # dropout on, as in the loop
    return _Session(
        key=key,
        model=model,
        optimiser=optimiser,
        groups={id(p): group for group in optimiser.param_groups for p in group["params"]},
        tokeniser=inputs.tokeniser,
        train_ids=inputs.train_ids,
        batches=batches,
        epochs=(
            EpochOrder(len(inputs.train_ids), config["block_size"], config["batch_size"], config["seed"])
            if config.get("sampling") == "epochs"
            else None
        ),
        rng_state=torch.get_rng_state(),
        completed=completed,
    )


def _check_size(model: GPT, steps: int) -> None:
    """Raise `too_many_steps` if taking `steps` steps of `model` in one request would
    take too long."""
    parameters = model.parameter_count()
    if parameters > BIG_MODEL and steps > BIG_MODEL_STEPS:
        raise LabError(
            "too_many_steps",
            f"Taking {steps} steps of a model with {parameters:,} parameters in one go would take too "
            f"long; a request takes at most {BIG_MODEL_STEPS} steps of a model this size.",
            "Step up one at a time: each step again continues from where the last one stopped.",
        )


def one_step(
    data_dir: Path,
    run_id: str,
    step: int | None,
    seed: int | None,
    steps: int,
    weight: WeightChoice,
    training_shares_generator: Callable[[], bool] = lambda: False,
) -> dict:
    """Take `steps` training steps in memory from `run_id`'s full checkpoint at `step`
    (None: the fresh weights a new run of it starts from) and report the last in full.

    `seed` None draws the batches the run itself would draw next, from the batch
    generator saved in the checkpoint (or, from fresh weights, seeded as a new run's
    is). A `seed` draws step k's batch (k from 0) from a generator of its own seeded
    `seed + k` instead: a different batch from the run's, for a look at another one.
    `weight` is "largest" (the weight whose gradient before clipping is largest) or
    `{"parameter", "index"}`.

    The stepped model is kept in memory, one session at a time, keyed by the run, the
    starting step and the seed: asking for more steps of the same session takes only
    the new ones, and asking about another weight at the step it is at takes none. The
    answer is the same as starting afresh would give. `training_shares_generator` says
    whether a training run is drawing dropout from the CPU's shared generator; if so,
    and this model has dropout too, the answer carries `"deterministic": false`.

    Returns `{"run_id", "from_step", "step", "seed", "steps", "dropout",
    "deterministic", "note", "batch_size", "parameters", "batch", "forward",
    "backward", "update", "after", "history"}`: `parameters` is every tensor's
    `{"name", "shape", "decayed"}` and `history` each step's `after`. Nothing is
    written to the run. Raises `run_not_found`, `ability_unavailable`,
    `needs_full_checkpoint`, `checkpoint_not_found`, `bad_weight`, `too_many_steps`,
    `dataset_not_found`, `tokeniser_not_found` or `loss_not_finite`.
    """
    global _session
    store = RunStore(data_dir)
    store.require_local(run_id)
    run = store.get(run_id, measure=False)
    _ability(run)
    if step is not None:
        require_full_checkpoint(run, step)  # a snapshot has no optimiser state to step with
    inputs = _inputs(data_dir, run)
    config = run.config
    batch_size, block_size = config["batch_size"], config["block_size"]
    # The model's shapes alone (no numbers, no random draws), to check the request first.
    with torch.device("meta"):
        shapes = GPT(model_config(config, inputs.tokeniser.vocab_size))
    _check_weight(shapes, weight)

    key = (str(data_dir), run_id, step, seed)
    with _step_lock:
        with _session_lock:
            session, forgets_seen = _session, _forgets
            if session is not None and (session.key != key or session.taken > steps):
                session = None  # another view, or fewer steps: start afresh
            _session = None  # out while it changes; put back once it has
        _check_size(shapes, steps - (session.taken if session else 0))
        with GLOBAL_RNG_LOCK:
            shared = training_shares_generator()
            outer = torch.get_rng_state()
            try:
                if session is None:
                    session = _new_session(key, run, store, inputs, step)
                else:
                    torch.set_rng_state(session.rng_state)
                for k in range(session.taken, steps):
                    batches = session.batches if seed is None else torch.Generator().manual_seed(seed + k)
                    number_of_step = session.completed + k + 1
                    # A run sampling in epochs draws its next windows from its own order.
                    starts = session.epochs.starts(number_of_step) if seed is None and session.epochs else None
                    batch_inputs, batch_targets = get_batch(
                        session.train_ids, batch_size, block_size, batches, starts
                    )  # (B, T) each
                    lr = lr_at(
                        number_of_step,
                        base_lr=config["learning_rate"],
                        warmup_steps=config["warmup_steps"],
                        total_steps=config["steps"],
                    )
                    last = k == steps - 1  # only the last step is reported in full
                    _take_step(session, batch_inputs, batch_targets, lr, config["grad_clip"], number_of_step, last)
                session.rng_state = torch.get_rng_state()
            finally:
                # The generator goes back to where it was, for everyone else.
                torch.set_rng_state(outer)
            shared = shared or training_shares_generator()
        if shared and config["dropout"] > 0:
            session.deterministic = False
        with _session_lock:
            if _forgets == forgets_seen:
                _session = session
        return _report(session, run_id, step, seed, weight, config)


def _report(
    session: _Session, run_id: str, step: int | None, seed: int | None, weight: WeightChoice, config: dict
) -> dict:
    """The answer for the session's last step, about `weight`."""
    taken = session.last
    assert taken is not None and taken.number == session.completed + session.taken
    name, index = taken.largest if weight == "largest" else (weight["parameter"], list(weight["index"]))
    return {
        "run_id": run_id,
        "from_step": step,
        "step": taken.number,
        "seed": seed,
        "steps": session.taken,
        "dropout": config["dropout"],
        "deterministic": session.deterministic,
        "note": None if session.deterministic else NOT_REPEATABLE,
        "batch_size": config["batch_size"],
        "parameters": [
            {"name": name, "shape": list(p.shape), "decayed": session.groups[id(p)]["weight_decay"] > 0}
            for name, p in session.model.named_parameters()
        ],
        "batch": [
            {"inputs": _window(session.tokeniser, inputs), "targets": _window(session.tokeniser, targets)}
            for inputs, targets in zip(taken.inputs, taken.targets, strict=True)
        ],
        "forward": {"loss": taken.loss, "per_position": taken.per_position.tolist()},
        "backward": {
            "layers": taken.layers,
            "total_norm": taken.total_norm,
            "clip_at": config["grad_clip"],
            "clipped": taken.clipped,
        },
        "update": _update(session, taken, name, index, config["grad_clip"]),
        "after": session.history[-1],
        "history": list(session.history),
    }
