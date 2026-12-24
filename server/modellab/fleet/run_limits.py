"""How large a run a machine takes from a control lab, and how many sent runs it keeps.

Closes two findings of the fleet's security review (lab-cuo): a key holder could queue a
run no machine can hold (the GPT kind's own ranges allow 12 layers of width 1,024, a
context of 1,024 and batches of 512, far past a Raspberry Pi's memory), and stopping
queued runs and sending them again grew the machine's runs without bound, since the
queue limit counts only runs that are waiting.

**Size.** A sent run is refused (`fleet_run_too_large`, 422) before it is queued, and
before the machine loads its text to train on, when its settings pass any of the limits
below (checked before the machine looks for its data at all), or
when the lab's own memory estimate of its arrays (`kinds.memory.gpt_memory`, the figure
the Train screen shows: weights, gradients, the two AdamW moments and a batch of token
ids, with activations and workspace left out) is more than `MEMORY_SHARE` of the memory
the machine reports in `hello` (`reported_memory_bytes`). A run made in the machine's own
browser is never held to these: its person chose it. The control lab checks the same
limits against the machine's `hello` before any data leaves (`send.preview`), so the
sender reads the refusal on the send screen; the machine checks again, since only its own
check binds it.

**Count.** Every run a control lab sent that the machine still holds takes a place,
whatever its status: queued, running, paused, finished, failed, interrupted or stopped.
Only the machine's person deleting the run (on Runs, in Storage, or Delete lab data)
frees its place; stopping it does not. A run over the limit is refused
(`fleet_sent_runs_full`, 409) before it is made. Counting and making the run hold one
lock (`counting`), so requests at once cannot pass the limit together.
"""

import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import psutil

from modellab.errors import LabError
from modellab.hardware import gigabytes

MAX_PARAMETERS = 30_000_000
"""The most parameters a sent model may have: five times the Medium preset (about 6
million), which the guides use for their largest runs. At 16 bytes a parameter for the
weights, gradients and optimiser state, that is about 480 MB of arrays."""
MAX_CONTEXT = 512
"""The longest context a sent run may have: twice the Medium preset's 256. The attention
scores of each layer grow with the square of the context."""
MAX_BATCH_TOKENS = 16_384
"""The most tokens one step of a sent run may train on (batch size times context): eight
times the Tiny run of the fleet guide (32 × 64 = 2,048) and twice the Medium preset with
the Train screen's batch of 32 (32 × 256 = 8,192). The activations kept for one step grow
with it, and the lab's estimate leaves them out."""
MAX_STEPS = 20_000
"""The most steps a sent run may take: forty times the Train screen's 500. Steps hold the
machine's only training place for their time; its person can stop a run sooner."""
MEMORY_SHARE = 4
"""A sent run's estimated arrays may take at most a quarter of the machine's memory. The
estimate leaves out activations and workspace, and the machine's lab and its person's own
programs need the rest. The activations can be far larger than the arrays: measured on
24 December 2026 (macOS, CPU, PyTorch's peak resident memory), a run within every other
limit (12 layers of width 448, 8 heads, context 512, batch 32, vocabulary 256) has an
estimate of 0.47 GB and peaked at 10.4 GB, mostly each layer's (batch, heads, context,
context) attention scores kept for the backward pass. So this check does not keep a sent
run within a small machine's memory; see the fleet guide."""
MAX_SENT_RUNS_PER_LAB = 30
"""Sent runs a machine keeps from one control lab. Three times the queue of 10, so a
control lab can fill the queue, let it train, and fill it again twice before the
machine's person deletes any. Against a key holder, who can claim any control lab's
identity, only the total bounds anything."""
MAX_SENT_RUNS = 100
"""Sent runs a machine keeps from every control lab together. The person at the machine
sees each one on Runs; deleting one frees its place."""


_ANY_ID = "000000000000"


def reported_memory_bytes() -> int:
    """The machine's memory, as `hello` and `status` report it (a test replaces it)."""
    return int(psutil.virtual_memory().total)


def _too_large(message: str, hint: str) -> LabError:
    return LabError("fleet_run_too_large", message, hint, status=422)


def check_size(settings: dict, vocab_size: int | None, memory_bytes: int) -> None:
    """Raise `fleet_run_too_large` when a run with GPT `settings` is larger than a machine
    with `memory_bytes` of memory takes from a control lab; with `vocab_size` None only
    the settings are checked (the parameters and memory need the vocabulary). Settings of
    the wrong type are left to the GPT kind's own checks (`bad_config`)."""
    def whole(name):
        value = settings.get(name)
        return value if type(value) is int else None

    context, batch, steps = whole("block_size"), whole("batch_size"), whole("steps")
    if context is not None and context > MAX_CONTEXT:
        raise _too_large(f"The run's context length is {context:,} tokens; a machine takes runs from a control lab "
                         f"of at most {MAX_CONTEXT:,}.", "Send a run with a shorter context length.")
    if context is not None and batch is not None and batch * context > MAX_BATCH_TOKENS:
        raise _too_large(f"Each step of the run trains on {batch * context:,} tokens (batch size {batch:,} times "
                         f"context length {context:,}); a machine takes runs from a control lab of at most "
                         f"{MAX_BATCH_TOKENS:,} a step.", "Send a run with a smaller batch size or a shorter context "
                         "length.")
    if steps is not None and steps > MAX_STEPS:
        raise _too_large(f"The run takes {steps:,} steps; a machine takes runs from a control lab of at most "
                         f"{MAX_STEPS:,}.", "Send a run with fewer steps.")
    if vocab_size is None:
        return
    from modellab.kinds import registry
    from modellab.kinds.memory import gpt_memory
    from modellab.training.loop import model_config

    kind = registry.get("gpt")
    # `bad_config` first: the counts need a whole model. The data is named by its hashes,
    # not by ids, so any id stands in for it here.
    kind.validate({"dataset_id": _ANY_ID, "tokeniser_id": _ANY_ID, **settings}, sys.maxsize, sys.maxsize)
    parameters = kind.parameter_count(settings, vocab_size)
    if parameters > MAX_PARAMETERS:
        raise _too_large(f"The model has {parameters:,} parameters; a machine takes runs from a control lab of at most "
                         f"{MAX_PARAMETERS:,}.", "Send a run with fewer layers, a smaller width or a smaller "
                         "vocabulary.")
    device = settings.get("device") if type(settings.get("device")) is str else "auto"
    training = gpt_memory(model_config(settings, vocab_size), parameters, settings["batch_size"], device)["training"]
    estimate = training["core_tensor_bytes"] + training["batch_ids_bytes"]
    allowed = memory_bytes // MEMORY_SHARE
    if estimate > allowed:
        raise _too_large(f"The run's weights, gradients, optimiser state and batch come to about "
                         f"{gigabytes(estimate)} by the lab's estimate, which leaves out activations. A machine takes "
                         f"runs from a control lab whose estimate is at most a quarter of its memory: "
                         f"{gigabytes(allowed)} of the {gigabytes(memory_bytes)} it reports.",
                         "Send a smaller run, or train this one on a machine with more memory.")


# ---------------------------------------------------------------- the count

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


@contextmanager
def counting(data_dir: Path):
    """One admission at a time that may add a sent run to this data folder."""
    key = str(Path(data_dir).resolve())
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        yield


def check_room(held: dict[str, int], controller: str) -> None:
    """Raise `fleet_sent_runs_full` unless one more run from `controller` may be kept;
    `held` is {control lab identity: sent runs this machine still holds}."""
    mine, total = held.get(controller, 0), sum(held.values())
    hint = ("The person at this machine can delete runs sent to it on its Runs screen or in Storage. Stopping a run "
            "does not free its place.")
    if mine >= MAX_SENT_RUNS_PER_LAB:
        raise LabError("fleet_sent_runs_full", f"This machine already holds {mine:,} runs sent by your control lab, "
                       f"the most it keeps from one control lab ({MAX_SENT_RUNS_PER_LAB:,}).", hint, status=409)
    if total >= MAX_SENT_RUNS:
        raise LabError("fleet_sent_runs_full", f"This machine already holds {total:,} runs sent by control labs, the "
                       f"most it keeps from all of them together ({MAX_SENT_RUNS:,}).", hint, status=409)
