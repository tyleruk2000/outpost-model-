"""Measure what Record gradients by layer costs per training step.

Times whole training steps with a wall clock, on the CPU, with the setting off and on,
alternating. Each step does what one step of `train_gpt` (`server/modellab/training/loop.py`)
does between taking a batch and reporting the row: cut a batch, move it to the device,
`training_step` (forward, backward, clipping, AdamW), `check_finite`, and, only when the
setting is on, `layer_gradient_norms`. It leaves out what happens on some steps only
(evaluation, saving) and the writing of the row.

It also keeps the duration a run records as `step_duration_s` (from cutting the batch to
the end of `training_step`), to show that the run page's step time and tokens per second
leave the norms out.

The batches are random token ids from a vocabulary of 100, so no data folder is read.
`MODELLAB_DATA` is still pointed at a new temporary folder, removed afterwards, so the
owner's `data/` is never touched.

Run it from the server folder, so it uses the server's environment:

    cd server
    uv run python ../scripts/measure_layer_gradients.py                 # Tiny and Small, 7 repeats of 100 steps
    uv run python ../scripts/measure_layer_gradients.py --repeats 3 --steps 50 --sizes tiny

Times depend on the machine and whatever else it is doing: read the spread between
repeats, not only the medians.
"""

import argparse
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

DATA = Path(tempfile.mkdtemp(prefix="modellab-layer-gradients-"))
os.environ["MODELLAB_DATA"] = str(DATA)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

import torch  # noqa: E402

from modellab.config import apply_torch_threads, torch_threads  # noqa: E402
from modellab.kinds.gpt_kind import LEARNING_RATES  # noqa: E402
from modellab.model.gpt import GPT, PRESETS  # noqa: E402
from modellab.training.loop import (  # noqa: E402
    check_finite,
    get_batch,
    layer_gradient_norms,
    make_optimiser,
    model_config,
    training_step,
)
from modellab.training.schedule import lr_at  # noqa: E402

VOCAB = 100
BATCH = 32
WARM_UP = 10  # untimed steps before each timed block, so the first allocations are not counted


def block(size: str, record: bool, steps: int, seed: int) -> dict:
    """Train a fresh model for `WARM_UP + steps` steps; return the median times of the timed ones."""
    config = {**PRESETS[size], "dropout": 0.0, "learning_rate": LEARNING_RATES[size],
              "weight_decay": 0.1, "grad_clip": 1.0, "warmup_steps": 50}
    torch.manual_seed(seed)
    model = GPT(model_config(config, VOCAB)).to("cpu")
    model.train()
    optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (200_000,), generator=torch.Generator().manual_seed(seed))
    total = WARM_UP + steps
    whole, recorded, norms = [], [], []
    for step in range(1, total + 1):
        started = time.perf_counter()
        inputs, targets = get_batch(ids, BATCH, config["block_size"], generator)
        lr = lr_at(step, base_lr=config["learning_rate"], warmup_steps=config["warmup_steps"], total_steps=total)
        inputs, targets = inputs.to("cpu"), targets.to("cpu")
        loss, grad_norm = training_step(model, optimiser, inputs, targets, lr, config["grad_clip"])
        step_duration_s = time.perf_counter() - started  # what the loop records
        check_finite(loss, grad_norm, step)
        if record:
            before = time.perf_counter()
            layer_gradient_norms(model)
            norms.append(time.perf_counter() - before)
        finished = time.perf_counter()
        if step > WARM_UP:
            whole.append(finished - started)
            recorded.append(step_duration_s)
    parameters = sum(p.numel() for p in model.parameters())
    return {"whole": statistics.median(whole), "recorded": statistics.median(recorded),
            "norms": statistics.median(norms[WARM_UP:]) if norms else None, "parameters": parameters}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", default="tiny,small")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    threads = torch_threads()
    apply_torch_threads(threads)
    print(f"{platform.platform()}, {platform.processor() or platform.machine()}, PyTorch {torch.__version__}, "
          f"{threads} threads, CPU, batch {BATCH}, vocabulary {VOCAB}, {args.repeats} repeats of {args.steps} steps")
    for size in args.sizes.split(","):
        results = {False: [], True: []}
        for repeat in range(args.repeats):
            # Alternate which goes first, so a slow spell on the machine falls on both.
            for record in ((False, True) if repeat % 2 == 0 else (True, False)):
                results[record].append(block(size, record, args.steps, seed=repeat + 1))
        parameters = results[False][0]["parameters"]
        print(f"\n{size} ({parameters:,} parameters): median of each repeat's median step, ms (lowest to highest repeat)")
        for record in (False, True):
            whole = [r["whole"] * 1000 for r in results[record]]
            recorded = [r["recorded"] * 1000 for r in results[record]]
            print(f"  {'on ' if record else 'off'}  whole step {statistics.median(whole):.2f} ({min(whole):.2f} to {max(whole):.2f})"
                  f"   step_duration_s {statistics.median(recorded):.2f} ({min(recorded):.2f} to {max(recorded):.2f})")
        norms = [r["norms"] * 1000 for r in results[True]]
        print(f"  norms alone {statistics.median(norms):.3f} ({min(norms):.3f} to {max(norms):.3f})")
        off = statistics.median(r["whole"] for r in results[False])
        on = statistics.median(r["whole"] for r in results[True])
        print(f"  difference in median whole step: {100 * (on - off) / off:+.1f} per cent")


if __name__ == "__main__":
    try:
        main()
    finally:
        shutil.rmtree(DATA, ignore_errors=True)
