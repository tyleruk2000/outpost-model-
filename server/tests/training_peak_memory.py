"""Measure the peak memory of a few real GPT training steps, in a fresh process.

The fleet's memory check for sent runs (`fleet/run_limits.py`) uses
`kinds.memory.gpt_training_peak`; its terms were fitted to measurements made with
this file, and the opt-in test in `test_fleet_sent_run_limits.py` re-measures with it.

    uv run python tests/training_peak_memory.py '{"n_layer": 2, ...}' [cpu|mps]

prints one JSON line (with `"measure_weight_updates": true` in the settings, the real
weight update measurement is made and its norms are in the line too). The child builds the model with the lab's own `prepare_gpt_state`,
cuts batches with `get_batch` and trains with `training_step`, as `train_gpt` does, from
random token ids, so only the training's own arrays and PyTorch's working space are
measured; the lab's server, data readers and checkpoints are not. A fresh process each
time, because neither the C allocator nor the MPS allocator gives all memory back, so a
second measurement in the same process would start from the first one's high-water mark.
"""

import json
import subprocess
import sys
from pathlib import Path

STEPS = 3
DEFAULTS = {"seed": 1, "dropout": 0.0, "learning_rate": 3e-4, "weight_decay": 0.1, "grad_clip": 1.0}


def measure(settings: dict, vocab_size: int, device: str = "cpu", timeout: float = 900) -> dict:
    """Run the child for GPT `settings` with `vocab_size` tokens on `device`; its JSON result:
    `baseline_rss` (resident bytes once PyTorch and the token ids are loaded),
    `peak_rss` (the process's peak resident bytes), `training_rss` (their difference),
    and on MPS `mps_driver_peak` (the most the MPS driver held at any of the samples)."""
    request = json.dumps({**DEFAULTS, **settings, "vocab_size": vocab_size, "device": device})
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), request],
                          capture_output=True, text=True, timeout=timeout, cwd=Path(__file__).resolve().parents[1])
    if done.returncode != 0:
        raise RuntimeError(f"measurement failed ({done.returncode}): {done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _peak_rss() -> int:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # bytes on macOS, KiB on Linux


def _footprint() -> tuple[int, int] | None:
    """macOS only: (physical footprint now, its lifetime peak) in bytes, from
    `proc_pid_rusage` (`rusage_info_v4`). Unlike resident memory it counts the process's
    GPU allocations, and it leaves out freed memory the allocator has not yet handed
    back; compressed memory can make it read below the arrays' own size."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import os

    fields = (ctypes.c_uint64 * 48)()  # 16 bytes of uuid, then 64-bit fields; v4 has 38
    libc = ctypes.CDLL("libc.dylib", use_errno=True)
    if libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(fields)) != 0:
        return None
    # After the uuid (two 64-bit slots): ri_phys_footprint is field 7, ri_lifetime_max_phys_footprint 28.
    return fields[2 + 7], fields[2 + 28]


def _child(request: dict) -> dict:
    import psutil
    import torch

    from modellab.training.loop import get_batch, prepare_gpt_state, training_step
    from modellab.training.weight_updates import WeightUpdateMeasurement

    device, vocab_size = request["device"], request["vocab_size"]
    ids = torch.randint(0, vocab_size, (max(200_000, 4 * request["block_size"]),), generator=torch.Generator().manual_seed(0))
    mps = device == "mps"
    driver = []
    if mps:
        torch.zeros(1, device="mps")  # start the MPS runtime before the baseline
    baseline = psutil.Process().memory_info().rss
    footprint_baseline = _footprint()
    state = prepare_gpt_state(request, vocab_size, device)
    # With `measure_weight_updates`, the real measurement, made where `train_gpt` makes it.
    weight_measurement = (WeightUpdateMeasurement(state.optimiser, device)
                          if request.get("measure_weight_updates") is True else None)
    norms = []
    generator = torch.Generator().manual_seed(request["seed"])
    for _ in range(STEPS):
        inputs, targets = get_batch(ids, request["batch_size"], request["block_size"], generator)
        inputs, targets = inputs.to(device), targets.to(device)
        training_step(state.model, state.optimiser, inputs, targets, request["learning_rate"], request["grad_clip"],
                      weight_measurement=weight_measurement)
        if weight_measurement is not None:
            norms.append(weight_measurement.norm)
        if mps:
            torch.mps.synchronize()
            driver.append(torch.mps.driver_allocated_memory())
    peak = _peak_rss()
    result = {"baseline_rss": baseline, "peak_rss": peak, "training_rss": peak - baseline}
    footprint = _footprint()
    if footprint_baseline is not None and footprint is not None:
        result |= {"baseline_footprint": footprint_baseline[0], "peak_footprint": footprint[1],
                   "training_footprint": footprint[1] - footprint_baseline[0]}
    if mps:
        result["mps_driver_peak"] = max(driver)
    if weight_measurement is not None:
        result["weight_update_norms"] = norms
    return result


if __name__ == "__main__":
    print(json.dumps(_child(json.loads(sys.argv[1]))))
