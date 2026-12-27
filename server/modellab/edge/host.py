"""The parent side of the edge bench's child: one new process per variant, with limits, Stop and a confirmed exit.

Each call starts `modellab.edge.worker` through `child_exchange.exchange`, which waits for
the ready byte within `STARTUP_SECONDS`, then sends the request and the files, then
gives the work its own limit counted from the ready byte, and on every path (a failure,
a limit, the person pressing Stop) kills the child's whole process group and collects it
before returning.

`run_timing` is one repetition of the cold-start ladder: the parent reads the variant's
file (`file_read_ms`, through `store.Staging`, so by descriptor and following no link),
then starts a new child and times it to its ready byte (`new_process_ms`), and the child
times the rest (`worker._timing`). The machine's load average is read before and after.
"""

import json
import os
import subprocess  # noqa: F401 -- tests watch the child's launch through this module
import time
from collections.abc import Callable
from dataclasses import dataclass

from modellab import child_exchange
from modellab.edge.protocol import LENGTHS, MAX_INPUT_BYTES, MAX_REPLY_BYTES, READY, failure

# A child's start (Python, PyTorch and the lab's model code importing) has its own
# limit, as the model debugger's does (3 to 6 s on the owner's Mac under a load average
# of 30 to 56, 25 December 2026, lab-l23), so a slow start is not taken from the work.
STARTUP_SECONDS = 120
_WORKER = "modellab.edge.worker"
# Failures that, before the child has written READY, mean it never started.
_BEFORE_READY = frozenset({child_exchange.TIMEOUT, child_exchange.EXIT, child_exchange.IO})


@dataclass(frozen=True)
class ChildResult:
    """What one child reported, and the parent's own clock around it."""

    report: dict
    started_to_ready_ms: float  # from just before the process starts to its ready byte
    exit_status: int


def environment(threads: int) -> dict[str, str]:
    """The child's environment: the lab source path, and `threads` for every numerical library."""
    return {**child_exchange.lab_environment(), **{name: str(threads) for name in child_exchange.THREAD_LIMITS}}


def run_child(request: dict, reference: bytes, variant: bytes, windows: bytes, *, check_stop: Callable[[], None],
              timeout: float, startup: float = STARTUP_SECONDS) -> ChildResult:
    """Measure one variant in a new child. `timeout` counts from the ready byte; raises the lab's error on failure."""
    encoded = json.dumps(request, separators=(",", ":"), allow_nan=False).encode()
    launched = ready = False
    clock = {"start": 0.0, "ready": 0.0}
    status = {"exit": None}

    def on_start(_pid: int) -> None:
        nonlocal launched
        launched = True

    def on_ready() -> None:
        nonlocal ready
        ready = True
        clock["ready"] = time.perf_counter()

    def on_exit(code: int) -> None:
        status["exit"] = code

    def errors(kind: str):
        if kind == child_exchange.START or (launched and not ready and kind in _BEFORE_READY):
            return failure("edge_not_started")
        return failure({child_exchange.TIMEOUT: "edge_timeout", child_exchange.BUDGET: "edge_budget"}.get(kind,
                                                                                                        "edge_failed"))

    parts = (LENGTHS.pack(len(encoded), len(reference), len(variant), len(windows)), encoded, reference, variant,
             windows)
    clock["start"] = time.perf_counter()
    output = child_exchange.exchange(
        child_exchange.module_program(_WORKER), parts, check_stop=check_stop, timeout=timeout,
        max_input=MAX_INPUT_BYTES, max_output=MAX_REPLY_BYTES, errors=errors, env=environment(request["threads"]),
        ready=READY, startup=startup, on_ready=on_ready, on_start=on_start, on_exit=on_exit,
    )
    try:
        report = json.loads(output)
    except ValueError as error:
        raise failure("edge_failed") from error
    if not isinstance(report, dict):
        raise failure("edge_failed")
    if isinstance(report.get("error"), str):
        raise failure(report["error"])
    if report.get("mode") != request["mode"] or report.get("variant") != request["variant"]:
        raise failure("edge_failed")
    return ChildResult(report, (clock["ready"] - clock["start"]) * 1000, status["exit"])


def run_timing(request: dict, staging, name: str, *, check_stop: Callable[[], None], timeout: float,
               startup: float = STARTUP_SECONDS) -> dict:
    """One repetition of the ladder for the variant in file `name` of `staging`: the parent's and the child's rungs."""
    load_before = load_average()
    started = time.perf_counter()
    raw = staging.read(name)
    file_read_ms = (time.perf_counter() - started) * 1000
    result = run_child(request, b"", raw, b"", check_stop=check_stop, timeout=timeout, startup=startup)
    return {"file_read_ms": file_read_ms, "new_process_ms": result.started_to_ready_ms, "child": result.report,
            "load_before": load_before, "load_after": load_average()}


def load_average() -> list[float] | None:
    """The machine's 1, 5 and 15 minute load averages, where the system reports them."""
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:
        return None
