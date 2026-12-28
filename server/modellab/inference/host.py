"""The parent side of a section's child: one new process per section, with its limit, Stop and a confirmed exit.

Each call starts `modellab.inference.worker` through `child_exchange.exchange`, which waits
for the ready byte within `edge.host.STARTUP_SECONDS`, then sends the request and the
model's weights, then gives the work its own limit counted from the ready byte, and on
every path (a failure, the limit, the person pressing Stop) kills the child's whole
process group and collects it before returning. The child's environment is the edge
bench's (`edge.host.environment`): the lab source path and the section's thread count for
every numerical library. This is its own small parent on `child_exchange.exchange`, not a
call to the bench's `run_child`, which checks the bench's own request (its `mode` and
`variant`).
"""

import json
import subprocess  # noqa: F401 -- tests watch the child's launch through this module
import time
from collections.abc import Callable
from dataclasses import dataclass

from modellab import child_exchange
from modellab.edge.host import STARTUP_SECONDS, environment
from modellab.inference.protocol import LENGTHS, MAX_INPUT_BYTES, MAX_REPLY_BYTES, READY, failure

WORKER = "modellab.inference.worker"
# Failures that, before the child has written READY, mean it never started.
_BEFORE_READY = frozenset({child_exchange.TIMEOUT, child_exchange.EXIT, child_exchange.IO})


@dataclass(frozen=True)
class ChildResult:
    """What one child reported, and the parent's own clock around it."""

    report: dict
    started_to_ready_ms: float  # from just before the process starts to its ready byte
    ready_to_reply_ms: float  # from the ready byte to the whole reply read


def run_section(request: dict, model_file: bytes, *, check_stop: Callable[[], None], timeout: float,
                startup: float = STARTUP_SECONDS, program: list[str] | None = None) -> ChildResult:
    """Measure one section in a new child. `timeout` counts from the ready byte.

    Raises the lab's error on failure: `inference_timeout` when the limit passed (the
    caller words it with the load it reads), `inference_not_started` when the child never
    became ready. `program` replaces the child's command line (tests only)."""
    encoded = json.dumps(request, separators=(",", ":"), allow_nan=False).encode()
    launched = ready = False
    clock = {"start": 0.0, "ready": 0.0}

    def on_start(_pid: int) -> None:
        nonlocal launched
        launched = True

    def on_ready() -> None:
        nonlocal ready
        ready = True
        clock["ready"] = time.perf_counter()

    def errors(kind: str):
        if kind == child_exchange.START or (launched and not ready and kind in _BEFORE_READY):
            return failure("inference_not_started")
        return failure({child_exchange.TIMEOUT: "inference_timeout",
                        child_exchange.BUDGET: "inference_budget"}.get(kind, "inference_failed"))

    parts = (LENGTHS.pack(len(encoded), len(model_file)), encoded, model_file)
    clock["start"] = time.perf_counter()
    output = child_exchange.exchange(
        program or child_exchange.module_program(WORKER), parts, check_stop=check_stop, timeout=timeout,
        max_input=MAX_INPUT_BYTES, max_output=MAX_REPLY_BYTES, errors=errors, env=environment(request["threads"]),
        ready=READY, startup=startup, on_ready=on_ready, on_start=on_start,
    )
    replied = time.perf_counter()
    try:
        report = json.loads(output)
    except ValueError as error:
        raise failure("inference_failed") from error
    if not isinstance(report, dict):
        raise failure("inference_failed")
    if isinstance(report.get("error"), str):
        raise failure(report["error"])
    if report.get("section") != request["section"] or not isinstance(report.get("result"), dict):
        raise failure("inference_failed")
    return ChildResult(report, (clock["ready"] - clock["start"]) * 1000, (replied - clock["ready"]) * 1000)
