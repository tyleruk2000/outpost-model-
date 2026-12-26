"""Supervise the isolated capture worker using bounded, cancellable pipes."""

import json
import subprocess  # noqa: F401 -- tests watch the worker's launch through this module
from collections.abc import Callable

from pydantic import ValidationError

from modellab import child_exchange
from modellab.errors import LabError
from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_PACKET_BYTES, MAX_RECORD_BYTES, CapturePacket, CapturedStep, checksum,
)
from modellab.inspect.model_debugger_protocol import LENGTHS, READY, exchange_failure, failure

# Failures that, before the child has written `READY`, mean it never started.
_BEFORE_READY = frozenset({child_exchange.TIMEOUT, child_exchange.EXIT, child_exchange.IO})

# The update's own work in the child: reading the save, one training step and the frames.
# The child's start (Python and PyTorch importing) is not counted in it, as for the
# continued-training proof (lab-l23): that start took 3 to 6 seconds on the owner's Mac
# under a load average of 30 to 56 on 25 December 2026, and longer on a slow or cold
# machine, where it would have refused a capture with nothing wrong (lab-016). The start
# has a limit of its own, STARTUP_SECONDS, so a child that never starts is still stopped.
TIMEOUT_SECONDS = 20
STARTUP_SECONDS = 120
_WORKER = "modellab.inspect.model_debugger_worker"


def _exchange(packet: bytes, archive: bytes, check_stop: Callable[[], None], timeout: float, *,
              startup: float = STARTUP_SECONDS, on_ready: Callable[[], None] | None = None) -> bytes:
    """`timeout` counts from when the worker has started (`READY`); its start has `startup` seconds.

    A child that never started has its own code, `debugger_not_started`: it could not be
    launched (START), or it was launched and then, before writing `READY`, passed its
    start-up limit, ended, wrote something else or could not be read. Failures before the
    launch (a spent limit, too much input) and after `READY` keep their own codes, and a
    stop raised by `check_stop` reaches the caller unchanged.
    """
    launched = ready = False

    def on_start(_pid: int) -> None:
        nonlocal launched
        launched = True

    def started() -> None:
        nonlocal ready
        ready = True
        if on_ready is not None:
            on_ready()

    def errors(kind: str) -> LabError:
        if kind == child_exchange.START or (launched and not ready and kind in _BEFORE_READY):
            return failure("debugger_not_started")
        return exchange_failure(kind)

    # Only the installed interpreter and the lab source path select the worker module.
    return child_exchange.exchange(
        child_exchange.module_program(_WORKER), (LENGTHS.pack(len(packet), len(archive)), packet, archive),
        check_stop=check_stop, timeout=timeout, max_input=LENGTHS.size + MAX_PACKET_BYTES + MAX_ARCHIVE_BYTES,
        max_output=MAX_RECORD_BYTES, errors=errors, env=child_exchange.lab_environment(),
        ready=READY, startup=startup, on_ready=started, on_start=on_start,
    )


def capture_in_child(packet: CapturePacket, archive: bytes, *, check_stop: Callable[[], None] = lambda: None,
                     timeout: float = TIMEOUT_SECONDS, startup: float = STARTUP_SECONDS,
                     on_ready: Callable[[], None] | None = None) -> CapturedStep:
    """Run one explicitly provided, already authorised capture packet in a fresh child.

    `timeout` counts from when the child has started; `on_ready` is called at that moment.
    """
    data = packet.model_dump_json().encode("utf-8")
    if not 1 <= len(data) <= MAX_PACKET_BYTES or not 1 <= len(archive) <= MAX_ARCHIVE_BYTES:
        raise failure("debugger_budget")
    output = _exchange(data, archive, check_stop, timeout, startup=startup, on_ready=on_ready)
    try:
        error = json.loads(output).get("error")
        if isinstance(error, str):
            raise failure(error)
        result = CapturedStep.model_validate_json(output)
    except (ValidationError, ValueError, AttributeError, RecursionError) as error:
        raise failure("debugger_failed") from error
    if (result.checksum != checksum(result.record) or result.record.source != packet.source
            or result.record.vocabulary != packet.vocabulary or result.record.prepare.batch != packet.batch
            or result.record.probe != packet.probe):
        raise failure("debugger_failed")
    check_stop()
    return result
