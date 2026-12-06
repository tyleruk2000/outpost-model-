"""Supervise the isolated capture worker using bounded, cancellable pipes."""

import json
import subprocess  # noqa: F401 -- tests watch the worker's launch through this module
from collections.abc import Callable

from pydantic import ValidationError

from modellab import child_exchange
from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_PACKET_BYTES, MAX_RECORD_BYTES, CapturePacket, CapturedStep, checksum,
)
from modellab.inspect.model_debugger_protocol import LENGTHS, exchange_failure, failure

TIMEOUT_SECONDS = 20
_WORKER = "modellab.inspect.model_debugger_worker"


def _exchange(packet: bytes, archive: bytes, check_stop: Callable[[], None], timeout: float) -> bytes:
    # Only the installed interpreter and the lab source path select the worker module.
    return child_exchange.exchange(
        child_exchange.module_program(_WORKER), (LENGTHS.pack(len(packet), len(archive)), packet, archive),
        check_stop=check_stop, timeout=timeout, max_input=LENGTHS.size + MAX_PACKET_BYTES + MAX_ARCHIVE_BYTES,
        max_output=MAX_RECORD_BYTES, errors=exchange_failure, env=child_exchange.lab_environment(),
    )


def capture_in_child(packet: CapturePacket, archive: bytes, *, check_stop: Callable[[], None] = lambda: None,
                     timeout: float = TIMEOUT_SECONDS) -> CapturedStep:
    """Run one explicitly provided, already authorised capture packet in a fresh child."""
    data = packet.model_dump_json().encode("utf-8")
    if not 1 <= len(data) <= MAX_PACKET_BYTES or not 1 <= len(archive) <= MAX_ARCHIVE_BYTES:
        raise failure("debugger_budget")
    output = _exchange(data, archive, check_stop, timeout)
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
