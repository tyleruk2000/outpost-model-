"""Fixed CPU subprocess entry point. Input is a bounded private pipe from the lab."""

import json
import sys

import torch

from modellab.errors import LabError
from modellab.inspect.model_debugger_capture import capture_cpu
from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_PACKET_BYTES, MAX_RECORD_BYTES, CapturePacket, CapturedStep, checksum,
)
from modellab.inspect.model_debugger_protocol import ERRORS, LENGTHS, READY, failure


def _calculate() -> bytes:
    stream = sys.stdin.buffer
    header = stream.read(LENGTHS.size)
    if len(header) != LENGTHS.size:
        raise failure("debugger_failed")
    packet_size, archive_size = LENGTHS.unpack(header)
    if not 1 <= packet_size <= MAX_PACKET_BYTES or not 1 <= archive_size <= MAX_ARCHIVE_BYTES:
        raise failure("debugger_budget")
    packet = CapturePacket.model_validate_json(stream.read(packet_size))
    archive = stream.read(archive_size)
    if len(archive) != archive_size or stream.read(1):
        raise failure("debugger_failed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    record = capture_cpu(packet, archive)
    data = CapturedStep(record=record, checksum=checksum(record)).model_dump_json().encode("utf-8")
    if len(data) > MAX_RECORD_BYTES:
        raise failure("debugger_budget")
    return data


def main() -> None:
    # Everything it needs is imported by now: the host's deadline for the update starts here.
    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    try:
        result = _calculate()
    except LabError as error:
        # Only a fixed error code crosses the process boundary on failure.
        result = json.dumps({"error": error.code if error.code in ERRORS else "debugger_failed"}).encode("utf-8")
    except Exception:
        result = b'{"error":"debugger_failed"}'
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
