"""Supervise the isolated capture worker using bounded, cancellable pipes."""

import json
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from pydantic import ValidationError

from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_PACKET_BYTES, MAX_RECORD_BYTES, CapturePacket, CapturedStep, checksum,
)
from modellab.inspect.model_debugger_protocol import LENGTHS, failure

TIMEOUT_SECONDS = 20
_POLL_SECONDS = 0.1
_CHUNK_BYTES = 64 * 1024
_WORKER = "modellab.inspect.model_debugger_worker"


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _exchange(packet: bytes, archive: bytes, check_stop: Callable[[], None], timeout: float, *,
              worker: str | None = None, max_output: int | None = None) -> bytes:
    check_stop()
    parts = iter((memoryview(LENGTHS.pack(len(packet), len(archive))), memoryview(packet), memoryview(archive)))
    pending = next(parts)
    # Keep the inherited working directory out of module lookup. Only the
    # installed interpreter and the lab source path select the worker module.
    program = [sys.executable, "-B", "-P", "-m", worker or _WORKER]
    output_limit = MAX_RECORD_BYTES if max_output is None else max_output
    env = {
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    deadline = time.monotonic() + timeout
    output = bytearray()
    try:
        with subprocess.Popen(program, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              env=env, start_new_session=True, close_fds=True) as child:
            assert child.stdin is not None and child.stdout is not None
            write_fd, read_fd = child.stdin.fileno(), child.stdout.fileno()
            try:
                os.set_blocking(write_fd, False)
                os.set_blocking(read_fd, False)
                with selectors.DefaultSelector() as selector:
                    selector.register(write_fd, selectors.EVENT_WRITE)
                    selector.register(read_fd, selectors.EVENT_READ)
                    while selector.get_map():
                        check_stop()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise failure("debugger_timeout")
                        for key, event in selector.select(min(_POLL_SECONDS, remaining)):
                            if event == selectors.EVENT_WRITE:
                                try:
                                    sent = os.write(key.fd, pending[:_CHUNK_BYTES])
                                except BlockingIOError:
                                    continue
                                except BrokenPipeError:
                                    selector.unregister(write_fd)
                                    child.stdin.close()
                                    continue
                                pending = pending[sent:]
                                if not pending:
                                    pending = next(parts, None)
                                    if pending is None:
                                        selector.unregister(write_fd)
                                        child.stdin.close()
                            else:
                                try:
                                    chunk = os.read(key.fd, min(_CHUNK_BYTES, output_limit + 1 - len(output)))
                                except BlockingIOError:
                                    continue
                                if not chunk:
                                    selector.unregister(read_fd)
                                elif len(output) + len(chunk) > output_limit:
                                    raise failure("debugger_budget")
                                else:
                                    output.extend(chunk)
                while child.poll() is None:
                    check_stop()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise failure("debugger_timeout")
                    try:
                        child.wait(timeout=min(_POLL_SECONDS, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                check_stop()
                if child.returncode:
                    raise failure("debugger_failed")
            finally:
                _terminate(child)
    except OSError as error:
        raise failure("debugger_failed") from error
    return bytes(output)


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
