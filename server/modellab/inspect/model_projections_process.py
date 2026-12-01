"""Run one bounded projection in a cancellable NumPy subprocess."""

from collections.abc import Callable
from contextlib import suppress
import json
from math import isfinite
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
from time import monotonic

from pydantic import TypeAdapter, ValidationError

from modellab.errors import LabError
from modellab.inspect.model_projections_math import EmbeddingTable, Projection, ProjectionBudget, ProjectionValues
from modellab.inspect.model_projections_protocol import MAX_WORKER_RESULT_BYTES, WORKER_ERRORS, projection_payload

DEFAULT_TIMEOUT = 15.0
_POLL = 0.05
_CHUNK = 64 * 1024
_WORKER = "modellab.inspect.model_projections_worker"
_RESULT = TypeAdapter(Projection)
_ERRORS = {
    "projection_budget": ("The saved embedding tables exceed the comparison limits.", 413),
    "projection_values": ("The saved embedding numbers could not be used for this map.", 409),
    "projection_calculation": ("The reference directions could not be calculated.", 409),
    "projection_timeout": ("The embedding calculation exceeded its time limit.", 503),
    "projection_worker_failed": ("The embedding worker did not return complete evidence.", 503),
}


def _error(code: str) -> LabError:
    message, status = _ERRORS[code]
    return LabError(code, message, "Choose a smaller saved model or try again.", status=status)


def _reap(child: subprocess.Popen) -> None:
    if child.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def _exchange(parts: tuple[bytes, ...], stop: Callable[[], None], timeout: float) -> bytes:
    stop()
    deadline = monotonic() + timeout
    if timeout <= 0:
        raise _error("projection_timeout")
    # Use installed code even if the parent was launched from another directory.
    env = {
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    }
    program = [sys.executable, "-B", "-P", "-m", _WORKER]
    incoming = bytearray()
    pending = iter(map(memoryview, parts))
    outgoing = next(pending)
    try:
        with subprocess.Popen(program, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              close_fds=True, start_new_session=True, env=env) as child:
            assert child.stdin is not None and child.stdout is not None
            write_fd, read_fd = child.stdin.fileno(), child.stdout.fileno()
            try:
                os.set_blocking(write_fd, False)
                os.set_blocking(read_fd, False)
                with selectors.DefaultSelector() as selector:
                    selector.register(write_fd, selectors.EVENT_WRITE)
                    selector.register(read_fd, selectors.EVENT_READ)
                    while selector.get_map():
                        stop()
                        remaining = deadline - monotonic()
                        if remaining <= 0:
                            raise _error("projection_timeout")
                        for key, event in selector.select(min(_POLL, remaining)):
                            if event == selectors.EVENT_WRITE:
                                try:
                                    outgoing = outgoing[os.write(key.fd, outgoing[:_CHUNK]):]
                                except BlockingIOError:
                                    continue
                                except BrokenPipeError:
                                    selector.unregister(key.fd)
                                    child.stdin.close()
                                    continue
                                if not outgoing:
                                    next_part = next(pending, None)
                                    if next_part is None:
                                        selector.unregister(key.fd)
                                        child.stdin.close()
                                    else:
                                        outgoing = next_part
                            else:
                                try:
                                    chunk = os.read(key.fd, min(_CHUNK, MAX_WORKER_RESULT_BYTES + 1 - len(incoming)))
                                except BlockingIOError:
                                    continue
                                if not chunk:
                                    selector.unregister(key.fd)
                                elif len(incoming) + len(chunk) > MAX_WORKER_RESULT_BYTES:
                                    raise _error("projection_budget")
                                else:
                                    incoming.extend(chunk)
                while child.poll() is None:
                    stop()
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise _error("projection_timeout")
                    with suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=min(_POLL, remaining))
                if child.returncode:
                    raise _error("projection_worker_failed")
            finally:
                _reap(child)
    except OSError as error:
        raise _error("projection_worker_failed") from error
    stop()
    return bytes(incoming)


def _finite_result(result: Projection, table: EmbeddingTable, count: int, reference: int) -> bool:
    basis = result.basis
    if (result.reference_index != reference or len(result.frames) != count or len(basis.mean) != table.width
            or not 0 <= basis.rank <= min(table.vocabulary - 1, table.width)
            or len(basis.axes) != min(basis.rank, 3)
            or any(len(axis) != table.width for axis in basis.axes)
            or any(not 0 <= start < min(basis.rank, 3) or not start + 1 < end <= basis.rank
                   for start, end in basis.tied_blocks)
            or any(not isfinite(value) or value < 0
                   for value in (basis.eigenvalue_threshold, result.radius_2d, result.radius_3d))):
        return False
    if not all(isfinite(value) for axis in (basis.mean, *basis.axes) for value in axis):
        return False
    for frame in result.frames:
        if len(frame.coordinates) != table.vocabulary or not all(
                isfinite(value) for row in frame.coordinates for value in row):
            return False
        for spread in (frame.spread_2d, frame.spread_3d):
            if (not all(isfinite(value) and value >= 0 for value in (spread.total, spread.shown))
                    or (spread.total == 0 and (spread.fraction is not None or spread.shown != 0))
                    or (spread.total > 0 and (spread.fraction is None or not 0 <= spread.fraction <= 1))):
                return False
    return True


def project_in_child(tables: tuple[EmbeddingTable, ...], *, reference_index: int,
                     check_stop: Callable[[], None] = lambda: None, timeout: float = DEFAULT_TIMEOUT) -> Projection:
    """Send copied native bytes only. Reap the subprocess before returning or raising."""
    try:
        parts = projection_payload(tables, reference_index)
    except ProjectionBudget as error:
        raise _error("projection_budget") from error
    except ProjectionValues as error:
        raise _error("projection_values") from error
    response = _exchange(parts, check_stop, timeout)
    try:
        decoded = json.loads(response)
        if type(decoded) is dict and set(decoded) == {"error"} and isinstance(decoded["error"], str):
            code = decoded["error"]
            raise _error(code if code in WORKER_ERRORS else "projection_worker_failed")
        result = _RESULT.validate_json(response, strict=True)
    except (UnicodeError, ValueError, ValidationError, RecursionError) as error:
        raise _error("projection_worker_failed") from error
    if not _finite_result(result, tables[0], len(tables), reference_index):
        raise _error("projection_worker_failed")
    check_stop()
    return result
