"""Run one bounded projection in a cancellable NumPy subprocess."""

from collections.abc import Callable
import json
from math import isfinite

from pydantic import TypeAdapter, ValidationError

from modellab import child_exchange
from modellab.errors import LabError
from modellab.inspect.model_projections_math import (
    MAX_FRAMES, MAX_TABLE_CELLS, EmbeddingTable, Projection, ProjectionBudget, ProjectionValues,
)
from modellab.inspect.model_projections_protocol import (
    INPUT, MAX_WORKER_RESULT_BYTES, WORKER_ERRORS, projection_payload,
)

DEFAULT_TIMEOUT = 15.0
_MAX_INPUT_BYTES = INPUT.size + MAX_FRAMES * MAX_TABLE_CELLS * 4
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


_KINDS = {"timeout": "projection_timeout", "budget": "projection_budget"}


def _exchange(parts: tuple[bytes, ...], stop: Callable[[], None], timeout: float) -> bytes:
    # Use installed code even if the parent was launched from another directory.
    return child_exchange.exchange(
        child_exchange.module_program(_WORKER), parts, check_stop=stop, timeout=timeout,
        max_input=_MAX_INPUT_BYTES, max_output=MAX_WORKER_RESULT_BYTES,
        errors=lambda kind: _error(_KINDS.get(kind, "projection_worker_failed")), env=child_exchange.lab_environment(),
    )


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
