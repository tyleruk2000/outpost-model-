"""Save a two-axis PCA view of the real vectors used in dense search."""

from collections.abc import Callable, Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from .dense import DenseScore, Encoding
from .limits import MAX_CHUNKS
from .types import EvidenceId, Frozen

ProjectionReason = Literal["too_few_valid_passages", "zero_variance", "rank_deficient", "numerical_failure"]
VarianceRatio = Annotated[float, Field(ge=0, le=1)]


class ProjectedPoint(Frozen):
    x: float
    y: float


class ProjectedChunk(ProjectedPoint):
    chunk_id: EvidenceId


class Projection(Frozen):
    method: Literal["pca"] = "pca"
    dimensions: Literal[2] = 2
    source_dimensions: Literal[32] = 32
    fit: Literal["valid_passages"] = "valid_passages"
    valid_passage_count: Annotated[int, Field(ge=0, le=MAX_CHUNKS)]
    explained_variance_ratio: tuple[VarianceRatio, VarianceRatio] | None = None
    points: Annotated[tuple[ProjectedChunk, ...], Field(max_length=MAX_CHUNKS)] = ()
    query: ProjectedPoint | None = None
    unavailable_reason: ProjectionReason | None = None
    query_unavailable_reason: Literal["invalid_query"] | None = None


def project_vectors(
    candidates: Sequence[DenseScore], query: Encoding, check_stop: Callable[[], None],
) -> Projection:
    """Fit the two directions of greatest spread to valid passages and place the question in that basis."""
    check_stop()
    if len(candidates) > MAX_CHUNKS:
        raise ValueError("The passage inventory exceeds the projection limit.")
    valid = sorted((row for row in candidates if row.dense.encoding.invalid_reason is None),
                   key=lambda row: row.chunk_id)
    metadata = {"valid_passage_count": len(valid),
                "query_unavailable_reason": "invalid_query" if query.invalid_reason is not None else None}
    if len(valid) < 2:
        return Projection(**metadata, unavailable_reason="too_few_valid_passages")

    matrix = np.asarray([row.dense.encoding.coordinates for row in valid], dtype=np.float64)
    if np.all(matrix == matrix[0]):
        return Projection(**metadata, unavailable_reason="zero_variance")
    centre = matrix.mean(axis=0)
    centred = matrix - centre
    check_stop()
    try:
        _, spreads, directions = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        check_stop()
        return Projection(**metadata, unavailable_reason="numerical_failure")
    check_stop()

    if not np.isfinite(spreads).all() or not np.isfinite(directions).all():
        return Projection(**metadata, unavailable_reason="numerical_failure")
    tolerance = spreads[0] * max(centred.shape) * np.finfo(np.float64).eps
    if spreads[1] <= tolerance:
        return Projection(**metadata, unavailable_reason="rank_deficient")

    # Either sign describes the same projection axis. Make its largest absolute
    # coordinate positive, using the first coordinate if several are tied.
    axes = directions[:2]
    for axis in axes:
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1

    points = tuple(ProjectedChunk(chunk_id=row.chunk_id, x=float(x), y=float(y))
                   for row, (x, y) in zip(valid, centred @ axes.T, strict=True))
    question_point = None
    if query.invalid_reason is None:
        x, y = (np.asarray(query.coordinates, dtype=np.float64) - centre) @ axes.T
        question_point = ProjectedPoint(x=float(x), y=float(y))
    # Sum of squared singular values is the total spread, including the discarded axes.
    variance = spreads**2
    first, second = variance[:2] / variance.sum()
    return Projection(**metadata, explained_variance_ratio=(float(first), float(second)),
                      points=points, query=question_point)
