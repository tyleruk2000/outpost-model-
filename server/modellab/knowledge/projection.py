"""Save a two-axis PCA view of the real vectors used in dense search."""

from collections.abc import Callable, Sequence
from typing import Annotated, Literal, Protocol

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
    source_dimensions: Literal[32, 384] = 32
    fit: Literal["valid_passages"] = "valid_passages"
    valid_passage_count: Annotated[int, Field(ge=0, le=MAX_CHUNKS)]
    explained_variance_ratio: tuple[VarianceRatio, VarianceRatio] | None = None
    points: Annotated[tuple[ProjectedChunk, ...], Field(max_length=MAX_CHUNKS)] = ()
    query: ProjectedPoint | None = None
    unavailable_reason: ProjectionReason | None = None
    query_unavailable_reason: Literal["invalid_query"] | None = None


class Coordinates(Protocol):
    coordinates: tuple[float, ...]
    invalid_reason: str | None


class SpatialPoint(Frozen):
    coordinates: Annotated[tuple[float, ...], Field(min_length=1, max_length=3)]


class SpatialChunk(SpatialPoint):
    chunk_id: EvidenceId


class ProjectionSpace(Frozen):
    available_axes: Literal[0, 1, 2, 3]
    explained_variance_ratio: Annotated[tuple[VarianceRatio, ...], Field(max_length=3)] = ()
    points: Annotated[tuple[SpatialChunk, ...], Field(max_length=MAX_CHUNKS)] = ()
    query: SpatialPoint | None = None
    unavailable_reason: ProjectionReason | None = None


def project_vectors(
    candidates: Sequence[DenseScore], query: Encoding, check_stop: Callable[[], None],
) -> Projection:
    """Fit and return the established two-axis passage view."""
    map2d, _ = project_spaces(tuple((row.chunk_id, row.dense.encoding) for row in candidates), query, 32, check_stop)
    return map2d


def project_spaces(
    candidates: Sequence[tuple[str, Coordinates]], query: Coordinates, width: Literal[32, 384],
    check_stop: Callable[[], None],
) -> tuple[Projection, ProjectionSpace]:
    """Fit up to three real axes on valid passages and project the query into that basis."""
    check_stop()
    if len(candidates) > MAX_CHUNKS:
        raise ValueError("The passage inventory exceeds the projection limit.")
    valid = sorted(((chunk_id, row) for chunk_id, row in candidates if row.invalid_reason is None),
                   key=lambda item: item[0])
    metadata = {"valid_passage_count": len(valid), "source_dimensions": width,
                "query_unavailable_reason": "invalid_query" if query.invalid_reason is not None else None}

    def unavailable(reason):
        return (Projection(**metadata, unavailable_reason=reason),
                ProjectionSpace(available_axes=0, unavailable_reason=reason))

    if len(valid) < 2:
        return unavailable("too_few_valid_passages")
    matrix = np.asarray([row.coordinates for _, row in valid], dtype=np.float64)
    if np.all(matrix == matrix[0]):
        return unavailable("zero_variance")
    centre = matrix.mean(axis=0)
    centred = matrix - centre
    check_stop()
    try:
        _, spreads, directions = np.linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        check_stop()
        return unavailable("numerical_failure")
    check_stop()

    if not np.isfinite(spreads).all() or not np.isfinite(directions).all():
        return unavailable("numerical_failure")
    tolerance = spreads[0] * max(centred.shape) * np.finfo(np.float64).eps
    count = min(3, int(np.count_nonzero(spreads > tolerance)))
    if count == 0:
        return unavailable("zero_variance")

    # Either sign describes the same axis. Make its largest absolute
    # coordinate positive, using the first coordinate if several are tied.
    axes = directions[:count]
    for axis in axes:
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1

    solved = centred @ axes.T
    question = ((np.asarray(query.coordinates, dtype=np.float64) - centre) @ axes.T
                if query.invalid_reason is None else None)
    # Discarded axes still contribute to the denominator.
    variance = spreads**2
    ratios = tuple(float(value) for value in variance[:count] / variance.sum())
    space = ProjectionSpace(
        available_axes=count, explained_variance_ratio=ratios,
        points=tuple(SpatialChunk(chunk_id=chunk_id, coordinates=tuple(values))
                     for (chunk_id, _), values in zip(valid, solved.tolist(), strict=True)),
        query=SpatialPoint(coordinates=tuple(question.tolist())) if question is not None else None,
        unavailable_reason="rank_deficient" if count < 3 else None,
    )
    if count < 2:
        return Projection(**metadata, unavailable_reason="rank_deficient"), space

    points = tuple(ProjectedChunk(chunk_id=point.chunk_id, x=point.coordinates[0], y=point.coordinates[1])
                   for point in space.points)
    projected_query = ProjectedPoint(x=float(question[0]), y=float(question[1])) if question is not None else None
    return Projection(**metadata, explained_variance_ratio=(ratios[0], ratios[1]), points=points, query=projected_query), space
