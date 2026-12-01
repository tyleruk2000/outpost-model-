"""Fixed-reference PCA and cosine evidence from bounded, copied CPU embedding rows.

Callers establish exact checkpoint and tokeniser identity before passing rows in
token ID order. This module accepts immutable binary32 bytes and returns plain
immutable numbers. Source selection, privacy and publication belong to the
caller that reads the saved model.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import NDArray

METHOD = "fixed_reference_pca_v1"
MAX_VOCABULARY = 4096
MAX_WIDTH = 384
MAX_TABLE_CELLS = 524_288
MAX_SCATTER_WORK = 134_217_728
MAX_FRAMES = 4
MAX_NEIGHBOURS = 12
_DIMENSIONS = 3
_EPSILON = np.finfo(np.float64).eps
_F32 = np.dtype("<f4")
FloatArray = NDArray[np.float64]


class ProjectionBudget(ValueError):
    """The requested frame count, shape or calculation exceeds the map limits."""


class ProjectionValues(ValueError):
    """The requested native values, dimensions or token IDs are invalid."""


class ProjectionCalculation(ValueError):
    """The numerical calculation could not establish a valid result."""


def check_table_shape(vocabulary: int, width: int) -> None:
    """Check the entire table and the worst reference scatter work before copying."""
    if (type(vocabulary) is not int or type(width) is not int
            or not 1 <= vocabulary <= MAX_VOCABULARY or not 1 <= width <= MAX_WIDTH
            or vocabulary * width > MAX_TABLE_CELLS
            or vocabulary * width * width > MAX_SCATTER_WORK):
        raise ProjectionBudget("The saved token embedding table falls outside the map limits.")


@dataclass(frozen=True, slots=True)
class EmbeddingTable:
    """The complete row-major native table, as little-endian binary32 bytes."""

    vocabulary: int
    width: int
    data: bytes

    def __post_init__(self):
        check_table_shape(self.vocabulary, self.width)
        if type(self.data) is not bytes or len(self.data) != self.vocabulary * self.width * _F32.itemsize:
            raise ProjectionValues("Expected the complete immutable float32 token embedding table.")


@dataclass(frozen=True, slots=True)
class ReferenceBasis:
    mean: tuple[float, ...]
    # Each active axis is one unit vector of the native width. Display pads to three values.
    axes: tuple[tuple[float, ...], ...]
    rank: int
    eigenvalue_threshold: float
    # Zero-based half-open ranges of tied active directions touching the displayed axes.
    tied_blocks: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class Spread:
    """Squared deviations about this frame's own mean and the part on the reference axes."""

    total: float
    shown: float
    fraction: float | None


@dataclass(frozen=True, slots=True)
class ProjectedFrame:
    coordinates: tuple[tuple[float, float, float], ...]
    spread_2d: Spread
    spread_3d: Spread


@dataclass(frozen=True, slots=True)
class Projection:
    reference_index: int
    basis: ReferenceBasis
    frames: tuple[ProjectedFrame, ...]
    # Common radius across every token in every frame. A zero radius is real.
    radius_2d: float
    radius_3d: float


@dataclass(frozen=True, slots=True)
class Neighbour:
    token_id: int
    cosine: float


@dataclass(frozen=True, slots=True)
class TokenNeighbours:
    token_id: int
    row: tuple[float, ...]
    norm: float
    cosine_defined: bool
    vocabulary: int
    candidates: int
    scored: int
    undefined: int
    neighbours: tuple[Neighbour, ...]

    @property
    def returned(self) -> int:
        return len(self.neighbours)


def _values(table: EmbeddingTable) -> FloatArray:
    values = np.frombuffer(table.data, dtype=_F32).reshape(table.vocabulary, table.width)
    if not np.isfinite(values).all():
        raise ProjectionValues("The saved embedding table contains a non-finite value.")
    return values.astype(np.float64)


def _orient(axis: FloatArray) -> FloatArray:
    """Both signs describe the same line. Use the first largest loading."""
    magnitudes = np.abs(axis)
    largest = magnitudes.max()
    tolerance = 64 * _EPSILON * len(axis) * largest
    anchor = np.flatnonzero(magnitudes >= largest - tolerance)[0]
    return -axis if axis[anchor] < 0 else axis


def _canonical_axes(directions: FloatArray, count: int) -> list[FloatArray]:
    """Use native feature directions to choose an orientation inside an eigenspace."""
    projector = directions @ directions.T
    width = projector.shape[0]
    threshold = 64 * _EPSILON * width
    axes: list[FloatArray] = []
    for feature in range(width):
        candidate = projector[:, feature].copy()
        # A second pass removes numerical leakage left by the first.
        for _ in range(2):
            for axis in axes:
                candidate -= np.dot(axis, candidate) * axis
        length = np.linalg.norm(candidate)
        if length > threshold:
            axes.append(_orient(candidate / length))
            if len(axes) == count:
                return axes
    raise ProjectionCalculation("The tied reference axes could not be determined.")


def _fit(reference: FloatArray) -> ReferenceBasis:
    mean = reference.mean(axis=0)
    centred = reference - mean
    # The covariance differs from this scatter matrix only by a common divisor.
    try:
        eigenvalues, directions = np.linalg.eigh(centred.T @ centred)
    except np.linalg.LinAlgError as error:
        raise ProjectionCalculation("The reference axes could not be calculated.") from error

    eigenvalues = eigenvalues[::-1]
    directions = directions[:, ::-1]
    threshold = float(64 * _EPSILON * max(reference.shape) * max(eigenvalues[0], 0))
    if not np.isfinite(eigenvalues).all() or eigenvalues[-1] < -threshold:
        raise ProjectionCalculation("The reference scatter has invalid eigenvalues.")
    rank = int(np.count_nonzero(eigenvalues > threshold))
    count = min(rank, _DIMENSIONS)
    axes: list[FloatArray] = []
    tied_blocks: list[tuple[int, int]] = []
    start = 0
    while start < count:
        end = start + 1
        while end < rank and eigenvalues[end - 1] - eigenvalues[end] <= threshold:
            end += 1
        if end - start == 1:
            axes.append(_orient(directions[:, start]))
        else:
            tied_blocks.append((start, end))
            axes.extend(_canonical_axes(directions[:, start:end], min(end, count) - start))
        start = end

    if axes:
        matrix = np.asarray(axes)
        if not np.allclose(matrix @ matrix.T, np.eye(count), rtol=0, atol=1e-10):
            raise ProjectionCalculation("The reference axes are not orthonormal.")
    return ReferenceBasis(tuple(mean.tolist()), tuple(tuple(axis.tolist()) for axis in axes),
                          rank, threshold, tuple(tied_blocks))


def _squared_sum(values: FloatArray) -> float:
    return float(np.vdot(values, values))


def _spread(total: float, shown: float, tolerance: float) -> Spread:
    if total == 0:
        return Spread(total, shown, None)
    fraction = shown / total
    if not 0 <= fraction <= 1 + tolerance:
        raise ProjectionCalculation("The projected spread falls outside the full spread.")
    return Spread(total, shown, min(fraction, 1.0))


def _project(values: FloatArray, mean: FloatArray, axes: FloatArray) -> tuple[ProjectedFrame, float, float]:
    coordinates = np.zeros((len(values), _DIMENSIONS), dtype=np.float64)
    coordinates[:, :axes.shape[1]] = (values - mean) @ axes
    squared = np.square(coordinates)
    radius_2d = sqrt(float(squared[:, :2].sum(axis=1).max()))
    radius_3d = sqrt(float(squared.sum(axis=1).max()))

    # Keep frame translation in the coordinates. Measure spread about this frame's own mean.
    centred = values - values.mean(axis=0)
    total = _squared_sum(centred)
    shown = centred @ axes
    tolerance = 256 * _EPSILON * max(values.shape)
    frame = ProjectedFrame(
        tuple((x, y, z) for x, y, z in coordinates.tolist()),
        _spread(total, _squared_sum(shown[:, :2]), tolerance),
        _spread(total, _squared_sum(shown), tolerance),
    )
    return frame, radius_2d, radius_3d


def project_frames(tables: tuple[EmbeddingTable, ...], *, reference_index: int) -> Projection:
    """Project all rows of each exact table with one fit, retaining the supplied frame order."""
    if not 1 <= len(tables) <= MAX_FRAMES:
        raise ProjectionBudget("Choose between one and four saved embedding tables.")
    if type(reference_index) is not int or not 0 <= reference_index < len(tables):
        raise ProjectionValues("Choose a reference from the supplied embedding tables.")
    reference = tables[reference_index]
    if any((table.vocabulary, table.width) != (reference.vocabulary, reference.width) for table in tables):
        raise ProjectionValues("Every frame must have the same token count and embedding width.")

    basis = _fit(_values(reference))
    mean = np.asarray(basis.mean)
    axes = np.asarray(basis.axes).reshape(-1, reference.width).T
    frames: list[ProjectedFrame] = []
    radius_2d = radius_3d = 0.0
    for table in tables:
        frame, r2, r3 = _project(_values(table), mean, axes)
        frames.append(frame)
        radius_2d = max(radius_2d, r2)
        radius_3d = max(radius_3d, r3)
    return Projection(reference_index, basis, tuple(frames), radius_2d, radius_3d)


def token_neighbours(table: EmbeddingTable, token_id: int, *, limit: int = MAX_NEIGHBOURS) -> TokenNeighbours:
    """Return the native row and rank defined cosine scores over the entire native table."""
    if type(token_id) is not int or not 0 <= token_id < table.vocabulary:
        raise ProjectionValues("Choose a token ID from the saved vocabulary.")
    if type(limit) is not int or not 1 <= limit <= MAX_NEIGHBOURS:
        raise ProjectionValues("Choose between one and twelve nearest neighbours.")

    values = _values(table)
    row = values[token_id]
    norms = np.sqrt(np.einsum("ij,ij->i", values, values))
    norm = float(norms[token_id])
    candidates = table.vocabulary - 1
    neighbours: tuple[Neighbour, ...] = ()
    scored = 0
    if norm > 0:
        eligible = norms > 0
        eligible[token_id] = False
        ids = np.flatnonzero(eligible)
        scored = len(ids)
        similarities = (values @ row)[ids] / (norms[ids] * norm)
        tolerance = 256 * _EPSILON * table.width
        if not np.isfinite(similarities).all() or np.any(np.abs(similarities) > 1 + tolerance):
            raise ProjectionCalculation("A cosine score falls outside its numerical limits.")
        # Apply endpoint round-off correction before ordering equal reported scores by ID.
        np.clip(similarities, -1, 1, out=similarities)
        order = np.lexsort((ids, -similarities))[:limit]
        neighbours = tuple(Neighbour(int(ids[index]), float(similarities[index])) for index in order)
    return TokenNeighbours(token_id, tuple(row.tolist()), norm, norm > 0, table.vocabulary,
                           candidates, scored, candidates - scored, neighbours)
