"""Typed saved-embedding requests and immutable numerical evidence."""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from modellab.inspect.model_projections_math import (
    MAX_FRAMES, MAX_VOCABULARY, EmbeddingTable, Neighbour, Projection, ReferenceBasis, Spread,
    TokenNeighbours, check_table_shape,
)
from modellab.tokenisers.base import TokeniserType

RunID = Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]
Revision = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Step = Annotated[int, Field(ge=0, lt=10**18)]
TokenID = Annotated[int, Field(ge=0, lt=MAX_VOCABULARY)]
TicketID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{32}$")]
NativeTensor = Literal["tok_emb.weight"]
MAX_RECEIPT_BYTES = 8 * 1024**2


def _json_array(value):
    # FastAPI has already parsed the JSON array. Keep the request model immutable.
    return tuple(value) if type(value) is list else value


class Frozen(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", allow_inf_nan=False)


class ExactSource(Frozen):
    run_id: RunID
    step: Step
    expected_revision: Revision
    confirm_private: bool
    format: Literal["checkpoint", "snapshot"] | None = None


class SavedSource(Frozen):
    run_id: RunID
    step: Step
    revision: Revision
    format: Literal["checkpoint", "snapshot"]

    def matches(self, source: ExactSource) -> bool:
        return ((self.run_id, self.step, self.revision) == (source.run_id, source.step, source.expected_revision)
                and (source.format is None or self.format == source.format))


class TokeniserIdentity(Frozen):
    id: RunID
    type: TokeniserType
    sha256: Revision


class TokenPiece(Frozen):
    id: TokenID
    text: str = Field(max_length=256)
    kind: Literal["piece", "unknown", "partial_utf8"]
    bytes_hex: str | None = Field(default=None, max_length=767, pattern=r"^[a-f0-9]{2}( [a-f0-9]{2})*$")


class ProjectionStart(Frozen):
    sources: Annotated[tuple[ExactSource, ...], BeforeValidator(_json_array)] = Field(min_length=1, max_length=MAX_FRAMES)
    reference_step: Step

    @model_validator(mode="after")
    def single_ordered_run(self):
        first = self.sources[0]
        steps = {source.step for source in self.sources}
        if (len(steps) != len(self.sources) or self.reference_step not in steps
                or any(source.run_id != first.run_id or source.confirm_private != first.confirm_private
                       for source in self.sources)):
            raise ValueError("Choose distinct saved steps and a reference from one run with one privacy choice.")
        ordered = tuple(sorted(self.sources, key=lambda source: source.step))
        object.__setattr__(self, "sources", ordered)
        return self


class CancelProjection(Frozen):
    ticket: TicketID


class ProjectionClaim(CancelProjection):
    confirm_private: bool


class TokenRequest(ProjectionClaim):
    token_id: TokenID
    steps: Annotated[tuple[Step, ...], BeforeValidator(_json_array)] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def unique_steps(self):
        if len(set(self.steps)) != len(self.steps):
            raise ValueError("Choose distinct steps for the token rows.")
        return self


class SavedProjectionFrame(Frozen):
    source: SavedSource
    coordinates: tuple[tuple[float, float, float], ...] = Field(min_length=1, max_length=MAX_VOCABULARY)
    spread_2d: Spread
    spread_3d: Spread


class ProjectionReceipt(Frozen):
    method: Literal["fixed_reference_pca_v1"] = "fixed_reference_pca_v1"
    reference: SavedSource
    tensor: NativeTensor = "tok_emb.weight"
    shape: tuple[int, int]
    tokeniser: TokeniserIdentity
    pieces: tuple[TokenPiece, ...] = Field(min_length=1, max_length=MAX_VOCABULARY)
    basis: ReferenceBasis
    frames: tuple[SavedProjectionFrame, ...] = Field(min_length=1, max_length=MAX_FRAMES)
    radius_2d: float = Field(ge=0)
    radius_3d: float = Field(ge=0)

    @model_validator(mode="after")
    def matching_inventory(self):
        vocabulary, width = self.shape
        check_table_shape(vocabulary, width)
        if (len(self.pieces) != vocabulary or any(piece.id != index for index, piece in enumerate(self.pieces))
                or self.reference not in tuple(frame.source for frame in self.frames)
                or any(frame.source.run_id != self.reference.run_id or len(frame.coordinates) != vocabulary
                       for frame in self.frames)
                or len({frame.source.step for frame in self.frames}) != len(self.frames)):
            raise ValueError("The projection does not describe the complete saved token inventory and frames.")
        if len(self.basis.mean) != width or any(len(axis) != width for axis in self.basis.axes):
            raise ValueError("The reference basis does not match the saved embedding width.")
        return self

    @classmethod
    def from_projection(cls, projection: Projection, sources: tuple[SavedSource, ...],
                        tokeniser: TokeniserIdentity, pieces: tuple[TokenPiece, ...], *, shape: tuple[int, int]):
        frames = tuple(SavedProjectionFrame(source=source, coordinates=frame.coordinates, spread_2d=frame.spread_2d,
                                            spread_3d=frame.spread_3d)
                       for source, frame in zip(sources, projection.frames, strict=True))
        return cls(reference=sources[projection.reference_index], shape=shape, tokeniser=tokeniser, pieces=pieces,
                   basis=projection.basis, frames=frames, radius_2d=projection.radius_2d, radius_3d=projection.radius_3d)


class VerifiedProjection(Frozen):
    sources: tuple[SavedSource, ...] = Field(min_length=1, max_length=MAX_FRAMES)
    expires_in_ms: int = Field(gt=0, le=120_000)


class ProjectionProgress(Frozen):
    ticket: TicketID
    phase: Literal["queued", "reading", "calculating", "cancelling", "cancelled"]
    ordinal: int | None = Field(default=None, ge=1, le=MAX_FRAMES)
    total: int | None = Field(default=None, ge=1, le=MAX_FRAMES)


class ProjectionProblem(Frozen):
    code: str
    message: str
    hint: str | None = None
    step: Step | None = None


class FailedProjection(Frozen):
    ticket: TicketID
    phase: Literal["failed"] = "failed"
    error: ProjectionProblem


class ReadyProjection(Frozen):
    ticket: TicketID
    phase: Literal["ready"] = "ready"
    expires_in_ms: int = Field(gt=0, le=120_000)
    receipt: ProjectionReceipt


ProjectionStatus = Annotated[ProjectionProgress | FailedProjection | ReadyProjection, Field(discriminator="phase")]


class TokenFrame(Frozen):
    source: SavedSource
    row: tuple[float, ...]
    norm: float
    cosine_defined: bool
    vocabulary: int
    candidates: int
    scored: int
    undefined: int
    returned: int
    neighbours: tuple[Neighbour, ...]

    @classmethod
    def from_neighbours(cls, source: SavedSource, details: TokenNeighbours):
        return cls(source=source, row=details.row, norm=details.norm, cosine_defined=details.cosine_defined,
                   vocabulary=details.vocabulary, candidates=details.candidates, scored=details.scored,
                   undefined=details.undefined, returned=details.returned, neighbours=details.neighbours)


class TokenEvidence(Frozen):
    token_id: TokenID
    tensor: NativeTensor = "tok_emb.weight"
    frames: tuple[TokenFrame, ...] = Field(min_length=1, max_length=2)


@dataclass(frozen=True, slots=True)
class ObservedEmbedding:
    """Bounded input and exact claim from the checked source reader."""

    source: SavedSource
    tokeniser: TokeniserIdentity
    table: EmbeddingTable
    pieces: tuple[TokenPiece, ...] | None
    recheck: Callable[[bool], None]


class ProjectionSourceProvider(Protocol):
    """The host can keep exact read and cohort rechecks under its source policy."""

    def protect(self, sources: tuple[ExactSource, ...]) -> AbstractContextManager: ...

    def read(self, source: ExactSource, *, include_pieces: bool,
             check_stop: Callable[[], None]) -> ObservedEmbedding: ...

    def verify(self, observed: tuple[ObservedEmbedding, ...], *, confirm_private: bool) -> None: ...
