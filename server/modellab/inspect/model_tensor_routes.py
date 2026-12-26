"""Revision-pinned catalogue, numerical window and download for native GPT tensors."""
import csv
import io
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from modellab.catalogue.owner import run_in_threadpool

from modellab.errors import LabError
from modellab.inspect.checkpoint import Manifest, Observation, OptimiserUnavailable, Source, StateRequest, admission
from modellab.inspect.checkpoint_optimiser import OptimiserInfo
from modellab.inspect.checkpoint_tensors import MAX_WINDOW, ArrayKind, Axes, Cell, InvalidWindow, Statistics, TensorInfo, TensorWindow, Window
from modellab.inspect.model_prompt_forward import _piece
from modellab.inspect.model_prompt_types import Piece
from modellab.inspect.model_state_routes import ModelStateRoute

router = APIRouter(route_class=ModelStateRoute)


class StrictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ExactSource(StateRequest):
    run_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    expected_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    confirm_private: bool

    def source(self, *, include_optimiser: bool = False) -> Source:
        return Source(self.run_id, self, include_optimiser)


class CatalogueRequest(StrictRequest):
    primary: ExactSource


class WindowRequest(CatalogueRequest):
    comparison: ExactSource | None = None
    array: ArrayKind = "weight"
    name: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_.]*$")
    # The parameter's own shape bounds the start (`checkpoint_tensors.measure`); this only
    # keeps the number a plain 32-bit index. A fixed 8,192 refused GPT-2's later rows (lab-06k).
    row: int = Field(ge=0, lt=2**31)
    column: int = Field(ge=0, lt=2**31)
    rows: int = Field(ge=1, le=MAX_WINDOW)
    columns: int = Field(ge=1, le=MAX_WINDOW)

    @model_validator(mode="after")
    def limit_cells(self):
        if self.rows * self.columns > MAX_WINDOW:
            raise ValueError("A tensor window has at most 1,024 cells.")
        if self.comparison is not None and self.array != "weight":
            raise ValueError("Optimiser moments are inspected at one saved state at a time.")
        return self

    def coordinates(self) -> Window:
        return Window(self.row, self.column, self.rows, self.columns)


class ExportRequest(WindowRequest):
    format: Literal["json", "csv", "npz"]


@dataclass(frozen=True)
class Catalogue:
    manifest: Manifest
    tensors: tuple[TensorInfo, ...]
    optimiser: OptimiserInfo


@dataclass(frozen=True)
class Identity:
    run_id: str
    step: int
    revision: str
    format: Literal["checkpoint", "snapshot"]


@dataclass(frozen=True)
class Arm:
    source: Identity
    values: tuple[Cell, ...]
    statistics: Statistics | None
    optimiser_step: int | None = None


@dataclass(frozen=True)
class Difference:
    operation: Literal["B-A"]
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class WindowResult:
    name: str
    tensor: TensorInfo
    window: Window
    axes: Axes
    primary: Arm
    comparison: Arm | None
    difference: Difference | None
    array: ArrayKind
    scope: Literal["parameter_window", "optimiser_moment_window"]
    order: Literal["row-major"] = "row-major"
    # The vocabulary piece for each shown row of a matrix whose rows are token IDs (tok_emb, head).
    row_pieces: tuple[Piece, ...] | None = None


TOKEN_ROW_TENSORS = frozenset({"tok_emb.weight", "head.weight"})


def _arm(manifest: Manifest, result: TensorWindow, step: int | None = None) -> Arm:
    source = Identity(manifest.run_id, manifest.step, manifest.revision, manifest.format)
    return Arm(source, result.values, result.statistics, step)


def _check_comparable(a: Manifest, b: Manifest) -> None:
    # Require the entire supported architecture and the same frozen token IDs.
    # This is conservative even for internal matrices whose axes lack token IDs.
    if (a.architecture != b.architecture or a.tokeniser.type != b.tokeniser.type
            or a.tokeniser.sha256 != b.tokeniser.sha256):
        raise LabError("tensor_comparison_incompatible", "The comparison uses a different GPT build or frozen vocabulary.",
                       "Choose two saves with the same model settings and frozen vocabulary.", status=409)


async def _window(body: WindowRequest, request: Request, *, statistics: bool, pieces: bool = False) -> WindowResult:
    coordinates = body.coordinates()
    row_pieces: tuple[Piece, ...] | None = None

    def read(view: Observation) -> tuple[Manifest, TensorWindow | None, int | None, str | None]:
        nonlocal row_pieces
        step = reason = None
        try:
            if body.array == "weight":
                result = view.tensor_window(body.name, coordinates, include_statistics=statistics)
            else:
                result, step = view.moment_window(body.name, body.array, coordinates, include_statistics=statistics)
        except OptimiserUnavailable as error:
            result, reason = None, str(error)
        except InvalidWindow:
            result = None
        if pieces and result is not None and len(result.axes) == 2 and (
                {result.tensor.name, *result.tensor.aliases} & TOKEN_ROW_TENSORS):
            tokeniser = view.frozen_tokeniser()
            last = min(coordinates.row + coordinates.rows, result.tensor.shape[0])
            row_pieces = tuple(_piece(tokeniser, token) for token in range(coordinates.row, last))
        return view.manifest, result, step, reason

    sources = (body.primary.source(include_optimiser=body.array != "weight"),)
    if body.comparison:
        sources += (body.comparison.source(),)
    with admission() as observe:
        (a, a_values, step, unavailable), *pair = await run_in_threadpool(observe, request.app.state.data_dir, sources, read)

    if unavailable:
        raise LabError("tensor_optimiser_unavailable", unavailable,
                       "Choose weights or another saved model with verified AdamW moments.", status=409)

    if pair:
        _check_comparable(a, pair[0][0])
    if a_values is None:
        raise LabError("tensor_window_invalid", "The requested window is outside this named tensor.",
                       "Choose a listed tensor and coordinates within its dimensions.", status=422)
    primary = _arm(a, a_values, step)
    comparison = difference = None
    if pair:
        b, b_values, _, _ = pair[0]
        if b_values is None or b_values.tensor != a_values.tensor:
            raise LabError("tensor_comparison_incompatible", "The selected parameter cannot be matched at the same coordinates.",
                           "Choose a matching parameter or a different saved step.", status=409)
        comparison = _arm(b, b_values)
        difference = Difference("B-A", tuple(right - left if isinstance(left, float) and isinstance(right, float) else None
                                             for left, right in zip(primary.values, comparison.values, strict=True)))
    scope = "parameter_window" if body.array == "weight" else "optimiser_moment_window"
    return WindowResult(body.name, a_values.tensor, coordinates, a_values.axes, primary, comparison, difference,
                        body.array, scope, row_pieces=row_pieces)


@router.post("/api/model-tensors/catalogue")
async def catalogue(body: CatalogueRequest, request: Request) -> Catalogue:
    """Safe manifest and one entry per unique native parameter in the same observation."""
    with admission() as observe:
        result, = await run_in_threadpool(observe, request.app.state.data_dir, (body.primary.source(include_optimiser=True),),
                                          lambda view: Catalogue(view.manifest, view.tensor_catalogue(), view.optimiser_info()))
    return result


@dataclass(frozen=True)
class Vocabulary:
    source: Identity
    pieces: tuple[Piece, ...]


@router.post("/api/model-tensors/vocabulary")
async def vocabulary(body: CatalogueRequest, request: Request) -> Vocabulary:
    """The piece for every token ID of this verified save, in ID order: the rows of tok_emb.weight."""
    def read(view: Observation) -> Vocabulary:
        manifest = view.manifest
        tokeniser = view.frozen_tokeniser()
        size = manifest.architecture.vocab_size
        return Vocabulary(Identity(manifest.run_id, manifest.step, manifest.revision, manifest.format),
                          tuple(_piece(tokeniser, token) for token in range(size)))

    with admission() as observe:
        result, = await run_in_threadpool(observe, request.app.state.data_dir, (body.primary.source(),), read)
    return result


@router.post("/api/model-tensors/window")
async def tensor_window(body: WindowRequest, request: Request) -> WindowResult:
    """Read zero-based coordinates. Vectors use column as index; a scalar is one cell."""
    return await _window(body, request, statistics=True, pieces=True)


def _export_json(result: WindowResult) -> dict:
    data = asdict(result)
    del data["row_pieces"]  # a download keeps only the numbers and their provenance
    for arm in ("primary", "comparison"):
        if data[arm] is not None:
            del data[arm]["statistics"]
    return data


def _export_csv(result: WindowResult) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    fields = ["run_id", "step", "revision", "format"]
    header = ["scope", "array", "tensor", "canonical_tensor", "shape", "dtype", "order",
              "row", "column", "index", *(f"a_{name}" for name in fields), "a_optimiser_step", "a_value"]
    if result.comparison is not None:
        header += [*(f"b_{name}" for name in fields), "b_value", "delta_b_minus_a"]
    writer.writerow(header)
    a = result.primary
    b = result.comparison
    delta = result.difference
    a_identity = tuple(asdict(a.source).values())
    b_identity = tuple(asdict(b.source).values()) if b is not None else ()
    window = result.window
    identity = [result.scope, result.array, result.name, result.tensor.name, json.dumps(result.tensor.shape),
                result.tensor.dtype, result.order]
    for i, value in enumerate(a.values):
        row, column = divmod(i, window.columns)
        coords = (window.row + row, window.column + column, None) if len(result.axes) == 2 else (
            None, None, window.column + column if result.axes else None)
        line = [*identity, *coords, *a_identity, a.optimiser_step, value]
        if b is not None and delta is not None:
            line += [*b_identity, b.values[i], delta.values[i]]
        writer.writerow(line)
    return output.getvalue()


def _export_npz(result: WindowResult) -> bytes:
    output = io.BytesIO()
    data = _export_json(result)
    window_shape = (result.window.rows, result.window.columns) if len(result.axes) == 2 else (
        (result.window.columns,) if result.axes else ())
    arrays = {"a": np.asarray(data["primary"].pop("values"), dtype=np.float32).reshape(window_shape)}
    if result.comparison is not None:
        arrays["b"] = np.asarray(data["comparison"].pop("values"), dtype=np.float32).reshape(window_shape)
        arrays["delta_b_minus_a"] = np.asarray(data["difference"].pop("values"), dtype=np.float64).reshape(window_shape)
    np.savez(output, **arrays, metadata=np.asarray(json.dumps(data, allow_nan=False)))
    return output.getvalue()


@router.post("/api/model-tensors/export", response_class=Response)
async def export_tensor(body: ExportRequest, request: Request) -> Response:
    """Download this verified window with coordinates and revision provenance."""
    result = await _window(body, request, statistics=False)
    if body.format == "npz":
        data, media = _export_npz(result), "application/octet-stream"
    elif body.format == "csv":
        data, media = _export_csv(result), "text/csv"
    else:
        data, media = json.dumps(_export_json(result), allow_nan=False), "application/json"
    step = result.primary.source.step
    filename = f"step-{step}-{result.name}-{result.array}.{body.format}"
    return Response(content=data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
