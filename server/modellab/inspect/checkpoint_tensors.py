"""Immutable parameter facts and bounded CPU calculations for an observation."""
import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

MAX_WINDOW = 1024
_STAT_CHUNK = 65536
_BINS = 32
Cell = float | Literal["nan", "+inf", "-inf"]
Axes = tuple[Literal["row", "column", "index"], ...]
ArrayKind = Literal["weight", "first_moment", "second_moment"]


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: Literal["float32"]
    elements: int
    payload_bytes: int
    aliases: tuple[str, ...]
    role: str


def _role(name: str, aliases: tuple[str, ...]) -> str:
    ordinary = {
        "tok_emb.weight": "Token embeddings and output projection" if aliases else "Token embeddings",
        "pos_emb.weight": "Position embeddings",
        "head.weight": "Output projection",
        "ln_f.weight": "Final layer normalisation scale",
        "ln_f.bias": "Final layer normalisation shift",
    }
    if name in ordinary:
        return ordinary[name]
    match = re.fullmatch(r"blocks\.([0-9]+)\.(.+)", name)
    if not match:
        raise ValueError("Unsupported GPT parameter name.")
    block, member = match.groups()
    kind = {
        "ln_1.weight": "attention normalisation scale",
        "ln_1.bias": "attention normalisation shift",
        "attn.qkv.weight": "query, key and value projection",
        "attn.qkv.bias": "query, key and value bias",
        "attn.proj.weight": "attention output projection",
        "attn.proj.bias": "attention output bias",
        "ln_2.weight": "feed-forward normalisation scale",
        "ln_2.bias": "feed-forward normalisation shift",
        "mlp.fc.weight": "feed-forward expansion",
        "mlp.fc.bias": "feed-forward expansion bias",
        "mlp.proj.weight": "feed-forward projection",
        "mlp.proj.bias": "feed-forward projection bias",
    }[member]
    # Numbered from 0, as the name itself (`blocks.0`) and every screen number layers.
    return f"Layer {int(block)} {kind}"


def catalogue(weights: dict[str, torch.Tensor]) -> tuple[TensorInfo, ...]:
    groups: dict[int, list[str]] = {}
    for name, tensor in weights.items():
        groups.setdefault(tensor.untyped_storage().data_ptr(), []).append(name)
    entries = []
    for names in groups.values():
        # The native named-parameter order puts tok_emb before head. A saved
        # state dictionary can itself be reordered, so pin that canonical name.
        if "tok_emb.weight" in names:
            names.remove("tok_emb.weight")
            names.insert(0, "tok_emb.weight")
        name, *other = names
        aliases = tuple(other)
        tensor = weights[name]
        entries.append(TensorInfo(name, tuple(tensor.shape), "float32", tensor.numel(),
                                  tensor.untyped_storage().nbytes(), aliases, _role(name, aliases)))
    return tuple(entries)


class InvalidWindow(ValueError):
    """The requested name or rectangle does not fit the verified model."""


@dataclass(frozen=True)
class Window:
    row: int
    column: int
    rows: int
    columns: int


@dataclass(frozen=True)
class Histogram:
    edges: tuple[float, ...]
    counts: tuple[int, ...]


@dataclass(frozen=True)
class Statistics:
    scope: Literal["full_tensor"]
    finite: int
    nonfinite: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    population_stddev: float | None
    histogram: Histogram


@dataclass(frozen=True)
class TensorWindow:
    tensor: TensorInfo
    axes: Axes
    values: tuple[Cell, ...]
    statistics: Statistics | None


def _finite_chunks(flat: np.ndarray):
    for index in range(0, flat.size, _STAT_CHUNK):
        values = flat[index:index + _STAT_CHUNK]
        yield values[np.isfinite(values)].astype(np.float64)


def _statistics(tensor: torch.Tensor) -> Statistics:
    """Read every element in two bounded passes. Pool finite, centred variances."""
    flat = tensor.numpy().reshape(-1)
    minimum, maximum, count, mean, m2 = math.inf, -math.inf, 0, 0.0, 0.0
    for values in _finite_chunks(flat):
        size = values.size
        if not size:
            continue
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        centre = float(values.mean())
        delta = centre - mean
        combined = count + size
        m2 += float(values.var()) * size + delta * delta * (count * size / combined)
        mean += delta * (size / combined)
        count = combined
    if not count:
        return Statistics("full_tensor", 0, flat.size, None, None, None, None, Histogram((), ()))
    if minimum == maximum:
        histogram = Histogram((minimum, maximum), (count,))
    else:
        edges = np.linspace(minimum, maximum, _BINS + 1, dtype=np.float64)
        bins = np.zeros(_BINS, dtype=np.int64)
        for values in _finite_chunks(flat):
            bins += np.histogram(values, bins=edges)[0]
        histogram = Histogram(tuple(edges.tolist()), tuple(bins.tolist()))
    return Statistics("full_tensor", count, flat.size - count, minimum, maximum, mean,
                      math.sqrt(m2 / count), histogram)


def _cell(value: float) -> Cell:
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "nan"
    return "+inf" if value > 0 else "-inf"


def measure(tensor: torch.Tensor, entry: TensorInfo, window: Window, include_statistics: bool) -> TensorWindow:
    row, column, rows, columns = window.row, window.column, window.rows, window.columns
    shape = entry.shape
    max_rows, max_columns = ((shape[0], shape[1]) if len(shape) == 2 else (1, math.prod(shape)))
    if (any(type(value) is not int for value in (row, column, rows, columns))
            or min(row, column) < 0 or min(rows, columns) < 1 or rows * columns > MAX_WINDOW
            or row + rows > max_rows or column + columns > max_columns):
        raise InvalidWindow("Choose a bounded window within this parameter.")
    axes: Axes = ("row", "column") if len(shape) == 2 else ("index",) if shape else ()
    subset = tensor.view(max_rows, max_columns)[row:row + rows, column:column + columns]
    return TensorWindow(entry, axes, tuple(_cell(value) for value in subset.reshape(-1).tolist()),
                        _statistics(tensor) if include_statistics else None)
