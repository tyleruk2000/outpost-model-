"""A bounded pipe format for copied tables and numerical projection evidence."""

from struct import Struct
from typing import BinaryIO

from modellab.inspect.model_projections_math import (
    MAX_FRAMES, EmbeddingTable, ProjectionBudget, ProjectionValues, check_table_shape,
)

INPUT = Struct("!4sHHBB")
MAX_WORKER_RESULT_BYTES = 2 * 1024**2
_MAGIC = b"MLP1"
WORKER_ERRORS = frozenset({"projection_budget", "projection_values", "projection_calculation", "projection_worker_failed"})


def projection_payload(tables: tuple[EmbeddingTable, ...], reference_index: int) -> tuple[bytes, ...]:
    if not 1 <= len(tables) <= MAX_FRAMES:
        raise ProjectionBudget("Choose between one and four saved tables.")
    if type(reference_index) is not int or not 0 <= reference_index < len(tables):
        raise ProjectionValues("The reference or table shapes do not match the request.")
    first = tables[0]
    shape = (first.vocabulary, first.width)
    if any((table.vocabulary, table.width) != shape for table in tables):
        raise ProjectionValues("The reference or table shapes do not match the request.")
    return (INPUT.pack(_MAGIC, *shape, len(tables), reference_index), *(table.data for table in tables))


def read_input(stream: BinaryIO) -> tuple[tuple[EmbeddingTable, ...], int]:
    header = stream.read(INPUT.size)
    if len(header) != INPUT.size:
        raise ValueError("Incomplete embedding input header.")
    magic, vocabulary, width, count, reference = INPUT.unpack(header)
    if magic != _MAGIC or not 1 <= count <= MAX_FRAMES or not 0 <= reference < count:
        raise ValueError("Invalid embedding input header.")
    check_table_shape(vocabulary, width)
    byte_count = vocabulary * width * 4
    tables = tuple(EmbeddingTable(vocabulary, width, stream.read(byte_count)) for _ in range(count))
    if stream.read(1):
        raise ValueError("Trailing bytes after native embedding tables.")
    return tables, reference
