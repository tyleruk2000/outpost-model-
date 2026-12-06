"""Write and read the safetensors file format by hand.

Safetensors is the format most open models are shared in on the Hugging Face Hub. Its
README (https://github.com/huggingface/safetensors, read 6 December 2026) describes the
whole layout:

1. 8 bytes: the length N of the header, an unsigned little-endian 64-bit integer.
2. N bytes: a JSON header that begins with "{". Each tensor's name maps to its "dtype",
   "shape" and "data_offsets" (where its bytes begin and end, counted from the start
   of the data). A "__metadata__" entry may hold a map of strings to strings. The
   header may end with spaces as padding.
3. The data: every tensor's numbers, little-endian, row-major, one after another.

The lab writes this by hand rather than through the `safetensors` package, so the
whole file can be read here. Each model in the tree is saved this way, so its file size
is the real size of its numbers plus a small header.
"""

import json
import os
import struct
from pathlib import Path

import numpy as np

# The dtype names the lab writes, from NumPy's types: 32-bit floats and unsigned bytes.
DTYPES = {np.dtype("<f4"): "F32", np.dtype("uint8"): "U8"}
READ_DTYPES = {name: dtype for dtype, name in DTYPES.items()}
MAX_HEADER_BYTES = 16 * 1024**2


def encode(tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> bytes:
    """The bytes of a safetensors file holding `tensors`, in name order, and `metadata`."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(key): str(value) for key, value in metadata.items()}
    chunks = []
    offset = 0
    for name in sorted(tensors):
        array = np.ascontiguousarray(tensors[name])
        if array.dtype == np.float32:
            array = array.astype("<f4", copy=False)
        dtype = DTYPES.get(array.dtype)
        if dtype is None:
            raise ValueError(f"{name}: the lab writes only 32-bit floats and bytes.")
        raw = array.tobytes(order="C")
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad the header with spaces to a multiple of 8 bytes, so the data starts aligned.
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + b"".join(chunks)


def write(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> int:
    """Write a new safetensors file at `path` (never replacing one) and return its size in bytes."""
    raw = encode(tensors, metadata)
    with open(path, "xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return os.stat(path).st_size


def read(raw: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The tensors and metadata of a safetensors file's bytes, checking every offset."""
    if len(raw) < 8:
        raise ValueError("Too short to be a safetensors file.")
    (length,) = struct.unpack("<Q", raw[:8])
    if length > MAX_HEADER_BYTES or 8 + length > len(raw):
        raise ValueError("The header is longer than the file.")
    header = json.loads(raw[8:8 + length].decode("utf-8"))
    data = memoryview(raw)[8 + length:]
    metadata = header.pop("__metadata__", {})
    tensors = {}
    for name, entry in header.items():
        dtype = READ_DTYPES[entry["dtype"]]
        start, end = entry["data_offsets"]
        count = int(np.prod(entry["shape"], dtype=np.int64))
        if not 0 <= start <= end <= len(data) or end - start != count * dtype.itemsize:
            raise ValueError(f"{name}: its offsets do not match its shape.")
        tensors[name] = np.frombuffer(data[start:end], dtype=dtype).reshape(entry["shape"])
    return tensors, metadata
