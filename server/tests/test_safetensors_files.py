"""The hand-written safetensors writer and reader: every dtype the lab writes reads back exactly."""

import struct
import json

import numpy as np
import pytest
import torch

from modellab.model_tree import files


def test_each_written_dtype_reads_back_with_its_name():
    tensors = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "b": np.array([1.5, -2.25, 65504.0], dtype=np.float16),
        "c": files.bf16_from_torch(torch.tensor([[1.0, -3.5], [1e30, 0.0078125]], dtype=torch.bfloat16)),
        "d": np.array([0, 7, 255], dtype=np.uint8),
    }
    raw = files.encode(tensors, {"kind": "test"})
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + length])
    assert {name: header[name]["dtype"] for name in "abcd"} == {"a": "F32", "b": "F16", "c": "BF16", "d": "U8"}
    # Every tensor's bytes are its numbers and nothing else: two bytes a number at 16 bits.
    assert header["b"]["data_offsets"][1] - header["b"]["data_offsets"][0] == 3 * 2
    assert header["c"]["data_offsets"][1] - header["c"]["data_offsets"][0] == 4 * 2
    back, metadata = files.read(raw)
    assert metadata == {"kind": "test"}
    np.testing.assert_array_equal(back["a"], tensors["a"])
    assert back["b"].dtype == np.dtype("<f2")
    np.testing.assert_array_equal(back["b"], tensors["b"])
    restored = files.bf16_to_torch(back["c"])
    assert restored.dtype == torch.bfloat16
    assert torch.equal(restored, torch.tensor([[1.0, -3.5], [1e30, 0.0078125]], dtype=torch.bfloat16))
    np.testing.assert_array_equal(back["d"], tensors["d"])


def test_brain_float_bits_are_written_little_endian_as_pytorch_holds_them():
    # 1.0 in bfloat16 is the top half of 1.0 in float32: 0x3F80.
    raw = files.encode({"one": files.bf16_from_torch(torch.ones(1, dtype=torch.bfloat16))})
    assert raw.endswith(b"\x80\x3f")


def test_other_dtypes_are_refused():
    with pytest.raises(ValueError, match="writes only"):
        files.encode({"x": np.zeros(2, dtype=np.float64)})
