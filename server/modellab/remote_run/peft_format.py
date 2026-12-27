"""The two files an export writes, in PEFT's adapter format: the one place that decides
the tensor names, the number type and the config (lab-4gh.10, phase 2).

**Not verified against Cloudflare.** Cloudflare's pages, as recorded on 26 December 2026
(`workers_ai_rules.json`, `not_checked` "tensor_names_and_type"), name the two files and
some config fields but not the tensor names or the number type inside
`adapter_model.safetensors`. This module writes what PEFT's own `save_pretrained` writes
(checked on PEFT 0.18.1 in `examples/standard_tools/tests/test_remote_run_roundtrip.py`):
the lab's training names with the adapter's name (`.default`) taken out, and the format
metadata `{"format": "pt"}`. The number type is float16 (the design's decision 5). The
first real deploy (phase 6) is the test; a correction belongs here and nowhere else.

Standard library only, with no import from the lab, so the standard-tools round trip
loads this very file by its path and checks what the server writes.
"""
from array import array
import json
import math
import re
import struct
import sys

# What the screen and each export's report say about the choices below.
UNVERIFIED = ("Tensor names and number type follow PEFT's own adapter files (PEFT 0.18.1); "
              "Cloudflare's pages do not state them, so they are not verified against Cloudflare.")
NUMBER_TYPE = "F16"
METADATA = {"format": "pt"}
MAX_HEADER_BYTES = 262144

# The lab's adapter tensors as its trainers save them (PEFT's in-memory names, the adapter
# called "default"; `tuning/chat_saved.py` reads them with an `adapter.` prefix) and the
# names PEFT's `save_pretrained` writes for the same tensors.
LAB_NAME = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_([AB])\.default\.weight")
EXPORTED_NAME = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)\.lora_([AB])\.weight")
# Said for both blocks `LAB_NAME` accepts (attention and feed-forward), not only attention.
NAMING_RULE = ("base_model.model.model.layers.<i>.<self_attn or mlp>.<module>.lora_<A or B>.default.weight is written as "
               "base_model.model.model.layers.<i>.<self_attn or mlp>.<module>.lora_<A or B>.weight")

_SIZES = {"F16": 2, "F32": 4, "BF16": 2, "F64": 8, "U8": 1, "I64": 8, "I32": 4}
FLOAT16_MAX = 65504.0


def exported_name(lab_name: str) -> str:
    """The name a tensor is written under, from its name in the lab's saved file."""
    found = LAB_NAME.fullmatch(lab_name)
    if found is None:
        raise ValueError(f"{lab_name!r} is not an adapter tensor name the lab writes")
    layer, block, module, half = found.groups()
    return f"base_model.model.model.layers.{int(layer)}.{block}.{module}.lora_{half}.weight"


def parts(name: str) -> tuple[int, str, str] | None:
    """(layer, module, "A" or "B") of an exported name, or None."""
    found = EXPORTED_NAME.fullmatch(name)
    return None if found is None else (int(found[1]), found[3], found[4])


def float32_to_float16(raw: bytes) -> bytes:
    """Little-endian float32 values rounded to the nearest float16 (ties to even), as
    little-endian bytes. Refuses a value that is not finite or does not fit float16."""
    if len(raw) % 4:
        raise ValueError("float32 bytes must come in fours")
    values = array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("a value is not finite")
    try:
        return struct.pack(f"<{len(values)}e", *values)
    except OverflowError:
        raise ValueError("a value is too large for float16") from None


def _pairs(items):
    found = {}
    for key, value in items:
        if key in found:
            raise ValueError(f"the header names {key!r} twice")
        found[key] = value
    return found


def write_safetensors(tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
                      metadata: dict[str, str] | None = None) -> bytes:
    """A safetensors file: 8 bytes of header length, the JSON header (padded with spaces to a
    multiple of 8, as the reference writer pads it) and the tensors' bytes in name order."""
    header: dict = {"__metadata__": dict(metadata)} if metadata else {}
    offset, body = 0, []
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        count = math.prod(shape)
        if len(data) != count * _SIZES[dtype]:
            raise ValueError(f"{name} holds {len(data)} bytes, not {count} values of {dtype}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        body.append(data)
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + b"".join(body)


def read_safetensors(raw: bytes) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], dict[str, str]]:
    """Every tensor (dtype, shape, bytes) and the metadata of a whole safetensors file,
    refusing a header that is too long, repeats a name, or leaves a hole or an overlap."""
    if len(raw) < 8:
        raise ValueError("too short for a safetensors file")
    size = int.from_bytes(raw[:8], "little")
    if not 2 <= size <= MAX_HEADER_BYTES or 8 + size > len(raw):
        raise ValueError("the header length is out of bounds")
    header = json.loads(raw[8:8 + size].decode("utf-8"), object_pairs_hook=_pairs,
                        parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))
    if not isinstance(header, dict):
        raise ValueError("the header is not an object")
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
        raise ValueError("the metadata is not text")
    payload = raw[8 + size:]
    tensors, extents = {}, []
    for name, entry in header.items():
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{name}: unexpected fields")
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if dtype not in _SIZES or not isinstance(shape, list) or not all(type(n) is int and n >= 0 for n in shape):
            raise ValueError(f"{name}: dtype or shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(n) is int for n in offsets):
            raise ValueError(f"{name}: offsets")
        begin, end = offsets
        if not 0 <= begin <= end <= len(payload) or end - begin != math.prod(shape) * _SIZES[dtype]:
            raise ValueError(f"{name}: extent")
        extents.append((begin, end))
        tensors[name] = (dtype, tuple(shape), payload[begin:end])
    cursor = 0
    for begin, end in sorted(extents):
        if begin != cursor:
            raise ValueError("the tensors overlap or leave a hole")
        cursor = end
    if cursor != len(payload):
        raise ValueError("bytes after the last tensor")
    return tensors, metadata


def adapter_config(*, base_repository: str, model_type: str, rank: int, alpha: int | float,
                   dropout: float, target_modules: list[str]) -> dict:
    """`adapter_config.json`: the fields PEFT's `LoraConfig` reads for this adapter, plus
    `model_type`, which Cloudflare's LoRA page requires."""
    return {"base_model_name_or_path": base_repository, "bias": "none", "lora_alpha": alpha,
            "lora_dropout": dropout, "model_type": model_type, "peft_type": "LORA", "r": rank,
            "target_modules": sorted(target_modules), "task_type": "CAUSAL_LM"}


def config_bytes(config: dict) -> bytes:
    return (json.dumps(config, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
