"""One trained GPT in six number formats: each variant's file, its size worked out from the shapes, and its model.

A variant is the same trained model stored, and sometimes run, with different numbers:

- `f32`: 32-bit floats, as trained.
- `f16` and `bf16`: the whole model cast to 16 bits (IEEE half precision, or brain float:
  float32's range with fewer digits); it also computes in 16 bits.
- `int8-storage` and `int4-storage`: the teaching quantiser (`model/quantise.py`, unchanged):
  every matrix and embedding table stored as 8-bit or 4-bit codes with a scale and zero
  point per row, biases and layer-norm numbers as 32-bit floats, in the Model tree's file
  layout. The codes are turned back into 32-bit weights before the model runs, so these
  save file space only.
- `int8-dynamic`: PyTorch's dynamic quantisation (`torch.ao.quantization.quantize_dynamic`):
  every `nn.Linear` holds 8-bit weights and does its matrix products in 8 bits, turning
  each input into 8 bits as it arrives. PyTorch marks this path deprecated (its own warning
  is kept in the variant's note), and it needs a quantised engine this computer's
  PyTorch offers; without one the variant is listed with the reason and never made.

The first five are safetensors files written by hand (`model_tree/files.py`). PyTorch's
packed 8-bit weights have no safetensors form, so `int8-dynamic` is PyTorch's own file
(`torch.save` of its state), read back with `weights_only=True`.
"""

import io
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from modellab.model import quantise
from modellab.model.gpt import GPT, GPTConfig
from modellab.model_tree import files


@dataclass(frozen=True)
class Variant:
    """One number format: what its file holds and what the model computes in."""

    id: str
    label: str
    file: str
    stores: str
    computes_in: str
    deprecated: bool = False


VARIANTS = (
    Variant("f32", "32-bit (as trained)", "f32.safetensors", "32-bit floats", "32-bit floats"),
    Variant("f16", "16-bit (F16)", "f16.safetensors", "16-bit floats", "16-bit floats"),
    Variant("bf16", "16-bit brain float (BF16)", "bf16.safetensors", "16-bit brain floats", "16-bit brain floats"),
    Variant("int8-storage", "8-bit storage", "int8-storage.safetensors",
            "8-bit codes, a scale and zero point per row", "32-bit floats (turned back before running)"),
    Variant("int4-storage", "4-bit storage", "int4-storage.safetensors",
            "4-bit codes, two to a byte, a scale and zero point per row", "32-bit floats (turned back before running)"),
    Variant("int8-dynamic", "8-bit compute (PyTorch dynamic quantisation, deprecated)", "int8-dynamic.pt",
            "PyTorch's packed 8-bit weights", "8-bit matrix products; everything else 32-bit floats", deprecated=True),
)
BY_ID = {variant.id: variant for variant in VARIANTS}
STORAGE_BITS = {"int8-storage": 8, "int4-storage": 4}
HALF = {"f16": torch.float16, "bf16": torch.bfloat16}
# Engines PyTorch's quantised layers can use, in the order the lab picks one. `qnnpack` is
# the one tried on the owner's Mac (26 December 2026, PyTorch 2.15.0); the others are
# PyTorch's names for its x86 engines, picked only where qnnpack is missing.
ENGINES = ("qnnpack", "x86", "fbgemm", "onednn")
NO_ENGINE = "PyTorch here has no engine for 8-bit matrix products, so this variant cannot run on this computer."
NO_QUANTISATION = "This PyTorch no longer has torch.ao.quantization, so this variant cannot be made."


class VariantError(Exception):
    """A variant's file does not hold a model of the expected shape and format."""


def supported_engines() -> list[str]:
    """The quantised engines this PyTorch offers (a test seam)."""
    return list(torch.backends.quantized.supported_engines)


def engine() -> str | None:
    """The engine the lab uses for 8-bit compute here, or None when there is none."""
    offered = supported_engines()
    return next((name for name in ENGINES if name in offered), None)


def unavailable_reason(variant_id: str) -> str | None:
    """Why `variant_id` cannot be made or run on this computer, or None when it can."""
    if variant_id != "int8-dynamic":
        return None
    if not hasattr(torch, "ao") or not hasattr(torch.ao, "quantization"):
        return NO_QUANTISATION
    return None if engine() else NO_ENGINE


def worked_out_bytes(config: GPTConfig, variant_id: str) -> int | None:
    """The bytes of numbers `variant_id`'s file holds for a model of `config`, from the shapes alone.

    32-bit: 4 bytes a number. F16 and BF16: 2. The teaching quantiser: per matrix (O, I),
    one byte a code at 8 bits or one byte for two codes at 4 bits (each row starting on a
    whole byte), plus a 4-byte scale and a 1-byte zero point per row; every 1-D tensor
    stays at 4 bytes a number. PyTorch's packed 8-bit format is measured only (None).
    The tied output projection is the token table, so it is counted once, as the file holds it.
    """
    if variant_id == "int8-dynamic":
        return None
    with torch.device("meta"):
        shapes = [tuple(parameter.shape) for _, parameter in GPT(config).named_parameters()]
    numbers = sum(int(np.prod(shape)) for shape in shapes)
    if variant_id == "f32":
        return 4 * numbers
    if variant_id in HALF:
        return 2 * numbers
    bits = STORAGE_BITS[variant_id]
    total = 0
    for shape in shapes:
        if len(shape) == 2:
            rows, columns = shape
            total += rows * ((columns * bits + 7) // 8) + 5 * rows
        else:
            total += 4 * int(np.prod(shape))
    return total


def dynamic_numbers_bytes(config: GPTConfig) -> int:
    """The bytes of numbers PyTorch's dynamic 8-bit file holds for a model of `config`, from the shapes.

    Every `nn.Linear` weight at one byte a number and its bias at four; every other learned
    number at four. A tied output projection is the token table: the table stays at 32
    bits and the projection gets its own 8-bit copy, so both are counted. PyTorch's own
    file layout comes on top (`bench.DYNAMIC_ALLOWANCE`).
    """
    with torch.device("meta"):
        model = GPT(config)
    total = 0
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            total += parameter.numel() * (1 if isinstance(module, nn.Linear) and name == "weight" else 4)
    return total


# [excerpt: edge_variants]
def stored_tensors(model: GPT, variant_id: str) -> dict[str, np.ndarray]:
    """What `variant_id`'s safetensors file holds for `model`: each learned tensor once, by name."""
    tensors = {}
    for name, parameter in model.named_parameters():
        values = parameter.detach().float().cpu()
        if variant_id == "f32":
            tensors[name] = values.numpy().astype("<f4", copy=True)
        elif variant_id == "f16":
            tensors[name] = values.to(torch.float16).numpy().astype("<f2", copy=True)
        elif variant_id == "bf16":
            tensors[name] = files.bf16_from_torch(values.to(torch.bfloat16))
        elif values.ndim == 2:
            # Matrices and embedding tables: the codes, and each row's scale and zero point.
            small = quantise.quantise(values.numpy(), STORAGE_BITS[variant_id])
            tensors[f"{name}.codes"] = quantise.pack(small)
            tensors[f"{name}.scale"] = small.scale
            tensors[f"{name}.zero"] = small.zero
        else:
            # Biases and layer-norm numbers are few; they stay 32-bit floats.
            tensors[name] = values.numpy().astype("<f4", copy=True)
    return tensors


def dynamic_model(model: GPT, chosen_engine: str) -> tuple[nn.Module, str | None]:
    """A copy of `model` with every `nn.Linear` in PyTorch's dynamic 8-bit form, and PyTorch's first warning."""
    torch.backends.quantized.engine = chosen_engine
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quantised = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    notes = [str(warning.message).splitlines()[0].strip() for warning in caught
             if issubclass(warning.category, (DeprecationWarning, UserWarning, FutureWarning))]
    return quantised.eval(), (notes[0] if notes else None)
# [/excerpt: edge_variants]


def make_file(model: GPT, variant_id: str, metadata: dict[str, str], *, chosen_engine: str | None = None
              ) -> tuple[bytes, str | None]:
    """`variant_id`'s file bytes for `model` (the 32-bit model, in evaluation mode), and any note PyTorch gave."""
    if variant_id == "int8-dynamic":
        if chosen_engine is None:
            raise VariantError(NO_ENGINE)
        quantised, note = dynamic_model(model, chosen_engine)
        buffer = io.BytesIO()
        torch.save({"model": quantised.state_dict(), "engine": chosen_engine, **metadata}, buffer)
        return buffer.getvalue(), note
    return files.encode(stored_tensors(model, variant_id), {**metadata, "variant": variant_id}), None


def _fresh(config: GPTConfig) -> GPT:
    # The starting weights are overwritten at once; a fixed seed keeps the build repeatable.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return GPT(config)


def build_model(raw: bytes, variant_id: str, config: GPTConfig, *, chosen_engine: str | None = None) -> nn.Module:
    """The model `variant_id`'s file bytes `raw` hold, on the CPU in evaluation mode, in its own number format.

    Raises VariantError when the file does not match the variant or the shape.
    """
    if variant_id not in BY_ID:
        raise VariantError("Unknown variant.")
    model = _fresh(config)
    model.eval()
    if variant_id == "int8-dynamic":
        if chosen_engine is None or chosen_engine not in supported_engines():
            raise VariantError(NO_ENGINE)
        quantised, _ = dynamic_model(model, chosen_engine)
        try:
            saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if saved.get("engine") != chosen_engine:
                raise VariantError("The 8-bit file was made for another engine.")
            quantised.load_state_dict(saved["model"])
        except (RuntimeError, KeyError, TypeError, AttributeError, ValueError, EOFError, OSError) as error:
            raise VariantError("The 8-bit file does not hold this model.") from error
        return quantised.eval()
    try:
        tensors, metadata = files.read(raw)
    except (ValueError, KeyError, TypeError) as error:
        raise VariantError("The file is not a readable safetensors file.") from error
    if metadata.get("variant") != variant_id:
        raise VariantError("The file holds another variant.")
    if variant_id in HALF:
        model = model.to(HALF[variant_id])
    expected = set()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if variant_id in STORAGE_BITS and parameter.ndim == 2:
                names = (f"{name}.codes", f"{name}.scale", f"{name}.zero")
                expected.update(names)
                values = _dequantised(tensors, name, tuple(parameter.shape), STORAGE_BITS[variant_id])
            else:
                expected.add(name)
                values = _plain(tensors, name, variant_id)
            if tuple(values.shape) != tuple(parameter.shape) or values.dtype != parameter.dtype:
                raise VariantError(f"{name} does not match the model's shape or number format.")
            parameter.copy_(values)
    if set(tensors) != expected:
        raise VariantError("The file holds other tensors than this model's.")
    return model.eval()


def _plain(tensors: dict[str, np.ndarray], name: str, variant_id: str) -> torch.Tensor:
    array = tensors.get(name)
    if array is None:
        raise VariantError(f"{name} is missing.")
    if variant_id == "bf16":
        if array.dtype != files.BF16_BITS:
            raise VariantError(f"{name} is in another number format.")
        return files.bf16_to_torch(array)
    if variant_id == "f16" and array.dtype != np.dtype("<f2") or variant_id != "f16" and array.dtype != np.dtype("<f4"):
        raise VariantError(f"{name} is in another number format.")
    return torch.from_numpy(array.copy())


def _dequantised(tensors: dict[str, np.ndarray], name: str, shape: tuple[int, int], bits: int) -> torch.Tensor:
    try:
        packed, scale, zero = tensors[f"{name}.codes"], tensors[f"{name}.scale"], tensors[f"{name}.zero"]
        rows = shape[0]
        if scale.shape != (rows,) or zero.shape != (rows,) or scale.dtype != np.dtype("<f4"):
            raise ValueError
        codes = quantise.unpack(packed, bits, shape)
    except (KeyError, ValueError) as error:
        raise VariantError(f"{name}'s codes do not match the model's shape.") from error
    small = quantise.Quantised(bits, shape, codes, scale.copy(), zero.copy())
    return torch.from_numpy(quantise.dequantise(small))
