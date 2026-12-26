"""The export's round trip, run on every export: the exported adapter, read back from disk
and applied, against the lab's own adapter (lab-4gh.10, phase 2).

**What it compares.** An adapter changes a layer's output by (alpha / r) B A x. The base
weights W0 are the same on both sides, so W0 x cancels out of the difference and the
round trip needs no base model: for every adapted layer it applies the lab's float32 A and
B and the exported float16 A and B, read back from the written file, to the same fixed
inputs (three columns of numbers from a seeded generator) and compares the two changes.
The arithmetic is in float64, so the only difference left is the float16 rounding of the
adapter's own numbers.

**The tolerance, worked out, not chosen.** Rounding to the nearest float16 moves a value v
by at most e(v) = max(|v| x 2^-11, 2^-25) (half a unit in the last place; the second term
covers the smallest values, below 2^-14, which float16 holds with less precision). So the
two products differ, entry by entry, by at most (alpha / r)(|B| e(A) + e(B) |A| + e(B) e(A))
applied to |x|, with |A| and |B| the lab's values: the bound is computed for each output
of each layer, and every measured difference must be within it.

**What it does not show.** It does not run a whole model, so it cannot catch a tensor
written under a name that a loader would put on the wrong layer; the standard-tools round
trip (`examples/standard_tools/remote_run/roundtrip.py`) loads the files with PEFT into a
tiny randomly initialised Mistral model for that.
"""
import torch

from . import peft_format

INPUTS = 3
SEED = 0
# Float64 arithmetic adds its own rounding, about 2^-53 of each sum's size; this margin on
# the bound covers it and nothing else.
FLOAT64_MARGIN = 1e-9


def _matrix(dtype: str, shape: tuple[int, ...], data: bytes) -> torch.Tensor:
    kind = {"F32": torch.float32, "F16": torch.float16}[dtype]
    return torch.frombuffer(bytearray(data), dtype=kind).reshape(shape).to(torch.float64)


def _error(values: torch.Tensor) -> torch.Tensor:
    return torch.maximum(values.abs() * 2.0 ** -11, torch.full_like(values, 2.0 ** -25))


def compare(lab: dict[str, tuple[str, tuple[int, ...], bytes]], exported: dict[str, tuple[str, tuple[int, ...], bytes]],
            *, scale: float) -> dict:
    """`lab`: the lab's tensors by exported name (float32); `exported`: as read back from the
    written file. Returns the measured differences, the bound and whether each layer holds."""
    generator = torch.Generator().manual_seed(SEED)
    layers, worst, widest, largest_change = [], 0.0, 0.0, 0.0
    pairs = sorted({name.rsplit(".lora_", 1)[0] for name in lab})
    for stem in pairs:
        a_name, b_name = f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"
        a0, b0 = _matrix(*lab[a_name]), _matrix(*lab[b_name])
        a1, b1 = _matrix(*exported[a_name]), _matrix(*exported[b_name])
        x = torch.randn((a0.shape[1], INPUTS), generator=generator, dtype=torch.float64)
        change_lab = scale * (b0 @ (a0 @ x))
        change_exported = scale * (b1 @ (a1 @ x))
        difference = (change_exported - change_lab).abs()
        ea, eb, ax = _error(a0), _error(b0), x.abs()
        bound = scale * (b0.abs() @ (ea @ ax) + eb @ (a0.abs() @ ax) + eb @ (ea @ ax))
        bound = bound * (1 + FLOAT64_MARGIN)
        holds = bool((difference <= bound).all())
        layer, module, _ = peft_format.parts(a_name)
        layers.append(dict(layer=layer, module=module, holds=holds, largest_difference=float(difference.max()),
                           bound=float(bound.max())))
        worst = max(worst, float(difference.max()))
        widest = max(widest, float(bound.max()))
        largest_change = max(largest_change, float(change_lab.abs().max()))
    return dict(
        method=("Each adapted layer's change, (alpha / r) B A x, from the lab's float32 numbers and from the exported "
                "float16 numbers read back from the file, applied to the same three seeded inputs, in float64."),
        inputs=INPUTS, seed=SEED, layers_compared=len(layers),
        largest_difference=worst, largest_bound=widest, largest_change=largest_change,
        tolerance=("Worked out from float16 rounding for each output of each layer: (alpha / r)(|B| e(A) + e(B) |A| + "
                   "e(B) e(A)) |x|, where e(v) = max(|v| x 2^-11, 2^-25)."),
        holds=all(layer["holds"] for layer in layers), failing=[layer for layer in layers if not layer["holds"]][:10],
        not_shown=("A whole model's outputs: this compares the adapter's change to each layer, not a model's logits. "
                   "The whole-model round trip on a tiny Mistral model runs in the standard-tools tests."))
