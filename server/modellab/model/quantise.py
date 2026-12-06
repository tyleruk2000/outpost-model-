"""A teaching quantiser: store a weight matrix in 8 or 4 bits instead of 32, by hand in NumPy.

A trained weight is a 32-bit floating-point number. Quantisation keeps, for each row of
a matrix, only a whole number between 0 and 2**bits - 1 per weight, plus two numbers for
the whole row (a scale and a zero point) that turn the whole numbers back into
approximate weights:

    q = clip(round(w / scale) + zero, 0, 2**bits - 1)     stored, one small whole number per weight
    w' = (q - zero) * scale                                what the model computes with

This is "affine" quantisation (a scale and a shift), done "per channel" (one scale and
zero point per output row), because one row's weights often have a very different
spread from another's. Eight bits give 256 levels per row (255 steps); four bits give 16 (15 steps), so
each step, and the largest rounding error (half a step), is seventeen times larger. Four-bit numbers are packed two to a byte.

This is a teaching quantiser, written to be read. The quantisers people run language
models with differ: llama.cpp's GGUF types (Q8_0, Q4_K_M and others, in
`tools/quantize/README.md` of llama.cpp) and bitsandbytes (LLM.int8() and 4-bit, in
its documentation) use their own layouts and kernels that compute in the small format
directly. This file only stores the small numbers and turns them back into 32-bit
weights before the model runs.

Shapes: `O` rows (a layer's outputs), `I` columns (its inputs).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quantised:
    """One matrix in the small form: the whole numbers, and each row's scale and zero point."""

    bits: int
    shape: tuple[int, int]  # (O, I) of the original matrix
    codes: np.ndarray  # (O, I) uint8, each between 0 and 2**bits - 1
    scale: np.ndarray  # (O,) float32: how far apart two neighbouring levels are
    zero: np.ndarray  # (O,) uint8: the level that stands for 0.0

    def stored_bytes(self) -> int:
        """Bytes this matrix takes when saved: the packed codes, plus a scale and zero per row."""
        rows, columns = self.shape
        code_bytes = rows * ((columns * self.bits + 7) // 8)  # each row starts on a whole byte
        return code_bytes + self.scale.nbytes + self.zero.nbytes


# [excerpt: quantise_affine]
def quantise(weights: np.ndarray, bits: int) -> Quantised:
    """Store each row of `weights` (O, I) as `bits`-bit whole numbers with a scale and zero point."""
    if bits not in (4, 8):
        raise ValueError("The teaching quantiser stores 8 or 4 bits.")
    w = np.asarray(weights, dtype=np.float32)  # (O, I)
    levels = 2**bits - 1  # 255 for 8 bits, 15 for 4
    # Each row's range must include 0.0, so that a weight of exactly zero (and the
    # padding of a packed row) comes back as exactly zero.
    low = np.minimum(w.min(axis=1), 0.0)  # (O,)
    high = np.maximum(w.max(axis=1), 0.0)  # (O,)
    # The levels are spread evenly across the row's range. A row of all zeros would
    # give a scale of 0 and a division by zero, so it gets scale 1 (every code is the zero).
    scale = (high - low) / levels  # (O,)
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)  # (O,)
    # The zero point is the whole-number level that stands for 0.0 in this row.
    zero = np.clip(np.round(-low / scale), 0, levels).astype(np.uint8)  # (O,)
    # Divide by the step, round to the nearest level, shift so the row's smallest
    # weight lands near level 0, and clip anything rounding pushed outside the range.
    codes = np.clip(np.round(w / scale[:, None]) + zero[:, None], 0, levels).astype(np.uint8)  # (O, I)
    return Quantised(bits, (int(w.shape[0]), int(w.shape[1])), codes, scale, zero)


def dequantise(quantised: Quantised) -> np.ndarray:
    """Turn the stored whole numbers back into approximate 32-bit weights, (O, I)."""
    shifted = quantised.codes.astype(np.float32) - quantised.zero.astype(np.float32)[:, None]  # (O, I)
    return shifted * quantised.scale[:, None]  # (O, I)


# [/excerpt]


def pack(quantised: Quantised) -> np.ndarray:
    """The codes as the bytes a file holds: one per byte for 8 bits, two per byte for 4."""
    codes = quantised.codes  # (O, I)
    if quantised.bits == 8:
        return codes.reshape(-1).copy()  # (O * I,)
    rows, columns = codes.shape
    if columns % 2:
        # Pad each row to an even length with its zero point, so rows start on a byte.
        codes = np.concatenate([codes, quantised.zero[:, None]], axis=1)  # (O, I + 1)
    # The first of each pair goes in the low four bits, the second in the high four.
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8).reshape(-1)  # (O * ceil(I / 2),)


def unpack(packed: np.ndarray, bits: int, shape: tuple[int, int]) -> np.ndarray:
    """The codes (O, I) back from `pack`'s bytes."""
    rows, columns = shape
    if bits == 8:
        return packed.reshape(rows, columns).copy()  # (O, I)
    pairs = packed.reshape(rows, -1)  # (O, ceil(I / 2))
    codes = np.empty((rows, pairs.shape[1] * 2), dtype=np.uint8)  # (O, even I)
    codes[:, 0::2] = pairs & 0x0F
    codes[:, 1::2] = pairs >> 4
    return codes[:, :columns]  # (O, I)
