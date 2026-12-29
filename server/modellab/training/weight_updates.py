"""Optional bounded measurement of the weights moved by one native GPT update."""

import math
from time import perf_counter

import torch

from modellab.errors import LabError
from modellab.kinds.memory import FLOAT32_BYTES
from modellab.training import timing
from modellab.training.timing import Measure, untimed

UPDATE_BUFFER_LIMIT = 64 * 1024 * 1024
SCRATCH_VALUES = 8192
SCRATCH_BYTES = SCRATCH_VALUES * 8  # float64
CHUNK_VALUES = (SCRATCH_VALUES - 1) // 2

# On Apple's graphics processor (MPS), which has no FP64, the before values stay on the
# device in zero-padded segments; each group of MPS_GROUP_VALUES squared changes is summed
# there in FP32 and only the group sums cross to the CPU, where they are added in FP64.
MPS_GROUP_VALUES = 1024
# 8 MiB of FP32 per segment: under the MPS allocator's 10 MiB `kMinLargeAlloc`, so each
# segment lands in a 32 MiB heap rather than a 1 GiB one (PyTorch 2.15, MPSAllocator.h).
MPS_SEGMENT_VALUES = 2**21
MPS_HEAP_BYTES = 32 * 2**20
MPS_SMALL_HEAP_BYTES = 8 * 2**20
_FP32_UNIT_ROUNDOFF = 2**-24
# Worst-case relative error of the MPS norm against an exact FP64 calculation of the same
# values, if every FP32 operation rounds to nearest: the subtraction's error enters the
# square twice, the square's once, a group's sum at most MPS_GROUP_VALUES - 1 times; the
# square root halves it; 2**-50 covers the FP64 sum, the square root and the reference's
# own rounding. Derived, not fitted (design, "The precision, and its bound").
MPS_RELATIVE_BOUND = ((1 + _FP32_UNIT_ROUNDOFF) ** (MPS_GROUP_VALUES + 2) - 1) / 2 + 2**-50
# MPS flushes subnormal arithmetic to zero: a change below 2**-63 loses its square.
MPS_CHANGE_FLOOR = 2**-63
# A change above sqrt(FP32's largest value) overflows when squared.
MPS_CHANGE_CEILING = math.sqrt(float(torch.finfo(torch.float32).max))


def mps_error_bound(norm_ref: float, values: int) -> float:
    """The largest difference rounding and flushing can make between an MPS reading and
    the FP64 norm `norm_ref` of the same `values` before and after values."""
    return MPS_RELATIVE_BOUND * norm_ref + math.sqrt(values) * 2**-62


def _plan_pieces(sizes: list[int]) -> tuple[list[int], list[tuple[int, int, int, int, int]]]:
    """Lay arrays of `sizes` values end to end over segments of at most
    MPS_SEGMENT_VALUES, the total padded to whole groups. Returns the segment lengths
    and the pieces `(array index, start, end, segment, offset)`; an array that crosses a
    segment boundary becomes two pieces."""
    total = sum(sizes)
    padded = -(-total // MPS_GROUP_VALUES) * MPS_GROUP_VALUES
    lengths = [min(MPS_SEGMENT_VALUES, padded - start) for start in range(0, padded, MPS_SEGMENT_VALUES)]
    pieces = []
    position = 0
    for index, size in enumerate(sizes):
        start = 0
        while start < size:
            segment, offset = divmod(position, MPS_SEGMENT_VALUES)
            end = min(size, start + MPS_SEGMENT_VALUES - offset)
            pieces.append((index, start, end, segment, offset))
            position += end - start
            start = end
    return lengths, pieces


def _group_norm_fp32(arrays: list[torch.Tensor], segments: list[torch.Tensor], partials: torch.Tensor,
                     pieces: list[tuple[int, int, int, int, int]]) -> float | None:
    """The norm of `arrays` minus the before values the segments hold, in FP32 groups on
    the arrays' device and one FP64 sum on the CPU. Overwrites the segments; their zero
    padding stays zero. Returns None when the calculation is not finite."""
    for index, start, end, segment, offset in pieces:
        segments[segment][offset:offset + end - start].sub_(arrays[index][start:end])
    row = 0
    for segment in segments:
        segment.square_()
        rows = segment.numel() // MPS_GROUP_VALUES
        torch.sum(segment.view(rows, MPS_GROUP_VALUES), dim=1, out=partials[row:row + rows])
        row += rows
    # The only copy to the CPU: 4 bytes per group. It also waits for the device's work.
    total = math.fsum(partials.cpu().tolist())
    return math.sqrt(total) if math.isfinite(total) else None


def weight_update_bytes(parameters: int, device: str) -> dict[str, int]:
    """The measurement's added bytes for an estimate; never refuses. On MPS: the padded
    before buffer and the group sums on the device, the group sums copied to the CPU with
    their Python list (36 bytes a group, transient), and an allowance of one 32 MiB heap
    per segment and one 8 MiB heap for the group sums. Any other device: the CPU's arrays."""
    if device != "mps":
        return {"before_copy_bytes": FLOAT32_BYTES * parameters, "scratch_bytes": SCRATCH_BYTES}
    groups = -(-parameters // MPS_GROUP_VALUES)
    segments = -(-groups * MPS_GROUP_VALUES // MPS_SEGMENT_VALUES)
    return {"before_copy_bytes": FLOAT32_BYTES * MPS_GROUP_VALUES * groups,
            "scratch_bytes": FLOAT32_BYTES * groups,
            "host_scratch_bytes": (FLOAT32_BYTES + 32) * groups,
            "allocator_allowance_bytes": segments * MPS_HEAP_BYTES + MPS_SMALL_HEAP_BYTES}


def _check_device(device: str) -> None:
    """Refuse a device the measurement has not been checked on. There is no CUDA path."""
    if device not in ("cpu", "mps"):
        message = "Measuring weight updates has been checked on the CPU and on Apple's graphics processor (MPS) only."
        if device.startswith("cuda"):
            message += " It has not been checked on an NVIDIA graphics processor (CUDA)."
        raise LabError("weight_update_device", message,
                       "Choose cpu or mps, or switch off Measure weight updates.", status=422)


def weight_update_budget(parameters: int, device: str) -> dict[str, int]:
    """Return the measurement's added bytes, or refuse an unsupported measurement: a
    device other than the CPU and MPS, or more than 64 MiB of arrays on the device."""
    _check_device(device)
    budget = weight_update_bytes(parameters, device)
    if budget["before_copy_bytes"] + budget["scratch_bytes"] > UPDATE_BUFFER_LIMIT:
        raise LabError("weight_update_budget", "Measuring this model's weight updates needs more than 64 MiB of extra arrays.",
                       "Choose a smaller model or switch off Measure weight updates.", status=422)
    return budget


class WeightUpdateMeasurement:
    """Reuse one before buffer and one small working buffer across AdamW updates.

    On the CPU: an FP32 before copy and an FP64 scratch of `SCRATCH_VALUES`, as before.
    On MPS: the before values in zero-padded segments on the device and one FP32 sum per
    group of `MPS_GROUP_VALUES`; the only copy to the CPU is those sums. `before_update`
    and `after_update` each run inside `measure("weight_measurement")`, so with phase
    timing on their time is kept apart from the optimiser's."""

    def __init__(self, optimiser: torch.optim.Optimizer, device: str, measure: Measure = untimed):
        _check_device(device)
        seen_parameters = set()
        seen_storage = set()
        arrays = []
        for group in optimiser.param_groups:
            for parameter in group["params"]:
                if id(parameter) in seen_parameters:
                    continue
                if (parameter.device.type != device or parameter.dtype != torch.float32
                        or parameter.layout != torch.strided or not parameter.is_contiguous()
                        or parameter.storage_offset() != 0
                        or parameter.untyped_storage().nbytes() != parameter.numel() * FLOAT32_BYTES
                        or parameter.untyped_storage().data_ptr() in seen_storage):
                    raise LabError("weight_update_layout", "This model's weight layout cannot be measured safely.",
                                   "Switch off Measure weight updates.", status=422)
                seen_parameters.add(id(parameter))
                seen_storage.add(parameter.untyped_storage().data_ptr())
                arrays.append(parameter.detach().view(-1))
        parameters = sum(array.numel() for array in arrays)
        weight_update_budget(parameters, device)
        try:
            if device == "mps":
                lengths, self._pieces = _plan_pieces([array.numel() for array in arrays])
                # Zeros: the padding must add nothing to the sum.
                self._segments = [torch.zeros(n, dtype=torch.float32, device=device) for n in lengths]
                self._partials = torch.empty(sum(lengths) // MPS_GROUP_VALUES, dtype=torch.float32, device=device)
            else:
                self._before = torch.empty(parameters, dtype=torch.float32, device="cpu")
                self._scratch = torch.empty(SCRATCH_VALUES, dtype=torch.float64, device="cpu")
        except (RuntimeError, MemoryError) as error:
            raise LabError("weight_update_memory", "There was not enough memory for the weight measurement arrays.",
                           "Choose a smaller model or switch off Measure weight updates.", status=422) from error
        self._arrays = arrays
        self._measure = measure
        self.device = device
        self.copy_seconds = 0.0
        self.compare_seconds = 0.0
        self.seconds = 0.0
        self.norm: float | None = None

    def before_update(self) -> None:
        """Remember the actual weights immediately before AdamW changes them."""
        with self._measure("weight_measurement"):
            if self.device == "mps":
                # Wait for the clipping's queued work, so it is not timed as the copy's;
                # then wait for the copy, so its time is not left to the optimiser's.
                timing.synchronise(self.device)
                started = perf_counter()
                for index, start, end, segment, offset in self._pieces:
                    self._segments[segment][offset:offset + end - start].copy_(self._arrays[index][start:end])
                timing.synchronise(self.device)
            else:
                started = perf_counter()
                offset = 0
                for array in self._arrays:
                    end = offset + array.numel()
                    self._before[offset:end].copy_(array)
                    offset = end
            self.copy_seconds = perf_counter() - started
        self.compare_seconds = 0.0
        self.seconds = self.copy_seconds

    def after_update(self) -> None:
        """Read the after-minus-before norm, using bounded working arrays."""
        with self._measure("weight_measurement"):
            if self.device == "mps":
                # Wait for AdamW's queued step, so it is not timed as the comparison's.
                timing.synchronise(self.device)
                started = perf_counter()
                self.norm = _group_norm_fp32(self._arrays, self._segments, self._partials, self._pieces)
            else:
                started = perf_counter()
                self.norm = self._cpu_norm()
            self.compare_seconds = perf_counter() - started
        self.seconds = self.copy_seconds + self.compare_seconds

    def _cpu_norm(self) -> float | None:
        offset = 0
        squares = 0.0
        total = self._scratch[-1]
        for array in self._arrays:
            for start in range(0, array.numel(), CHUNK_VALUES):
                end = min(start + CHUNK_VALUES, array.numel())
                size = end - start
                difference = self._scratch[:size]
                old = self._scratch[CHUNK_VALUES:CHUNK_VALUES + size]
                # Convert both chunks before subtracting. The calculation and
                # its scalar reduction then reuse this buffer without dtype casts.
                difference.copy_(array[start:end])
                old.copy_(self._before[offset + start:offset + end])
                difference.sub_(old)
                difference.square_()
                torch.sum(difference, dim=0, out=total)
                squares += float(total)
            offset += array.numel()
        return math.sqrt(squares) if math.isfinite(squares) else None
