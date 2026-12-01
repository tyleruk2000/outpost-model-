"""Optional bounded measurement of the weights moved by one native GPT update."""

import math
from time import perf_counter

import torch

from modellab.errors import LabError
from modellab.kinds.memory import FLOAT32_BYTES

UPDATE_BUFFER_LIMIT = 64 * 1024 * 1024
SCRATCH_VALUES = 8192
SCRATCH_BYTES = SCRATCH_VALUES * 8  # float64
CHUNK_VALUES = (SCRATCH_VALUES - 1) // 2


def weight_update_budget(parameters: int, device: str) -> dict[str, int]:
    """Return the two added tensor payloads, or refuse an unsupported measurement."""
    if device != "cpu":
        raise LabError("weight_update_device", "Measuring weight updates currently needs the CPU.",
                       "Choose CPU or switch off Measure weight updates.", status=422)
    copy_bytes = FLOAT32_BYTES * parameters
    if copy_bytes + SCRATCH_BYTES > UPDATE_BUFFER_LIMIT:
        raise LabError("weight_update_budget", "Measuring this model's weight updates needs more than 64 MiB of extra arrays.",
                       "Choose a smaller model or switch off Measure weight updates.", status=422)
    return {"before_copy_bytes": copy_bytes, "scratch_bytes": SCRATCH_BYTES}


class WeightUpdateMeasurement:
    """Reuse one before buffer and one small difference buffer across AdamW updates."""

    def __init__(self, optimiser: torch.optim.Optimizer, device: str):
        seen_parameters = set()
        seen_storage = set()
        arrays = []
        for group in optimiser.param_groups:
            for parameter in group["params"]:
                if id(parameter) in seen_parameters:
                    continue
                if (parameter.device.type != "cpu" or parameter.dtype != torch.float32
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
            self._before = torch.empty(parameters, dtype=torch.float32, device="cpu")
            self._scratch = torch.empty(SCRATCH_VALUES, dtype=torch.float64, device="cpu")
        except (RuntimeError, MemoryError) as error:
            raise LabError("weight_update_memory", "There was not enough memory for the weight measurement arrays.",
                           "Choose a smaller model or switch off Measure weight updates.", status=422) from error
        self._arrays = arrays
        self.seconds = 0.0
        self.norm: float | None = None

    def before_update(self) -> None:
        """Remember the actual weights immediately before AdamW changes them."""
        started = perf_counter()
        offset = 0
        for array in self._arrays:
            end = offset + array.numel()
            self._before[offset:end].copy_(array)
            offset = end
        self.seconds = perf_counter() - started

    def after_update(self) -> None:
        """Read the after-minus-before norm, using one bounded float64 working array."""
        started = perf_counter()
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
        self.norm = math.sqrt(squares) if math.isfinite(squares) else None
        self.seconds += perf_counter() - started
