"""The CPU dropout state attached to a native GPT training boundary."""

import re

import torch
from torch import Tensor

MAX_CPU_RNG_BYTES = 16 * 1024
TRAINING_RNG_VERSION = 1
_DEVICE = re.compile(r"cpu|(?:cuda|mps)(?::[0-9]{1,2})?")


class SavedDropoutStateError(ValueError):
    """The declared training dropout state cannot be restored safely."""


def _policy(device: str, dropout: float) -> str:
    if not dropout:
        return "inactive"
    return "recorded" if device == "cpu" else "unavailable"


def training_rng_record(device: str, dropout: float) -> dict:
    """Record the actual device and the kind of dropout state in this full save."""
    return {"version": TRAINING_RNG_VERSION, "device": device, "dropout": _policy(device, dropout)}


def training_rng_device(saved: dict, dropout: float) -> str | None:
    """Check a modern receipt, including whether its declared state is present."""
    if "training_rng" not in saved:
        return None
    record = saved["training_rng"]
    step = saved.get("step")
    if (type(record) is not dict or record.keys() != {"version", "device", "dropout"}
            or type(record["version"]) is not int or record["version"] != TRAINING_RNG_VERSION
            or type(step) is not int or step <= 0 or "tiny_operation" in saved or "lesson_evaluation" in saved
            or not isinstance(device := record["device"], str) or not _DEVICE.fullmatch(device)):
        raise SavedDropoutStateError("The saved dropout receipt is invalid.")
    policy = _policy(device, dropout)
    if type(record["dropout"]) is not str or record["dropout"] != policy or ("cpu_rng" in saved) != (policy == "recorded"):
        raise SavedDropoutStateError("The saved dropout state differs from its receipt.")
    return device


def checked_cpu_rng_state(state: object) -> Tensor:
    """Check the complete native byte state with an independent CPU generator."""
    if (type(state) is not Tensor or state.dtype is not torch.uint8 or state.device.type != "cpu" or state.layout is not torch.strided
            or state.ndim != 1 or state.stride() != (1,) or state.storage_offset() != 0
            or not 1 <= state.numel() <= MAX_CPU_RNG_BYTES or state.untyped_storage().nbytes() != state.numel()):
        raise SavedDropoutStateError("The saved CPU generator state has an invalid layout.")
    try:
        return torch.Generator(device="cpu").set_state(state).get_state()
    except torch.OutOfMemoryError:
        raise
    except (ValueError, RuntimeError) as error:
        raise SavedDropoutStateError("This runtime could not restore the saved CPU generator state.") from error
