"""Where the lab keeps its files, and which device it computes on."""

import os
from pathlib import Path

import torch

from modellab.errors import LabError

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
PORT = 8321


def default_data_dir() -> Path:
    """The data directory: `MODELLAB_DATA` if set, else `<repo>/data`."""
    configured = os.environ.get("MODELLAB_DATA")
    return Path(configured).expanduser().resolve() if configured else REPO_ROOT / "data"


def available_devices() -> list[str]:
    """Devices PyTorch can use here, best first; `cpu` is always last."""
    devices = []
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    devices.append("cpu")
    return devices


def pick_device(force: str | None = None) -> str:
    """The best available device (`mps`, else `cuda`, else `cpu`), or `force` if it is available."""
    devices = available_devices()
    if force is None:
        return devices[0]
    if force not in devices:
        raise LabError(
            "device_unavailable",
            f"The device {force!r} is not available on this machine.",
            f"Choose one of: {', '.join(devices)}.",
        )
    return force
