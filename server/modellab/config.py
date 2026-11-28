"""Where the lab keeps its files, and which device it computes on."""

import os
from pathlib import Path

import torch

from modellab.errors import LabError

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"
PORT = 8321
# The built web app the server hands to the browser (`cd web && pnpm build` makes it).
WEB_DIST = REPO_ROOT / "web" / "dist"


def default_data_dir() -> Path:
    """The data directory: `MODELLAB_DATA` if set, else `<repo>/data`."""
    configured = os.environ.get("MODELLAB_DATA")
    return Path(configured).expanduser().resolve() if configured else REPO_ROOT / "data"


def default_port() -> int:
    """The port to serve on: `PORT` if set, else 8321. The host is always 127.0.0.1."""
    configured = os.environ.get("PORT", "").strip()
    if not configured:
        return PORT
    if not configured.isdigit() or not 1 <= int(configured) <= 65535:
        raise LabError(
            "bad_port",
            f"PORT is set to {configured!r}, which is not a port number.",
            "Set PORT to a whole number from 1 to 65535, or unset it to use 8321.",
        )
    return int(configured)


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
