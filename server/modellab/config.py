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
    # `isdecimal`, not `isdigit`: "²" is a digit to Python but not a number `int` reads.
    if not (configured.isascii() and configured.isdecimal()) or not 1 <= int(configured) <= 65535:
        raise LabError(
            "bad_port",
            f"PORT is set to {configured!r}, which is not a port number.",
            "Set PORT to a whole number from 1 to 65535, or unset it to use 8321.",
        )
    return int(configured)


# The most text and downloads one dataset may take: "20 GB" unless set otherwise.
DEFAULT_MAX_DATASET_BYTES = 20_000_000_000


def max_dataset_bytes() -> int:
    """The most one dataset may take, in bytes: `MODELLAB_MAX_DATASET_BYTES` if set, else 20 GB.

    It bounds the files a dataset downloads and the text it reads from its sources, and
    is enforced as the bytes arrive and as the text is read, not only from what a server
    or a file says its size is.
    """
    configured = os.environ.get("MODELLAB_MAX_DATASET_BYTES", "").strip()
    if not configured:
        return DEFAULT_MAX_DATASET_BYTES
    if not (configured.isascii() and configured.isdecimal()) or int(configured) < 1:
        raise LabError(
            "bad_max_dataset_bytes",
            f"MODELLAB_MAX_DATASET_BYTES is set to {configured!r}, which is not a number of bytes.",
            "Set it to a whole number of bytes (20000000000 is 20 GB), or unset it to use 20 GB.",
        )
    return int(configured)


def torch_threads() -> int:
    """How many CPU threads PyTorch may use: `MODELLAB_THREADS` if set, else half the CPUs.

    Half, so the lab leaves room for everything else the machine is doing: when every
    core is busy, PyTorch's threads wait on one another and small models slow badly.
    """
    configured = os.environ.get("MODELLAB_THREADS", "").strip()
    if not configured:
        return max(1, (os.cpu_count() or 1) // 2)
    if not (configured.isascii() and configured.isdecimal()) or int(configured) < 1:
        raise LabError(
            "bad_threads",
            f"MODELLAB_THREADS is set to {configured!r}, which is not a number of threads.",
            "Set MODELLAB_THREADS to a whole number of 1 or more, or unset it to use half the CPUs.",
        )
    return int(configured)


def apply_torch_threads(threads: int) -> None:
    """Give PyTorch `threads` threads for its sums, and one for running work side by side."""
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # It can be set only once, before any parallel work; after that the first setting stands.
        pass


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
