"""Where the lab keeps its files, and which device it computes on."""

import ipaddress
import os
import re
import socket
import stat
from dataclasses import dataclass
from pathlib import Path

from modellab.errors import LabError
from modellab.paths import REPOSITORY

REPO_ROOT = REPOSITORY
HOST = "127.0.0.1"
PORT = 8321
# The built web app the server hands to the browser (`cd web && pnpm build` makes it).
WEB_DIST = REPO_ROOT / "web" / "dist"


def default_data_dir(*, preserve_leaf: bool = False) -> Path:
    """The data directory: `MODELLAB_DATA` if set, else `<repo>/data`."""
    configured = os.environ.get("MODELLAB_DATA")
    if not configured:
        return REPO_ROOT / "data"
    path = Path(configured).expanduser().absolute()
    # Network access credentials live in the data folder. Preserve the selected leaf
    # for its no-follow check, while accepting platform aliases such as macOS /tmp.
    return path.parent.resolve() / path.name if preserve_leaf else path.resolve()


def default_port() -> int:
    """The port to serve on: `PORT` if set, else 8321."""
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
    import torch  # here, not at the top: see `modellab/__main__.py` on spawned children

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # It can be set only once, before any parallel work; after that the first setting stands.
        pass


def available_devices() -> list[str]:
    """Devices PyTorch can use here, best first; `cpu` is always last."""
    import torch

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


@dataclass(frozen=True)
class Network:
    """Operator settings captured once, before any worker or HTTP listener starts."""

    enabled: bool
    bind: str
    hosts: tuple[str, ...]
    roots: tuple[Path, ...]
    machine: str
    require_access_token: bool = True
    fleet_peer: bool = False
    """`MODELLAB_FLEET_PEER=1`: other labs holding this lab's fleet key may use it as a
    machine. It adds nothing to where the lab may listen (the bind rules above apply)."""


LAB_NAME = "Model lab"
LAB_NAME_LIMIT = 80


def lab_name() -> str:
    """The name this lab gives itself to other labs of a fleet: in `hello`, as the
    machine's `name` and as a control lab's `controller_name`, and with each dataset and
    run it sends. `MODELLAB_LAB_NAME` if the person who starts the lab set one, cleaned
    (no control, direction-override or line-separator characters) and cut to 80
    characters; otherwise "Model lab". Never the computer's host name, which often
    holds a person's name or a network address and crosses the network readable.
    """
    from modellab.fleet.text import clean_text

    return clean_text(os.environ.get("MODELLAB_LAB_NAME", ""), LAB_NAME_LIMIT).strip() or LAB_NAME


def _network_host(name: str) -> str:
    name = name.strip().lower().removesuffix(".")
    if name.startswith("[") and name.endswith("]"):
        name = name[1:-1]
    try:
        address = ipaddress.ip_address(name)
        if not address.is_unspecified and not address.is_multicast:
            return str(address)
    except ValueError:
        if len(name) <= 253 and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in name.split(".")):
            return name
    raise LabError("bad_network_host", "MODELLAB_HOSTS contains an invalid machine name or address.",
                   "Use names or addresses separated by commas, without ports, paths or wildcards.")


def network_settings() -> Network:
    """Read the listener and access settings without contacting another computer."""
    from modellab.hosts import LOOPBACK_HOSTS

    flag = os.environ.get("MODELLAB_NETWORK", "0").strip()
    if flag not in ("0", "1", ""):
        raise LabError("bad_network", "MODELLAB_NETWORK needs 0 or 1.", "Set it to 1 to allow other computers.")
    enabled = flag == "1"
    token_flag = os.environ.get("MODELLAB_REQUIRE_ACCESS_TOKEN", "1").strip()
    if token_flag not in ("0", "1"):
        raise LabError("bad_access_token_setting", "MODELLAB_REQUIRE_ACCESS_TOKEN needs 0 or 1.",
                       "Leave it unset or use 1 to require a token; 0 allows anyone who can reach the lab.")
    require_access_token = token_flag == "1"
    fleet_flag = os.environ.get("MODELLAB_FLEET_PEER", "0").strip()
    if fleet_flag not in ("0", "1", ""):
        raise LabError("bad_fleet_peer", "MODELLAB_FLEET_PEER needs 0 or 1.",
                       "Leave it unset or use 0 to keep fleet access off; 1 lets control labs holding this lab's fleet key use it.")
    fleet_peer = fleet_flag == "1"
    machine = socket.gethostname()
    bind = os.environ.get("MODELLAB_BIND", "").strip() or ("0.0.0.0" if enabled else HOST)
    try:
        local = bind == "localhost" or ipaddress.ip_address(bind).is_loopback
    except ValueError:
        raise LabError("bad_bind", "MODELLAB_BIND needs an IP address or localhost.", "Choose an address on this computer.") from None
    if not enabled:
        # The container needs a bridge listener. Its published port is local to
        # the host, and the wildcard is never an accepted Host or Origin.
        container_bind = bind == "0.0.0.0" and os.environ.get("MODELLAB_CONTAINER") == "1"
        if not local and not container_bind:
            raise LabError("bad_bind", "MODELLAB_BIND must be local when network mode is off.",
                           "Use 127.0.0.1 or enable network mode and choose the folders to share.")
        hosts = tuple(dict.fromkeys((*LOOPBACK_HOSTS, bind))) if local else LOOPBACK_HOSTS
        return Network(False, bind, hosts, (), machine, require_access_token, fleet_peer)
    roots = []
    for raw in os.environ.get("MODELLAB_ROOTS", "").split(os.pathsep):
        if not raw.strip():
            continue
        try:
            path = Path(raw).expanduser()
            if not path.is_absolute() or ".." in path.parts:
                raise LabError("bad_roots", "MODELLAB_ROOTS needs full folder paths.", "Choose absolute paths without parent steps.")
            canonical = path.resolve()
            try:
                node = canonical.stat()
            except FileNotFoundError:
                pass  # configured removable roots may be offline at startup
            else:
                if not stat.S_ISDIR(node.st_mode):
                    raise LabError("bad_roots", "A MODELLAB_ROOTS path is not a folder.", "Choose a folder containing documents.")
            roots.append(canonical)
        except (OSError, RuntimeError, ValueError) as error:
            raise LabError("bad_roots", "A MODELLAB_ROOTS folder cannot be resolved.", "Check its path and links.") from error
    if not roots:
        raise LabError("bad_roots", "Network mode needs MODELLAB_ROOTS.", "Set it to the full paths of the folders to share.")
    raw_hosts = os.environ.get("MODELLAB_HOSTS", "").strip()
    hosts = list(LOOPBACK_HOSTS)
    if raw_hosts:
        hosts.extend(_network_host(name) for name in raw_hosts.split(","))
    else:
        hosts.append(_network_host(machine))
        import psutil
        hosts.extend(address.address.split("%", 1)[0] for group in psutil.net_if_addrs().values()
                     for address in group if address.family in (socket.AF_INET, socket.AF_INET6))
    return Network(True, bind, tuple(dict.fromkeys(hosts)), tuple(dict.fromkeys(roots)), machine, require_access_token,
                   fleet_peer)
