"""Start launch-private processes only when the operator explicitly enables them."""
import ipaddress
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .bridge import Bridge
from .supervisor import Client


def private_ip(value):
    address = ipaddress.ip_address(value)
    ranges = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
    if "%" in value or not any(address in ipaddress.ip_network(item) for item in ranges):
        raise ValueError("Use a numeric private LAN address for the coding runner.")
    return str(address)


def settings(port, network):
    flag = os.environ.get("MODELLAB_CODING_RUNNER", "0")
    origin = os.environ.get("MODELLAB_CODING_RUNNER_LAN_ORIGIN", "")
    peers = os.environ.get("MODELLAB_CODING_RUNNER_LAN_PEERS", "")
    if flag == "0" and not origin and not peers:
        return None
    if flag != "1":
        raise ValueError("Set MODELLAB_CODING_RUNNER to 1 to enable runner settings.")
    hosts = {f"127.0.0.1:{port}": {"127.0.0.1"}}
    if origin or peers:
        if not network.enabled or not origin or not peers:
            raise ValueError("LAN execution needs network mode, an exact runner origin and peer addresses.")
        parsed = urlsplit(origin)
        address = private_ip(parsed.hostname or "")
        host = f"[{address}]:{port}" if ":" in address else f"{address}:{port}"
        if origin != "http://" + host or address not in network.hosts:
            raise ValueError("The runner origin must match an allowed main app address and port.")
        hosts[host] = {private_ip(peer.strip()) for peer in peers.split(",")}
    return hosts


def wait_socket(path, child):
    deadline = time.monotonic() + 25
    while True:
        if path.is_socket():
            with socket.socket(socket.AF_UNIX) as probe:
                probe.settimeout(0.25)
                try:
                    probe.connect(str(path))
                    return
                except (FileNotFoundError, ConnectionRefusedError, TimeoutError):
                    pass
        if child.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError("The coding helper could not start. Check its terminal and ownership directory.")
        time.sleep(0.025)


def private_temp():
    # A short directory keeps AF_UNIX addresses within the macOS 104-byte limit.
    return TemporaryDirectory(prefix="ml-code-", dir="/tmp")


@contextmanager
def supervised(journal=None):
    directory = journal or Path(os.getenv("MODELLAB_CODING_RUNNER_STATE", Path.home() / ".modellab-coding-runner"))
    with private_temp() as temp:
        path = Path(temp) / "owner.sock"
        with subprocess.Popen([sys.executable, "-m", "modellab.coding_laboratory.supervisor", str(path),
                               str(directory), "0"], stdin=subprocess.PIPE, start_new_session=True) as child:
            try:
                wait_socket(path, child)
                yield Client(str(path))
            finally:
                child.stdin.close()
                # Let the independent supervisor finish its bounded recovery calls.
                child.wait()


@contextmanager
def launch_runner(port, network):
    hosts = settings(port, network)
    if hosts is None:
        yield None
        return
    with private_temp() as temp:
        path = Path(temp) / "http.sock"
        key = secrets.token_urlsafe(32)
        with subprocess.Popen([sys.executable, "-m", "modellab.coding_laboratory.helper", str(path)],
                              stdin=subprocess.PIPE, start_new_session=True) as child:
            try:
                child.stdin.write(key.encode() + b"\n")
                child.stdin.flush()
                wait_socket(path, child)
                print(f"Coding runner key: {key}", flush=True)
                yield Bridge(key, hosts, path)
            finally:
                child.stdin.close()
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
