"""Real lab processes for the fleet tests (helper, not a test file).

`LabProcess` starts `python -m modellab` on a spare loopback port with its own temporary
data folder, as a person would start a lab, and stops it when the test ends. It never
uses ports 8321 (the owner's lab) or 8399 (the try-out copy), refusing both as
`e2e/e2e-port.mjs` does, and it clears every network and fleet setting it inherits, so
each process is a loopback lab; `fleet=True` turns fleet access on (a machine).

A process that cannot start (no free port, a machine without what the lab needs to run)
raises `StartFailed` with the reason and the end of its output, so the test can skip
with that reason rather than fail.
"""

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

REFUSED_PORTS = frozenset({8321, 8399})
START_S = 90.0
_CLEARED = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
            "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN", "PORT", "MODELLAB_DATA",
            "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
PAGE = {"X-Modellab-Page": "1"}


class StartFailed(Exception):
    """A lab process did not start; the message says why."""


def spare_port() -> int:
    """A free loopback port chosen by the system, never 8321 or 8399."""
    for _ in range(20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        if port not in REFUSED_PORTS:
            return port
    raise StartFailed("no free loopback port other than 8321 and 8399")


class LabProcess:
    """One lab process on 127.0.0.1:`port` with the data folder `data_dir`."""

    def __init__(self, data_dir: Path, *, fleet: bool = False, port: int | None = None):
        self.data_dir = Path(data_dir)
        self.fleet = fleet
        self.port = spare_port() if port is None else port
        if self.port in REFUSED_PORTS:
            raise ValueError("ports 8321 and 8399 belong to the owner's labs")
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen | None = None
        self.client: httpx.Client | None = None
        self._log = self.data_dir.parent / f"{self.data_dir.name}.log"

    def __enter__(self) -> "LabProcess":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        self.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.data_dir.chmod(0o700)
        env = {name: value for name, value in os.environ.items() if name not in _CLEARED}
        env.update(PORT=str(self.port), MODELLAB_DATA=str(self.data_dir), MODELLAB_THREADS="1",
                   PYTHONUNBUFFERED="1")
        if self.fleet:
            env["MODELLAB_FLEET_PEER"] = "1"
        log = open(self._log, "wb")
        try:
            self.process = subprocess.Popen([sys.executable, "-m", "modellab"], env=env, stdout=log,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as error:
            log.close()
            raise StartFailed(f"the lab process could not be started: {error}") from None
        log.close()
        try:
            self.client = httpx.Client(base_url=self.url, trust_env=False, timeout=60.0)
            deadline = time.monotonic() + START_S
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise StartFailed(f"the lab process ended at start (code {self.process.returncode}): "
                                      f"{self.output()}")
                try:
                    if self.client.get("/api/system").status_code == 200:
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.2)
            raise StartFailed(f"the lab process did not answer within {START_S:.0f} s: {self.output()}")
        except BaseException:
            # Interrupted (Ctrl-C) or refused while waiting: the process is in its own
            # session, so nothing else would stop it.
            self.stop()
            raise

    def output(self, last: int = 2000) -> str:
        try:
            return self._log.read_bytes()[-last:].decode("utf-8", "replace")
        except OSError:
            return ""

    def key(self) -> str:
        """The machine's fleet key, read from its data folder as its person would."""
        return (self.data_dir / "fleet-key").read_text().strip()

    def stop(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.process is not None and self.process.poll() is None:
            # The lab leads its own session: the signal goes to its whole group (a
            # training child too), sent while the lab is not yet reaped, so its id cannot
            # have been given to another process.
            self._signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                self.process.wait(timeout=10)
        self.process = None

    def _signal(self, number: int) -> None:
        try:
            os.killpg(self.process.pid, number)
        except (ProcessLookupError, PermissionError):
            if number == signal.SIGKILL:
                self.process.kill()
            else:
                self.process.terminate()


def wait(check, *, timeout: float, interval: float = 0.2, what: str = "the condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(interval)
    raise AssertionError(f"timed out after {timeout:.0f} s waiting for {what}")
