"""Bound one interactive Python session to one named, disposable Docker container."""
import asyncio
import json
import os
import secrets
from tempfile import TemporaryDirectory

from .protocol import EVENT, Output, Paused

LIFETIME = 180
OUTPUT_LIMIT = 128 * 1024


def container_arguments(name):
    return ["docker", "create", "-i", "--rm", "--name", name, "--pull=never",
            "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--cpus=1", "--memory=1g",
            "--memory-swap=1g", "--pids-limit=64", "--log-driver=none",
            "--ulimit", "nofile=256:256", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=32m",
            "modellab-coding:1"]


async def docker_command(*args):
    process = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        env=engine_environment() if "--config" in args else None)
    try:
        async with asyncio.timeout(12):
            output, _ = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return process.returncode, output.decode(errors="replace")[:768]


def engine_environment():
    # The selected socket and empty client config are explicit. Docker's context,
    # proxy, authentication and TLS environment settings belong to the operator.
    return {"PATH": os.environ.get("PATH", os.defpath), "LC_ALL": "C"}


async def local_docker():
    # Context inspection reads the CLI configuration. The actual engine calls
    # below use an explicit local socket even if the selected context changes.
    endpoint = os.environ.get("DOCKER_HOST")
    if os.environ.get("DOCKER_CONTEXT") or not endpoint:
        code, endpoint = await docker_command(
            "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
        if code:
            raise RuntimeError("Start Docker locally and select its local context.")
        endpoint = endpoint.strip()
    if not endpoint.startswith("unix:///"):
        raise RuntimeError("Select a local Docker context with a Unix socket to run this experiment.")
    return ["docker", "--host", endpoint]


class Session:
    def __init__(self, identity):
        self.identity = identity
        self.name = "modellab-coding-" + secrets.token_hex(12)
        self.lifecycle = asyncio.Lock()
        self.busy = asyncio.Lock()
        self.reading = asyncio.Lock()
        self.closed = False
        self.removal_pending = False
        self.config = TemporaryDirectory(prefix="modellab-coding-client-")
        self.docker = []
        self.process = None
        self.output_size = 0
        self.watchdog = asyncio.create_task(self.expire())

    async def expire(self):
        await asyncio.sleep(LIFETIME)
        await self.close()

    async def start(self):
        async with self.lifecycle:
            if self.closed:
                raise RuntimeError("This session has stopped.")
            self.docker = await local_docker()
            self.docker.extend(["--config", self.config.name])
            # A timed-out create can already have allocated this name in Docker.
            self.removal_pending = True
            code, detail = await docker_command(*self.docker, *container_arguments(self.name)[1:])
            if code:
                raise RuntimeError("The coding image could not start. Check Docker and run "
                                   f"scripts/prepare-coding-lab.sh. {detail}")
            self.process = await asyncio.create_subprocess_exec(
                *self.docker, "start", "-ai", self.name, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                limit=OUTPUT_LIMIT, env=engine_environment())

    async def close(self):
        async with self.lifecycle:
            self.closed = True
            if self.watchdog is not asyncio.current_task():
                self.watchdog.cancel()
            if self.removal_pending:
                try:
                    async with asyncio.timeout(12):
                        while True:
                            code, detail = await docker_command(*self.docker, "rm", "-f", self.name)
                            if not code or "No such container" in detail:
                                break
                            # The image's --rm can start deletion just before our request.
                            if "already in progress" not in detail:
                                raise RuntimeError(f"Docker could not remove {self.name}. {detail}")
                            await asyncio.sleep(0.1)
                    self.removal_pending = False
                finally:
                    if self.process and self.process.returncode is None:
                        self.process.kill()
                        # A paused, full stdout pipe can keep Process.wait() pending.
                        # The reader exits as soon as it sees that this run is closed.
                        async with self.reading:
                            while await self.process.stdout.read(65536):
                                pass
                        await self.process.wait()
            self.config.cleanup()

    async def exchange(self, command):
        if self.busy.locked():
            raise ValueError("A debugger command is in progress.")
        async with self.busy:
            if self.closed:
                raise RuntimeError("This session has stopped.")
            if self.process is None:
                await self.start()
            stdin, stdout = self.process.stdin, self.process.stdout
            stdin.write(json.dumps(command).encode() + b"\n")
            await stdin.drain()
            console = []
            while not self.closed:
                async with self.reading:
                    raw = await stdout.readline()
                if not raw:
                    break
                self.output_size += len(raw)
                if self.output_size > OUTPUT_LIMIT:
                    raise RuntimeError("The session reached its 128 KiB output limit.")
                try:
                    event = EVENT.validate_json(raw)
                except ValueError:
                    raise RuntimeError("The runner returned an unreadable debugger message.") from None
                if isinstance(event, Output):
                    console.append(event.text)
                else:
                    if not isinstance(event, Paused):
                        await self.close()
                    return {"event": event.model_dump(), "console": "".join(console)}
            raise RuntimeError("The session ended. It may have been stopped or reached a resource limit.")
