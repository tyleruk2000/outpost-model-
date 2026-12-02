"""Own Docker operations independently of the HTTP process and learner code."""
import asyncio
import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from . import session
from .ownership import Ownership


class Supervisor:
    def __init__(self, journal, docker, lifetime=session.LIFETIME):
        self.journal = journal
        self.docker = docker
        self.lifetime = lifetime
        self.active = None
        self.last_closed = None
        self.timer = None
        self.lock = asyncio.Lock()
        self.stopping = False
        self.pending = journal.pending
        self.command = None

    async def reconcile(self):
        if self.journal.pending:
            self.command = self.command or await self.docker()
            await self.journal.reconcile(self.command)
        self.pending = False

    async def create(self, identity):
        if self.stopping or self.active or self.lock.locked():
            raise RuntimeError("A session is already open or cleanup is in progress.")
        self.active = identity
        self.last_closed = None
        async def expire():
            await asyncio.sleep(self.lifetime)
            with suppress(RuntimeError, OSError, TimeoutError, ValueError):
                await self.close_session(identity)
        self.timer = asyncio.create_task(expire())
        async with self.lock:
            try:
                await self.reconcile()
                self.command = self.command or await self.docker()
                cid = await self.journal.create(self.command)
                return {"id": cid, "host": self.command[self.command.index("--host")+1]}
            except BaseException:
                self.active = None
                self.last_closed = identity
                self.timer.cancel()
                self.pending = self.journal.pending
                raise

    async def close_session(self, identity):
        async with self.lock:
            if identity == self.last_closed and not self.active and not self.pending:
                return
            if identity != self.active and not (self.pending and self.active is None and self.last_closed == identity):
                raise RuntimeError("Start a new session for this editor.")
            try:
                await self.reconcile()
            finally:
                self.pending = self.journal.pending
                self.active = None
                self.last_closed = identity
                if self.timer and self.timer != asyncio.current_task():
                    self.timer.cancel()

    async def shutdown(self):
        self.stopping = True
        async with self.lock:
            if self.timer:
                self.timer.cancel()
            await self.reconcile()


class Client:
    def __init__(self, path):
        self.path = path

    async def request(self, action, identity=None):
        async with asyncio.timeout(40):
            reader, writer = await asyncio.open_unix_connection(self.path, limit=4096)
            try:
                writer.write(json.dumps([action, str(identity or "")]).encode() + b"\n")
                await writer.drain()
                reply = json.loads(await reader.readline())
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply
            finally:
                writer.close()
                await writer.wait_closed()


async def serve(path, journal_dir, monitor):
    with Ownership(journal_dir, session.docker_command) as journal, TemporaryDirectory() as config:
        async def docker():
            return [*await session.local_docker(), "--config", config]
        owner = Supervisor(journal, docker)
        if journal.pending:
            with suppress(OSError, RuntimeError, ValueError, TimeoutError):
                await owner.reconcile()

        async def handle(reader, writer):
            try:
                async with asyncio.timeout(2):
                    message = await reader.readline()
                    if not message:
                        writer.close()
                        return
                    action, identity = json.loads(message)
                if action == "status":
                    reply = {"pending": owner.pending}
                elif action == "create":
                    reply = await owner.create(str(UUID(identity)))
                elif action == "close":
                    await owner.close_session(str(UUID(identity)))
                    reply = {}
                else:
                    raise ValueError("Unknown operation.")
            except (ValueError, OSError, RuntimeError, TimeoutError) as error:
                reply = {"error": str(error)[:256] or "The local engine did not respond."}
            try:
                writer.write(json.dumps(reply).encode() + b"\n")
                await writer.drain()
            except OSError:
                pass
            finally:
                writer.close()

        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.add_reader(monitor, stopped.set)
        try:
            async with await asyncio.start_unix_server(handle, path=path, limit=4096):
                await stopped.wait()
            await owner.shutdown()
        finally:
            loop.remove_reader(monitor)
            os.close(monitor)


if __name__ == "__main__":
    asyncio.run(serve(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])))
