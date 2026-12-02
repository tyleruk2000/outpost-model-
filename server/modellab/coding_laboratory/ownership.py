"""Durable, exclusive ownership of one container on one local Docker engine."""
import asyncio
import fcntl
import json
import os
import re
import secrets
import stat
import tempfile
from pathlib import Path


class Ownership:
    def __init__(self, directory: Path, engine):
        self.directory = directory
        self.path = directory / "ownership.json"
        self.engine = engine
        self.pinned_id = None

    def __enter__(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError("The coding runner needs a private ownership directory.")
        self.lock = os.open(self.directory / "lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self.lock)
            raise RuntimeError("Another coding supervisor holds the ownership journal.") from None
        return self

    def __exit__(self, *_):
        os.close(self.lock)

    @property
    def pending(self):
        return self.path.exists()

    def _sync(self):
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _write(self, record):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as output:
            json.dump(record, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(output.name, self.path)
        self._sync()

    async def _engine_id(self, command):
        code, identity = await self.engine(*command, "info", "--format", "{{.ID}}")
        if code or not re.fullmatch(r"[a-zA-Z0-9:-]{1,128}", identity.strip()):
            raise RuntimeError("The local Docker engine is unavailable.")
        if self.pinned_id is not None and identity.strip() != self.pinned_id:
            raise RuntimeError("The selected Docker engine changed. Restore the original local engine.")
        return identity.strip()

    async def create(self, command):
        from .session import container_arguments
        if self.pending:
            await self.reconcile(command)
        identity = self.pinned_id = await self._engine_id(command)
        code, image = await self.engine(*command, "image", "inspect", "--format", "{{.Id}}", "modellab-coding:1")
        if code or not re.fullmatch(r"sha256:[0-9a-f]{64}", image.strip()):
            raise RuntimeError("Prepare the CPU image with scripts/prepare-coding-lab.sh, then retry.")
        name = "modellab-coding-" + secrets.token_hex(16)
        labels = {"org.modellab.coding.owner": secrets.token_hex(32),
                  "org.modellab.coding.name": name}
        record = {"host": command[command.index("--host") + 1], "engine": identity,
                  "name": name, "labels": labels, "id": None}
        args = container_arguments(name)[1:]
        args[-1] = image.strip()
        for key, value in labels.items():
            args[1:1] = ["--label", f"{key}={value}"]
        self._write(record)
        code, result = await self.engine(*command, *args)
        if code or not re.fullmatch(r"[0-9a-f]{64}", result.strip()):
            raise RuntimeError("Docker creation was not confirmed. Cleanup is pending.")
        record["id"] = result.strip()
        self._write(record)
        return record["id"]

    async def _inspect(self, command, record):
        name = record["name"]
        lookup = record["id"] or name
        fields = '{"Id":{{json .Id}},"Name":{{json .Name}},"Config":{"Labels":{{json .Config.Labels}}}}'
        code, detail = await self.engine(*command, "container", "inspect", "--format", fields, lookup)
        if code:
            if detail.strip() in {f"Error: No such container: {lookup}", f"Error response from daemon: No such container: {lookup}"}:
                return None
            raise RuntimeError("Docker could not confirm container ownership.")
        try:
            data = json.loads(detail)
            cid = data["Id"]
            labels = data["Config"]["Labels"]
            matches = (re.fullmatch(r"[0-9a-f]{64}", cid) and data["Name"] == "/" + name
                       and all(labels.get(k) == v for k, v in record["labels"].items())
                       and record["id"] in {cid, None})
        except (TypeError, KeyError, AttributeError, ValueError):
            matches = False
        if not matches:
            raise RuntimeError("Container ownership does not match the journal. Cleanup is pending.")
        return cid

    async def reconcile(self, command):
        if not self.pending:
            return
        try:
            record = json.loads(self.path.read_bytes())
            name = record["name"]
            labels = record["labels"]
            valid = (re.fullmatch(r"modellab-coding-[0-9a-f]{32}", name)
                     and set(labels) == {"org.modellab.coding.name", "org.modellab.coding.owner"}
                     and labels["org.modellab.coding.name"] == name
                     and re.fullmatch(r"[0-9a-f]{64}", labels["org.modellab.coding.owner"])
                     and (record["id"] is None or re.fullmatch(r"[0-9a-f]{64}", record["id"]))
                     and isinstance(record["host"], str) and isinstance(record["engine"], str))
        except (TypeError, ValueError, KeyError):
            valid = False
        if not valid:
            raise RuntimeError("The ownership journal is unreadable. Cleanup is pending.")
        if (command[command.index("--host") + 1] != record["host"] or
                await self._engine_id(command) != record["engine"]):
            raise RuntimeError("The local engine does not match the ownership journal.")
        self.pinned_id = record["engine"]
        cid = await self._inspect(command, record)
        if cid is None and not record["id"]:
            raise RuntimeError("The outcome of container creation is unknown. Cleanup is pending.")
        if cid:
            # Once observed, a lost create acknowledgement is resolved even if
            # Docker auto-removes the object during this removal attempt.
            record["id"] = cid
            self._write(record)
            await self.engine(*command, "rm", "-f", cid)
            async with asyncio.timeout(12):
                while await self._inspect(command, record) is not None:
                    await asyncio.sleep(0.15)
        await self._engine_id(command)
        self.path.unlink()
        self._sync()
