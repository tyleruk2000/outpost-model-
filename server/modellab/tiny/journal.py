"""Durable worker intent, physical reservations and immutable tiny-step receipts."""
import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

MIB = 1024 * 1024
CAP = 64 * MIB
TRACE_LIMIT = MIB
CHECKPOINT_LIMIT = 256 * 1024
OVERHEAD = 16 * 1024
LOCK = threading.RLock()
ID = re.compile(r"[a-f0-9]{32}")


def problem(message):
    return LabError("tiny_state_unavailable", message, "Check the saved files or initialise a new tiny run.", status=409)


def encoded(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def folder(store, run_id, *, create=False, child="tiny"):
    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
        raise problem("The run identity is invalid.")
    with Folder.at(store.root.parent) as base, base.folder("runs", create=create) as runs:
        with runs.folder(run_id, create=create) as run:
            if child is None:
                yield run
            else:
                with run.folder(child, create=create) as target:
                    yield target


def read(directory, name, limit):
    try:
        with directory.open(name, "rb") as stream:
            data = stream.read(limit + 1)
    except FileNotFoundError:
        return None
    if len(data) > limit:
        raise problem("A saved tiny-lab file exceeds its size limit.")
    return data


def publish(directory, name, data):
    temporary = f".{uuid.uuid4().hex}.tmp"
    try:
        with directory.open(temporary, "wb", permissions=0o600) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        directory.rename_exclusive(temporary, directory, name)
        directory.fsync(strict=True)
    finally:
        directory.unlink(temporary)


def object_at(directory, name):
    data = read(directory, name, OVERHEAD)
    return json.loads(data) if data is not None else None


@dataclass(frozen=True)
class Operation:
    request: str
    source: int
    target: int
    revision: str | None
    capture: bool
    arguments: dict

    @property
    def allowance(self):
        return CHECKPOINT_LIMIT + OVERHEAD + (TRACE_LIMIT if self.capture else 0)

    def stamp(self, step):
        return {"version": 1, "request": self.request, "source_revision": self.revision, "step": step}


def lookup(directory, request):
    if not ID.fullmatch(request):
        raise problem("Choose a new request identity.")
    value = object_at(directory, f"{request}.intent.json")
    return Operation(**value) if value is not None else None


def pending(directory):
    found = [name[:-12] for name in directory.names()
             if name.endswith(".intent.json") and directory.lstat(f"{name[:-12]}.done.json") is None]
    if len(found) != 1:
        raise problem("The run has no single pending authorised operation.")
    return lookup(directory, found[0])


def reserve(store, run_id, directory, op, occupied):
    amount = op.allowance * (op.target - op.source)
    if occupied + amount + OVERHEAD > CAP or directory.free_bytes() < amount + OVERHEAD:
        raise LabError("tiny_storage_limit", "There is too little room for this request within the 64 MiB run limit or on the disk.",
                       "Continue fewer steps or use ordinary Train.", status=409)
    # Writing real bytes reserves disk blocks on both macOS and Linux. Release
    # only the next step's share immediately before its bounded publication.
    with directory.open("reservation", "wb", permissions=0o600) as stream:
        block = bytes(64 * 1024)
        left = amount
        while left:
            n = min(left, len(block))
            stream.write(block[:n])
            left -= n
        stream.flush()
        os.fsync(stream.fileno())
    publish(directory, f"{op.request}.intent.json", encoded(asdict(op)))


def release_step(directory, op):
    with directory.open("reservation", "r+b") as stream:
        remaining = os.fstat(stream.fileno()).st_size - op.allowance
        if remaining < 0:
            raise problem("There is no reservation for the next step.")
        stream.truncate(remaining)


def revision(store, run_id, step):
    with folder(store, run_id, child="checkpoints") as directory:
        raw = read(directory, f"step_{step}.pt", CHECKPOINT_LIMIT)
    if raw is None:
        raise problem(f"The full checkpoint for step {step} is missing.")
    return digest(raw), len(raw)


def step_receipt(directory, step):
    return object_at(directory, f"step-{step}.json")


def finish(directory, op, status, step, revision):
    outcome = {"request": op.request, "status": status, "step": step, "revision": revision,
               "source": op.source, "source_revision": op.revision, "target": op.target}
    publish(directory, f"{op.request}.done.json", encoded(outcome))
    directory.unlink("reservation")
    return outcome
