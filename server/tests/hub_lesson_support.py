"""Shared helpers for the Hub lesson's run tests: the stand-in child, a fake lease and
worker, small pictures and a way to wait for a run to end."""

from __future__ import annotations

import json
import struct
import sys
import threading
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

import psutil

from modellab.errors import LabError
from modellab.hub_lesson.process import Launch, Limits
from modellab.hub_lesson.runs import HubRuns

STAND_IN = Path(__file__).with_name("hub_lesson_stand_in_child.py")
GIB = 1024**3


def stand_in() -> Launch:
    return Launch(python=Path(sys.executable), script=STAND_IN, sandbox=False)


def png(width: int = 64, height: int = 48, *, text: bytes = b"") -> bytes:
    body = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = lambda kind, data: (struct.pack(">I", len(data)) + kind + data  # noqa: E731
                                + struct.pack(">I", zlib.crc32(kind + data)))
    # Real pixels (a gradient) for a small picture, so a real model can read it; a large
    # one is only ever refused by its header, so its data stays a stub.
    rows = b"".join(b"\0" + bytes((x * 4 % 256, y * 5 % 256, 128)[c] for x in range(width) for c in range(3))
                    for y in range(height)) if width * height <= 1_000_000 else b"\0" * 64
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", body) + (chunk(b"tEXt", text) if text else b"") \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def header(phrases, picture: str = "own", operation_id: str = "6f1c2d3e-4b5a-4c6d-8e9f-0a1b2c3d4e5f") -> str:
    return json.dumps({"phrases": phrases, "picture": picture, "operation_id": operation_id}, ensure_ascii=True)


class FakeLease:
    """Records the order of the lease calls, as the locked `AuxiliaryLease` needs them."""

    def __init__(self, events: list):
        self.events = events
        self.cancelled = threading.Event()
        self.owners = []
        self.confirmed = False

    def assert_active(self):
        if self.cancelled.is_set():
            raise RuntimeError("Auxiliary lease is no longer active")

    def register_owner(self, owner, settled):
        self.assert_active()
        self.events.append("register_owner")
        self.owners.append((owner, settled))

    def confirm_teardown(self):
        if not all(check() is True for _, check in self.owners):
            raise RuntimeError("Auxiliary custody is not settled")
        self.events.append("confirm_teardown")
        self.confirmed = True


class FakeWorker:
    """`worker.auxiliary_operation` and `work_status`, recording what the run does."""

    def __init__(self, *, refuse: bool = False, status=(None, 0, False)):
        self.events: list = []
        self.refuse, self.status = refuse, status
        self.lease: FakeLease | None = None

    def work_status(self):
        return self.status

    @contextmanager
    def auxiliary_operation(self, operation_id, cancelled):
        if self.refuse:
            raise LabError("training_busy", "The shared training slot is busy or closing.", None, status=409)
        self.lease = FakeLease(self.events)
        self.events.append("lease")
        try:
            yield self.lease
        finally:
            if not self.lease.confirmed:
                self.events.append("release refused")
                raise RuntimeError("Auxiliary custody has not been confirmed")
            self.events.append("release")


def make_runs(data_dir: Path, worker, *, tmp: Path, bus=None, limits: Limits | None = None, **options) -> HubRuns:
    model = tmp / "model"
    model.mkdir(exist_ok=True)
    defaults = dict(stand_in=stand_in(), lock_path=tmp / "native.lock", model_state=lambda: "ready",
                    verify_model=lambda data, check_stop: model, available_memory=lambda: 8 * GIB,
                    limits=limits or Limits(deadline_seconds=30))
    return HubRuns(data_dir, worker, bus, **{**defaults, **options})


def wait_until(condition, seconds: float = 30.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("timed out")


def ended(runs: HubRuns, seconds: float = 30.0) -> dict:
    return wait_until(lambda: (s := runs.summary()) is not None and s["state"] != "running"
                      and not runs.busy() and s, seconds)


def gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
