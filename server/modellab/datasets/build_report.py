"""Measure one dataset build's orchestration thread and identity-checked child work."""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import os
from threading import Lock, get_ident
from time import monotonic_ns, process_time_ns, thread_time_ns
from typing import Annotated, Literal
from uuid import uuid4

import psutil
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SAMPLE_INTERVAL_MS = 250
SAMPLE_LIMIT = 240
_MAX_PROCESSES = 64

Number = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]
Timestamp = Annotated[str, Field(max_length=40, pattern=r"^\d{4}-\d{2}-\d{2}T[0-9:.]+\+00:00$")]
Stage = Literal["sources", "read", "spark", "publish"]
Outcome = Literal["building", "ready", "failed", "cancelled", "interrupted"]


class _Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Stage(_Evidence):
    stage: Stage
    start_ms: Number
    end_ms: Number | None


class _Sample(_Evidence):
    elapsed_ms: Number
    cpu_percent: Number | None
    rss_bytes: Count | None
    process_count: Count


class _Coverage(_Evidence):
    cpu: Literal["complete", "partial", "unavailable"]
    memory: Literal["sampled", "partial", "unavailable"]
    children_started: Count
    children_observed: Count
    children_completed: Count
    descendants_observed: Count
    descendants_may_be_unobserved: bool
    download_worker_excluded: bool


class _Output(_Evidence):
    record_files: Count
    record_bytes: Count


class _Report(_Evidence):
    version: Annotated[int, Field(ge=1, le=1)]
    attempt_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    processor: Literal["python", "spark"]
    outcome: Outcome
    started_at: Timestamp
    ended_at: Timestamp | None
    # Millisecond monotonic duration to a recorded outcome, or null when absent.
    wall_ms: Number | None
    # Latest sampled offset. Cancellation or restart can leave a final gap.
    observed_ms: Number
    cpu_ms: Number | None  # Measured self CPU in milliseconds. Null means no reading.
    orchestration_cpu_ms: Number | None
    child_cpu_ms: Number | None
    peak_sampled_rss_bytes: Count | None  # Peak simultaneous owned-worker sample, not server or host RAM.
    gpu: Literal["not_used", "unavailable"]
    minimum_sample_interval_ms: Annotated[int, Field(gt=0)]  # Periodic cadence. Lifecycle points can be closer.
    samples_dropped: Count
    stages: Annotated[list[_Stage], Field(max_length=4)]
    samples: Annotated[list[_Sample], Field(max_length=SAMPLE_LIMIT)]
    coverage: _Coverage
    output: _Output | None


def validated_report(value: object) -> dict | None:
    """Keep only recognised, bounded report evidence when reopening a dataset."""
    if value is None:
        return None
    try:
        return _Report.model_validate(value).model_dump()
    except (ValidationError, TypeError, RecursionError):
        return None


def interrupted_report(value: dict | None) -> dict | None:
    """Retain recorded work when a restart cannot determine how long the build ran."""
    if value is None:
        return None
    return {**value, "outcome": "interrupted", "ended_at": None, "wall_ms": None,
            "coverage": {
                **value["coverage"],
                "cpu": "partial" if value["cpu_ms"] is not None else "unavailable",
                "memory": "partial" if value["peak_sampled_rss_bytes"] is not None else "unavailable",
            }}


@dataclass(frozen=True)
class ProcessReading:
    """One process's own counters, with no aggregate children CPU added."""

    created_at: float
    cpu_ns: int | None
    rss_bytes: int | None
    descendants: tuple[tuple[int, float], ...] = ()


def _counter(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _identity(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _total(*values: int | None) -> int | None:
    available = [value for value in values if value is not None]
    return sum(available) if available else None


def _ms(value: int | None) -> float | None:
    return value / 1_000_000 if value is not None else None


def _read_clock(clock):
    try:
        return _counter(clock())
    except (OSError, RuntimeError):
        return None


def _time() -> str:
    return datetime.now(timezone.utc).isoformat()


def observe_process(pid: int, include_descendants: bool) -> ProcessReading | None:
    """Read a currently matching regular process and its observed descendants."""
    try:
        process = psutil.Process(pid)
        created = process.create_time()
        cpu_ns = rss = None
        descendants = []
        with process.oneshot():
            try:
                cpu = process.cpu_times()
                cpu_ns = round((cpu.user + cpu.system) * 1_000_000_000)
            except (psutil.Error, OSError, ValueError, OverflowError):
                pass
            try:
                rss = process.memory_info().rss
            except (psutil.Error, OSError):
                pass
        if include_descendants:
            for child in process.children(recursive=True)[:_MAX_PROCESSES]:
                try:
                    descendants.append((child.pid, child.create_time()))
                except (psutil.Error, OSError):
                    continue
        if psutil.Process(pid).create_time() == created:
            return ProcessReading(created, cpu_ns, rss, tuple(descendants))
    except (psutil.Error, OSError):
        pass
    return None


def child_measurement() -> dict:
    """The launched reader can report its exact self CPU before leaving the queue."""
    pid = os.getpid()
    try:
        created_at = psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        created_at = None
    return {"pid": pid, "created_at": created_at, "cpu_ns": _read_clock(process_time_ns)}


@dataclass
class _Child:
    pid: int
    may_spawn: bool
    created_at: float | None = None
    cpu_ns: int | None = None
    terminal: bool = False
    with_memory: bool = False
    descendants: dict[tuple[int, float], int | None] = field(default_factory=dict)
    measured_descendants: set[tuple[int, float]] = field(default_factory=set)


class Collector:
    """Read thread CPU cooperatively, and sample only children launched by this build.

    Ordinary periodic samples are at least 250 ms apart. Lifecycle observations
    may be closer. A bounded tail supplies the graph, while the measured peak
    and CPU totals accumulate over all observations. No server RSS is used.
    """

    def __init__(self, processor, *, monotonic=monotonic_ns, thread_cpu=thread_time_ns, observe=observe_process):
        self.processor = processor
        self.attempt_id = uuid4().hex
        self.started_at = _time()
        self._monotonic, self._thread_cpu, self._observe = monotonic, thread_cpu, observe
        self._owner = get_ident()
        self._start = self._monotonic()
        self._thread_start = _read_clock(thread_cpu)
        self._thread_ns = None if self._thread_start is None else 0
        self._thread_incomplete = self._thread_start is None
        self._lock = Lock()
        self._active: list[_Child] = []
        self._settled_cpu = None
        self._children_started = self._children_observed = self._children_completed = 0
        self._children_with_memory = self._descendants_observed = 0
        self._descendants_incomplete = self._download_worker_excluded = False
        self._last = self._start
        self._last_cpu = self._thread_ns
        self._peak = None
        self._samples_taken = 0
        self._rows = deque(maxlen=SAMPLE_LIMIT)
        self._stages: list[dict] = []

    def stage(self, stage: Stage) -> None:
        """Record the actual start of a build phase and close its predecessor."""
        self.sample(force=True)
        with self._lock:
            point = _ms(self._last - self._start)
            if self._stages:
                self._stages[-1]["end_ms"] = point
            self._stages.append({"stage": stage, "start_ms": point, "end_ms": None})

    def excluded_download(self) -> None:
        """The existing downloads service uses workers outside this build's CPU scope."""
        with self._lock:
            self._download_worker_excluded = True

    def attach(self, pid: int, *, may_spawn: bool = False) -> _Child:
        """Register only the PID returned by the actual child launch."""
        reading = self._read(pid, False)
        created = reading.created_at if reading is not None and _identity(reading.created_at) else None
        # A missed launch check leaves the root unidentified until its own queue
        # reports identity. Later PID-only polling could find a different process.
        child = _Child(pid, may_spawn, created_at=created)
        with self._lock:
            self._active.append(child)
            self._children_started += 1
            self._descendants_incomplete |= may_spawn
        self.sample(force=True)
        return child

    def _read(self, pid, include_descendants):
        try:
            return self._observe(pid, include_descendants)
        except (psutil.Error, OSError, ValueError, OverflowError):
            return None

    def _observe_child(self, child, *, newly_arrived=False):
        reading = self._read(child.pid, child.may_spawn) if child.created_at is not None else None
        cpu_current = child.terminal
        rss = None
        new_descendant = False
        if reading is not None and reading.created_at == child.created_at:
            if (cpu := _counter(reading.cpu_ns)) is not None:
                child.cpu_ns = max(child.cpu_ns or 0, cpu)
                cpu_current = True
            rss = _counter(reading.rss_bytes)
            for identity in reading.descendants:
                if (len(child.descendants) < _MAX_PROCESSES and identity not in child.descendants
                        and _identity(identity[1]) and identity[0] != child.pid):
                    child.descendants[identity] = None
                    new_descendant = True
        child.with_memory |= rss is not None
        values = [] if rss is None else [rss]
        for (pid, born), previous in child.descendants.items():
            observed = self._read(pid, False)
            if observed is None or observed.created_at != born:
                cpu_current = False
                continue
            if (cpu := _counter(observed.cpu_ns)) is not None:
                child.descendants[(pid, born)] = max(previous or 0, cpu)
                child.measured_descendants.add((pid, born))
            else:
                cpu_current = False
            if (memory := _counter(observed.rss_bytes)) is not None:
                values.append(memory)
                child.measured_descendants.add((pid, born))
        # Work done before a newly discovered descendant was observed cannot
        # be assigned to just this interval. Re-anchor on the next complete sample.
        return values, cpu_current and (not new_descendant or newly_arrived)

    def complete(self, child: _Child, reading: dict) -> None:
        """Use a trusted terminal message from this child's own queue."""
        born = reading.get("created_at")
        if reading.get("pid") != child.pid or not _identity(born):
            return
        if child.created_at not in (None, born):
            # psutil shifts a creation time by any clock step since it was imported
            # into the reading process, so this server and its fresh child can give
            # the same process different times. The child is not reaped before its
            # message is handled, so its PID still names it: confirm it here.
            here = self._read(child.pid, False)
            if here is None or here.created_at != child.created_at:
                return
            born = child.created_at
        with self._lock:
            if child not in self._active:
                return
            child.created_at = born
            if (cpu := _counter(reading.get("cpu_ns"))) is not None:
                child.cpu_ns = max(child.cpu_ns or 0, cpu)
                child.terminal = True
        self.sample(force=True)

    def detach(self, child: _Child) -> None:
        """Keep the last observed counters of a finished or unobserved child."""
        with self._lock:
            self._active.remove(child)
            self._children_observed += child.cpu_ns is not None or child.with_memory
            self._children_completed += child.terminal
            self._children_with_memory += child.with_memory
            self._descendants_observed += len(child.measured_descendants)
            self._settled_cpu = _total(self._settled_cpu, child.cpu_ns, *child.descendants.values())

    def _child_cpu(self):
        return _total(self._settled_cpu, *(
            value for child in self._active for value in (child.cpu_ns, *child.descendants.values())
        ))

    def sample(self, *, force: bool = False) -> None:
        """Take one bounded lifecycle or polling sample from the owning thread."""
        if self._owner != get_ident():
            return
        with self._lock:
            now = self._monotonic()
            elapsed = now - self._last
            if elapsed < 0 or not force and elapsed < SAMPLE_INTERVAL_MS * 1_000_000:
                return
            thread = _read_clock(self._thread_cpu)
            thread_current = self._thread_start is not None and thread is not None and thread >= self._thread_start
            if thread_current:
                self._thread_ns = max(self._thread_ns or 0, thread - self._thread_start)
            else:
                self._thread_incomplete = True
            observations = [self._observe_child(child, newly_arrived=self._last == self._start) for child in self._active]
            memory = [rss for values, _ in observations for rss in values]
            cpu = _total(self._thread_ns, self._child_cpu())
            endpoint = cpu if thread_current and all(current for _, current in observations) else None
            percent = None
            if elapsed > 0 and endpoint is not None and self._last_cpu is not None:
                percent = (endpoint - self._last_cpu) / elapsed * 100
            self._last, self._last_cpu = now, endpoint
            total_rss = sum(memory) if memory else None
            if total_rss is not None:
                self._peak = max(self._peak or 0, total_rss)
            if percent is not None or total_rss is not None or self._rows and self._active:
                self._samples_taken += 1
                self._rows.append({"elapsed_ms": _ms(now - self._start), "cpu_percent": percent,
                                   "rss_bytes": total_rss, "process_count": len(memory)})

    def report(self, outcome: Outcome, *, output: dict | None = None) -> dict:
        """Read a snapshot without charging the thread that requested cancellation.

        wall_ms runs to the recorded outcome. observed_ms ends at the last
        sensor snapshot. The two can differ when a job is stopped. A restarted
        app has no terminal wall clock for the interrupted attempt.
        """
        with self._lock:
            final = outcome != "building"
            complete = outcome in ("ready", "failed")
            observed = _ms(self._last - self._start)
            children = self._children_observed + sum(child.cpu_ns is not None or child.with_memory for child in self._active)
            completed = self._children_completed + sum(child.terminal for child in self._active)
            memory = self._children_with_memory + sum(child.with_memory for child in self._active)
            descendants = self._descendants_observed + sum(len(child.measured_descendants) for child in self._active)
            child_cpu = self._child_cpu()
            cpu = _total(self._thread_ns, child_cpu)
            stages = [stage.copy() for stage in self._stages]
            if stages and complete:
                stages[-1]["end_ms"] = observed
            return {
                "version": 1, "attempt_id": self.attempt_id, "processor": self.processor,
                "outcome": outcome, "started_at": self.started_at, "ended_at": _time() if final else None,
                "wall_ms": _ms(max(self._last, self._monotonic()) - self._start) if final else None,
                "observed_ms": observed, "cpu_ms": _ms(cpu), "orchestration_cpu_ms": _ms(self._thread_ns),
                "child_cpu_ms": _ms(child_cpu), "peak_sampled_rss_bytes": self._peak,
                "gpu": "unavailable" if self.processor == "spark" else "not_used",
                "minimum_sample_interval_ms": SAMPLE_INTERVAL_MS,
                "samples_dropped": self._samples_taken - len(self._rows),
                "stages": stages, "samples": list(self._rows),
                "coverage": {
                    "cpu": "unavailable" if cpu is None else "complete" if (
                        complete and not self._thread_incomplete and completed == self._children_started
                        and not self._descendants_incomplete
                    ) else "partial",
                    "memory": "unavailable" if self._peak is None else "sampled" if (
                        complete and memory == self._children_started and not self._descendants_incomplete
                    ) else "partial",
                    "children_started": self._children_started, "children_observed": children, "children_completed": completed,
                    "descendants_observed": descendants, "descendants_may_be_unobserved": self._descendants_incomplete,
                    "download_worker_excluded": self._download_worker_excluded,
                },
                "output": output,
            }
