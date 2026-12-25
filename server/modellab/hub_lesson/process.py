"""The Hub lesson's model process: one CLIPSeg run in `examples/hub_models/child.py`,
started under macOS's `sandbox-exec` and watched until it has certainly ended.

The run service (`runs.py`) holds the lab's one model slot (the training worker's heavy
lease) and the shared native flock before it calls `ChildRun.run`. This module then:

- builds the Seatbelt profile from `tuning/chat_process.seatbelt_profile` (no network;
  reads only the job folder, the model folder, `examples/hub_models/` and the
  interpreter's two folders, and nothing else in the data folder wherever it is; writes
  only the job's `output/` and `cache/` and `/dev/null`; runs only the interpreter;
  signals only itself);
- registers the process with the lease (`lease.register_owner`) before it starts it, in
  a new session, with no inherited environment (`chat_process.runtime_environment`: no
  Hub token, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HOME` inside the job's
  `cache/`), the native flock's descriptor passed on so a child the lab cannot reap still
  holds it;
- starts it with a file-size limit set in the kernel (RLIMIT_FSIZE, `FSIZE_LAUNCHER`), so
  no file it writes can pass `job_write_bytes` even between two checks;
- watches it every 125 ms: Stop, the lab stopping (`lease.cancelled`), the deadline, the
  sampled memory of its whole process group, how much it wrote in all (checked once more
  after it exits), the size of its reply;
- ends it (SIGTERM to the group, SIGKILL after 0.25 s), confirms the exit without
  collecting it first (`waitid(WNOWAIT)`), reaps the whole group (`reap_owned_group`),
  writes `supervisor.json` in the shape `chat_ownership._confirmed_receipt` accepts, and
  only then may the caller confirm the lease's teardown. If the exit cannot be confirmed,
  the outcome says so and the caller keeps the slot and the flock.

The deadline, the memory backstop and the free-memory check were set from the first real
measurement, on the owner's Mac on 21 December 2026 (`runtime/hub_models/measurement.json`,
whose `limits` section gives each rule and margin); every limit is in one place, `LIMITS`.
This file is in the `runtime/hub_models` source lock: change it only with the owner's
approval and a fresh measurement.
"""

from __future__ import annotations

import json
import logging
import math
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import psutil

from modellab.config import REPO_ROOT
from modellab.errors import LabError
from modellab.hub_lesson import catalogue
from modellab.hub_lesson.jobs import LAUNCHED
from modellab.tuning.chat_process import (
    REAP_SECONDS,
    child_exited,
    interpreter_executables,
    profile_string,
    reap_owned_group,
    runtime_environment,
    seatbelt_profile,
    signal_owned_group,
    wait_exited,
)

log = logging.getLogger(__name__)

HUB_MODELS = REPO_ROOT / "examples" / "hub_models"
CHILD_SCRIPT = HUB_MODELS / "child.py"
PROTOCOL = 1
GRID = 352


@dataclass(frozen=True)
class Limits:
    """Every limit of a run. Tests pass lowered ones; the lab uses `LIMITS`."""

    # The whole run, from starting the process to its reply: the larger of 60 s and three
    # times the slowest measured run (18.9 s), rounded up to 10 s.
    deadline_seconds: float = 60.0
    # The sampled resident memory of the child's whole process group: the larger of 2 GiB
    # and twice the highest measured peak (1,800,716,288 bytes), rounded up to 256 MiB.
    rss_backstop_bytes: int = 3584 * 1024**2  # 3.5 GiB
    # A run is refused when the computer has less memory available than this at start:
    # as much as the run is allowed to use.
    minimum_available_bytes: int = 3584 * 1024**2
    reply_bytes: int = 64 * 1024  # the child's one JSON line
    maps_bytes: int = 4 * GRID * GRID * 4  # 1,982,464: at most 4 phrases of float32
    # What the child may write into output/ and cache/ (its maps, and any cache file a
    # library makes) before it is stopped.
    job_write_bytes: int = 64 * 1024 * 1024
    watch_seconds: float = 0.125
    term_grace_seconds: float = 0.25


LIMITS = Limits()

# Run by the lab's own Python (`-I -S`, so nothing is imported from the folder) before the
# command: it sets RLIMIT_FSIZE, soft and hard, to its first argument and becomes the rest
# by exec. The child cannot raise a hard limit, and the kernel refuses a write past it (the
# limit is inherited across `sandbox-exec`'s own exec). Between the supervisor's checks a
# burst of writes therefore cannot make any one file larger than `job_write_bytes`.
FSIZE_LAUNCHER = ("import os, resource, sys; n = int(sys.argv[1]); "
                  "resource.setrlimit(resource.RLIMIT_FSIZE, (n, n)); os.execv(sys.argv[2], sys.argv[2:])")

# The child's own stages (task 4's `Stage.name`) and the supervisor's, in order.
CHILD_STAGES = ("load_processor", "load_model", "prepare", "call", "post")
STAGES = ("check_model_files", "start_process", *CHILD_STAGES)

# The child's refusal codes and what the run reports for each. Its `detail` sentence is
# not passed on: the page shows these fixed sentences only.
CHILD_REFUSALS = {
    "picture_unreadable": "hub_picture_unreadable",
    "picture_too_large": "hub_picture_too_large",
    "phrase_too_long": "hub_phrase_too_long",
    "model_files": "hub_model_files_unreadable",
}

# code -> (message, hint). Fixed sentences: never a phrase, a path, or a library's text.
ERRORS: dict[str, tuple[str, str | None]] = {
    "hub_picture_unreadable": ("The model process could not read the picture as a PNG or JPEG.",
                               "Choose another picture, or save this one again as a PNG or JPEG."),
    "hub_picture_too_large": ("The picture is too large once decoded: at most 4,096 pixels a side "
                              "and 16,777,216 pixels in all.",
                              "Make the picture smaller, then run again."),
    "hub_phrase_too_long": ("A phrase is longer than CLIPSeg's 77 tokens.",
                            "Shorten the phrase, then run again."),
    "hub_model_files_unreadable": ("The model process could not load CLIPSeg's files.",
                                   "Remove the model in Storage and download it again from the card step."),
    "hub_run_deadline": ("The run did not finish within its time limit, so the lab ended it.",
                         "Try a smaller picture or fewer phrases, or close other programs, then run again."),
    "hub_run_memory": ("The model process used more memory than the lab allows it, so the lab ended it.",
                       "Close other programs, or try a smaller picture, then run again."),
    "hub_run_wrote_too_much": ("The model process wrote more files than the lab allows it, so the lab ended it.",
                               "Run again; if this happens again, the lesson's environment may need installing again."),
    "hub_run_reply_too_large": ("The model process sent a reply larger than the lab accepts, so the lab ended it.",
                                "Run again; if this happens again, the lesson's environment may need installing again."),
    "hub_run_bad_reply": ("The model process ended without a reply the lab could read.",
                          "Run again; if this happens again, install the lesson's environment again."),
    "hub_run_maps_invalid": ("The model process did not leave a scores file of the expected size.",
                             "Run again; if this happens again, install the lesson's environment again."),
    "hub_run_token_refused": ("The model process refused to start because a Hugging Face token was in its "
                              "environment.",
                              "The lab passes no token to it; restart the lab, then run again."),
    "hub_run_ended_itself": ("The model process ended itself: its own time limit passed, or it lost track of the lab.",
                             "Run again."),
    "hub_run_crashed": ("The model process ended with an error before it replied.",
                        "Run again; if this happens again, install the lesson's environment again."),
    "hub_run_failed": ("The run could not be completed.", "Run again; if this happens again, restart the lab."),
    "hub_run_teardown_unconfirmed": (
        "The lab could not confirm that the model process ended, so it keeps the model slot held.",
        "Restart the lab to free the slot. When it starts, the lab checks whether the model process has ended."),
}


def run_error(code: str, status: int = 409) -> LabError:
    message, hint = ERRORS[code]
    return LabError(code, message, hint, status=status)


def run_profile(job: Path, model_dir: Path, python: Path) -> str:
    """The Seatbelt profile one run's child starts under.

    `seatbelt_profile` denies reads under `/Users`, `/Volumes`, `/private/tmp` and the other
    protected roots, except its read roots and the listing of each root's parent folder. A
    data folder elsewhere would then be readable whole, and the listings show the names of
    other runs and models. So the last two rules (the last matching rule wins) deny the data
    folder (`<data>/hub-lesson/jobs/<id>` is the job's place in it) and allow the read roots
    again, without their parents."""
    reads = [job, model_dir, HUB_MODELS, python.parent.parent.resolve(), python.resolve().parent.parent]
    data = job.parents[2]
    again = " ".join(f"(subpath {profile_string(root)})" for root in reads)
    return (seatbelt_profile(reads, job, executables=interpreter_executables(python))
            + f"(deny file-read-data (subpath {profile_string(data)}))\n(allow file-read-data {again})\n")


@dataclass(frozen=True)
class Launch:
    """What to start: the hub environment's Python and `child.py` under `sandbox-exec`, or
    (tests only, by constructor argument, never by an environment variable) a stand-in
    script run without the sandbox."""

    python: Path
    script: Path = CHILD_SCRIPT
    sandbox: bool = True


@dataclass
class ProcessRecord:
    """The owner registered with the lease. `settled` is true once the child's exit is
    confirmed and its group reaped and collected, or when no child was ever started."""

    process: subprocess.Popen | None = None
    creation_time: float | None = None
    launch_done: bool = False
    collected: bool = False

    def settled(self) -> bool:
        if not self.launch_done:
            return False
        return self.process is None or self.collected


StopReason = Literal["stop", "lab_stopping"]
State = Literal["finished", "stopped", "failed", "teardown_unconfirmed"]


@dataclass
class Outcome:
    state: State
    error: LabError | None = None
    reply: dict[str, Any] | None = None
    peak_rss_bytes: int = 0
    rss_sample_count: int = 0
    return_code: int | None = None
    exit_confirmed: bool = False
    stop_reason: str | None = None
    seconds: float = 0.0
    stages: list[dict[str, Any]] = field(default_factory=list)


class _Ended(Exception):
    """The watch loop ends the child early for this reason."""

    def __init__(self, state: State, reason: str, error: LabError | None = None):
        super().__init__(reason)
        self.state, self.reason, self.error = state, reason, error


def _job_bytes(job: Path) -> int:
    total = 0
    for name in ("output", "cache"):
        for root, folders, files in os.walk(job / name):
            for entry in files + folders:
                try:
                    total += os.lstat(os.path.join(root, entry)).st_size
                except FileNotFoundError:
                    continue
    return total


def _finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _short_text(value: Any, limit: int = 200) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit


def _shapes(value: Any) -> bool:
    return (isinstance(value, dict) and len(value) <= 16 and all(
        _short_text(k, 64) and isinstance(v, list) and len(v) <= 8 and all(_count(n) for n in v)
        for k, v in value.items()))


def _dtypes(value: Any) -> bool:
    return isinstance(value, dict) and len(value) <= 16 and all(
        _short_text(k, 64) and _short_text(v, 64) for k, v in value.items())


def check_reply(line: bytes, phrases: int) -> dict[str, Any]:
    """The child's reply, checked strictly against protocol 1. Raises `_Ended` (failed)."""
    bad = _Ended("failed", "bad_reply", run_error("hub_run_bad_reply"))
    try:
        reply = json.loads(line, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise bad from None
    if not isinstance(reply, dict) or reply.get("protocol") != PROTOCOL or reply.get("ok") not in (True, False):
        raise bad
    if reply["ok"] is False:
        if set(reply) != {"protocol", "ok", "code", "detail"} or reply["code"] not in CHILD_REFUSALS:
            raise bad
        raise _Ended("failed", "refused", run_error(CHILD_REFUSALS[reply["code"]], 422))
    keys = {"protocol", "ok", "image_width", "image_height", "grid", "phrases", "token_counts", "logits_min",
            "logits_max", "stages", "versions", "classes"}
    if set(reply) != keys:
        raise bad
    sides = (reply["image_width"], reply["image_height"])
    if not all(_count(n) and 1 <= n <= 4096 for n in sides):
        raise bad
    if (sides[0] * sides[1] > 16_777_216 or not _count(reply["grid"]) or reply["grid"] != GRID
            or not _count(reply["phrases"]) or reply["phrases"] != phrases):
        raise bad
    for name, check in (("token_counts", _count), ("logits_min", _finite_number), ("logits_max", _finite_number)):
        if not isinstance(reply[name], list) or len(reply[name]) != phrases or not all(map(check, reply[name])):
            raise bad
    stages = reply["stages"]
    if (not isinstance(stages, list) or [s.get("name") if isinstance(s, dict) else None for s in stages]
            != list(CHILD_STAGES)):
        raise bad
    for stage in stages:
        if (set(stage) != {"name", "seconds", "shapes", "dtypes"} or not _finite_number(stage["seconds"])
                or stage["seconds"] < 0 or not _shapes(stage["shapes"]) or not _dtypes(stage["dtypes"])):
            raise bad
    if not _dtypes(reply["versions"]) or not isinstance(reply["classes"], dict) \
            or set(reply["classes"]) != {"tokenizer", "image_processor"} or not _dtypes(reply["classes"]):
        raise bad
    return reply


def check_maps(path: Path, phrases: int, limit: int) -> None:
    """The scores file: a plain file of exactly phrases x 352 x 352 float32 values, each
    finite and between 0 and 1, no larger than the limit. Raises `_Ended` (failed)."""
    import numpy

    bad = _Ended("failed", "maps_invalid", run_error("hub_run_maps_invalid"))
    expected = phrases * GRID * GRID * 4
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise bad from None
    try:
        node = os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_size != expected or node.st_size > limit:
            raise bad
        with os.fdopen(os.dup(fd), "rb") as handle:
            data = handle.read(limit + 1)
    finally:
        os.close(fd)
    if len(data) != expected:
        raise bad
    values = numpy.frombuffer(data, dtype="<f4")
    if not bool(numpy.all(numpy.isfinite(values))) or values.min() < 0 or values.max() > 1:
        raise bad


class ChildRun:
    """One child, from launch to a confirmed (or honestly unconfirmed) end."""

    def __init__(self, *, job: Path, model_dir: Path, phrases: list[str], launch: Launch,
                 limits: Limits = LIMITS, lock_fd: int | None,
                 should_stop: Callable[[], StopReason | None],
                 on_stage: Callable[[str, float | None], None] = lambda name, seconds: None) -> None:
        self.job, self.model_dir, self.phrases = job, model_dir, phrases
        self.launch, self.limits, self.lock_fd = launch, limits, lock_fd
        self.should_stop, self.on_stage = should_stop, on_stage
        self.record = ProcessRecord()
        self.descendants: set[tuple[int, float]] = set()
        self.peak_rss = 0
        self.samples = 0

    # -- launch

    def _argv(self) -> list[str]:
        python = self.launch.python
        argv = [str(python), "-I", "-B", str(self.launch.script)]
        if self.launch.sandbox:
            profile = run_profile(self.job, self.model_dir, python)
            # The record; the profile itself goes inline (-p), so nothing is read from disk.
            (self.job / "profile.sb").write_text(profile, encoding="utf-8")
            argv = [str(catalogue.SANDBOX_EXEC), "-p", profile, *argv]
        # The lab's own Python sets the file-size limit, then becomes the command (same
        # process, same group): no file the child writes can pass the limit.
        return [sys.executable, "-I", "-S", "-c", FSIZE_LAUNCHER, str(self.limits.job_write_bytes), *argv]

    def _start(self, lease) -> subprocess.Popen:
        lease.assert_active()
        lease.register_owner(self.record, self.record.settled)
        try:
            started = time.monotonic()
            environment = runtime_environment(self.job)  # makes cache/, HF_HOME inside it
            (self.job / "output").mkdir(mode=0o700, exist_ok=True)
            argv = self._argv()
            # Before the start: a folder with this mark may have had a running child.
            (self.job / LAUNCHED).touch(mode=0o600)
            try:
                process = subprocess.Popen(
                    argv, cwd=self.job, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, start_new_session=True, bufsize=0,
                    pass_fds=() if self.lock_fd is None else (self.lock_fd,))
            except BaseException:
                # Popen raises only once its child has failed to exec and been collected:
                # no child exists, so the folder must not read as one whose exit is unknown.
                (self.job / LAUNCHED).unlink(missing_ok=True)
                raise
            self.record.process = process
            try:
                self.record.creation_time = psutil.Process(process.pid).create_time()
            except psutil.NoSuchProcess:
                self.record.creation_time = None
        finally:
            self.record.launch_done = True
        self.on_stage("start_process", time.monotonic() - started)
        return process

    # -- watching

    def _record_descendants(self, process: subprocess.Popen) -> frozenset[tuple[int, float]]:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in children:
            try:
                self.descendants.add((child.pid, child.create_time()))
            except psutil.NoSuchProcess:
                continue
        return frozenset(self.descendants)

    def _group_rss(self, process: subprocess.Popen) -> int:
        total = 0
        try:
            leader = psutil.Process(process.pid)
            members = [leader, *leader.children(recursive=True)]
        except psutil.NoSuchProcess:
            return 0
        for member in members:
            try:
                if member.status() != psutil.STATUS_ZOMBIE:
                    total += member.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    def _watch(self, process: subprocess.Popen, started: float) -> bytes:
        """Read the child's reply until it exits; raise `_Ended` to end it early."""
        limits = self.limits
        buffer = bytearray()
        stdout = process.stdout.fileno()
        poller = select.poll()
        poller.register(stdout, select.POLLIN | select.POLLHUP)
        eof = False
        while True:
            reason = self.should_stop()
            if reason is not None:
                raise _Ended("stopped", reason)
            if time.monotonic() - started > limits.deadline_seconds:
                raise _Ended("failed", "deadline", run_error("hub_run_deadline"))
            if child_exited(process):
                # Its reply is already in the pipe; take what is there, then stop reading.
                while not eof and poller.poll(0):
                    block = os.read(stdout, 65536)
                    eof = block == b""
                    buffer.extend(block)
                    if len(buffer) > limits.reply_bytes:
                        raise _Ended("failed", "reply_too_large", run_error("hub_run_reply_too_large"))
                return bytes(buffer)
            self._record_descendants(process)
            rss = self._group_rss(process)
            self.peak_rss = max(self.peak_rss, rss)
            self.samples += 1
            if rss > limits.rss_backstop_bytes:
                raise _Ended("failed", "memory", run_error("hub_run_memory"))
            if _job_bytes(self.job) >= limits.job_write_bytes:
                raise _Ended("failed", "wrote_too_much", run_error("hub_run_wrote_too_much"))
            if eof:
                time.sleep(limits.watch_seconds)
                continue
            for _fd, _event in poller.poll(int(limits.watch_seconds * 1000)):
                block = os.read(stdout, 65536)
                if block == b"":
                    eof = True
                    poller.unregister(stdout)
                    break
                buffer.extend(block)
                if len(buffer) > limits.reply_bytes:
                    raise _Ended("failed", "reply_too_large", run_error("hub_run_reply_too_large"))

    # -- ending

    def _end(self, process: subprocess.Popen, *, force: bool) -> bool:
        """End and reap the child's group; True once its exit is confirmed and it is collected."""
        record = self.record
        refresh = lambda: self._record_descendants(process)  # noqa: E731
        if force and not child_exited(process):
            try:
                os.killpg(process.pid, signal.SIGTERM)  # uncollected: the group is still ours
            except (ProcessLookupError, PermissionError):
                pass
            if not wait_exited(process, self.limits.term_grace_seconds, refresh=refresh):
                signal_owned_group(process, record.creation_time, refresh())
        if not wait_exited(process, REAP_SECONDS, refresh=refresh):
            return False
        if not reap_owned_group(process, record.creation_time, refresh):
            return False
        try:
            process.wait(timeout=REAP_SECONDS)
        except subprocess.TimeoutExpired:
            return False
        record.collected = True
        for stream in (process.stdin, process.stdout):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass
        return True

    def _receipt(self, outcome: Outcome) -> None:
        receipt = {
            "child_exit_confirmed": outcome.exit_confirmed,
            "return_code": outcome.return_code,
            "stop_reason": outcome.stop_reason,
            "state": outcome.state,
            "error_code": outcome.error.code if outcome.error is not None else None,
            "wall_seconds": outcome.seconds,
            "peak_sampled_child_rss_bytes": outcome.peak_rss_bytes,
            "rss_sample_count": outcome.rss_sample_count,
            "sample_interval_ms": round(self.limits.watch_seconds * 1000),
            "sandbox": self.launch.sandbox,
        }
        path = self.job / "supervisor.json"
        temporary = path.with_name("supervisor.json.tmp")
        temporary.write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)

    def run(self, lease, image: Path) -> Outcome:
        """Start, watch and end the child. Never raises for what the child does."""
        started = time.monotonic()
        outcome = Outcome(state="failed", error=run_error("hub_run_failed"))
        process = None
        try:
            process = self._start(lease)
            request = {"protocol": PROTOCOL, "model_dir": str(self.model_dir), "image": str(image),
                       "phrases": self.phrases, "deadline_seconds": self.limits.deadline_seconds,
                       "output_dir": str(self.job / "output")}
            try:
                process.stdin.write((json.dumps(request, ensure_ascii=True) + "\n").encode("ascii"))
                process.stdin.close()
            except (BrokenPipeError, ValueError):
                pass  # it ended before reading; its exit code says why
            self.on_stage("running_model", None)
            line = self._watch(process, started)
            reason = self.should_stop()
            if reason is not None:  # Stop pressed as it replied: never a stale result
                raise _Ended("stopped", reason)
            outcome = Outcome(state="finished")
            outcome.reply = line  # checked once the exit code is known
        except _Ended as ended:
            outcome = Outcome(state=ended.state, error=ended.error, stop_reason=ended.reason)
        except Exception as error:  # noqa: BLE001: the run fails; the reason's type is kept
            reason = self.should_stop()
            if reason is not None:  # the lease refused because the lab is stopping
                outcome = Outcome(state="stopped", stop_reason=reason)
            else:
                outcome = Outcome(state="failed", error=run_error("hub_run_failed"), stop_reason=type(error).__name__)
        finally:
            process = self.record.process  # set as soon as it started, even if a later step raised
            if process is None:
                outcome.exit_confirmed = True  # nothing was started
            else:
                try:
                    confirmed = self._end(process, force=outcome.state != "finished" or outcome.reply is None)
                except Exception:  # noqa: BLE001: an owned child collected elsewhere fails closed
                    confirmed = False
                outcome.exit_confirmed = confirmed
                outcome.return_code = process.returncode if confirmed else None
            outcome.peak_rss_bytes, outcome.rss_sample_count = self.peak_rss, self.samples
            outcome.seconds = time.monotonic() - started
        if not outcome.exit_confirmed:
            outcome.state, outcome.error, outcome.reply = "teardown_unconfirmed", run_error(
                "hub_run_teardown_unconfirmed"), None
        elif outcome.state == "finished":
            self._finish(outcome)
        try:
            self._receipt(outcome)
        except Exception as error:  # noqa: BLE001: a full disk, say; only its type is logged
            log.error("hub_lesson.run receipt not written: %s", type(error).__name__)
            if outcome.exit_confirmed:
                # The exit is confirmed and the child collected, so no child of this folder
                # can run. Without its receipt the `launched` mark alone would read as one
                # that might (and the prior-job guard would refuse every model job until a
                # restart): take the mark away, or failing that the whole folder.
                try:
                    (self.job / LAUNCHED).unlink(missing_ok=True)
                except OSError:
                    shutil.rmtree(self.job, ignore_errors=True)
            # Not confirmed: the folder stays unsettled, which is the truth.
        return outcome

    def _finish(self, outcome: Outcome) -> None:
        """With the exit confirmed: the exit code first, then the reply and the maps."""
        line, outcome.reply = outcome.reply, None
        code = outcome.return_code
        try:
            # Checked again after the exit, before anything else: a child that wrote up to
            # the limit and ended before the next check still fails, whatever it replied.
            if _job_bytes(self.job) >= self.limits.job_write_bytes:
                raise _Ended("failed", "wrote_too_much", run_error("hub_run_wrote_too_much"))
            if code == 2:
                raise _Ended("failed", "exit_2", run_error("hub_run_token_refused"))
            if code == 3:
                raise _Ended("failed", "exit_3", run_error("hub_run_ended_itself"))
            if code != 0:
                raise _Ended("failed", f"exit_{code}", run_error("hub_run_crashed"))
            if line.count(b"\n") != 1 or not line.endswith(b"\n"):
                raise _Ended("failed", "bad_reply", run_error("hub_run_bad_reply"))
            reply = check_reply(line, len(self.phrases))
            check_maps(self.job / "output" / "maps.f32", len(self.phrases), self.limits.maps_bytes)
        except _Ended as ended:
            outcome.state, outcome.error, outcome.stop_reason = ended.state, ended.error, ended.reason
            return
        outcome.reply = reply
        for stage in reply["stages"]:
            self.on_stage(stage["name"], stage["seconds"])
