"""Run CLIPSeg on the person's picture: start a run, follow it, stop it, read the result.

Routes (all under `/api/hub-lesson`):

- `POST /runs`: the picture as the body (`Content-Type: image/png` or `image/jpeg`, at
  most 10 MiB, checked while reading), or an empty body for the example picture; the
  header `X-Hub-Lesson-Request` holds ASCII JSON `{"phrases": [...], "picture": "own" |
  "example", "operation_id": <uuid>}` (non-ASCII characters written as `\\uXXXX`). The
  phrases are never in the address. Replies with the run's summary (`RunSummary`), or
  refuses at once: the run never waits for the model slot.
- `GET /runs/latest`: the latest run's result (`RunResult`), with the scores base64.
- `GET /runs/latest/picture`: the latest run's picture, to draw the result again after a
  reload (`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, the type read
  from its first bytes). The address names no file.
- `POST /runs/{id}/stop`, `DELETE /runs/{id}` (Clear this run).

The order of a run: check the request, the picture's header and the free memory; take the
lab's one model slot (`worker.auxiliary_operation`) and the shared native flock; remove
earlier job folders; write the picture into the new job folder; re-hash the model files
in full (`assets.verify_model_folder`, the stage "check_model_files"); run the child
(`process.ChildRun`); confirm its teardown with the lease and release the flock. A
teardown that cannot be confirmed keeps both, and says so.

Events, on the lab's bus: `{"type": "hub_lesson.stage", "run_id", "stage", "seconds"}`
and `{"type": "hub_lesson.run", "run": RunSummary}`. Neither carries the picture or a
phrase; nor does any log line or error.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import stat
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil
from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from modellab.errors import LabError
from modellab.hub_lesson import assets, catalogue, jobs
from modellab.hub_lesson.picture_header import CONTENT_TYPES, picture_header, unreadable
from modellab.hub_lesson.process import LIMITS, ChildRun, Launch, Limits, run_error

log = logging.getLogger(__name__)
router = APIRouter()

HEADER = "X-Hub-Lesson-Request"
MAX_HEADER_BYTES = 4096
MAX_PICTURE_BYTES = 10 * 1024 * 1024
MAX_SIDE = 4096
MAX_PIXELS = 16_777_216
MAX_PHRASES = 4
MAX_PHRASE_CHARACTERS = 60
STOP_WAIT_SECONDS = 5.0
GIB = 1024**3


# ------------------------------------------------------------------ refusals


def _invalid(message: str) -> LabError:
    return LabError("hub_run_request_invalid", message, "Reload the page, then run again.", status=422)


def _phrases_invalid(message: str) -> LabError:
    return LabError("hub_phrases_invalid", message, "Give one to four phrases of 1 to 60 characters each.",
                    status=422)


def too_many_bytes() -> LabError:
    return LabError("hub_picture_too_many_bytes", "The picture is larger than 10 MiB.",
                    "Choose a smaller picture, or save this one smaller.", status=413)


def too_large(width: int, height: int) -> LabError:
    return LabError("hub_picture_too_large",
                    f"The picture is {width:,} by {height:,} pixels; the lab takes at most 4,096 pixels a side "
                    "and 16,777,216 pixels in all.",
                    "Make the picture smaller, then run again.", status=422)


def unsupported_platform() -> LabError:
    # In the lab's Docker container step 4's script cannot run either (no uv, no files).
    works = ("The card, code and kinds steps work here; step 4's script runs on a Mac with Apple silicon or a Linux "
             "computer outside the lab's Docker container." if assets.downloads_off()
             else "The card, code and script steps work here; step 4's commands can run CLIPSeg without the lab.")
    return LabError("unsupported_platform",
                    "Running the model needs macOS's sandbox-exec, which this computer does not have.",
                    works, status=409)


def environment_missing(python: Path) -> LabError:
    return LabError("hub_environment_missing",
                    "The lesson's optional environment is not installed.",
                    "In Terminal, from the lab's folder: cd examples/hub_models && uv sync --locked --python 3.13 "
                    f"(or set {catalogue.ENVIRONMENT_VARIABLE} to its Python). Then reload this page.",
                    status=409)


def memory_low(available: int, needed: int) -> LabError:
    # Tenths of a GiB, the available memory rounded down so it never reads as the limit
    # it is below (3.46 GiB is "3.4", not "3.5" beside a limit of 3.5 GiB).
    return LabError("hub_memory_low",
                    f"This computer has {available * 10 // GIB / 10:.1f} GiB of memory available; a run needs at "
                    f"least {needed / GIB:.1f} GiB.",
                    "Close other programs, then run again.", status=409)


def model_refusal(state: str) -> LabError | None:
    if state == "ready":
        return None
    if state in ("downloading", "verifying"):
        return LabError("hub_model_downloading", "CLIPSeg's files are still being downloaded or checked.",
                        "Wait for the download on the card step to finish, then run again.", status=409)
    if state == "changed":
        return LabError("hub_model_files_changed", "The model files changed after they were checked.",
                        "Remove the model in Storage and download it again from the card step.", status=409)
    return LabError("hub_model_not_downloaded", "CLIPSeg's files are not downloaded yet.",
                    "Download CLIPSeg from the card step first.", status=409)


def already_running() -> LabError:
    return LabError("hub_run_running", "A run of this lesson is already running.",
                    "Wait for it to finish, or stop it, then run again.", status=409)


def slot_busy(worker, *, closing: bool = False) -> LabError:
    """The locked lease refusal (`training_busy`) does not name its holder; say what the lab
    can tell from `worker.work_status()`, and no more. `closing`: the lesson's own runs are
    already closed (the lab's shutdown closes them before the worker)."""
    active, queued, _ = worker.work_status()
    if closing or getattr(worker, "_closing", False):
        message = "The lab is stopping, so it starts no new model work."
    elif active is not None:
        message = "A training run is using the model slot."
    elif queued:
        message = "Training runs are waiting for the model slot, and they go first."
    else:
        message = "Another model job is using the model slot."
    return LabError("training_busy", message,
                    "Wait for that work to finish, then run again. A run here does not wait in a queue.", status=409)


def absent() -> LabError:
    return LabError("hub_run_absent", "There is no run yet.", "Run the model from step 3.", status=404)


def unknown_run() -> LabError:
    return LabError("hub_run_unknown", "That run is not the latest one.", "Reload the page.", status=404)


def interrupted() -> dict:
    return {"code": "hub_run_interrupted", "message": "The lab stopped before this run finished.",
            "hint": "Run again."}


def slot_held() -> dict:
    return {"code": "hub_run_slot_held",
            "message": "The model process ended, but the lab could not confirm that the model slot was free, "
                       "so it held the slot until it restarted. Nothing is running now.",
            "hint": "Clear this run, or run again."}


# Before a restart (lab-4dn): the child's exit was confirmed, but the lease refused to give
# the slot back, so this lab holds it until it restarts. Not offered Clear: the slot is still
# held, and clearing would take away the only account of why while nothing new can start.
SLOT_STILL_HELD_HINT = "Restart the lab to free the slot."


def slot_still_held() -> dict:
    return {"code": "hub_run_slot_still_held",
            "message": "The model process ended, but the lab could not confirm that the model slot was free, "
                       "so it is holding the slot. Nothing is running.",
            "hint": SLOT_STILL_HELD_HINT}


def slot_still_held_refusal() -> LabError:
    """A new run asked for while the slot is held after a confirmed exit."""
    return LabError("hub_run_slot_still_held",
                    "The model process of the last run ended, but the lab could not confirm that the model slot "
                    "was free, so it is holding the slot. Nothing is running.", SLOT_STILL_HELD_HINT, status=409)


def still_ending() -> dict:
    return {"code": "hub_run_still_ending",
            "message": "An earlier Hub run may still be ending: its model process was not confirmed to have ended.",
            "hint": "It ends itself within its time limit. Run again after that; if this stays, restart the computer."}


# ------------------------------------------------------------------ the request


@dataclass(frozen=True)
class RunRequest:
    phrases: tuple[str, ...]
    picture: str  # "own" or "example"
    operation_id: str


def _bad_character(text: str) -> bool:
    return any(unicodedata.category(ch) in ("Cc", "Cs") for ch in text)


def parse_request(value: str | None) -> RunRequest:
    """The `X-Hub-Lesson-Request` header, strictly. Messages never repeat a phrase."""
    if value is None:
        raise _invalid(f"The request has no {HEADER} header.")
    if len(value) > MAX_HEADER_BYTES or not value.isascii():
        raise _invalid(f"The {HEADER} header must be ASCII JSON of at most 4,096 bytes.")
    try:
        body = json.loads(value)
    except (ValueError, RecursionError):
        raise _invalid(f"The {HEADER} header is not JSON.") from None
    if not isinstance(body, dict) or set(body) != {"phrases", "picture", "operation_id"}:
        raise _invalid(f"The {HEADER} header needs exactly phrases, picture and operation_id.")
    if body["picture"] not in ("own", "example"):
        raise _invalid("picture must be own or example.")
    try:
        operation = str(uuid.UUID(body["operation_id"])) if isinstance(body["operation_id"], str) else None
    except ValueError:
        operation = None
    if operation is None:
        raise _invalid("operation_id must be a UUID.")
    phrases = body["phrases"]
    if not isinstance(phrases, list) or not 1 <= len(phrases) <= MAX_PHRASES:
        raise _phrases_invalid("Give one to four phrases.")
    for phrase in phrases:
        if (not isinstance(phrase, str) or not 1 <= len(phrase) <= MAX_PHRASE_CHARACTERS
                or not phrase.strip() or _bad_character(phrase)):
            raise _phrases_invalid("Each phrase must be 1 to 60 characters of text.")
    return RunRequest(tuple(phrases), body["picture"], operation)


def check_picture(data: bytes, content_type: str | None) -> tuple[str, int, int]:
    """The picture's kind and size from its header; its declared type must match its bytes."""
    if len(data) > MAX_PICTURE_BYTES:
        raise too_many_bytes()
    kind, width, height = picture_header(data)
    if content_type is not None and content_type != CONTENT_TYPES[kind]:
        raise unreadable()
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise too_large(width, height)
    return kind, width, height


# ------------------------------------------------------------------ one run


@dataclass
class Run:
    id: str
    request: RunRequest
    picture_type: str
    width: int
    height: int
    state: str = "running"
    stage: str | None = "check_model_files"
    stages: list[dict[str, Any]] = field(default_factory=list)
    error: dict | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    reply: dict | None = None
    peak_rss_bytes: int | None = None
    rss_sample_count: int | None = None
    seconds: float | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    admitted: threading.Event = field(default_factory=threading.Event)
    refusal: LabError | None = None
    thread: threading.Thread | None = None
    lease: Any = None

    def summary(self) -> dict:
        return {"id": self.id, "state": self.state, "stage": self.stage,
                "stages": [dict(s) for s in self.stages], "error": self.error}

    def record(self) -> dict:
        return {**self.summary(), "picture": self.request.picture, "phrases": list(self.request.phrases),
                "picture_type": self.picture_type, "picture_width": self.width, "picture_height": self.height,
                "started_at": self.started_at, "finished_at": self.finished_at, "reply": self.reply,
                "peak_rss_bytes": self.peak_rss_bytes, "rss_sample_count": self.rss_sample_count,
                "seconds": self.seconds}

    @classmethod
    def from_record(cls, value: dict) -> "Run | None":
        try:
            run = cls(id=value["id"], request=RunRequest(tuple(value["phrases"]), value["picture"], ""),
                      picture_type=value["picture_type"], width=value["picture_width"],
                      height=value["picture_height"], state=value["state"], stage=value["stage"],
                      stages=list(value["stages"]), error=value["error"], started_at=value["started_at"],
                      finished_at=value["finished_at"], reply=value["reply"], peak_rss_bytes=value["peak_rss_bytes"],
                      rss_sample_count=value["rss_sample_count"], seconds=value["seconds"])
        except (KeyError, TypeError):
            return None
        if not jobs.JOB_NAME.fullmatch(str(run.id)) or run.picture_type not in CONTENT_TYPES:
            return None
        return run


def _lab_error(error: LabError) -> dict:
    return {"code": error.code, "message": error.message, "hint": error.hint}


class HubRuns:
    """The lesson's runs: one at a time, the latest kept. `app.state.hub_runs`.

    `stand_in` (tests only, a constructor argument and never an environment variable)
    runs a stand-in child script without the sandbox; the lab passes none, so the hub
    environment's Python runs `child.py` under `sandbox-exec`."""

    def __init__(self, data_dir: Path, worker, bus=None, *, stand_in: Launch | None = None, limits: Limits = LIMITS,
                 lock_path: Path = jobs.NATIVE_LOCK,
                 model_state: Callable[[], str] | None = None,
                 verify_model: Callable[[Path, Callable[[], None]], Path] = assets.verify_model_folder,
                 verify_example: Callable[[Path], Path] = assets.verify_picture,
                 available_memory: Callable[[], int] = lambda: psutil.virtual_memory().available) -> None:
        self.data_dir, self.worker, self.bus = data_dir, worker, bus
        self.stand_in, self.limits, self.lock_path = stand_in, limits, lock_path
        self.model_state = model_state or (lambda: assets.files_state(data_dir, "model"))
        self.verify_model, self.verify_example = verify_model, verify_example
        self.available_memory = available_memory
        self._lock = threading.Lock()
        self._current: Run | None = None
        self._starting = False
        self._closed = False
        self._notice: dict | None = None  # an earlier run's folder kept by the sweep
        self._kept_flocks: list[int] = []  # flocks kept for a teardown that was not confirmed
        self._sweep()

    # -- start-up

    def _sweep(self) -> None:
        latest, unsettled = jobs.sweep(self.data_dir, self.lock_path)
        if unsettled:
            newest = max(unsettled, key=lambda job: os.lstat(job).st_mtime)
            run = self._load(newest)
            if run is None:
                return
            run.state, run.stage, run.error = "teardown_unconfirmed", None, still_ending()
            self._current = run
            return
        if latest is None:
            return
        run = self._load(latest)
        if run is None:
            jobs.remove(latest)
            return
        if run.state == "running":  # the lab stopped mid-run; the child's exit was confirmed or never started
            run.state, run.stage, run.error, run.reply = "stopped", None, interrupted(), None
            self._save(run)
        elif run.state == "teardown_unconfirmed" and jobs.settled(latest):
            # Settled: the child's exit was confirmed (or none started), and only the lease
            # refused to give the slot back. That lease ended with the earlier lab (lab-26g).
            # A folder whose exit was not confirmed is never `latest`: the sweep keeps it as
            # unsettled while its flock is held, and removes it otherwise.
            run.state, run.stage, run.error, run.reply = "failed", None, slot_held(), None
            self._save(run)
        self._current = run

    def _load(self, job: Path) -> Run | None:
        value = jobs.read_json(job / jobs.STATE, jobs.MAX_STATE_BYTES)
        run = Run.from_record(value) if value is not None else None
        return run if run is not None and run.id == job.name else None

    def _save(self, run: Run) -> None:
        job = jobs.job_dir(self.data_dir, run.id)
        if job.is_dir():
            jobs.write_json(job / jobs.STATE, run.record())

    def _publish(self, event: dict) -> None:
        if self.bus is not None:
            try:
                self.bus.publish(event)
            except Exception:  # noqa: BLE001: a closed bus must not end the run
                log.debug("hub_lesson event not delivered")

    def _changed(self, run: Run) -> None:
        self._save(run)
        self._publish({"type": "hub_lesson.run", "run": run.summary()})

    def _stage(self, run: Run, name: str, seconds: float | None) -> None:
        run.stage = name
        if seconds is not None:
            run.stages.append({"name": name, "seconds": seconds})
            self._publish({"type": "hub_lesson.stage", "run_id": run.id, "stage": name, "seconds": seconds})
        self._changed(run)

    # -- what the page reads

    def busy(self) -> bool:
        with self._lock:
            run = self._current
            return self._starting or bool(self._kept_flocks) or (
                run is not None and (run.state == "running" or (run.thread is not None and run.thread.is_alive())))

    def summary(self) -> dict | None:
        with self._lock:
            return self._current.summary() if self._current is not None else None

    def latest(self) -> dict:
        with self._lock:
            run = self._current
        if run is None:
            raise absent()
        result = {**run.summary(), "picture": run.request.picture, "phrases": list(run.request.phrases),
                  "picture_type": run.picture_type, "picture_width": run.width, "picture_height": run.height,
                  "started_at": run.started_at, "finished_at": run.finished_at,
                  "reply": None, "maps": None, "peak_rss_bytes": run.peak_rss_bytes,
                  "rss_sample_count": run.rss_sample_count, "sample_interval_ms": round(self.limits.watch_seconds * 1000),
                  "seconds": run.seconds, "device": "cpu",
                  "model_revision": catalogue.manifest().models[catalogue.CLIPSEG].revision,
                  "limits": {"deadline_seconds": self.limits.deadline_seconds,
                             "rss_backstop_bytes": self.limits.rss_backstop_bytes}}
        if run.state == "finished" and run.reply is not None:
            maps = self._read(jobs.job_dir(self.data_dir, run.id) / "output" / "maps.f32", self.limits.maps_bytes)
            if maps is not None:
                result["reply"], result["maps"] = run.reply, base64.b64encode(maps).decode("ascii")
        return result

    def picture(self) -> tuple[bytes, str]:
        with self._lock:
            run = self._current
        if run is None or run.error == still_ending():
            raise absent()
        data = self._read(jobs.job_dir(self.data_dir, run.id) / "input" / "picture", MAX_PICTURE_BYTES)
        if data is None:
            raise absent()
        kind, _, _ = picture_header(data)
        return data, CONTENT_TYPES[kind]

    @staticmethod
    def _read(path: Path, limit: int) -> bytes | None:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return None
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode) or os.fstat(fd).st_size > limit:
                return None
            with os.fdopen(os.dup(fd), "rb") as handle:
                return handle.read(limit + 1)
        finally:
            os.close(fd)

    # -- start

    def _launch(self) -> Launch:
        if self.stand_in is not None:
            return self.stand_in
        if not catalogue.SANDBOX_EXEC.is_file():
            raise unsupported_platform()
        python = catalogue.hub_models_python()
        if not python.is_absolute():
            raise catalogue.relative_python(python)
        if not python.is_file():
            raise environment_missing(python)
        return Launch(python=python)

    def start(self, request: RunRequest, body: bytes, content_type: str | None) -> dict:
        """Check everything that can be checked first, then take the slot or refuse at once."""
        launch = self._launch()
        refusal = model_refusal(self.model_state())
        if refusal is not None:
            raise refusal
        if request.picture == "example":
            if body:
                raise _invalid("The example picture is the lab's own: send no body with it.")
            picture = self._read(self.verify_example(self.data_dir), MAX_PICTURE_BYTES)
            if picture is None:
                raise assets._picture_changed()
            kind, width, height = check_picture(picture, None)
        else:
            picture = body
            kind, width, height = check_picture(picture, content_type)
        with self._lock:
            if self._closed:
                raise slot_busy(self.worker, closing=True)
            current = self._current
            # A run whose thread is still giving the slot back counts as running.
            if self._starting or (current is not None and (
                    current.state == "running" or (current.thread is not None and current.thread.is_alive()))):
                raise already_running()
            if self._kept_flocks:
                if current is not None and current.error == slot_still_held():
                    raise slot_still_held_refusal()
                raise run_error("hub_run_teardown_unconfirmed")
            self._starting = True
        try:
            # A folder the start-up sweep kept because an earlier lab's child still held the
            # flock blocks every native job through the locked prior-job guard. Sweep again
            # now: once that child has ended, its folder goes (lab-6vp). No run of this lab
            # is running or starting here, so no folder of a live child of its own is touched.
            with self._lock:
                if jobs.any_unsettled(self.data_dir):
                    self._current = None
                    self._sweep()
            available = self.available_memory()
            if available < self.limits.minimum_available_bytes:
                raise memory_low(available, self.limits.minimum_available_bytes)
            run = Run(id=uuid.uuid4().hex, request=request, picture_type=kind, width=width, height=height)
            thread = threading.Thread(target=self._run, args=(run, launch, picture),
                                      name=f"hub-lesson-run-{run.id[:8]}", daemon=True)
            run.thread = thread
            thread.start()
            run.admitted.wait()
            if run.refusal is not None:
                thread.join(STOP_WAIT_SECONDS)
                raise run.refusal
            with self._lock:
                return run.summary()
        finally:
            with self._lock:
                self._starting = False

    def _check_stop(self, run: Run) -> None:
        if run.stop.is_set() or (run.lease is not None and run.lease.cancelled.is_set()):
            raise InterruptedError("stopped")

    def _should_stop(self, run: Run):
        if run.lease is not None and run.lease.cancelled.is_set():
            return "lab_stopping"
        return "stop" if run.stop.is_set() else None

    def _run(self, run: Run, launch: Launch, picture: bytes) -> None:
        try:
            with self.worker.auxiliary_operation(f"hub-lesson-{run.request.operation_id}",
                                                 lambda: run.stop.is_set()) as lease:
                run.lease = lease
                self._admitted(run, lease, launch, picture)
        except LabError as error:
            if not run.admitted.is_set():
                run.refusal = slot_busy(self.worker) if error.code == "training_busy" else error
            else:
                log.error("hub_lesson.run ended with %s", error.code)
        except RuntimeError as error:
            # The locked release() refuses an unconfirmed teardown: that keeps the slot held.
            log.error("hub_lesson.run kept the model slot: %s", type(error).__name__)
            if not run.admitted.is_set():
                run.refusal = run_error("hub_run_failed")
        except Exception as error:  # noqa: BLE001
            log.error("hub_lesson.run failed: %s", type(error).__name__)
            if not run.admitted.is_set():
                run.refusal = run_error("hub_run_failed")
        finally:
            run.admitted.set()

    def _admitted(self, run: Run, lease, launch: Launch, picture: bytes) -> None:
        """With the lease held: take the flock, run, then confirm the teardown and give the
        flock back, or keep both when the child's end cannot be confirmed. Raises only
        before admission (the flock is held elsewhere)."""
        try:
            lock_fd = jobs.take_flock(self.lock_path)
        except BaseException:
            lease.confirm_teardown()  # nothing was started
            raise
        with self._lock:
            self._current = run
        run.admitted.set()
        outcome = None
        try:
            # The slot and the flock are held: no earlier child can be using a folder.
            jobs.clear_others(self.data_dir, run.id)
            job = jobs.make_job(self.data_dir, run.id)
            jobs.write_private(job / "input" / "picture", picture)
            jobs.write_private(job / "request.json", json.dumps(
                {"picture": run.request.picture, "phrases": list(run.request.phrases)}).encode("utf-8"))
            self._changed(run)
            started = time.monotonic()
            model_dir = self.verify_model(self.data_dir, lambda: self._check_stop(run))
            self._stage(run, "check_model_files", time.monotonic() - started)
            child = ChildRun(job=job, model_dir=model_dir, phrases=list(run.request.phrases), launch=launch,
                             limits=self.limits, lock_fd=lock_fd, should_stop=lambda: self._should_stop(run),
                             on_stage=lambda name, seconds: self._stage(run, name, seconds))
            outcome = child.run(lease, job / "input" / "picture")
        except InterruptedError:
            run.state = "stopped"
        except LabError as error:
            run.state, run.error = "failed", _lab_error(error)
        except Exception as error:  # noqa: BLE001: the reason's type is logged, nothing of the request
            log.error("hub_lesson.run failed: %s", type(error).__name__)
            run.state, run.error = "failed", _lab_error(run_error("hub_run_failed"))
        if outcome is not None:
            run.state = outcome.state
            run.error = _lab_error(outcome.error) if outcome.error is not None else None
            run.reply = outcome.reply
            run.peak_rss_bytes, run.rss_sample_count = outcome.peak_rss_bytes, outcome.rss_sample_count
            run.seconds = outcome.seconds
        if run.state == "stopped":
            run.error = None
        confirmed = False
        if run.state != "teardown_unconfirmed":
            try:
                lease.confirm_teardown()
                confirmed = True
            except RuntimeError:
                # The child's exit was confirmed (or none started): only the lease refused (lab-4dn).
                run.state, run.error = "teardown_unconfirmed", slot_still_held()
        run.stage, run.finished_at = None, time.time()
        if confirmed:
            os.close(lock_fd)
        else:
            # Kept open: the slot stays held (the locked release() refuses) and so does the flock.
            with self._lock:
                self._kept_flocks.append(lock_fd)
            log.error("hub_lesson.run teardown unconfirmed; the model slot and flock stay held")
        try:
            self._changed(run)
        except Exception as error:  # noqa: BLE001
            log.error("hub_lesson.run state not saved: %s", type(error).__name__)

    # -- stop, clear, close

    def stop(self, run_id: str) -> dict:
        with self._lock:
            run = self._current
        if run is None or run.id != run_id:
            raise unknown_run()
        run.stop.set()
        if run.thread is not None and run.thread is not threading.current_thread():
            run.thread.join(STOP_WAIT_SECONDS)
        with self._lock:
            return run.summary()

    def clear(self, run_id: str) -> dict:
        with self._lock:
            run = self._current
            if run is None or run.id != run_id:
                raise unknown_run()
            if run.error == slot_still_held() and not (run.thread is not None and run.thread.is_alive()):
                raise LabError("hub_run_not_clearable", "This run cannot be cleared while the lab holds its model slot.",
                               SLOT_STILL_HELD_HINT, status=409)
            if run.state in ("running", "teardown_unconfirmed") or (run.thread is not None and run.thread.is_alive()):
                raise LabError("hub_run_not_clearable",
                               "This run cannot be cleared while its model process may still be running.",
                               "Stop it first; if its end was not confirmed, restart the lab.", status=409)
            self._current = None
        jobs.remove(jobs.job_dir(self.data_dir, run_id))
        self._publish({"type": "hub_lesson.run", "run": None})
        return {"id": run_id, "cleared": True}

    def close(self, timeout: float = STOP_WAIT_SECONDS) -> None:
        """At shutdown: stop a running run and wait for its teardown."""
        with self._lock:
            self._closed = True
            run = self._current
        if run is None:
            return
        run.stop.set()
        if run.thread is not None:
            run.thread.join(timeout)
            if run.thread.is_alive():
                raise RuntimeError("Hub lesson run is still stopping")


def latest_summary(state) -> dict | None:
    """The status route's `latest_run`: the latest run's summary, or None."""
    runs = getattr(state, "hub_runs", None)
    return runs.summary() if runs is not None else None


def _service(request: Request) -> HubRuns:
    return request.app.state.hub_runs


async def _body(request: Request, limit: int) -> bytes:
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 9:
            raise _invalid("Content-Length is not a number.")
        if int(length) > limit:
            raise too_many_bytes()
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > limit:
            raise too_many_bytes()
        data.extend(block)
    return bytes(data)


@router.post("/runs")
async def start_run(request: Request) -> dict:
    run_request = parse_request(request.headers.get(HEADER))
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower() or None
    if run_request.picture == "own" and content_type not in CONTENT_TYPES.values():
        raise unreadable()
    body = await _body(request, MAX_PICTURE_BYTES)
    return await run_in_threadpool(_service(request).start, run_request, body, content_type)


@router.get("/runs/latest")
def latest_run(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return _service(request).latest()


@router.get("/runs/latest/picture")
def latest_picture(request: Request) -> Response:
    data, content_type = _service(request).picture()
    return Response(data, media_type=content_type,
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.post("/runs/{run_id}/stop")
async def stop_run(request: Request, run_id: str) -> dict:
    return await run_in_threadpool(_service(request).stop, run_id)


@router.delete("/runs/{run_id}")
def clear_run(request: Request, run_id: str) -> dict:
    return _service(request).clear(run_id)

