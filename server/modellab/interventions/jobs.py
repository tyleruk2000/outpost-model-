"""One patching map at a time in the background, with its progress, Stop, a time limit and Save.

The app makes one `InterventionJobs` (`app.state.interventions`) and stops it at shutdown.
`start` takes the microscope's one saved-state slot (`checkpoint.evaluation_admission`)
before it returns, so a second map, or another saved-model reading, is refused at once
with `model_state_busy` while this one runs; the worker thread holds the slot until it
leaves the reader, on every path. It does not take the lab's training model slot
(`training/auxiliary.py`), as the edge bench does not: it reads one save into memory and
writes nothing a run reads.

What a stop can do: a Python thread cannot be killed, so Stop and the time limit take
effect at the next `check_stop`, which runs before every batch and as a pre-hook on every
block inside a pass (`hooks.py`). Every hook is on the disposable model the reader built
for this job and is removed on the way out, and that model is dropped with the job.

A finished map is held in memory for `READY_TTL` seconds, or until a newer job starts, so
the person can save it; it is saved only on request (the design's decision 8). A stopped,
failed or timed-out job keeps nothing. The job lives in this process only: after a restart
of the lab its ticket is unknown (`intervention_job_not_found`), and the page says to patch
again. A saved map survives.

`run_now` answers the pair checks and the corrupted-prompt search synchronously, through
the same slot, within the microscope's 15-second limit for one prompt reading.
"""

import json
import logging
import os
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic

import torch

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.model_prompt_provider import DEADLINE_SECONDS as CHECK_DEADLINE_SECONDS
from modellab.interventions import copying
from modellab.interventions import job as calculation_module
from modellab.interventions import records
from modellab.interventions.job import InterventionCalculation, InterventionRequest

logger = logging.getLogger("modellab")

# The longest map the lesson's limits allow, measured on 28 December 2026 on the owner's
# Mac (12 cores, CPU, another project loading it: load average 36 to 48 over the runs):
# Medium (6 layers, 6 heads, 288 wide), vocabulary 2,048, 32 positions, so 1,870 runs and
# 399,275 million multiply-adds of the 400,000 million allowed, read from its 76.3 MiB
# full checkpoint (a one-update run, so its pair was let through the checks for the
# timing; the passes are the same). Five maps each, the whole job: with the server's
# default of 6 threads (half the cores) 18.3, 11.5, 13.4, 11.1 and 10.6 s; with 1 thread
# 5.1 to 5.8 s. The limit is four times the slowest of five (the design's rule), 73 s,
# rounded up to 75.
DEADLINE_SECONDS = 75.0
# "Average over 50 pairs" on a copying-task run: MEASURED BELOW (phase 4).
AVERAGE_DEADLINE_SECONDS = 240.0
READY_TTL = 120.0  # seconds a finished map is held for Save (as the microscope's projections)

RUNNING, STOPPING = "running", "stopping"
READY, SAVED = "ready", "saved"
STOPPED, FAILED, TIMED_OUT = "stopped", "failed", "timed_out"


class _Stopped(Exception):
    """The person pressed Stop (or a reset or shutdown stopped the job)."""


class _TimedOut(Exception):
    """The job passed its time limit."""


def _busy() -> LabError:
    return LabError("intervention_busy", "A patching map is already running in this lab.",
                    "Wait for it to finish, or stop it, then try again.", status=409)


def _check_running() -> LabError:
    return LabError("intervention_busy", "A pair check is running in this lab, and it holds the saved model until it ends.",
                    "Wait for the check to finish, then patch.", status=409)


def _not_found() -> LabError:
    return LabError("intervention_job_not_found",
                    "This patching job is not kept here. A finished map is kept for "
                    f"{int(READY_TTL // 60)} minutes, or until a newer job starts, and no job survives a restart "
                    "of the lab.", "Patch again.", status=404)


def _closed() -> LabError:
    return LabError("intervention_unavailable", "The lab is stopping, so no patching map can start.",
                    "Start the lab again, then patch.", status=503)


def _failed() -> LabError:
    return LabError("intervention_failed", "The patching map could not be finished.",
                    "Try again with the same save, or choose another saved step.", status=503)


def _shape(data_dir: Path, run_id: str):
    """The run's model shape from its settings and tokeniser, and whether it needs the
    privacy confirmation; (None, True) when either cannot be read here (the reader then
    refuses with its own words)."""
    from modellab.edge import bench
    from modellab.training.runs import RunStore

    try:
        run = RunStore(data_dir).get(run_id, measure=False, recover_placed=False)
    except (LabError, OSError, ValueError):
        return None, True
    try:
        config = bench.run_config(data_dir, run) if run.kind == "gpt" else None
    except (LabError, KeyError, TypeError, ValueError):
        config = None
    return config, bench.is_private(run)


def _admissible(data_dir: Path, request: InterventionRequest):
    """Refuse, before the slot is taken, a run whose weights the reader cannot hold or a
    private run without the person's confirmation; return the run's shape and privacy."""
    config, private = _shape(data_dir, request.run_id)
    if config is not None and (refused := calculation_module.too_large_for_weights(config)) is not None:
        raise refused
    if private and config is not None and not request.confirm_private:
        raise LabError("private_training_data", "This run was trained on private data.",
                       "Confirm that you want to patch this private model.", status=403)
    return config, private


def explain(error: Exception, config) -> LabError:
    """The words a person sees for a failure: the lesson's own for its size limits, the
    reader's for everything it refuses, and a plain failure for anything else (a native
    exception's text can quote a file or a prompt)."""
    if isinstance(error, LabError):
        if error.code == "checkpoint_revision_unavailable" and getattr(error, "file_bytes", None) is not None:
            return calculation_module.too_large_for_archive(config, error.file_bytes, error.limit_bytes)
        if error.code == "checkpoint_too_large" and config is not None:
            return calculation_module.too_large_for_weights(config) or error
        if error.code == "checkpoint_changed":
            # The reader checks the file again after the calculation; its own words speak of
            # "the comparison", which this lesson is not.
            return LabError("checkpoint_changed", "The saved step changed or was deleted while it was being "
                            "read, so nothing was kept.", "Choose a saved step again, then patch.", status=409)
        return error
    logger.error("A patching map failed", exc_info=error)
    return _failed()


@dataclass
class _Job:
    request: InterventionRequest
    ticket: str
    private: bool
    config: object
    started: float
    deadline: float
    stop: threading.Event = field(default_factory=threading.Event)
    worker: threading.Thread | None = None
    state: str = RUNNING
    stage: str = "opening the saved step"
    done: int = 0
    total: int | None = None
    ended: float | None = None
    result: dict | None = None
    error: LabError | None = None
    record: dict | None = None
    training_at_start: bool | None = False
    load_at_end: float | None = None  # the load average when the time limit stopped the job
    cores: int | None = None
    # The time limit as given. `deadline - started` is not it: adding a limit to a clock
    # reading and taking the reading away again can lose the last digit (74.99999999999994).
    limit: float = 0.0


class InterventionJobs:
    """The most recent patching job of this lab: running, ready to save, saved, stopped or failed."""

    def __init__(self, data_dir, *, deadline: float = DEADLINE_SECONDS, average_deadline: float = AVERAGE_DEADLINE_SECONDS,
                 ttl: float = READY_TTL,
                 check_deadline: float = CHECK_DEADLINE_SECONDS, clock=monotonic, training=None):
        """`training()` says whether a training run is working now: recorded beside a map,
        not refused (the map reads one save into memory and writes nothing a run reads)."""
        self.data_dir = Path(data_dir)
        self.deadline = deadline
        self.average_deadline = average_deadline
        self.ttl = ttl
        self.check_deadline = check_deadline
        self.clock = clock
        self.training = training or (lambda: False)
        self._host = catalogue_owner.current()
        self._lock = threading.Lock()
        self._job: _Job | None = None
        self._checking = 0
        self._closed = False
        self._last: dict | None = None  # the last finished map's timing, for the next estimate
        self._saving = threading.Lock()  # one save at a time, so a double press writes one record

    @property
    def occupied(self) -> bool:
        """True while a map's worker or a synchronous check holds (or is about to hold) the slot."""
        with self._lock:
            return self._checking > 0 or (self._job is not None and self._job.worker is not None)

    # ------------------------------------------------------------------ the map job

    def start(self, request: InterventionRequest) -> dict:
        """Take the saved-state slot and start one map in the background; return its status with the ticket."""
        if request.mode not in ("patch", "average"):
            raise LabError("intervention_bad_request", "A background job draws the maps (mode patch) or averages "
                           "them over written pairs (mode average).", "Check a pair with the check route.",
                           status=422)
        config, private = _admissible(self.data_dir, request)
        if request.mode == "average":
            found = self.copying(request.run_id)
            if found is None:
                raise LabError("intervention_not_copying", "This run was not trained on the lab's copying text, so "
                               "the lab's written pairs mean nothing to it.", "Make the copying dataset in section 8, "
                               "train a run on it, then average over that run.", status=409)
            request = replace(request, copying=found)
        elif (found := self.copying(request.run_id)) is not None:
            # A map on a copying-task run draws the probe beside it when the pair is of the
            # written pairs' shape (`job.InterventionCalculation._probe_plan`).
            request = replace(request, copying=found)
        with self._lock:
            if self._closed:
                raise _closed()
            if self._job is not None and self._job.worker is not None:
                raise _busy()
            if self._checking:
                raise _check_running()
            training = self._training()  # before the slot is taken: nothing between taking and the thread may raise
            with ExitStack() as entering:
                observe = entering.enter_context(checkpoint.evaluation_admission())
                lease = entering.pop_all()
            prior = self._job
            try:
                now = self.clock()
                # The probe beside a map of a written-shape pair on a copying-task run trains as the
                # average's does, so such a map takes the average's limit. This is the guess from the
                # pair's text; `_planned` sets the limit from the plan once the run's tokeniser is read.
                probed = request.copying is not None and copying.written_shape(request.clean, request.corrupted)
                limit = self.average_deadline if request.mode == "average" or probed else self.deadline
                job = _Job(request, token_urlsafe(24), private, config, now, now + limit,
                           training_at_start=training, limit=limit)
                calculation = InterventionCalculation(request, progress=lambda done, total, stage:
                                                      self._progress(job, done, total, stage),
                                                      planned=lambda probe: self._planned(job, probe))
                worker = threading.Thread(target=self._run, args=(job, calculation, observe, lease),
                                          name="interventions-map", daemon=True)
                job.worker = worker
                self._job = job
                catalogue_owner.start_thread(worker, host=self._host or catalogue_owner.current())
            except BaseException:
                # The thread did not start, so the slot is released here, not by the thread.
                self._job = prior
                lease.close()
                raise
            if prior is not None:
                prior.result = None  # a newer job replaces a finished map that was not saved
            return self._status(job)

    def copying(self, run_id: str) -> dict | None:
        """The copying form and seed a run was trained on (`copying.provenance`), or None."""
        from modellab.training.runs import RunStore

        try:
            run = RunStore(self.data_dir).get(run_id, measure=False, recover_placed=False)
        except (LabError, OSError, ValueError):
            return None
        return copying.provenance(run.config) if run.kind == "gpt" else None

    def _training(self) -> bool | None:
        """Whether a training run is working now; None when that cannot be read (it is only recorded)."""
        try:
            return bool(self.training())
        except Exception:
            logger.warning("A patching map could not read whether a run is training", exc_info=True)
            return None

    def _check_stop(self, job: _Job) -> None:
        if job.stop.is_set():
            raise _Stopped
        if self.clock() >= job.deadline:
            raise _TimedOut

    def _planned(self, job: _Job, probe: bool) -> None:
        """A map's time limit from its plan: the average's when the probe is drawn beside it, else the map's."""
        limit = self.average_deadline if probe else self.deadline
        with self._lock:
            job.limit, job.deadline = limit, job.started + limit

    def _progress(self, job: _Job, done: int, total: int, stage: str) -> None:
        with self._lock:
            job.done, job.total, job.stage = done, total, stage

    def _run(self, job: _Job, calculation: InterventionCalculation, observe, lease: ExitStack) -> None:
        raw = error = result = None
        state = FAILED  # until the work below says otherwise, so no path leaves the job running
        try:
            try:
                with lease:
                    self._check_stop(job)
                    raw = calculation_module.run_admitted(observe, self.data_dir, calculation,
                                                          lambda: self._check_stop(job))
                state = READY
            except _Stopped:
                state = STOPPED
            except _TimedOut:
                state = TIMED_OUT
                job.load_at_end, job.cores = os.getloadavg()[0], os.cpu_count()
            except Exception as failure:  # every failure is reported; the slot is already released
                state, error = FAILED, explain(failure, job.config)
            # The slot is free here: `with lease` has exited on every path.
            if raw is not None:
                try:
                    result = json.loads(raw)
                    if "conditions" in result:
                        result["conditions"]["training_running"] = {"at_start": job.training_at_start,
                                                                    "at_end": self._training()}
                except Exception as failure:
                    state, error, result = FAILED, explain(failure, job.config), None
        finally:
            # On every path, even one that raised past the handlers above: the job ends and
            # no longer counts as holding the slot, so the lab is never left busy.
            with self._lock:
                job.worker, job.ended = None, self.clock()
                if job.stop.is_set() and state == READY:
                    state, result = STOPPED, None  # stopped after the last check: nothing is kept
                if state == FAILED and error is None:
                    error = _failed()
                # A refused pair is ready too: its checks are the result, and there is no map to save.
                job.state, job.error, job.result = state, error, result
                if state == READY and result is not None and "conditions" in result and "maps" in result:
                    # The map's own time, without the probe's, so the next estimate scales the patched runs only.
                    self._last = {"seconds": result["conditions"]["seconds"]
                                  - result["conditions"].get("probe_seconds", 0.0),
                                  "multiply_adds": result.get("plan", {}).get("multiply_adds"),
                                  "threads": result["conditions"]["threads"]}

    def _matching(self, ticket: str) -> _Job:
        job = self._job
        if self._closed or job is None or not compare_digest(job.ticket.encode(), str(ticket).encode()):
            raise _not_found()
        if job.ended is not None and job.state in (READY, SAVED, STOPPED, FAILED, TIMED_OUT) \
                and self.clock() >= job.ended + self.ttl:
            self._job = None
            raise _not_found()
        return job

    def _status(self, job: _Job) -> dict:
        now = job.ended if job.ended is not None else self.clock()
        status = {"ticket": job.ticket, "state": job.state, "stage": job.stage, "done": job.done,
                  "total": job.total, "elapsed_seconds": now - job.started, "deadline_seconds": job.limit,
                  "holds_saved_state_slot": job.worker is not None}
        if job.ended is not None:
            status["kept_seconds"] = max(0.0, job.ended + self.ttl - self.clock())
        if job.state == TIMED_OUT:
            what = "average" if job.request.mode == "average" else "map"
            message = (f"The {what} passed this lesson's time limit of {job.limit:.0f} seconds after "
                       f"{now - job.started:.1f} seconds, so it stopped. Nothing was kept.")
            average = job.request.mode == "average"
            hint = ("Average again when the computer is less busy, or average a smaller saved model, such as the "
                    "Tiny preset." if average else
                    "Use a shorter pair or a smaller saved model, or patch again when the computer is less busy.")
            if job.load_at_end is not None:
                # The limit was set at four times the slowest map measured at a load of 36 to
                # 48 on 12 cores, so a timed-out map says how busy the computer was.
                status["load_at_end"], status["cores"] = job.load_at_end, job.cores
                message += (f" When it stopped, the computer's load average was {job.load_at_end:.1f}"
                            + (f" on {job.cores} cores." if job.cores else "."))
                if job.cores and job.load_at_end > job.cores:
                    message += (f" That is more work waiting to run than the computer has cores, so the {what} "
                                "shared them with other work.")
                    if not average:
                        hint = ("Patch again when the computer is less busy, or use a shorter pair or a smaller "
                                "saved model.")
            status["error"] = {"code": "intervention_timeout", "message": message, "hint": hint}
        elif job.error is not None:
            status["error"] = {"code": job.error.code, "message": job.error.message, "hint": job.error.hint}
        if job.state in (READY, SAVED) and job.result is not None:
            status["result"] = job.result
        if job.record is not None:
            status["record"] = job.record
        return status

    def status(self, ticket: str) -> dict:
        """The job's state and progress; its result once ready; its saved record once saved."""
        with self._lock:
            return self._status(self._matching(ticket))

    def cancel(self, ticket: str) -> dict:
        """Ask the job to stop at its next check: nothing it made is kept."""
        with self._lock:
            job = self._matching(ticket)
            if job.state == RUNNING:
                job.stop.set()
                job.state = STOPPING
            elif job.state == READY:
                job.stop.set()
                job.state, job.result = STOPPED, None
            return self._status(job)

    def save(self, ticket: str) -> dict:
        """Save the job's finished map as a record (once: saving again returns the same record)."""
        with self._saving:
            return self._save(ticket)

    def _save(self, ticket: str) -> dict:
        with self._lock:
            job = self._matching(ticket)
            if job.state == SAVED and job.record is not None:
                return job.record
            result = job.result
            if job.state != READY or result is None or not result.get("usable") or "maps" not in result:
                raise LabError("intervention_nothing_to_save", "This job has no finished map to save.",
                               "Patch every place, wait for the map, then save it.", status=409)
            private = job.private
        saved = records.save(self.data_dir, result, private=private)
        with self._lock:
            if self._job is job and job.state == READY:
                job.state, job.record = SAVED, saved
        return saved

    # ------------------------------------------------------------------ check and suggest

    def run_now(self, request: InterventionRequest) -> dict:
        """The pair checks (mode check) or the corrupted-prompt search (mode suggest), synchronously."""
        if request.mode not in ("check", "suggest"):
            raise LabError("intervention_bad_request", "Only the check and the search run at once.",
                           "Start a job to draw the maps.", status=422)
        config, _ = _admissible(self.data_dir, request)
        if request.mode == "check" and (found := self.copying(request.run_id)) is not None:
            request = replace(request, copying=found)  # so the plan says whether the probe would be drawn
        with self._lock:
            if self._closed:
                raise _closed()
            if self._job is not None and self._job.worker is not None:
                raise _busy()
            self._checking += 1
        started = self.clock()
        deadline = started + self.check_deadline

        def check_stop():
            if self._closed:
                raise _Stopped
            if self.clock() >= deadline:
                raise _TimedOut

        try:
            raw = calculation_module.run(self.data_dir, InterventionCalculation(request), check_stop)
        except _TimedOut:
            raise LabError("intervention_check_timeout",
                           f"Checking the pair passed its time limit of {self.check_deadline:.0f} seconds.",
                           "Try again when the computer is less busy, or choose a smaller saved model.",
                           status=503) from None
        except _Stopped:
            raise _closed() from None
        except Exception as failure:
            raise explain(failure, config) from None
        finally:
            with self._lock:
                self._checking -= 1
        reply = json.loads(raw)
        if "plan" in reply:
            reply["plan"]["estimate"] = self._estimate(reply["plan"]["multiply_adds"])
        return reply

    def _estimate(self, work: int) -> dict | None:
        """An estimate of a map's time from the last map this lab drew, scaled by its work; None before any."""
        with self._lock:
            last = self._last
        if not last or not last.get("multiply_adds"):
            return None
        return {"seconds": last["seconds"] * work / last["multiply_adds"], "from_seconds": last["seconds"],
                "from_multiply_adds": last["multiply_adds"], "threads": torch.get_num_threads(),
                "load_now": os.getloadavg()[0]}

    # ------------------------------------------------------------------ reset and shutdown

    def revoke_all(self) -> bool:
        """Forget the last job and its unsaved map (a data reset); False while work still holds the slot."""
        with self._lock:
            job = self._job
            if job is not None and job.worker is not None:
                job.stop.set()
                return False
            if self._checking:
                return False
            self._job = None
            self._last = None
            return True

    def shutdown(self, timeout: float = 30.0) -> bool:
        """Stop a running map and wait for its worker to leave the reader."""
        with self._lock:
            self._closed = True
            worker = self._job.worker if self._job is not None else None
            if worker is not None:
                self._job.stop.set()
        if worker is not None:
            worker.join(timeout)
        return not self.occupied

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the running map's worker to end (for tests)."""
        with self._lock:
            worker = self._job.worker if self._job is not None else None
        if worker is not None:
            worker.join(timeout)
