"""Measure one section at a time in the background, with its progress and a way to stop it.

The app makes one service (`app.state.inference`) and stops it at shutdown. A section
refuses to start while another runs, or while `excluded` names other work: the app passes
a speed, size and quality bench running, its Ollama reference reply, and the Model tree
growing (each is a long processor-bound measurement or pass that would change the
other's timings), and those refuse to start while a section runs, through the same shared
`admission` lock, so two cannot start at once. A data reset refuses while a section runs,
and so does deleting a record. A training run or the knowledge-base lab working is not
refused but recorded (`observe`, the overlap flags the edge bench records).

It does not take the lab's one model slot (`training/auxiliary.py`), for the edge
bench's reason: the slot is for jobs whose model process a training run must wait for,
and a section reads the save into memory when it opens it, writes nothing a run reads,
and would hold queued runs back for its minutes. How many records are kept, and their
bytes, are bounded by `store`.
"""

import threading
import time
from pathlib import Path

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.inference import jobs
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import Job


class InferenceService:
    """The most recent section job: running, finished with its record, failed or stopped."""

    def __init__(self, data_dir, *, excluded=None, observe=None, admission=None):
        """Serve the lab in `data_dir`; nothing runs until a section is started.

        `excluded()` returns, as a sentence, other work that would change a section's
        timings, or None; `observe()` returns `{"training": bool, "knowledge": bool}` for the
        record. `admission` is a lock shared with the excluded work's services."""
        self.data_dir = Path(data_dir)
        self.excluded = excluded or (lambda: None)
        self.observe = observe
        self.admission = admission or threading.Lock()
        self._host = catalogue_owner.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.closed = False

    def busy(self) -> bool:
        """True while a section runs."""
        with self.lock:
            return self.worker is not None

    def running(self) -> dict | None:
        """The running section's job ID and section number, or None: a page opened while it
        runs (or opened again after the person went elsewhere) follows it by this ID."""
        with self.lock:
            if self.worker is None or self.job is None:
                return None
            return {"id": self.job.id, "section": self.job.status.get("section")}

    def measuring_run(self) -> str | None:
        """The run whose section is being measured now, or None: deleting it, or its snapshots, waits."""
        with self.lock:
            return self.job.status.get("run_id") if self.worker is not None and self.job is not None else None

    def start(self, body: dict) -> str:
        """Start a section; return the job's ID. Refuses a second at once, and a bad request before starting."""
        jobs.check_body(body)
        with self.admission, self.lock:
            if self.closed or self.worker is not None:
                raise LabError("inference_busy", "A section is already being measured.",
                               "Wait for it to finish, or stop it and try again.", status=409)
            reason = self.excluded()
            if reason:
                raise LabError("inference_excluded", f"{reason}, so a section cannot be measured now.",
                               "Wait for it to finish, or stop it, then measure the section.", status=409)
            job = Job(self.lock, "opening", None)
            job.status["section"] = body["section"]
            job.status["run_id"] = body["run_id"]
            thread = threading.Thread(target=self._run, args=(job, body), name="inference-section", daemon=True)
            self.job, self.worker = job, thread
            try:
                catalogue_owner.start_thread(thread, host=self._host or catalogue_owner.current())
            except BaseException:
                self.job = self.worker = None
                raise
            return job.id

    def _run(self, job, body):
        outcome, error = "completed", None
        try:
            jobs.make_record(self.data_dir, body, job, observe=self.observe)  # completes the job as it saves
        except FitCancelled:
            outcome = "cancelled"
        except Exception as exc:
            outcome = "failed"
            error = ({"code": exc.code, "message": exc.message, "hint": exc.hint} if isinstance(exc, LabError)
                     else {"code": "inference_failed", "message": f"The section failed ({exc}).",
                           "hint": "Check the run and try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic() - job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id: str, *, stop: bool = False) -> dict:
        """The job's state and progress, and the record's ID once it is saved; optionally ask it to stop."""
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("inference_job_not_found", "This job is no longer kept.",
                               "Only the most recent job is kept. Open the saved measurements instead.", status=404)
            if stop and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            status = {"elapsed_seconds": time.monotonic() - job.started, **job.status}
            result = status.pop("result", None)
            if result is not None:
                status["record_id"] = result["id"]
            return status

    def reset(self):
        """Forget the last job (after the data folder was reset)."""
        with self.lock:
            self.job = None

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the running section's thread to end (for tests and shutdown)."""
        with self.lock:
            worker = self.worker
        if worker:
            worker.join(timeout)

    def shutdown(self):
        """Stop a running section and wait for its thread."""
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()
