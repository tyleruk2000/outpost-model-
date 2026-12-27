"""Grow one tree at a time in the background, with its progress and a way to stop it."""

import threading
import time
from pathlib import Path

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.model_tree import build
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import Job


class ModelTreeService:
    """The most recent grow job: running, finished with its tree, failed or stopped."""

    def __init__(self, data_dir, *, excluded=None, admission=None):
        """Serve the lab in `data_dir`; nothing runs until a tree is grown.

        `excluded()` returns, as a sentence, other work a tree must not grow beside (the
        app passes a speed, size and quality bench running), or None. `admission` is a
        lock shared with that work's service, so the two cannot both start at once.
        """
        self.data_dir = Path(data_dir)
        self.excluded = excluded or (lambda: None)
        self.admission = admission or threading.Lock()
        self._host = catalogue_owner.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.closed = False

    def busy(self) -> bool:
        """True while a tree is growing."""
        with self.lock:
            return self.worker is not None

    def grow(self, body: dict) -> str:
        """Start growing a tree; return the job's ID. Refuses a second job at once."""
        with self.admission, self.lock:
            if self.closed or self.worker is not None:
                raise LabError("model_tree_busy", "A tree is already growing.",
                               "Wait for it to finish, or stop it and try again.", status=409)
            reason = self.excluded()
            if reason:
                raise LabError("model_tree_excluded", f"{reason}, so a tree cannot grow now.",
                               "Wait for it to finish, or stop it, then grow the tree.", status=409)
            job = Job(self.lock, "opening", None)
            thread = threading.Thread(target=self._run, args=(job, body), name="model-tree-grow", daemon=True)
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
            job.complete(build.grow(self.data_dir, body, job))
        except FitCancelled:
            outcome = "cancelled"
        except Exception as exc:
            outcome = "failed"
            error = ({"code": exc.code, "message": exc.message, "hint": exc.hint} if isinstance(exc, LabError)
                     else {"code": "model_tree_failed", "message": f"Growing the tree failed ({exc}).",
                           "hint": "Check the fine-tune run and try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic() - job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id: str, *, cancel: bool = False) -> dict:
        """The job's state and progress, and the tree's ID once it is saved; optionally ask it to stop."""
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("model_tree_job_not_found", "This job is no longer kept.",
                               "Only the most recent job is kept. Open the saved trees instead.", status=404)
            if cancel and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            status = {"elapsed_seconds": time.monotonic() - job.started, **job.status}
            result = status.pop("result", None)
            if result is not None:
                status["tree_id"] = result["id"]
            return status

    def reset(self):
        """Forget the last job (after the data folder was reset)."""
        with self.lock:
            self.job = None

    def shutdown(self):
        """Stop a running job and wait for its thread."""
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()
