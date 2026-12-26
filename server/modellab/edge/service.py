"""Make one bench at a time in the background, with its progress and a way to stop it.

Not yet wired into the app: phase 2 of the lesson adds the routes, the refusal while a
Model tree grows, and the lab's shutdown, on this service. Also left for phase 2: a
`.making-<id>` folder left by a lab that was killed mid-bench is never removed (the
deletion kind and reset must cover it), and nothing yet limits how many benches, or
how many bytes of them, are kept.
"""

import threading
import time
from pathlib import Path

from modellab.catalogue import owner as catalogue_owner
from modellab.edge import bench
from modellab.errors import LabError
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import Job


class EdgeBenchService:
    """The most recent bench job: running, finished with its bench, failed or stopped."""

    def __init__(self, data_dir):
        """Serve the lab in `data_dir`; nothing runs until a bench is started."""
        self.data_dir = Path(data_dir)
        self._host = catalogue_owner.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.closed = False

    def busy(self) -> bool:
        """True while a bench runs."""
        with self.lock:
            return self.worker is not None

    def start(self, body: dict) -> str:
        """Start a bench; return the job's ID. Refuses a second bench at once, and a bad request before starting."""
        bench.check_body(body)
        with self.lock:
            if self.closed or self.worker is not None:
                raise LabError("edge_busy", "A bench is already running.",
                               "Wait for it to finish, or stop it and try again.", status=409)
            job = Job(self.lock, "opening", None)
            thread = threading.Thread(target=self._run, args=(job, body), name="edge-bench", daemon=True)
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
            bench.make_bench(self.data_dir, body, job)  # completes the job as it saves the bench
        except FitCancelled:
            outcome = "cancelled"
        except Exception as exc:
            outcome = "failed"
            error = ({"code": exc.code, "message": exc.message, "hint": exc.hint} if isinstance(exc, LabError)
                     else {"code": "edge_failed", "message": f"The bench failed ({exc}).",
                           "hint": "Check the run and try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic() - job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id: str, *, cancel: bool = False) -> dict:
        """The job's state and progress, and the bench's ID once it is saved; optionally ask it to stop."""
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("edge_job_not_found", "This job is no longer kept.",
                               "Only the most recent bench job is kept. Open the saved benches instead.", status=404)
            if cancel and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            status = {"elapsed_seconds": time.monotonic() - job.started, **job.status}
            result = status.pop("result", None)
            if result is not None:
                status["bench_id"] = result["id"]
            return status

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the running bench's thread to end (for tests and shutdown)."""
        with self.lock:
            worker = self.worker
        if worker:
            worker.join(timeout)

    def shutdown(self):
        """Stop a running bench and wait for its thread."""
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()
