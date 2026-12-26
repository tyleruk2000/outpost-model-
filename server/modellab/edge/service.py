"""Make one bench at a time in the background, with its progress and a way to stop it.

The app makes one service (`app.state.edge`) and stops it at shutdown. A bench refuses
to start while another runs, or while `excluded` names other work: the app passes the
Model tree growing (both are long processor-bound passes over a lab GPT's save, so each
would change the other's timings), and the Model tree refuses to grow while a bench
runs. A data reset refuses while a bench runs. A training run or the knowledge-base lab
working is not refused but recorded (`observe`, the overlap flags Chat's measurements
use): the bench reads the save it measures into memory when it opens it, writes nothing
a run reads, and the lab's one model slot (`training/auxiliary.py`) is for jobs whose
model process a training run must wait for; taking it would hold queued runs back for a
bench's minutes. How many benches are kept, and their bytes, are bounded by `store`.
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

    def __init__(self, data_dir, *, excluded=None, observe=None, admission=None):
        """Serve the lab in `data_dir`; nothing runs until a bench is started.

        `excluded()` returns, as a sentence, other work that holds what a bench needs, or
        None; `observe()` returns `{"training": bool, "knowledge": bool}` for the bench's
        record of what else was working. `admission` is a lock shared with the excluded
        work's service, so the two cannot both start at once.
        """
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
        """True while a bench runs."""
        with self.lock:
            return self.worker is not None

    def start(self, body: dict) -> str:
        """Start a bench; return the job's ID. Refuses a second bench at once, and a bad request before starting."""
        bench.check_body(body)
        with self.admission, self.lock:
            if self.closed or self.worker is not None:
                raise LabError("edge_busy", "A bench is already running.",
                               "Wait for it to finish, or stop it and try again.", status=409)
            reason = self.excluded()
            if reason:
                raise LabError("edge_excluded", f"{reason}, so a bench cannot start now.",
                               "Wait for it to finish, or stop it, then start the bench.", status=409)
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
            bench.make_bench(self.data_dir, body, job, observe=self.observe)  # completes the job as it saves the bench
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

    def reset(self):
        """Forget the last job (after the data folder was reset)."""
        with self.lock:
            self.job = None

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
