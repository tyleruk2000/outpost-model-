"""Run the worked-steps exercise in the background and save each finished run.

One run at a time: the three forms (``steps.FORMS``) for each seed asked for, one after
another, on the CPU. It holds the knowledge-base lab's work lease, as a thinking run does,
so a data reset waits for it or stops it. The screen reads the job's progress: which form
and seed is training, the update it is on, and every held-back check so far.

A finished run is saved as ``knowledge_bases/thinking_steps/<id>.json`` with a content
digest; a stopped or failed run is not saved. Nothing here contacts anything outside the
lab's own process.
"""

import json
import threading
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.knowledge.types import canonical_bytes, content_digest

from . import steps

VERSION = 1
FOLDER = "thinking_steps"
MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_LISTED = 50
MAX_JOBS = 8
RECORDED = Path(__file__).with_name("steps_recorded.json")


class StopRequested(Exception):
    """The person pressed Stop."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _missing() -> LabError:
    return LabError("steps_run_missing", "This worked-steps run is not saved here.", status=404)


def _damaged() -> LabError:
    return LabError("steps_run_damaged", "This saved worked-steps run could not be verified.",
                    "Train again to make a new record.", 409)


def _store(data_dir, *, create=False) -> Folder:
    root = Folder.registered(data_dir)
    try:
        knowledge = root.folder("knowledge_bases", create=create)
    finally:
        root.close()
    try:
        return knowledge.folder(FOLDER, create=create)
    finally:
        knowledge.close()


def _check_id(run_id: str) -> None:
    if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
        raise _missing()


def save(data_dir, record: dict) -> dict:
    saved = {**record, "digest": content_digest(record)}
    raw = canonical_bytes(saved)
    if len(raw) > MAX_RECORD_BYTES:
        raise LabError("steps_record_large", "This run is too large to save.", status=413)
    with _store(data_dir, create=True) as folder:
        folder.write(record["id"] + ".json", raw, durable=True, strict=True)
    return saved


def load(data_dir, run_id: str) -> dict:
    """One saved run, its digest checked."""
    _check_id(run_id)
    try:
        with _store(data_dir) as folder, folder.open(run_id + ".json", "rb") as stream:
            raw = stream.read(MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        raise _missing() from None
    except OSError:
        raise _damaged() from None
    try:
        record = json.loads(raw)
        digest = record.pop("digest")
        if len(raw) > MAX_RECORD_BYTES or record.get("version") != VERSION or record.get("id") != run_id \
                or content_digest(record) != digest:
            raise _damaged()
    except (ValueError, TypeError, KeyError, AttributeError):
        raise _damaged() from None
    return {**record, "digest": digest}


def summary(record: dict) -> dict:
    """What the list shows: when, how long, and each form's mean share right."""
    means = {}
    for form in steps.FORMS:
        finals = [arm["final"] for arm in record["arms"] if arm["form"] == form]
        means[form] = sum(f["right"] / f["checked"] for f in finals) / len(finals) if finals else None
    return {"id": record["id"], "created_at": record["created_at"], "steps": record["steps"], "seeds": record["seeds"],
            "right": means}


def saved_runs(data_dir, limit: int = MAX_LISTED) -> tuple[list[dict], int]:
    """The newest saved runs, newest first; a damaged record is left out."""
    try:
        with _store(data_dir) as folder:
            names = [name for name in folder.names() if name.endswith(".json")]
    except FileNotFoundError:
        return [], 0
    found = []
    for name in names:
        try:
            found.append(summary(load(data_dir, name[:-5])))
        except LabError:
            continue
    found.sort(key=lambda row: row["created_at"], reverse=True)
    return found[:limit], len(found)


def disk_bytes(data_dir) -> int | None:
    """Bytes of the saved runs, or None when the folder cannot be read."""
    try:
        with _store(data_dir) as folder:
            return sum(folder.size(name) or 0 for name in folder.names() if name.endswith(".json"))
    except FileNotFoundError:
        return 0
    except (LabError, OSError):
        return None


def recorded() -> dict | None:
    """The fixed result recorded on the machine this was built on (``scripts/record_steps_training.py``)."""
    try:
        return json.loads(RECORDED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class StepsRuns:
    """One background run at a time, with progress for the screen and a Stop."""

    def __init__(self, data_dir, knowledge):
        self.data_dir = data_dir
        self._knowledge = knowledge
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._stops: dict[str, threading.Event] = {}

    def active(self) -> dict | None:
        with self._lock:
            ids = [job_id for job_id, job in self._jobs.items() if job["state"] in ("running", "stopping")]
        return self.status(ids[-1]) if ids else None

    # [excerpt: steps_run]
    def start(self, seeds: int, updates: int) -> dict:
        """Train every form for seeds 0 to `seeds` - 1, `updates` updates each, then save the run."""
        if updates not in steps.STEP_CHOICES or not 1 <= seeds <= steps.MAX_SEEDS:
            raise LabError("steps_settings", "These settings are outside what the lab allows.", status=422)
        job_id, stop, admitted = uuid4().hex, threading.Event(), threading.Event()
        order = [(seed, form) for seed in range(seeds) for form in steps.FORMS]
        job = {"id": job_id, "state": "running", "started_at": _now(), "steps": updates, "seeds": list(range(seeds)),
               "arm": 0, "arms": len(order), "form": order[0][1], "seed": 0, "curve": [], "done": [], "run_id": None,
               "error": None}

        def work(lease_stop):
            admitted.set()

            def check_stop():
                lease_stop()
                if stop.is_set():
                    raise StopRequested()

            arms = []
            for index, (seed, form) in enumerate(order):
                self._update(job_id, arm=index, form=form, seed=seed, curve=[])
                result = steps.train_arm(form, seed, updates, check_stop=check_stop,
                                         progress=lambda step, curve: self._update(job_id, curve=list(curve)))
                arms.append(result)
                self._update(job_id, done=[*self._get(job_id)["done"], {"form": form, "seed": seed, **result["final"]}])
            record = {"version": VERSION, "id": uuid4().hex, "created_at": _now(), "steps": updates,
                      "seeds": list(range(seeds)), "device": "cpu", "threads": torch.get_num_threads(), "torch": torch.__version__,
                      "settings": steps.train_settings(), "arms": arms}
            return save(self.data_dir, record)
        # [/excerpt: steps_run]

        def thread():
            try:
                saved = self._knowledge.inspect(work)
                self._update(job_id, state="complete", run_id=saved["id"])
            except StopRequested:
                self._update(job_id, state="stopped")
            except Exception as error:  # Shown to the person; nothing is saved.
                found = {"code": error.code, "message": error.message, "hint": error.hint} if isinstance(error, LabError) \
                    else {"code": "steps_failed", "message": "The training could not finish.", "hint": "Try again."}
                self._update(job_id, state="failed", error=found)

        with self._lock:
            if any(item["state"] in ("running", "stopping") for item in self._jobs.values()):
                raise LabError("steps_busy", "A worked-steps run is already training.",
                               "Wait for it to finish or stop it, then try again.", 409)
            self._jobs[job_id], self._stops[job_id] = job, stop
            while len(self._jobs) > MAX_JOBS:
                old, _ = self._jobs.popitem(last=False)
                self._stops.pop(old, None)
        worker = threading.Thread(target=thread, name="thinking-steps", daemon=True)
        worker.start()
        # A refusal before the run held the lease (the knowledge-base lab busy) is the request's error.
        while not admitted.wait(0.02):
            if not worker.is_alive():
                status = self.status(job_id)
                if status["state"] == "failed":
                    with self._lock:
                        self._jobs.pop(job_id, None)
                    error = status["error"]
                    raise LabError(error["code"], error["message"], error["hint"], 409)
                break
        return self.status(job_id)

    def _get(self, job_id: str) -> dict:
        with self._lock:
            return dict(self._jobs[job_id])

    def _update(self, job_id: str, **fields) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def status(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("steps_job_missing", "This worked-steps run is not training here.",
                               "Open its saved record from the list instead.", 404)
            return json.loads(json.dumps(job))

    def stop(self, job_id: str) -> dict:
        """Ask a running job to stop at its next update. A stopped run is not saved."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("steps_job_missing", "This worked-steps run is not training here.", status=404)
            if job["state"] == "running":
                job["state"] = "stopping"
                self._stops[job_id].set()
        return self.status(job_id)
