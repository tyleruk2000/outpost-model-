"""The lab's background work in one list: the Tasks part of the Downloads and tasks page.

A read-only view, after the tasks list of Outpost's Downloads and tasks screen (MIT, the
same owner). It adds no kind of work and controls none: it shows what already runs in
the background, each kind from the register it already keeps of what runs now, and its
progress from the events it already publishes:

| Kind | What runs now | Progress |
| --- | --- | --- |
| `dataset_build` | `datasets/builds._builds` | `dataset.progress` (download in bytes, read in files, decode and rows in rows) |
| `dataset_conversion` | `datasets/store._converting` | `dataset.progress`, stage `convert`, in documents |
| `tokeniser_training` | `tokenisers/store._children` | `tokeniser.progress`, in merges |
| `encoding` | `datasets/encoded._jobs` | the job itself, in characters |
| `neuron_index` | `inspect/neurons._current` | the build itself: preparing (characters), then scanning (windows) |
| `training` | the training worker's run, and the queue | `run.step` rows, in steps |

Rate and time left come from the progress seen over the last minute, so they are
estimates and are shown as such; a task that does not know how much there is to do has
neither. Listing reads nothing but those registers and, for a name, one small file per
task; the queue of runs, which is read from the runs' folders, is read again only after
a run's status has changed (`run.status`), never on every request.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from fastapi import APIRouter, Request

RATE_WINDOW_SECONDS = 60.0  # rate is measured over the progress seen in this long


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat(timespec="seconds")


@dataclass
class _Seen:
    """What the events have said about one task."""

    first_at: float  # wall clock, when it was first seen
    stage: str | None = None
    label: str | None = None
    done: int | None = None
    total: int | None = None
    updated_at: float = 0.0
    samples: deque = field(default_factory=deque)  # (monotonic time, done), the last minute's

    def note(self, done: int | None, total: int | None, stage: str | None = None, label: str | None = None) -> None:
        if stage != self.stage:
            self.samples.clear()  # a new stage counts something else
        self.stage, self.label, self.updated_at = stage, label, time.time()
        if total is not None:
            self.total = total
        if done is not None:
            self.done = done
            now = time.monotonic()
            self.samples.append((now, done))
            while len(self.samples) > 2 and now - self.samples[0][0] > RATE_WINDOW_SECONDS:
                self.samples.popleft()

    def rate(self) -> float | None:
        """Units a second over the last minute, or None while too little has been seen."""
        if len(self.samples) < 2:
            return None
        (began, first), (ended, last) = self.samples[0], self.samples[-1]
        if ended - began < 1.0 or last <= first:
            return None
        return (last - first) / (ended - began)


# How each stage of a dataset build counts.
_BUILD_UNITS = {"download": "bytes", "read": "files", "decode": "rows", "rows": "rows", "convert": "documents"}
_ENDS = {
    "dataset.ready": "dataset_build", "dataset.failed": "dataset_build",
    "dataset.converted": "dataset_conversion", "dataset.conversion_failed": "dataset_conversion",
    "tokeniser.ready": "tokeniser_training", "tokeniser.failed": "tokeniser_training",
}  # fmt: skip


class TaskBoard:
    """Keeps the progress events of one data folder's background work, and lists it.

    `listen` is given every event the app publishes (`EventBus.listen`); `tasks()` is
    the list. `worker` is the training worker (its run and the queue's store).
    """

    def __init__(self, data_dir: Path, worker, recorder=None, knowledge=None, gpt2_jobs=None) -> None:
        self.gpt2_jobs = gpt2_jobs
        self.qwen_preparation = None  # set by the app; own-example Qwen preparation jobs
        self.recorder = recorder
        self.knowledge = knowledge
        self.data_dir = Path(data_dir)
        self.worker = worker
        self._lock = threading.Lock()
        self._seen: dict[tuple[str, str], _Seen] = {}
        self._queue: list[str] | None = None  # runs waiting to train, read again after a change

    def _note(self, key: tuple[str, str], done, total, stage=None, label=None) -> None:
        seen = self._seen.get(key)
        if seen is None:
            seen = self._seen[key] = _Seen(first_at=time.time())
        seen.note(done, total, stage, label)

    def listen(self, event: dict) -> None:
        kind = event.get("type")
        with self._lock:
            if kind == "dataset.progress":
                which = "dataset_conversion" if event.get("stage") == "convert" else "dataset_build"
                self._note((which, event["dataset_id"]), event.get("done"), event.get("total"), event.get("stage"), event.get("label"))
            elif kind in _ENDS:
                which = _ENDS[kind]
                self._seen.pop((which, event.get("dataset_id") or event.get("tokeniser_id")), None)
            elif kind == "tokeniser.progress":
                self._note(("tokeniser_training", event["tokeniser_id"]), event.get("done"), event.get("total"), "merges")
            elif kind == "encoding.progress":
                key = f"{event['dataset_id']}/{event['tokeniser_id']}/{event['split']}"
                self._note(("encoding", key), event.get("done"), event.get("total"), "encode")
            elif kind == "neurons.progress":
                self._note(("neuron_index", f"{event['run_id']}/{event['step']}"), event.get("done"), event.get("total"), event.get("phase"))
            elif kind in ("neurons.ready", "neurons.failed", "neurons.stopped"):
                self._seen.pop(("neuron_index", f"{event.get('run_id')}/{event.get('step')}"), None)
            elif kind == "run.step" and isinstance(event.get("step"), int):
                self._note(("training", event["run_id"]), event["step"], None, "train")
            elif kind == "run.status":
                self._queue = None  # the queue has changed
                if event.get("status") != "running":
                    self._seen.pop(("training", event.get("run_id")), None)

    # ------------------------------------------------------------ the list

    def _seen_copy(self, key: tuple[str, str]) -> _Seen | None:
        """What the events have said about a task, copied (the board's lock is held only for this)."""
        with self._lock:
            seen = self._seen.get(key)
            if seen is None:
                return None
            return _Seen(seen.first_at, seen.stage, seen.label, seen.done, seen.total, seen.updated_at, deque(seen.samples))

    def _task(self, kind: str, subject_id: str, title: str, state: str, subject: dict, **more) -> dict:
        seen = self._seen_copy((kind, subject_id))
        rate = seen.rate() if seen is not None else None
        done = more.pop("done", None) if "done" in more else (seen.done if seen else None)
        total = more.pop("total", None) if "total" in more else (seen.total if seen else None)
        stage = more.pop("stage", None) if "stage" in more else (seen.stage if seen else None)
        left = None
        if rate and done is not None and total is not None and total >= done:
            left = round((total - done) / rate)
        return {
            "id": f"{kind}:{subject_id}",
            "kind": kind,
            "title": title,
            "state": state,
            "subject": subject,
            "stage": stage,
            "label": seen.label if seen else None,
            "done": done,
            "total": total,
            "unit": more.pop("unit", None),
            "rate_per_second": round(rate, 3) if rate else None,
            "eta_seconds": left,
            "started_at": _iso(seen.first_at) if seen else None,
            "updated_at": _iso(seen.updated_at) if seen and seen.updated_at else None,
            **more,
        }

    def tasks(self) -> list[dict]:
        """Every task under way or waiting: running first, then waiting, each oldest first.

        Each register is read under its own lock and the board's only for a moment: a
        thread holding a register's lock may be publishing, and so waiting for the
        board's (`listen`)."""
        found = [*self._builds(), *self._conversions(), *self._tokenisers(), *self._encodes(), *self._neurons(), *self._training()]
        if self.recorder is not None and (recorder_task := self.recorder.task()):
            found.append(recorder_task)
        if self.knowledge is not None and (knowledge_task := self.knowledge.task()):
            found.append(knowledge_task)
        if self.gpt2_jobs is not None:
            found.extend(self._task("gpt2", info.job_id, "Local GPT-2 " + info.kind,
                                    info.status, {"job_id": info.job_id})
                         for info in self.gpt2_jobs.active())
        if self.qwen_preparation is not None:
            found.extend(self._task("qwen_prepare", info["operation_id"], "Preparing own Qwen chat examples",
                                    "running" if info["state"] in ("running", "retained") else "queued",
                                    {"operation_id": info["operation_id"]})
                         for info in self.qwen_preparation.active())
        order = {"running": 0, "waiting": 1, "queued": 2}
        return sorted(found, key=lambda task: (order.get(task["state"], 3), task["started_at"] or ""))

    def count(self, *, training: int) -> int:
        """Count registered work without loading names, subjects or progress details."""
        tokens, characters = self._tokeniser_ids()
        return (len(self._build_ids()) + len(self._conversion_ids()) + len(tokens) + len(characters)
                + len(self._encode_jobs()) + int(self._neuron_job() is not None) + training
                + int(self.recorder is not None and self.recorder.task_running)
                + int(self.knowledge is not None and self.knowledge.busy())
                + (len(self.gpt2_jobs.active()) if self.gpt2_jobs is not None else 0)
                + (len(self.qwen_preparation.active()) if self.qwen_preparation is not None else 0))

    def _dataset_name(self, dataset_id: str) -> str:
        from modellab.datasets.store import read_dataset
        from modellab.errors import LabError

        try:
            return read_dataset(self.data_dir, dataset_id).name
        except LabError:
            return dataset_id

    def _build_ids(self) -> list[str]:
        from modellab.datasets import builds

        with builds._builds_lock:
            return [dataset_id for dataset_id, build in builds._builds.items() if build.data_dir == self.data_dir]

    def _builds(self) -> list[dict]:
        from modellab.downloads import service as downloads

        service = downloads._services.get(self.data_dir.resolve())
        found = []
        for dataset_id in self._build_ids():
            task = self._task(
                "dataset_build", dataset_id, f"Making the dataset {self._dataset_name(dataset_id)}",
                "running", {"dataset_id": dataset_id}, waiting_for=None,
            )
            # A build can change stage while the list is being read. Use the
            # same progress snapshot for the stage, its counters and their unit.
            stage = task["stage"]
            task["unit"] = _BUILD_UNITS.get(stage)
            if service is not None and stage == "download":
                held = [d for d in service.for_dataset(dataset_id) if d["state"] in ("queued", "paused", "needs_attention")]
                if held:
                    task["state"] = "waiting"
                    task["waiting_for"] = {"kind": "download", "download_id": held[0]["id"], "state": held[0]["state"]}
            found.append(task)
        return found

    def _conversion_ids(self) -> list[str]:
        from modellab.datasets import store

        with store._converting_lock:
            return [dataset_id for folder, dataset_id in store._converting if Path(folder) == self.data_dir]

    def _conversions(self) -> list[dict]:
        return [self._task("dataset_conversion", dataset_id, f"Converting {self._dataset_name(dataset_id)} to records", "running",
                           {"dataset_id": dataset_id}, unit="documents") for dataset_id in self._conversion_ids()]  # fmt: skip

    def _tokeniser_ids(self) -> tuple[list[str], set[str]]:
        from modellab.tokenisers import store

        with store._children_lock:
            bpe = [tokeniser_id for tokeniser_id, (folder, _) in store._children.items() if Path(folder) == self.data_dir]
            chars = {tokeniser_id for tokeniser_id, (folder, _) in store._char_training.items() if Path(folder) == self.data_dir}
            return bpe, chars

    def _tokenisers(self) -> list[dict]:
        from modellab.errors import LabError
        from modellab.tokenisers import store

        ids, chars = self._tokeniser_ids()
        found = []
        for tokeniser_id in [*ids, *sorted(chars)]:
            kind = "character" if tokeniser_id in chars else "byte-pair"
            try:
                info = store.get_tokeniser(self.data_dir, tokeniser_id)
                on = f" on {self._dataset_name(info.dataset_id)}"
                subject = {"tokeniser_id": tokeniser_id, "dataset_id": info.dataset_id}
            except LabError:
                on, subject = "", {"tokeniser_id": tokeniser_id}
            found.append(self._task("tokeniser_training", tokeniser_id, f"Training a {kind} tokeniser{on}", "running", subject,
                                    unit="merges" if kind == "byte-pair" else None))  # fmt: skip
        return found

    def _encode_jobs(self):
        from modellab.datasets import encoded

        with encoded._jobs_lock:
            return [job for key, job in encoded._jobs.items() if Path(key[0]) == self.data_dir]

    def _encodes(self) -> list[dict]:
        found = []
        for job in self._encode_jobs():
            _, dataset_id, tokeniser_id, split = job.key
            split_name = "training" if split == "train" else "validation"
            found.append(self._task(
                "encoding", f"{dataset_id}/{tokeniser_id}/{split}", f"Encoding the {split_name} split of {self._dataset_name(dataset_id)}",
                "running", {"dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "split": split},
                done=job.done, total=job.total or None, unit="characters", stage="encode",
            ))  # fmt: skip
        return found

    def _neuron_job(self):
        from modellab.inspect import neurons

        with neurons._lock:
            job = neurons._current
            return job if job is not None and job.data_dir == self.data_dir else None

    def _neurons(self) -> list[dict]:
        job = self._neuron_job()
        if job is None:
            return []
        return [self._task(
            "neuron_index", f"{job.run_id}/{job.step}", f"Building the neuron index of run {job.run_id} at step {job.step:,}", "running",
            {"run_id": job.run_id, "step": job.step}, done=job.done, total=job.total or None, stage=job.phase,
            unit="characters" if job.phase == "preparing" else "windows",
        )]  # fmt: skip

    def _training(self) -> list[dict]:
        from modellab.errors import LabError

        store = self.worker.store
        found = []
        active = self.worker.active_run_id
        if active is not None:
            try:
                total = store.get(active, measure=False).config.get("steps")
            except LabError:
                total = None
            found.append(self._task("training", active, f"Training run {active}", "running", {"run_id": active},
                                    total=total if isinstance(total, int) else None, unit="steps"))  # fmt: skip
        queue = self._queue
        if queue is None:
            queue = self._queue = store.queue()  # read again only after a run's status changed
        for position, run_id in enumerate(queue):
            if run_id == active:
                continue
            found.append(self._task("training", run_id, f"Training run {run_id}", "queued", {"run_id": run_id}, unit="steps",
                                    queue_position=position + 1))  # fmt: skip
        return found


router = APIRouter()


@router.get("/api/tasks")
def tasks(request: Request) -> dict:
    """The lab's background work under way and waiting (see this module's docstring)."""
    return {"tasks": request.app.state.tasks.tasks()}
