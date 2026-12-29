"""A person's students: train them on a set, stop and resume, and score one once on the authored test split.

**Training** (`start`, `stop`, `resume`). One job at a time, in one thread
(`distil-student`), on the CPU at the server's thread count. A job trains each arm and
seed of its plan in turn with `train.train` (the phase 3 trainer, unchanged), each with
the development split's right answers and the teacher-written held-back lines' at every
check; the authored test split is never read here (`development_only` refuses a test id).
The settings are one of phase 3's declared candidates (`experiment.CANDIDATES`), by
default the one phase 3's rule chose on the development split (`CHOSEN`, checked against
the record by a test), with the person's own number of updates if they give one; the
student's frozen configuration is `experiment.frozen_configuration` with this plan's seeds
and arms. The job holds the knowledge-base lab's lease (`knowledge.inspect`) for its whole
length, as the worked-steps run does, so it is refused while that lab is busy and that lab
waits for it; it does not take the lab's model slot, so a Train run alongside is neither
refused nor held back (the design's audit). Each arm and seed is saved when it finishes;
**Stop** ends the job between updates and discards the arm in flight (decision 13);
**Resume** trains only the missing ones. A job ends `stopped` with the reason at its time
limit (`MAX_JOB_SECONDS`), and each student has its own (`train.MAX_SECONDS`). A job that
a stopped lab left queued, training or stopping reads `left_running` at the next start
and can be resumed. Every path out of the thread clears the job and frees the lease (the
intervening lesson's review found a slot leaked and a lab left busy on such paths).

**Scoring** (`evaluate`). The person's own experiment, not a second read of phase 3's
record: their student on the same 210 authored test queries. Only after its training
ended complete, and only through a `TestReads` in the student's own folder: the first
evaluation opens the test split once and records it; a second is refused unless the
person gives a reason, which is recorded beside the first read. Before the read, the
teacher is described (Ollama's version and the model's digest must be the set's, or the
scores would be another teacher's). The teacher's calls go to the person's local Ollama
only from this press: it labels the test queries and the outside strings with phase 1's
labelling call, answers the general requests when asked (`DISTIL_GENERAL`), and the
optional `qwen3:0.6b` reference labels the test queries when asked. Then the scores are
made by phase 3's `experiment.final`, given the students already trained, inside the
knowledge-base lab's lease (the student's part only, seconds; not during teacher calls).
"""

import json
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace

import torch

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

from . import evaluate, experiment, task, teacher, train
from .generate import machine_load
from .students import MAX_STUDENTS, MAX_STUDENTS_BYTES, TEST_READS, VERSION, StudentStore, new_id

THREAD = "distil-student"
# The setting phase 3's rule chose on the development split (`experiment.choose` on
# `tests/fixtures/distil/students/development.json`; a test checks it): the default for a
# person's student.
CHOSEN = "small-1000-dropout-0.2"
MAX_SEEDS = len(experiment.SEEDS)
ARM_CHOICES = ("hard", "both")  # the hard arm is always trained: the scores' headline is its median seed
MIN_LINES_PER_LABEL = 20  # the design's state: fewer training lines for a label refuses training, naming it
# A job trains at most three hard seeds and one soft seed, each bounded by its own limit
# (`train.MAX_SECONDS`, 50 minutes: phase 3's slowest development student, 758 s, times
# four, rounded up), so a job's limit is four of those.
MAX_JOB_SECONDS = (MAX_SEEDS + 1) * train.MAX_SECONDS
# A scoring job: 260 labelling calls (210 test queries, 50 outside strings), 20 general
# requests and, with the reference, 210 more; phase 3's took 3 minutes in all with the
# students' timing. Half an hour, then it ends failed with the reason.
MAX_EVALUATION_SECONDS = 30 * 60
REFERENCE = "qwen3:0.6b"
RESUMABLE = ("stopped", "failed", "left_running")
# The lab's own count of the openings of the authored test split, in `<data>/distil/`: each
# student keeps its own reads, so a person who scores a student, trains a new one and scores
# it again has read the same split twice while each student's record says once. Deleting a
# student keeps its entry here; a data reset empties the lesson's folder and this with it.
LAB_READS = "test-reads.json"
MAX_LAB_READS_BYTES = 256 * 1024  # about 1,500 openings
LAB_READS_ABOUT = ("Each opening of the authored test split by a student's scoring in this lab, kept when the "
                   "student is deleted. Each opening also sends the test queries to the teacher (and to the "
                   "reference when asked), so the teacher's labels on the test split are part of the same read.")
# What the page shows under the count (lab-sq7): a whole sentence. The file keeps LAB_READS_ABOUT, which no
# reader compares, so a count written before reads the same.
LAB_READS_SHOWN = ("This lab counts each time a student’s scoring opens the authored test split, and keeps the count "
                   "when that student is deleted. Each opening also sends the test queries to the teacher (and to the "
                   "reference when asked), so the teacher’s labels on the test split are part of the same read.")
RUNNING = ("queued", "training", "stopping")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _refused(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


def development_only(items, where: str):
    """The items, refused if any is a query of the authored test split: tuning and choosing read development only."""
    test_ids = {item.id for item in task.load_authored().test}
    found = sorted(item.id for item in items if item.id in test_ids)
    if found:
        raise _refused("distil_test_item", f"{where} reads the development split only; {len(found)} of the items given "
                       f"are test queries ({', '.join(found[:3])}).", "This is a fault in the lab; nothing was read.",
                       500)
    return items


def _key(arm: str, seed: int) -> str:
    return f"{arm}-{seed}"


def _closed() -> LabError:
    return _refused("distil_closed", "The lab is stopping, so no student can start.", "Start the lab again.", 503)


def _lab_reads_damaged() -> LabError:
    return _refused("distil_lab_reads_damaged", "The lab's count of reads of the authored test split cannot be read, "
                    "so it cannot say how often the test split has been opened; the test split is not opened until "
                    "it can.", "Put the file test-reads.json in the lesson's folder back as it was.")


def _busy(what: str) -> LabError:
    return _refused("distil_student_busy", f"{what}, and the lab trains or scores one student at a time.",
                    "Wait for it to finish, or stop it, then try again.")


class StudentJobs:
    """Students: train, stop, resume, score and read. `sets` is the lesson's `generate.SetJobs`.

    `knowledge` is the knowledge-base lab (its `inspect` lease and `busy()`); `gate` holds
    the teacher while a scoring job calls it (`lab.TeacherGate`); `transport()` gives a
    test's `httpx.MockTransport` or None; `test_items()` gives the authored test split
    (a test gives items written for the tests instead, so no test reads the real split)."""

    def __init__(self, data_dir, sets, *, knowledge, gate, transport: Callable[[], object] = lambda: None,
                 test_items: Callable[[], tuple] = lambda: task.load_authored().test,
                 load: Callable[[], dict] = machine_load, clock: Callable[[], float] = time.monotonic,
                 max_seconds: float = MAX_JOB_SECONDS, student_seconds: float = train.MAX_SECONDS):
        self.store = StudentStore(data_dir)
        self.sets = sets
        self.knowledge = knowledge
        self.gate = gate
        self.transport = transport
        self.test_items = test_items
        self.load = load
        self.clock = clock
        self.max_seconds = max_seconds
        self.student_seconds = student_seconds
        self._lock = threading.Lock()
        self._running: dict | None = None  # {"id", "kind": "training" | "evaluation"}
        self._progress: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self.recover()

    # ---- state ----

    def recover(self) -> None:
        """A job a stopped lab left queued, training or stopping reads `left_running`; a scoring job left going, failed."""
        for student_id in self.store.ids():
            try:
                record = self.store.record(student_id)
            except LabError:
                continue
            changed = False
            if record["state"] in RUNNING:
                record["state"], changed = "left_running", True
            scoring = record.get("evaluation")
            if isinstance(scoring, dict) and scoring.get("state") == "running":
                record["evaluation"] = {**scoring, "state": "failed", "error": {
                    "code": "distil_evaluation_interrupted", "message": "The lab stopped while this student was being "
                    "scored, so nothing was kept. The test split's read is recorded.",
                    "hint": "Score it again, giving the reason."}}
                changed = True
            if changed:
                try:
                    self.store.write_record(record)
                except (OSError, ValueError, LabError):
                    pass

    def busy(self) -> str | None:
        """What a student job is doing now, as a clause, or None."""
        with self._lock:
            if self._running is None:
                return None
            return "A student is being trained" if self._running["kind"] == "training" else "A student is being scored"

    def running(self) -> dict | None:
        """The student job going now (its `id` and `kind`), or None."""
        with self._lock:
            return dict(self._running) if self._running is not None else None

    def get(self, student_id: str) -> dict:
        """The student's record, progress (when it is going), scores and test reads, and the test split's count."""
        record = self.store.record(student_id)
        with self._lock:
            progress = dict(self._progress or {}) if self._running and self._running["id"] == student_id else None
        evaluation = self.store.evaluation(student_id)
        reads = self._own_reads(student_id)
        return {**record, "progress": progress, "result": evaluation, "test_reads": reads,
                "test_split": self.test_split()}

    def students(self) -> list[dict]:
        """Every student as the list shows it, newest first; a damaged one as the store lists it."""
        found = []
        for record in self.store.records():
            if record.get("damaged"):
                found.append(record)
                continue
            found.append(self.summary(record))
        return found

    def summary(self, record: dict) -> dict:
        """What the list shows of one student: its set, setting, state, arms done, scoring and its own test reads."""
        done = [key for key, arm in record["arms"].items() if isinstance(arm, dict)]
        own = self._own_reads(record["id"])
        reads = len(own) if own is not None else None
        return {"id": record["id"], "set_id": record["set_id"], "created": record["created"],
                "candidate": record.get("candidate"), "state": record["state"], "plan": record["plan"],
                "arms_done": sorted(done), "evaluation": (record.get("evaluation") or {}).get("state"),
                "test_reads": reads, "error": record.get("error")}

    # ---- the lab's count of the test split's openings ----

    def _lab_reads_raw(self) -> bytes | None:
        try:
            with Folder.registered(self.store.data_dir) as root, root.folder("distil") as folder, \
                    folder.open(LAB_READS, "rb") as stream:
                raw = stream.read(MAX_LAB_READS_BYTES + 1)
        except FileNotFoundError:
            return None
        except (OSError, UnsafeFile):
            raise _lab_reads_damaged() from None
        if len(raw) > MAX_LAB_READS_BYTES:
            raise _lab_reads_damaged()
        return raw

    def lab_reads(self) -> list[dict]:
        """Every opening of the test split in this lab, by any student, kept or deleted; refused when unreadable."""
        raw = self._lab_reads_raw()
        if raw is None:
            return []
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            raise _lab_reads_damaged() from None
        reads = value.get("reads") if isinstance(value, dict) else None
        if not isinstance(reads, list) or not all(isinstance(entry, dict) for entry in reads):
            raise _lab_reads_damaged()
        return reads

    def _count_read(self, record: dict, change: str | None) -> int:
        """Add this opening to the lab's count before the test split is opened; return its number in this lab."""
        reads = [*self.lab_reads(), {"student_id": record["id"], "set_id": record["set_id"], "at": _now(),
                                     "configuration_sha256": record["configuration_sha256"], "change": change}]
        raw = (json.dumps({"about": LAB_READS_ABOUT, "reads": reads}, ensure_ascii=False, indent=1) + "\n").encode()
        if len(raw) > MAX_LAB_READS_BYTES:
            raise _refused("distil_lab_reads_full", "The lab's count of reads of the authored test split is as long "
                           "as the lab keeps, so the test split is not opened again.",
                           "A data reset empties the lesson and its count.")
        try:
            with Folder.registered(self.store.data_dir) as root, root.folder("distil", create=True) as folder:
                folder.write(LAB_READS, raw, durable=True, strict=True)
        except UnsafeFile:
            raise _lab_reads_damaged() from None
        return len(reads)

    def test_split(self) -> dict:
        """How often the authored test split has been opened in this lab, for every page that shows a test score."""
        try:
            reads, readable = self.lab_reads(), True
        except LabError:
            reads, readable = [], False
        return {"test_n": len(self.test_items()), "readable": readable,
                "reads_in_this_lab": len(reads) if readable else None,
                "students": len({entry.get("student_id") for entry in reads}) if readable else None,
                "recorded_result_reads": 1, "about": LAB_READS_SHOWN,
                "recorded_result_about": "The lesson's recorded result (28 December 2026) read it once, on the "
                                         "owner's computer; that read is not counted in this lab's."}

    def students_of(self, set_id: str) -> list[str]:
        """The ids of every readable student made from the set (a damaged one names no set)."""
        found = []
        for student_id in self.store.ids():
            try:
                if self.store.record(student_id)["set_id"] == set_id:
                    found.append(student_id)
            except LabError:
                continue
        return found

    def working_on(self, student_id: str) -> str | None:
        """What the job going now is doing to this student, as a clause, or None."""
        with self._lock:
            if self._running is not None and self._running["id"] == student_id:
                return "This student is being trained" if self._running["kind"] == "training" \
                    else "This student is being scored"
        return None

    # ---- training ----

    def _rows(self, set_id: str) -> list[dict]:
        try:
            plan = self.sets.get(set_id)
        except LabError:
            raise _refused("distil_set_missing", "There is no such set.", "Refresh the page to see the sets kept now.",
                           404) from None
        if self.sets.running() is not None and self.sets.running()["id"] == set_id:
            raise _refused("distil_set_busy", "This set is being written now.", "Wait for it to finish, or stop it.")
        rows = self.sets.rows(set_id)
        training = [row for row in rows if row.get("split") == "train"]
        if not training:
            raise _refused("distil_set_empty", "This set has no training lines yet.",
                           "Write the set, or resume it, then clean it.", 422)
        short = [label for label in task.LABELS if sum(row.get("label") == label for row in training)
                 < MIN_LINES_PER_LABEL]
        if short:
            counted = ", ".join(f"{label} {sum(row.get('label') == label for row in training)}" for label in short)
            raise _refused("distil_set_too_small", f"After cleaning, this set has fewer than {MIN_LINES_PER_LABEL} "
                           f"training lines for {', '.join(short)} ({counted}).",
                           "Write a larger set, or re-run cleaning with the relabel filter off.", 422)
        return rows, plan

    def _check_can_start(self) -> None:
        if self._closed:
            raise _closed()
        with self._lock:
            if self._running is not None:
                raise _busy("A student is being trained" if self._running["kind"] == "training"
                            else "A student is being scored")
        if self.knowledge.busy():
            raise _refused("distil_knowledge_busy", "The knowledge-base lab is working, and a student holds that lab's "
                           "work lease while it trains.", "Wait for its work to finish, then train the student.")

    def start(self, body: dict) -> dict:
        """Check the plan and the set, write the student's record (`queued`) and train in the background."""
        candidate_name = body.get("candidate") or CHOSEN
        candidate = next((c for c in experiment.CANDIDATES if c["name"] == candidate_name), None)
        if candidate is None:
            raise _refused("distil_student_refused", f"There is no candidate setting {candidate_name!r}.",
                           f"Choose one of {', '.join(c['name'] for c in experiment.CANDIDATES)}.", 422)
        seeds = body.get("seeds", MAX_SEEDS)
        arms = body.get("arms", "both")
        steps = body.get("steps")
        if not isinstance(seeds, int) or isinstance(seeds, bool) or not 1 <= seeds <= MAX_SEEDS:
            raise _refused("distil_student_refused", f"Seeds must be a whole number from 1 to {MAX_SEEDS}.",
                           "Choose fewer seeds.", 422)
        if arms not in ARM_CHOICES:
            raise _refused("distil_student_refused", "The arms are hard, or both hard and soft.",
                           "Choose hard or both.", 422)
        if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool)
                                  or not 1 <= steps <= train.MAX_STEPS):
            raise _refused("distil_student_refused", f"Updates must be a whole number from 1 to {train.MAX_STEPS:,}.",
                           "Choose fewer updates.", 422)
        set_id = body.get("set_id")
        if not isinstance(set_id, str) or not self.sets.store.valid(set_id):
            raise _refused("distil_set_missing", "There is no such set.", "Refresh the page to see the sets kept now.",
                           404)
        self._check_can_start()
        rows, plan = self._rows(set_id)
        if len(self.store.ids()) >= MAX_STUDENTS:
            raise _refused("distil_students_full", f"The lab keeps at most {MAX_STUDENTS} students.",
                           "Delete a student first.")
        if self.store.total_bytes() >= MAX_STUDENTS_BYTES:
            raise _refused("distil_students_full", "The students kept use 1 GiB, the most the lab keeps.",
                           "Delete a student first.")
        settings = experiment.candidate_settings(candidate)
        if steps is not None:
            settings = {**settings, "steps": steps}
        planned = [{"arm": "hard", "seed": seed} for seed in range(seeds)]
        soft_seeds = list(experiment.SOFT_SEEDS) if arms == "both" else []
        planned += [{"arm": "soft", "seed": seed} for seed in soft_seeds]
        configuration = experiment.frozen_configuration(candidate, rows, plan.get("teacher") or {},
                                                        threads=torch.get_num_threads())
        configuration.update(lesson="a person's student (distillation lesson, lab-asr.4)", set_id=set_id,
                             seeds=list(range(seeds)), soft_seeds=soft_seeds,
                             arms=["hard", "soft"] if soft_seeds else ["hard"])
        configuration["student"] = {"candidate": candidate, "settings": settings}
        record = {"v": VERSION, "id": new_id(), "set_id": set_id, "created": _now(), "candidate": candidate["name"],
                  "steps_changed": steps is not None and steps != candidate["steps"], "settings": settings,
                  "plan": planned, "configuration": configuration,
                  "configuration_sha256": evaluate.configuration_sha256(configuration),
                  "rows": {"train": configuration["training_rows"], "held": configuration["held_rows"],
                           "sha256": configuration["training_rows_sha256"]},
                  "teacher": configuration["teacher"], "state": "queued", "error": None, "runs": [], "arms": {},
                  "evaluation": None}
        self.store.write_rows(record["id"], rows)
        return self._launch(record)

    def rows_of(self, student_id: str) -> list[dict]:
        """The lines kept with the student, or none when they cannot be read whole."""
        return self.store.rows(student_id) or []

    def _rows_intact(self, record: dict) -> list[dict]:
        rows = self.rows_of(record["id"])
        if not rows or experiment.rows_sha256(rows) != record["rows"]["sha256"]:
            raise _refused("distil_student_rows", "This student's copy of its training lines is missing or changed, so "
                           "it would be trained or scored on other lines.", "Train a new student.")
        return rows

    def resume(self, student_id: str) -> dict:
        """Resume a stopped, failed or left-running student in the background; refused when its kept lines changed."""
        record = self.store.record(student_id)
        if record["state"] not in RESUMABLE:
            raise _refused("distil_student_resume", "Only a stopped, failed or left-running student can be resumed.",
                           "Train a new student instead." if record["state"] == "complete" else "Wait for it.")
        self._check_can_start()
        self._rows_intact(record)
        record.update(state="queued", error=None)
        return self._launch(record)

    def _launch(self, record: dict) -> dict:
        with self._lock:
            if self._closed:
                raise _closed()
            if self._running is not None:
                raise _busy("A student is being trained")
            record["runs"] = [*record["runs"], {"started": _now(), "ended": None, "state": None, "reason": None,
                                                "load_start": self.load(), "load_end": None,
                                                "threads": torch.get_num_threads()}]
            self.store.write_record(record)
            self._running = {"id": record["id"], "kind": "training"}
            self._progress = {"state": "queued", "done": len(record["arms"]), "of": len(record["plan"])}
            self._stop.clear()
            # The reply is what was just written (queued), taken before the job can change it.
            reply = {**json.loads(json.dumps(record)), "progress": dict(self._progress)}
            self._thread = threading.Thread(target=self._train, args=(record,), name=THREAD, daemon=True)
            self._thread.start()
        return reply

    def stop(self, student_id: str) -> dict:
        """Stop between updates: the arm in flight is discarded, the finished ones kept."""
        with self._lock:
            if self._running is not None and self._running["id"] == student_id and self._running["kind"] == "training":
                self._progress = {**(self._progress or {}), "state": "stopping"}
                self._stop.set()
        return self.get(student_id)

    def _update(self, **fields) -> None:
        with self._lock:
            self._progress = {**(self._progress or {}), **fields}

    def _train(self, record: dict) -> None:
        state, error = "complete", None
        deadline = self.clock() + self.max_seconds
        try:
            rows = self.rows_of(record["id"])
            training = [row for row in rows if row["split"] == "train"]
            held = [row for row in rows if row["split"] == "held"]
            dev = development_only(task.load_authored().dev, "The training curve")

            def check(model) -> dict:
                return {"dev_right": experiment.right(model, dev), "dev_n": len(dev),
                        "held_right": experiment.right_rows(model, held), "held_n": len(held)}

            def work(lease_stop):
                record["state"] = "training"
                self.store.write_record(record)
                self._update(state="training")

                def check_stop():
                    if self._stop.is_set():
                        raise train.Stopped()
                    try:
                        lease_stop()  # the knowledge-base lab is stopping with the lab
                    except LabError:
                        self._stop.set()
                        raise train.Stopped() from None

                for index, entry in enumerate(record["plan"]):
                    key = _key(entry["arm"], entry["seed"])
                    if key in record["arms"]:
                        continue
                    left = deadline - self.clock()
                    if left <= 0:
                        return "time limit"
                    self._update(arm=entry["arm"], seed=entry["seed"], index=index, step=0,
                                 steps=record["settings"]["steps"], curve=[])
                    trained = train.train(training, entry["arm"], entry["seed"], record["settings"], check=check,
                                          check_stop=check_stop, max_seconds=min(self.student_seconds, left),
                                          progress=lambda step, curve: self._update(step=step, curve=list(curve)))
                    if trained.ended != "complete":
                        return trained.ended
                    size = self.store.write_weights(record["id"], entry["arm"], entry["seed"], trained.model)
                    arm_record = {key: value for key, value in trained.record().items() if key != "settings"}
                    record["arms"][key] = {**arm_record, "weights_bytes": size, "finished": _now()}
                    self.store.write_record(record)
                    self._update(done=len(record["arms"]))
                return None

            ended = self.knowledge.inspect(work)
            if ended == "stopped":
                state = "stopped"
            elif ended == "time limit":
                state = "stopped"
                error = {"code": "distil_time_limit", "message": "The training reached its time limit and stopped; the "
                         "arms finished are kept.", "hint": "Resume to train the rest."}
        except LabError as failure:
            state, error = "failed", {"code": failure.code, "message": failure.message, "hint": failure.hint}
        except Exception:  # noqa: BLE001 - a job never leaves its record training, nor the lab busy
            state, error = "failed", {"code": "distil_failed", "message": "The training stopped on an error; the arms "
                                      "finished are kept.", "hint": "Resume to try again."}
        finally:
            record.update(state=state, error=error)
            record["runs"] = [*record["runs"][:-1], {**record["runs"][-1], "ended": _now(), "state": state,
                                                     "reason": (error or {}).get("code"),
                                                     "load_end": self.load()}]
            try:
                self.store.write_record(record)
            except (OSError, ValueError, LabError):
                pass
            with self._lock:
                self._running = None
                self._progress = None

    # ---- scoring on the authored test split, once ----

    def _reads(self, student_id: str) -> "evaluate.TestReads":
        return evaluate.TestReads(read=lambda: self.store.read_test_reads(student_id),
                                  write=lambda raw: self.store.write_test_reads(student_id, raw))

    def _own_reads(self, student_id: str) -> list[dict] | None:
        """This student's own openings of the test split: none yet, or None when its record cannot be read."""
        if not self.store.has(student_id, TEST_READS):
            return []
        return self._reads(student_id).reads() if self._readable_reads(student_id) else None

    def _readable_reads(self, student_id: str) -> bool:
        raw = self.store.read_test_reads(student_id)
        if raw is None:
            return False
        try:
            return isinstance(json.loads(raw).get("reads"), list)
        except (ValueError, RecursionError, UnicodeDecodeError, AttributeError):
            return False

    def evaluate(self, student_id: str, body: dict, *, describe: Callable[[str], dict]) -> dict:
        """Check, describe the teacher, then score in the background. Contacts Ollama: only from the person's press."""
        record = self.store.record(student_id)
        if record["state"] != "complete":
            raise _refused("distil_student_not_trained", "This student's training has not ended complete, so it cannot "
                           "be scored.", "Resume its training, then score it.")
        self.lab_reads()  # refused, before anything is sent, when the lab's count cannot be read
        change = body.get("change")
        change = change.strip() if isinstance(change, str) and change.strip() else None
        if self.store.has(student_id, TEST_READS):
            if not self._readable_reads(student_id):
                raise _refused("distil_test_reads_damaged", "This student's record of its test reads cannot be read, so "
                               "the lab cannot tell how often the test split was opened for it.",
                               "Train a new student to score it.")
            if self._reads(student_id).reads() and change is None:
                raise _refused("distil_test_read_again", "This student has already been scored on the authored test "
                               "split once, and each further read of the test split is recorded with its reason.",
                               "Give the reason for scoring it again; it is kept beside the first read.")
        rows = self._rows_intact(record)
        self._check_can_start()
        ollama.local_only_required()
        options = {"general": bool(body.get("include_teacher_general")),
                   "reference": bool(body.get("include_small_reference"))}
        token = self.gate.claim("A student is being scored with the teacher")
        try:
            facts = describe(record["teacher"]["model"])  # by the press: the version and digest now
            changed = []
            if facts.get("version") != record["teacher"].get("version"):
                changed.append(f"Ollama's version is {facts.get('version')} now; the set was written with "
                               f"{record['teacher'].get('version')}")
            if facts.get("digest") != record["teacher"].get("digest"):
                changed.append(f"the model {record['teacher']['model']} is not the copy the set was written with (its "
                               "digest differs)")
            if changed:
                raise _refused("distil_teacher_changed", "The teacher has changed since this student's set was made: "
                               f"{'; '.join(changed)}. Its labels on the test split would be another teacher's.",
                               "Score it with the set's Ollama and model if you can put them back; otherwise write a "
                               "new set and train a student on it.")
            with self._lock:
                if self._closed:
                    raise _closed()
                if self._running is not None:
                    raise _busy("A student is being trained")
                record["evaluation"] = {"state": "running", "started": _now(), "ended": None, "options": options,
                                        "change": change, "error": None, "load_start": self.load()}
                self.store.write_record(record)
                self._running = {"id": student_id, "kind": "evaluation"}
                self._progress = {"stage": "opening the test split"}
                self._stop.clear()
                # The reply is the state just written, taken before the job opens the test split.
                reply = {**json.loads(json.dumps(record)), "progress": dict(self._progress),
                         "result": self.store.evaluation(student_id),
                         "test_reads": self._own_reads(student_id),
                         "test_split": self.test_split()}
                self._thread = threading.Thread(target=self._evaluate,
                                                args=(record, rows, options, change, facts, token),
                                                name=THREAD + "-score", daemon=True)
                self._thread.start()
        except BaseException:
            self.gate.release(token)
            raise
        return reply

    def _loaded(self, record: dict) -> dict:
        trained = {}
        for entry in record["plan"]:
            arm, seed = entry["arm"], entry["seed"]
            state = self.store.read_weights(record["id"], arm, seed)
            if state is None:
                raise _refused("distil_student_weights", f"The weights of the {arm} student of seed {seed} cannot be "
                               "read.", "Train a new student.")
            model = train.make_model(record["settings"], seed)
            model.load_state_dict(state)
            model.eval()
            done = record["arms"][_key(arm, seed)]
            trained[(arm, seed)] = train.Trained(model=model, arm=arm, seed=seed, settings=dict(record["settings"]),
                                                 curve=done.get("curve") or [], seconds=done.get("seconds") or 0.0,
                                                 steps_done=done.get("steps_done") or 0, ended=done.get("ended"),
                                                 threads=done.get("threads") or 0)
        return trained

    def _evaluate(self, record: dict, rows: list[dict], options: dict, change: str | None, facts: dict, token) -> None:
        state, error, result = "complete", None, None
        deadline = self.clock() + MAX_EVALUATION_SECONDS
        try:
            labeller = teacher.Teacher(self.transport())
            model_name = record["teacher"]["model"]
            outside = task.load_outside()
            # Counted in the lab first, then the one opening of the test split for this student (or a
            # further one, with its reason).
            read_number = self._count_read(record, change)
            items = self._reads(record["id"]).open(record["configuration"], change=change, items=self.test_items())

            def go_on():
                if self._stop.is_set() or self._closed:
                    raise _refused("distil_evaluation_stopped", "The lab is stopping, so the scoring stopped; nothing "
                                   "was kept. The test split's read is recorded.", "Score it again, giving the reason.")
                if self.clock() > deadline:
                    raise _refused("distil_evaluation_time", "The scoring reached its limit of "
                                   f"{MAX_EVALUATION_SECONDS // 60} minutes; nothing was kept. The test split's read is "
                                   "recorded.", "Check that Ollama is answering, then score it again with the reason.")

            calls = {}
            labelled = [item.query for item in items] + [entry["query"] for entry in outside
                                                         if entry["kind"] != "general"]
            for number, query in enumerate(labelled, 1):
                go_on()
                self._update(stage="the teacher labels the test queries and outside strings", done=number - 1,
                             of=len(labelled))
                calls[query] = labeller.label(model_name, query)
            general = None
            if options["general"]:
                replies, asker = {}, experiment.GeneralTeacher(self.transport())
                asked = [entry for entry in outside if entry["kind"] == "general"]
                for number, entry in enumerate(asked, 1):
                    go_on()
                    self._update(stage="the teacher answers the general requests", done=number - 1, of=len(asked))
                    replies[entry["query"]] = asker.reply(model_name, entry["query"])
                general = SimpleNamespace(reply=lambda model, query: replies[query])
            reference = None
            if options["reference"]:
                reference = {}
                for number, item in enumerate(items, 1):
                    go_on()
                    self._update(stage=f"the reference {REFERENCE} labels the test queries", done=number - 1,
                                 of=len(items))
                    try:
                        reference[item.id] = labeller.label(REFERENCE, item.query).label
                    except LabError as failure:
                        reference = {"error": {"code": failure.code, "message": failure.message, "hint": failure.hint}}
                        break
            self.gate.release(token)
            go_on()
            self._update(stage="scoring the students", done=None, of=None)
            trained = self._loaded(record)
            cached = SimpleNamespace(label=lambda model, query: calls[query])
            opened = SimpleNamespace(open=lambda configuration, change=None: items)

            def score(check_stop):
                return experiment.final(rows, record["configuration"], opened, cached,
                                        dev_items=development_only(task.load_authored().dev, "Scoring on development"),
                                        outside_items=outside, general=general, trained=trained)

            # The test split is read and labelled by now: work the knowledge-base lab started
            # meanwhile is waited for (to the job's limit, or Stop), not allowed to end the
            # scoring with the read spent and nothing kept.
            while True:
                go_on()
                try:
                    result = self.knowledge.inspect(score)
                    break
                except LabError as failure:
                    if failure.code != "knowledge_busy":
                        raise
                    self._update(stage="waiting for the knowledge-base lab to finish its work")
                    self._stop.wait(1.0)
            teacher_answers = result["answers"]["teacher"]
            if isinstance(reference, dict) and "error" not in reference:
                result["models"][REFERENCE] = experiment.score_all(REFERENCE, items, reference,
                                                                   teacher_answers=teacher_answers)
                result["answers"][REFERENCE] = reference
            elif isinstance(reference, dict):
                result["reference_error"] = reference["error"]
            result.update(
                about="This person's own student, scored on the authored test split by its own read (its "
                      "test_reads.json); not a second read of the lesson's recorded result.",
                student_id=record["id"], set_id=record["set_id"], teacher=facts, change=change,
                made=_now(), test_ids=[item.id for item in items], test_split_read_in_this_lab=read_number)
        except LabError as failure:
            state, error = "failed", {"code": failure.code, "message": failure.message, "hint": failure.hint}
        except Exception:  # noqa: BLE001 - a job never leaves its record running, nor the lab busy
            state, error = "failed", {"code": "distil_evaluation_failed", "message": "The scoring stopped on an error; "
                                      "nothing was kept. The test split's read is recorded.",
                                      "hint": "Score it again, giving the reason."}
        finally:
            self.gate.release(token)
            if result is not None and state == "complete":
                try:
                    self.store.write_evaluation(record["id"], result)
                except (OSError, ValueError, LabError):
                    state, error = "failed", {"code": "distil_evaluation_unsaved", "message": "The scores could not be "
                                              "saved.", "hint": "Check the data folder, then score it again."}
            record["evaluation"] = {**(record.get("evaluation") or {}), "state": state, "ended": _now(),
                                    "error": error, "load_end": self.load()}
            try:
                self.store.write_record(record)
            except (OSError, ValueError, LabError):
                pass
            with self._lock:
                self._running = None
                self._progress = None

    # ---- the lab stopping ----

    def wait(self, seconds: float | None = None) -> None:
        """Wait for the job's thread to end, for at most `seconds` (None: for as long as it takes)."""
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    def shutdown(self) -> None:
        """Stop the job going (between updates, or between teacher calls), wait for it, refuse every start."""
        with self._lock:
            self._closed = True
            self._stop.set()
        self.wait(ollama.DISTIL_LABEL.overall_seconds + 30)

    def reset(self) -> None:
        """After a data reset: nothing is going (the reset refuses while a job is), so forget nothing but the state."""
        with self._lock:
            self._running = None
            self._progress = None

