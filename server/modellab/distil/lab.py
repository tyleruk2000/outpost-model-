"""The distillation lesson as one service (`app.state.distil`): sets, students, the teacher check and the overview.

The app makes one `DistilLab` at start-up and stops it at shutdown. It holds:

- the set jobs (`generate.SetJobs` with the topic task's `topics.Pipeline`);
- the students (`student_jobs.StudentJobs`);
- `TeacherGate`, the one teacher job at a time other than a set (the teacher check, a
  student being scored). A set, the check and a scoring job refuse each other, and each
  refuses, and is refused by, an edge bench or an Ollama reference timing through the lock
  the edge lesson shares with the Model tree (`admission`): each would change the other's
  timings (the design's "Refusals"). Other Ollama work going (`others()`, the evaluation
  lesson's `ollama_work`) refuses a teacher job too. A training job is none of these: it
  holds the knowledge-base lab's lease instead (`student_jobs`).

Only these contact the person's local Ollama, each only from a press on the page (the
routes need the page's header): the teacher check, starting or resuming a set, and
scoring a student. Opening the page, the overview, the saved sets and students, Re-run
cleaning, training and Save as a dataset contact nothing.

**Save as a dataset** writes a set's cleaned training lines through the lab's one dataset
writer (`datasets.store.create_dataset`, the code behind `POST /api/datasets`), as pasted
text: one line a query, with `>` and its label (the student's format), or the queries
alone. The text source's title names the set and the teacher; the set's folder keeps a
record of each dataset saved from it (`datasets.json`).
"""

import json
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime

from pydantic import ValidationError

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

from . import check, experiment, generate, task, teacher, topics, train
from .generate import MAX_JOB_SECONDS as SET_JOB_SECONDS
from .generate import MAX_SETS, MAX_SETS_BYTES, SetJobs
from .student_jobs import CHOSEN, MAX_EVALUATION_SECONDS, MAX_SEEDS, MIN_LINES_PER_LABEL, REFERENCE, StudentJobs
from .student_jobs import MAX_JOB_SECONDS as TRAINING_JOB_SECONDS
from .student_jobs import development_only
from .students import MAX_STUDENTS, MAX_STUDENTS_BYTES

CHECK_FILE = "teacher-check.json"
DATASETS_FILE = "datasets.json"
MAX_CHECK_BYTES = 2 * 1024 * 1024
MAX_DATASETS_RECORD_BYTES = 256 * 1024
DATASET_FORMS = ("labelled", "queries")
# The teacher's name in a saved dataset's title is cut to this, so the title (with the set's id
# and the words around it, about 110 characters) stays within the 200 the datasets allow.
TITLE_MODEL_CHARACTERS = 80
# Measured on the owner's Mac (12 cores) on 28 December 2026, with another project loading
# it: each candidate's three seeds as phase 3 trained them (4 threads, from its committed
# development record), and one Tiny student of 2,000 updates trained in phase 3b the way a
# student job trains it, at 6 threads (the server's count, half the cores). The page shows
# them as measurements on one busy machine, with the load beside each; a student's own
# record keeps its own seconds.
TRAINING_TIMES = [
    {"candidate": "tiny-500", "threads": 4, "seconds": [76.53, 83.72, 88.84], "load_1m": [53.89, 57.38],
     "measured": "phase 3"},
    {"candidate": "tiny-2000", "threads": 4, "seconds": [333.02, 353.18, 398.38], "load_1m": [53.89, 55.27],
     "measured": "phase 3"},
    {"candidate": "tiny-2000-dropout-0.2", "threads": 4, "seconds": [424.12, 485.1, 474.42],
     "load_1m": [53.89, 65.81], "measured": "phase 3"},
    {"candidate": "small-1000-dropout-0.2", "threads": 4, "seconds": [720.16, 757.57, 688.53],
     "load_1m": [53.89, 55.93], "measured": "phase 3"},
    {"candidate": "tiny-2000", "threads": 6, "seconds": [892.4], "load_1m": [61.8, 69.8], "measured": "phase 3b"},
]
TRAINING_TIMES_NOTE = ("Seconds to train one seed on the owner's Mac (12 cores) on 28 December 2026, while another "
                       "project kept its load average between 54 and 70. Each is one measurement on one busy "
                       "machine; the 6-thread run was slower than the 4-thread ones under a higher load.")
# The one real default set, phase 2 (`tests/fixtures/distil/recorded_set/summary.json`; a test
# checks these against it): 336 generation calls, then one labelling call for each line the
# funnel kept before that step, on the owner's Mac with other agents working. A plan's time is
# worked out from these medians and shown with them as its basis, never as a promise.
SET_TIMES = {
    "set_id": "s-20261228-051601177-fa4217", "made": "2026-12-28", "model": "qwen3:1.7b", "version": "0.40.16",
    "calls": 336, "generation_seconds": 731.99, "generation_call_ms": {"median": 1862.5, "min": 360.1, "max": 11813.2},
    "tokens_per_second": 37.8, "labelling_calls": 1923, "labelling_seconds": 597.86,
    "labelling_call_ms": {"median": 306.6, "min": 177.6, "max": 906.4},
    "labelled_per_line_asked": round(1923 / 3360, 4), "load_1m": {"min": 52.81, "max": 85.39}, "cores": 12,
    "bytes": 22912597,
}
SET_TIMES_NOTE = ("Worked out from the one real default set (28 December 2026, qwen3:1.7b on the owner's Mac, load "
                  "average 53 to 85 on 12 cores with other programs working): its median time per generation call, "
                  "and per labelling call times the share of lines asked for that reached the labelling step. "
                  "Your computer, your teacher and how busy both are will change it; loading the teacher again "
                  "after another model adds seconds each time.")


def plan_estimate(settings: dict, calls: int) -> dict:
    """A plan's time and disk, worked out from the recorded set (`SET_TIMES`), with that basis."""
    lines = calls * settings["count"]
    labelling = round(lines * SET_TIMES["labelled_per_line_asked"])
    generation_s = calls * SET_TIMES["generation_call_ms"]["median"] / 1000
    labelling_s = labelling * SET_TIMES["labelling_call_ms"]["median"] / 1000
    per_line = SET_TIMES["bytes"] / (SET_TIMES["calls"] * 10)
    return {"generation_seconds": round(generation_s), "labelling_calls": labelling,
            "labelling_seconds": round(labelling_s), "seconds": round(generation_s + labelling_s),
            "bytes": round(lines * per_line), "basis": SET_TIMES, "note": SET_TIMES_NOTE}


def authored_test() -> tuple:
    """The authored test split, opened only by a student's scoring through its `TestReads` (tests replace this)."""
    return task.load_authored().test


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class TeacherGate:
    """One teacher job at a time (besides a set, which keeps its own), refused while excluded work goes."""

    def __init__(self, admission, excluded: Callable[[], str | None]):
        self.admission = admission
        self.excluded = excluded
        self._lock = threading.Lock()
        self._held: tuple[object, str] | None = None

    def busy(self) -> str | None:
        """What the teacher job holding the gate is doing, or None."""
        with self._lock:
            return self._held[1] if self._held is not None else None

    def claim(self, what: str) -> object:
        """Take the gate for `what`, refused while excluded work or another teacher job goes; returns a token."""
        with self.admission:
            reason = self.excluded()
            if reason:
                raise LabError("distil_shared", f"{reason}, and the teacher's calls would share Ollama with it.",
                               "Wait for it to finish, then try again.", 409)
            with self._lock:
                if self._held is not None:
                    raise LabError("distil_teacher_busy", f"{self._held[1]}.", "Wait for it to finish, then try again.",
                                   409)
                token = object()
                self._held = (token, what)
                return token

    def release(self, token: object) -> None:
        """Give the gate back, if `token` still holds it."""
        with self._lock:
            if self._held is not None and self._held[0] is token:
                self._held = None

    @contextmanager
    def held(self, what: str):
        """Hold the gate for `what` while the block runs."""
        token = self.claim(what)
        try:
            yield
        finally:
            self.release(token)


class DistilLab:
    """Every part of the lesson the routes reach. `transport` is a test's `httpx.MockTransport` (None: Ollama's)."""

    def __init__(self, data_dir, *, knowledge, admission=None, excluded: Callable[[], str | None] = lambda: None,
                 others: Callable[[], list[str]] = lambda: [], test_items=None, bus=None):
        self.data_dir = data_dir
        self.bus = bus
        self.admission = admission or threading.Lock()
        self._excluded = excluded
        self._others = others
        self._closed = False
        self.holding_lock = threading.RLock()  # a deletion holds it; every start takes it briefly
        self.gate = TeacherGate(self.admission, self._gate_excluded)
        self.sets = SetJobs(data_dir, topics.Pipeline(), describe=self.describe, transport=None,
                            others=self._set_others, admission=self.admission)
        self.students = StudentJobs(data_dir, self.sets, knowledge=knowledge, gate=self.gate,
                                    transport=lambda: self.transport,
                                    test_items=test_items or (lambda: authored_test()))

    @property
    def transport(self):
        """A test's `httpx.MockTransport` for every call of the lesson, or None (the configured local Ollama)."""
        return self.sets.transport

    @transport.setter
    def transport(self, value) -> None:
        """Set the transport every call of the lesson uses (None: the configured local Ollama)."""
        self.sets.transport = value

    # ---- who refuses whom ----

    def _gate_excluded(self) -> str | None:
        running = self.sets.running()
        if running is not None:
            return "A synthetic set is being written"
        found = self._excluded()
        if found:
            return found
        other = self._others()
        return f"Other Ollama work is going ({'; '.join(other)})" if other else None

    def _set_others(self) -> list[str]:
        found = []
        held = self.gate.busy()
        if held:
            found.append(held[0].lower() + held[1:])
        excluded = self._excluded()
        if excluded:
            found.append(excluded[0].lower() + excluded[1:])
        return found + list(self._others())

    def teacher_busy(self) -> str | None:
        """Teacher work of this lesson going now (a set being written, the check, a student being scored), or None."""
        running = self.sets.running()
        if running is not None:
            return "A synthetic set is being written"
        return self.gate.busy()

    def busy(self) -> str | None:
        """Any work of this lesson going now, as a clause, or None."""
        return self.teacher_busy() or self.students.busy()

    def describe(self, model: str) -> dict:
        """What Ollama reports about `model` (`teacher.Teacher.describe`), through the lesson's transport."""
        return teacher.Teacher(self.transport).describe(model)

    @contextmanager
    def holding(self):
        """Hold the lock every start takes, so nothing starts while the block runs."""
        with self.holding_lock:
            yield

    def _start(self, function, *args):
        with self.holding_lock:
            if self._closed:
                raise LabError("distil_closed", "The lab is stopping, so nothing can start.", "Start the lab again.",
                               503)
            return function(*args)

    # ---- the overview (contacts nothing) ----

    def overview(self) -> dict:
        """The page's overview: the task, the plan's defaults, the candidates, the limits, the counts, what is
        going and the last teacher check. Contacts nothing."""
        sets = self.list_sets()
        students = self.students.students()
        return {
            "task": {"labels": list(task.LABELS), "guide": [{"label": label, "covers": text}
                                                            for label, text in task.GUIDE.items()],
                     "alphabet": task.ALPHABET, "separator": task.SEPARATOR, "styles": list(task.STYLES),
                     "generation_template": task.GENERATION_TEMPLATE, "question": task.QUESTION,
                     "authored": {"dev": len(task.load_authored().dev), "test": len(task.load_authored().test),
                                  "outside": len(task.load_outside())}},
            "plan_defaults": {key: value for key, value in topics.DEFAULTS.items()},
            "candidates": [{**candidate, "settings": experiment.candidate_settings(candidate)}
                           for candidate in experiment.CANDIDATES],
            "chosen": CHOSEN,
            "limits": self.limits(),
            "estimates": {"training": TRAINING_TIMES, "note": TRAINING_TIMES_NOTE},
            "counts": {"sets": len(sets), "students": len(students)},
            "busy": {"set": self.sets.running()["id"] if self.sets.running() else None,
                     "teacher": self.gate.busy(), "student": self.students.running(),
                     "excluded": self._gate_excluded()},
            "teacher_check": self.teacher_check_record(),
            "test_split": self.students.test_split(),
            "contacts": "nothing: this overview reads the lesson's files only",
        }

    @staticmethod
    def limits() -> dict:
        """Every limit of the lesson: sets, students, the jobs' times and each kind of Ollama call's."""
        def of(limits):
            return {"read_seconds": limits.read_seconds, "overall_seconds": limits.overall_seconds,
                    "max_reply_bytes": limits.max_reply_bytes}
        return {
            "calls_per_set": topics.MAX_CALLS, "lines_per_set": topics.MAX_RAW_LINES,
            "template_bytes": task.MAX_TEMPLATE_BYTES, "sets": MAX_SETS, "sets_bytes": MAX_SETS_BYTES,
            "set_job_seconds": SET_JOB_SECONDS, "students": MAX_STUDENTS, "students_bytes": MAX_STUDENTS_BYTES,
            "seeds": MAX_SEEDS, "steps": train.MAX_STEPS, "student_seconds": train.MAX_SECONDS,
            "training_job_seconds": TRAINING_JOB_SECONDS, "evaluation_seconds": MAX_EVALUATION_SECONDS,
            "min_lines_per_label": MIN_LINES_PER_LABEL, "reference": REFERENCE,
            "calls": {"label": of(ollama.DISTIL_LABEL), "generate": of(ollama.DISTIL_GENERATE),
                      "general": of(ollama.DISTIL_GENERAL)},
        }

    # ---- the teacher check (contacts Ollama, from the press) ----

    def teacher_check(self, model: str) -> dict:
        """Check `model` as the teacher on the authored development split, holding the gate, and keep the record."""
        def run():
            ollama.local_only_required()
            with self.gate.held("The teacher is being checked"):
                result = check.run(teacher.Teacher(self.transport), model,
                                   items=development_only(task.load_authored().dev, "The teacher check"))
            record = {**result.record, "saved": _now()}
            self._write_check(record)
            return record
        return self._start(run)

    def _write_check(self, record: dict) -> None:
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_CHECK_BYTES:
            raise LabError("distil_check_large", "The teacher check's record is larger than the lab keeps.",
                           "Check the model in Ollama.", 502)
        try:
            with Folder.registered(self.data_dir) as root, root.folder("distil", create=True) as folder:
                folder.write(CHECK_FILE, raw, durable=True, strict=True)
        except UnsafeFile:
            raise LabError("distil_folder", "The distillation lesson's folder in the data folder is not a plain folder "
                           "(it may be a link), so the lab wrote nothing there.", "Remove the link or move it away.",
                           409) from None

    def teacher_check_record(self) -> dict | None:
        """The teacher check kept last, or None when there is none or it cannot be read."""
        try:
            with Folder.registered(self.data_dir) as root, root.folder("distil") as folder, \
                    folder.open(CHECK_FILE, "rb") as stream:
                raw = stream.read(MAX_CHECK_BYTES + 1)
        except (OSError, UnsafeFile):
            return None
        if len(raw) > MAX_CHECK_BYTES:
            return None
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            return None
        return value if isinstance(value, dict) else None

    # ---- sets ----

    def list_sets(self) -> list[dict]:
        """Every set, newest first, with its counts; a set whose plan cannot be read is listed as damaged."""
        found = []
        for set_id in reversed(self.sets.store.ids()):
            try:
                record = self.sets.get(set_id)
            except LabError:
                found.append({"id": set_id, "damaged": True, "error": {
                    "code": "distil_set_damaged", "message": f"The set {set_id} is kept in a plan the lab cannot read.",
                    "hint": "Delete it in Storage, or put its files back as they were."}})
                continue
            funnel = self.sets.funnel(set_id)
            found.append({"id": set_id, "created": record.get("created"), "state": record.get("state"),
                          "phase": record.get("phase"), "calls": record.get("calls"),
                          "teacher": {key: (record.get("teacher") or {}).get(key) for key in ("model", "digest",
                                                                                              "version")},
                          "progress": record.get("progress"), "error": record.get("error"),
                          "counts": (funnel or {}).get("counts"), "students": self.students.students_of(set_id)})
        return found

    def get_set(self, set_id: str) -> dict:
        """One set's plan and progress, with its funnel, the datasets saved from it and its students."""
        record = self.sets.get(set_id)
        return {**record, "funnel": self.sets.funnel(set_id), "datasets": self.saved_datasets(set_id),
                "students": self.students.students_of(set_id)}

    def plan(self, spec: dict) -> dict:
        """What a set with these settings would do, before anything is sent: its calls, the exact text of call 1,
        the time and disk worked out from the recorded set, and every reason it cannot run. Contacts nothing."""
        settings, refusals = topics.settings(spec if isinstance(spec, dict) else {})
        calls = len(task.LABELS) * len(task.STYLES) * settings["repeats"] if isinstance(settings["repeats"], int) \
            and not isinstance(settings["repeats"], bool) and settings["repeats"] >= 1 else 0
        first = None
        if not refusals:
            call = topics.planned_calls({**settings, "repeats": 1})[0]
            first = {"number": call.number, **call.meta, "prompt": call.prompt,
                     "body": topics.generation_body(settings, call)}
        # The funnel's own list of steps, in its order, from the code that runs them on nothing.
        steps = [{"id": stage["id"], "label": stage["label"]}
                 for stage in topics.clean(topics.DEFAULTS, [], [], [], {})[0]["stages"]]
        return {"settings": settings, "refusals": refusals, "calls": calls, "steps": steps,
                "lines_asked": calls * settings["count"] if not refusals else None,
                "first_call": first, "estimate": plan_estimate(settings, calls) if not refusals else None,
                "kept": {"sets": len(self.sets.store.ids()), "max_sets": MAX_SETS,
                         "bytes": self.sets.store.total_bytes(), "max_bytes": MAX_SETS_BYTES},
                "contacts": "nothing: a plan is worked out by the lab's own code"}

    def lines(self, set_id: str, *, split: str, label: str | None, offset: int, limit: int) -> dict:
        """A page of the set's kept lines (`set.jsonl`): each line, its label for training, the label it was written
        for, its split, call and style, and the teacher's top probability. Generated lines only, so no authored
        query is among them. Contacts nothing."""
        self.sets.get(set_id)  # refused for a set that is not kept
        rows = self.sets.rows(set_id)
        chosen = [row for row in rows if (split == "all" or row.get("split") == split)
                  and (label is None or row.get("label") == label)]
        fields = ("text", "label", "written_for", "split", "call", "style", "top_p")
        return {"set_id": set_id, "split": split, "label": label, "total": len(chosen), "kept": len(rows),
                "offset": offset, "limit": limit,
                "lines": [{key: row.get(key) for key in fields} for row in chosen[offset:offset + limit]]}

    def entry(self, set_id: str, kind: str, number: int) -> dict:
        """One entry of the set's journals as kept: a generation call by its number (`journal.jsonl`) or the
        `number`th labelling call (`relabel.jsonl`, from 1). The request is rebuilt from the plan with the code that
        sent it, and `matches_journal` says whether its SHA-256 is the one the journal kept; the reply is the bytes
        received. For a labelling call, `tokens` is the teacher's 20 listed tokens where the label's value starts,
        each with the label the read-out counted it for (`teacher.token_view`). Contacts nothing."""
        record = self.sets.get(set_id)
        journal = self.sets.journal(set_id) if kind == "generate" else self.sets.relabels(set_id)
        entries = journal.entries()
        if kind == "generate":
            # A call tried again (Resume after a failure) is shown by its latest attempt that ended ok, else its last.
            attempts = [entry for entry in entries if entry.get("call") == number]
            done = [entry for entry in attempts if entry.get("ended") == "ok"]
            found = (done or attempts or [None])[-1]
        else:
            found = entries[number - 1] if 1 <= number <= len(entries) else None
        if found is None:
            raise LabError("distil_entry_missing", f"This set's journal has no {kind} entry {number}.",
                           f"It holds {len(entries):,}.", 404)
        settings = record["settings"]
        body = None
        if kind == "generate":
            call = next((call for call in self.sets.pipeline.planned_calls(settings) if call.number == number), None)
            if call is not None:
                body = generate.encode(self.sets.pipeline.generation_body(settings, call))
        elif isinstance(found.get("text"), str):
            # The labelling request as the job made it, through `labelling_body`, which refuses a test query: no
            # labelling call can have sent one, and this read never shows one, whatever the journal holds.
            try:
                body = generate.encode(self.sets.pipeline.labelling_body(settings["model"], found["text"]))
            except topics.TestQuerySent:
                raise LabError("distil_entry_test_query", "This journal entry holds a query of the authored test "
                               "split, which the lab never shows.", "No labelling call sends one; the journal has "
                               "been changed outside the lab.", 409) from None
        reply = generate.reply_bytes(found)
        tokens = None
        if kind == "label" and body is not None and reply is not None and found.get("ended") == "ok":
            try:
                tokens = teacher.token_view(teacher.read_reply(found["text"], 0, body, reply, 200, 0.0))
            except LabError:
                tokens = None
        fields = ("call", "meta", "options") if kind == "generate" else ("text",)
        return {"set_id": set_id, "kind": kind, "number": number, "of": len(entries),
                "fields": {key: found.get(key) for key in fields},
                "request": body.decode("utf-8") if body is not None else None,
                "request_sha256": teacher.sha256(body) if body is not None else None,
                "matches_journal": body is not None and teacher.sha256(body) == found.get("request_sha256"),
                "reply": reply.decode("utf-8", errors="replace") if reply is not None else None,
                "reply_sha256": found.get("reply_sha256"), "reply_bytes": found.get("reply_bytes"),
                "ended": found.get("ended"), "status": found.get("status"), "error": found.get("error"),
                "lab_ms": found.get("lab_ms"), "metrics": found.get("metrics"), "at": found.get("at"),
                "load_1m": found.get("load_1m"), "tokens": tokens,
                "contacts": "nothing: read from the set's journal"}

    def start_set(self, spec: dict) -> dict:
        """Start a set (`SetJobs.start`) unless the lab is stopping."""
        return self._start(self.sets.start, spec)

    def resume_set(self, set_id: str) -> dict:
        """Resume a set (`SetJobs.resume`) unless the lab is stopping."""
        return self._start(self.sets.resume, set_id)

    def clean_set(self, set_id: str, cleaning: dict) -> dict:
        """Re-run a set's cleaning (`SetJobs.clean`) unless the lab is stopping."""
        return self._start(self.sets.clean, set_id, cleaning)

    # ---- Save as a dataset (through the lab's one dataset writer) ----

    def saved_datasets(self, set_id: str) -> list:
        """The datasets saved from the set (its `datasets.json`), or none when it cannot be read."""
        value = self.sets.store.read_json(set_id, DATASETS_FILE, limit=MAX_DATASETS_RECORD_BYTES)
        return value.get("datasets", []) if isinstance(value, dict) and isinstance(value.get("datasets"), list) else []

    def save_dataset(self, set_id: str, form: str, name: str | None) -> dict:
        """Save the set's training lines as a lab dataset (labelled, or queries alone) and record it with the set."""
        from modellab.datasets.routes import NewDataset
        from modellab.datasets.store import create_dataset

        def run():
            record = self.sets.get(set_id)
            if self.sets.running() is not None and self.sets.running()["id"] == set_id:
                raise LabError("distil_set_busy", "This set is being written now.", "Wait for it or stop it.", 409)
            rows = [row for row in self.sets.rows(set_id) if row.get("split") == "train"]
            if not rows:
                raise LabError("distil_set_empty", "This set has no training lines yet.",
                               "Write the set, or resume it, then clean it.", 422)
            lines = [f"{row['text']}{task.SEPARATOR}{row['label']}" if form == "labelled" else row["text"]
                     for row in rows]
            facts = record.get("teacher") or {}
            model = facts.get("model") or "the teacher"
            if len(model) > TITLE_MODEL_CHARACTERS:  # the title stays within the datasets' limit for one
                model = model[:TITLE_MODEL_CHARACTERS - 1] + "…"
            title = (f"Synthetic set {set_id}: {len(lines):,} search queries written and labelled by {model} through "
                     "this computer's Ollama" if form == "labelled" else
                     f"Synthetic set {set_id}: {len(lines):,} search queries written by {model} through this "
                     "computer's Ollama, without labels")
            # The request `POST /api/datasets` would be given, checked by its own model, then made
            # by the same call the route makes: one writer of datasets.
            try:
                parsed = NewDataset.model_validate({"name": name or f"Distilled set {set_id}", "sources": [
                    {"type": "text", "title": title, "text": "\n".join(lines) + "\n"}]})
            except ValidationError as error:
                problems = "; ".join(str(problem.get("msg", "")) for problem in error.errors())
                raise LabError("distil_dataset_refused", f"This dataset cannot be made: {problems}.",
                               "Choose a shorter name.", 422) from None
            made = create_dataset(self.data_dir, parsed.name, parsed.source_dir, parsed.sources, self.bus,
                                  parsed.cleaning, private=parsed.private, processor=parsed.processor)
            entry = {"dataset_id": made.id, "name": made.name, "form": form, "lines": len(lines), "made": _now(),
                     "title": title,
                     "provenance": {"set_id": set_id, "teacher": {key: facts.get(key) for key in
                                                                  ("model", "version", "digest")},
                                    "written_by": "a local model through Ollama on this computer",
                                    "split": "the set's training lines (the held-back lines are not included)"},
                     "licence": {"read": False, "words": "The teacher's licence, as Ollama reports it, was not read by "
                                 "the lab. Read it before using what a model writes outside this lab."}}
            saved = [*self.saved_datasets(set_id), entry]
            self.sets.store.write_json(set_id, DATASETS_FILE, {"datasets": saved}, limit=MAX_DATASETS_RECORD_BYTES)
            return {"dataset": {"id": made.id, "name": made.name, "status": made.status}, "saved": entry}
        return self._start(run)

    # ---- students ----

    def start_student(self, body: dict) -> dict:
        """Train a student (`StudentJobs.start`) unless the lab is stopping."""
        return self._start(self.students.start, body)

    def resume_student(self, student_id: str) -> dict:
        """Resume a student's training (`StudentJobs.resume`) unless the lab is stopping."""
        return self._start(self.students.resume, student_id)

    def evaluate_student(self, student_id: str, body: dict) -> dict:
        """Score a student (`StudentJobs.evaluate`) unless the lab is stopping."""
        return self._start(lambda: self.students.evaluate(student_id, body, describe=self.describe))

    # ---- the lab stopping, and a reset ----

    def shutdown(self) -> None:
        """Refuse every start from now on, then stop the student and set jobs and wait for them."""
        with self.holding_lock:
            self._closed = True
        self.students.shutdown()
        self.sets.shutdown()

    def reset(self) -> None:
        """After a data reset, forget the student jobs' state (`StudentJobs.reset`)."""
        self.students.reset()

