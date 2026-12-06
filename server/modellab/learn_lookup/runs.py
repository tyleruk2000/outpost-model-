"""One learn-or-look-up comparison at a time: train, ask, check and save the record.

A run holds the knowledge-base lab's work lease (as the thinking lesson does), so a
data reset or another knowledge-base job waits for it. It trains three small GPTs in
this process on the CPU, asks every fixed question of four arms against snapshot 1,
then asks again after the note changed (snapshot 2), and saves one record under
`knowledge_bases/learn_lookup/<id>.json`. A stopped or failed run saves nothing.
"""

from collections import OrderedDict
from dataclasses import asdict, replace
from datetime import UTC, datetime
import hashlib
import platform
import threading
from time import perf_counter
from uuid import uuid4
import json

import torch

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.knowledge.types import canonical_bytes, content_digest

from . import arms, lesson

VERSION = 1
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_LISTED = 50
MAX_JOBS = 8
MAX_SEED = 999
PRACTICE_SAMPLE_CHARS = 1200

# The arms, in the order the screen shows them. "Weights" says what the notes changed.
ARMS = {
    "scratch": {"title": "A. Trained from scratch on the notes", "weights": "new, trained on the notes only",
                "notes_in": "weights"},
    "base": {"title": "B. Base model alone", "weights": "the base, unchanged", "notes_in": "nowhere"},
    "trained": {"title": "C. Base trained on the notes", "weights": "the base, changed by training on the notes",
                "notes_in": "weights"},
    "retrieval": {"title": "D. Base with retrieval", "weights": "the base, unchanged", "notes_in": "input"},
    "retrained": {"title": "C again, retrained on snapshot 2", "weights": "the base, trained on snapshot 2",
                  "notes_in": "weights"},
}
BEFORE = ("scratch", "base", "trained", "retrieval")
AFTER = ("trained", "retrieval", "retrained")
STAGES = ("checking", "base", "reading", "scratch", "trained", "asking", "retrained", "asking_after", "saving")


class StopRequested(Exception):
    """The person pressed Stop."""


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _error(error: Exception) -> dict:
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return {"code": "learn_lookup_failed", "message": "The comparison could not finish.",
            "hint": "Try again. If it fails again, the lab's log has the details."}


def _store(data_dir, *, create=False):
    root = Folder.registered(data_dir)
    try:
        knowledge = root.folder("knowledge_bases", create=create)
    finally:
        root.close()
    try:
        return knowledge.folder("learn_lookup", create=create)
    finally:
        knowledge.close()


def _damaged():
    return LabError("learn_lookup_damaged", "This saved comparison could not be read or has changed since it was saved.",
                    "Run the comparison again.", 409)


def _missing():
    return LabError("learn_lookup_missing", "There is no saved comparison with this id.",
                    "Open one from the list of saved comparisons.", 404)


def save(data_dir, record: dict) -> dict:
    """Write a record with its content digest, refusing one that is too large."""
    saved = {**record, "digest": content_digest(record)}
    raw = canonical_bytes(saved)
    if len(raw) > MAX_RECORD_BYTES:
        raise LabError("learn_lookup_record_large", "This comparison's record is too large to save.", status=413)
    with _store(data_dir, create=True) as folder:
        folder.write(record["id"] + ".json", raw, durable=True, strict=True)
    return saved


def load(data_dir, run_id: str) -> dict:
    """Read one saved record and check its digest."""
    if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
        raise _missing()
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
    """The list row for a saved record: when, its seed and threads, and how many answers each arm got right."""
    def tally(rows):
        right = {}
        for row in rows:
            counts = right.setdefault(row["arm"], {"right": 0, "wrong": 0, "unchecked": 0})
            counts[row["check"]["verdict"]] += 1
        return right
    changed = next((row for row in record["after"] if row["arm"] == "retrieval" and row["kind"] == "changed"), None)
    return {"id": record["id"], "created_at": record["created_at"], "right": tally(record["before"]),
            "right_after": tally(record["after"]), "seed": record["recipe"]["seed"],
            "threads": record["machine"]["torch_threads"],
            "retrieval_after_changed": changed["check"]["verdict"] if changed else None,
            "reading": {"right": record["reading_check"]["right"], "asked": record["reading_check"]["asked"]},
            "wall_ms": record["timing"]["wall_ms"]}


def saved_runs(data_dir, limit: int = MAX_LISTED, *, model: str | None = None) -> tuple[list[dict], int]:
    """Summaries of the newest saved records of one model (None: the lab's small models;
    "qwen3-0.6b": the Qwen arms), damaged ones left out, and how many there are."""
    from . import qwen

    try:
        with _store(data_dir) as folder:
            names = [name[:-5] for name in folder.names() if name.endswith(".json")]
    except FileNotFoundError:
        return [], 0
    found = []
    for name in names:
        try:
            record = load(data_dir, name)
            if record.get("model") != model:
                continue
            found.append(qwen.summary(record) if model == qwen.MODEL else summary(record))
        except (LabError, KeyError, TypeError):
            continue
    found.sort(key=lambda item: item["created_at"], reverse=True)
    return found[:limit], len(found)


def disk_bytes(data_dir) -> int | None:
    """Bytes of the saved records, or None when the folder cannot be read."""
    try:
        with _store(data_dir) as folder:
            return sum(folder.size(name) or 0 for name in folder.names() if name.endswith(".json"))
    except FileNotFoundError:
        return 0
    except (LabError, OSError):
        return None


def _text_record(text: str, tok, *, sample: int | None = None) -> dict:
    return {"characters": len(text), "tokens": len(tok.encode(text)), "sha256": _sha(text),
            **({"sample": text[:sample]} if sample else {"text": text})}


def _model_record(model, training: dict | None, started_from: str | None) -> dict:
    digest, size = arms.weights_digest(model)
    return {"sha256": digest, "bytes": size, "parameters": arms.parameters(model),
            "started_from": started_from, "training": training}


def _answers(arm: str, model, tok, recipe, snapshot: int, *, retrieve: bool, check_stop) -> list[dict]:
    rows = []
    for item in lesson.questions():
        check_stop()
        found = arms.search(lesson.snapshot(snapshot), item["text"], recipe) if retrieve else None
        text = arms.prompt(item["text"], found["chosen"] if found else [])
        answer = arms.ask(model, tok, text, recipe, check_stop)
        rows.append({"arm": arm, "snapshot": snapshot, "question_id": item["id"], "kind": item["kind"],
                     "prompt": text, "search": found, "answer": answer,
                     "check": lesson.check(item, answer["output"], snapshot=snapshot)})
    return rows


def compare(recipe: arms.Recipe, *, check_stop, stage) -> dict:
    """Train the arms and ask every question; returns the record without id or dates."""
    started = perf_counter()
    stage("checking")
    pieces = lesson.practice_pieces(seed=recipe.practice_seed, items=recipe.practice_items)
    practice = "".join(pieces)
    # Where each practice piece begins (one token per character), so that with
    # `windows_at_pieces` every base window starts at the start of a piece.
    offsets, at = [], 0
    for piece in pieces:
        offsets.append(at)
        at += len(piece)
    notes = {1: lesson.notes_text(1), 2: lesson.notes_text(2)}
    leaks = {"practice": lesson.leaks(practice), "notes_1": lesson.leaks(notes[1]), "notes_2": lesson.leaks(notes[2])}
    if any(leaks.values()) or "Falcon" in practice:
        raise LabError("learn_lookup_leak", "A fixed question appears in a training text, so the comparison would not be fair.",
                       "This is a fault in the lesson's data. Report it.", 500)
    tok = arms.tokeniser([practice, notes[1], notes[2]])
    vocab = tok.vocab_size

    # [excerpt: learn_lookup_arms]
    stage("base", 0, recipe.base_steps)
    base = arms.new_model(recipe, vocab, recipe.seed)
    initial, _ = arms.weights_digest(base)
    base_training = arms.train(base, tok.encode(practice), steps=recipe.base_steps, batch=recipe.base_batch,
                               rate=recipe.base_rate, recipe=recipe, seed=recipe.seed, window=recipe.block_size, check_stop=check_stop,
                               progress=lambda step: stage("base", step, recipe.base_steps),
                               starts=offsets if recipe.windows_at_pieces else None, warmup=recipe.base_warmup)
    base_digest, _ = arms.weights_digest(base)

    stage("reading")
    reading = []
    for item in lesson.reading_check(count=recipe.reading_items):
        answer = arms.ask(base, tok, item["prompt"], recipe, check_stop)
        reading.append({"prompt": item["prompt"], "expected": item["expected"], "output": answer["output"],
                        "check": lesson.check_reading(item, answer["output"])})

    stage("scratch", 0, recipe.notes_steps)
    scratch = arms.new_model(recipe, vocab, recipe.seed + 1)
    scratch_training = arms.train(scratch, tok.encode(notes[1]), steps=recipe.notes_steps, batch=recipe.notes_batch,
                                  rate=recipe.scratch_rate, recipe=recipe, seed=recipe.seed + 1, window=recipe.notes_window, check_stop=check_stop,
                                  progress=lambda step: stage("scratch", step, recipe.notes_steps))

    stage("trained", 0, recipe.notes_steps)
    trained = arms.copy_model(base)
    trained_training = arms.train(trained, tok.encode(notes[1]), steps=recipe.notes_steps, batch=recipe.notes_batch,
                                  rate=recipe.notes_rate, recipe=recipe, seed=recipe.seed + 2, window=recipe.notes_window, check_stop=check_stop,
                                  progress=lambda step: stage("trained", step, recipe.notes_steps))

    stage("asking")
    before = (_answers("scratch", scratch, tok, recipe, 1, retrieve=False, check_stop=check_stop)
              + _answers("base", base, tok, recipe, 1, retrieve=False, check_stop=check_stop)
              + _answers("trained", trained, tok, recipe, 1, retrieve=False, check_stop=check_stop)
              + _answers("retrieval", base, tok, recipe, 1, retrieve=True, check_stop=check_stop))

    stage("retrained", 0, recipe.notes_steps)
    retrained = arms.copy_model(base)
    retrained_training = arms.train(retrained, tok.encode(notes[2]), steps=recipe.notes_steps, batch=recipe.notes_batch,
                                    rate=recipe.notes_rate, recipe=recipe, seed=recipe.seed + 2, window=recipe.notes_window, check_stop=check_stop,
                                    progress=lambda step: stage("retrained", step, recipe.notes_steps))
    stage("asking_after")
    index_started = perf_counter()
    arms.search(lesson.snapshot(2), lesson.questions()[0]["text"], recipe)
    index_ms = (perf_counter() - index_started) * 1000
    after = (_answers("trained", trained, tok, recipe, 2, retrieve=False, check_stop=check_stop)
             + _answers("retrieval", base, tok, recipe, 2, retrieve=True, check_stop=check_stop)
             + _answers("retrained", retrained, tok, recipe, 2, retrieve=False, check_stop=check_stop))
    # [/excerpt]
    stage("saving")
    base_after, _ = arms.weights_digest(base)
    return {
        "recipe": asdict(recipe),
        "machine": {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
                    "device": "cpu", "torch": torch.__version__, "torch_threads": torch.get_num_threads()},
        "texts": {"practice": {**_text_record(practice, tok, sample=PRACTICE_SAMPLE_CHARS),
                               "seed": recipe.practice_seed, "items": recipe.practice_items},
                  "notes_1": _text_record(notes[1], tok), "notes_2": _text_record(notes[2], tok)},
        "leaks": leaks,
        "tokeniser": {"type": "char", "vocab_size": vocab, "chars": tok.chars},
        "models": {"base": {**_model_record(base, base_training, None), "initial_sha256": initial},
                   "scratch": _model_record(scratch, scratch_training, None),
                   "trained": _model_record(trained, trained_training, base_digest),
                   "retrained": _model_record(retrained, retrained_training, base_digest)},
        "reading_check": {"asked": len(reading), "right": sum(row["check"]["verdict"] == "right" for row in reading),
                          "by_chance": lesson.reading_chance(lesson.reading_check(count=recipe.reading_items)),
                          "answers": reading},
        "base_unchanged": base_after == base_digest,
        "reindex_ms": index_ms,
        "before": before, "after": after,
        "timing": {"wall_ms": (perf_counter() - started) * 1000},
    }


def qwen_status(data_dir, chat_runs=None) -> dict:
    """Whether the Qwen arms can run here (learn_lookup/qwen.py status), with their saved runs."""
    from . import qwen

    listed, total = saved_runs(data_dir, MAX_LISTED, model=qwen.MODEL)
    return {**qwen.status(data_dir, chat_runs), "arms": qwen.ARMS, "before": list(qwen.BEFORE),
            "after": list(qwen.AFTER), "stages": list(qwen.STAGES), "runs": listed, "runs_total": total}


class LearnLookupRuns:
    """One background comparison at a time, with its stage for the screen and a Stop."""

    def __init__(self, data_dir, knowledge, recipe: arms.Recipe | None = None, chat_runs=lambda: None):
        self.data_dir = data_dir
        # The chat-tuning run service (tuning/chat_run.py), which owns every native Qwen
        # child; a callable, because a data reset replaces it.
        self.chat_runs = chat_runs
        self.recipe = recipe or arms.Recipe()
        self._knowledge = knowledge
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._stops: dict[str, threading.Event] = {}

    def active(self) -> dict | None:
        with self._lock:
            ids = [job_id for job_id, job in self._jobs.items() if job["state"] in ("running", "stopping")]
        return self.status(ids[-1]) if ids else None

    def start(self, seed: int = 0) -> dict:
        """Start a comparison with `seed` in the background once it holds the work lease, or raise why not."""
        recipe = replace(self.recipe, seed=seed)
        return self._launch("small", seed, lambda check, stage: compare(recipe, check_stop=check, stage=stage))

    def start_qwen(self, seed: int = 0) -> dict:
        """Start the Qwen arms with `seed`, or raise why they cannot run here."""
        from modellab.tuning.chat_assets import read_receipt
        from modellab.tuning.chat_ownership import assert_jobs_settled
        from modellab.tuning.chat_run import JOBS
        from . import qwen

        recipe = replace(self.recipe, seed=seed)
        chat_runs = self.chat_runs()
        gate = qwen.status(self.data_dir, chat_runs)
        if not gate["runnable"]:
            raise LabError("learn_lookup_qwen_unavailable", "The Qwen arms cannot run here yet.",
                           gate["reason"] or "Verify the float Qwen3-0.6B bundle on Train, Chat tuning, Set up, then try again.", 409)

        def body(check, stage):
            # Every earlier native job must have a record that its child ended, and the
            # shared model slot must be free (NativeWorker takes it), before this child starts.
            assert_jobs_settled(self.data_dir)
            receipt = read_receipt(self.data_dir)
            native = chat_runs.allocate_native(receipt, check, job_parent=self.data_dir / JOBS, role="notes")
            try:
                result = qwen.compare(native, recipe, check_stop=check, stage=stage)
            finally:
                chat_runs.reap_native(native)
            receipt.recheck(check)
            return result
        return self._launch("qwen", seed, body)

    def _launch(self, kind: str, seed: int, body) -> dict:
        job_id = uuid4().hex
        stop = threading.Event()
        admitted = threading.Event()
        job = {"id": job_id, "kind": kind, "state": "running", "stage": "checking", "done": None, "total": None,
               "seed": seed, "started_at": _now(), "run_id": None, "error": None}

        def stage(name, done=None, total=None):
            with self._lock:
                job.update(stage=name, done=done, total=total)

        def work(lease_stop):
            admitted.set()

            def check():
                lease_stop()
                if stop.is_set():
                    raise StopRequested()

            result = body(check, stage)
            record = {"version": VERSION, "id": job_id, "created_at": job["started_at"], **result}
            return save(self.data_dir, record)

        def thread():
            try:
                saved = self._knowledge.inspect(work)
                self._finish(job_id, state="complete", run_id=saved["id"])
            except StopRequested:
                self._finish(job_id, state="stopped")
            except Exception as error:
                self._finish(job_id, state="failed", error=_error(error))

        with self._lock:
            if any(item["state"] in ("running", "stopping") for item in self._jobs.values()):
                raise LabError("learn_lookup_busy", "A comparison is already running.",
                               "Wait for it to finish or stop it, then try again.", 409)
            self._jobs[job_id] = job
            self._stops[job_id] = stop
            while len(self._jobs) > MAX_JOBS:
                old, _ = self._jobs.popitem(last=False)
                self._stops.pop(old, None)
        worker = threading.Thread(target=thread, name="learn-lookup-run", daemon=True)
        worker.start()
        # A refusal before the run held the lease (the knowledge-base lab busy) goes back
        # to the request itself rather than becoming a failed run.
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

    def _finish(self, job_id, **fields):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def status(self, job_id: str) -> dict:
        """The job's state and stage."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("learn_lookup_job_missing", "This comparison is not running here.",
                               "Open its saved record from the list instead.", 404)
            return dict(job)

    def stop(self, job_id: str) -> dict:
        """Ask a running comparison to stop; nothing is saved."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("learn_lookup_job_missing", "This comparison is not running here.", status=404)
            if job["state"] == "running":
                job["state"] = "stopping"
                self._stops[job_id].set()
        return self.status(job_id)
