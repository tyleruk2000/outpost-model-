"""Course progress, one small JSON file per course in the lab's data folder.

`courses/<course id>.json` holds which steps are done, which exercises were answered
wrong and not yet answered right in review ("missed"), the step the person was on
last, so any browser on the lab can continue where they left off, what each passed do-it's
check found (`found`, its kind and ID, so later steps read the tokeniser or run the step
passed on rather than whichever the lab made last), and when each lesson
was first opened (`lessons`), so a build's do-it can ask for something made in it. Each change reads the
file, changes it and writes it whole under a temporary name, then renames it into place
(`Folder.write`), so a reader sees the old file or the new one, never half of one.
"""

import json
import threading
from datetime import UTC, datetime

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

from . import manifest

FOLDER = "courses"
VERSION = 1
MAX_BYTES = 256 * 1024
RESULTS = ("seen", "done", "right", "wrong")

# Held while one change is read, made and written, and while a deletion removes a file.
LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def empty(course_id: str) -> dict:
    """The progress of a course nobody has started."""
    return {"course": course_id, "steps": {}, "last": None, "updated_at": None}


def _damaged(course_id: str) -> LabError:
    return LabError("course_progress_damaged", f"The saved progress of {course_id!r} could not be read.",
                    "Delete it under Storage, Other saved records, Course progress, then start the course again.", status=409)


def _folder(data_dir, *, create: bool) -> Folder | None:
    root = Folder.registered(data_dir)
    try:
        return root.folder(FOLDER, create=create)
    except FileNotFoundError:
        return None
    finally:
        root.close()


def read(data_dir, course_id: str) -> dict:
    """One course's progress (empty if never started). Reading writes nothing."""
    record = _read_record(data_dir, course_id)
    return {key: record.get(key) for key in ("course", "steps", "last", "updated_at")}


def lesson_opened(data_dir, course_id: str, lesson_id: str) -> datetime | None:
    """When the lesson was first opened, or None if never (or if the record cannot be read)."""
    try:
        record = _read_record(data_dir, course_id)
    except LabError:
        return None
    opened = (record.get("lessons") or {}).get(lesson_id, {}).get("opened")
    try:
        return datetime.fromisoformat(opened) if isinstance(opened, str) else None
    except ValueError:
        return None


def _read_record(data_dir, course_id: str) -> dict:
    """The whole saved record, `lessons` included (empty if never started)."""
    manifest.course(course_id)
    folder = _folder(data_dir, create=False)
    if folder is None:
        return empty(course_id)
    with folder:
        raw = folder.read(course_id + ".json")
    if raw is None:
        return empty(course_id)
    try:
        if len(raw) > MAX_BYTES:
            raise ValueError("too large")
        record = json.loads(raw)
        if record.get("version") != VERSION or record.get("course") != course_id or not isinstance(record.get("steps"), dict):
            raise ValueError("not a progress record")
        if not isinstance(record.setdefault("lessons", {}), dict):
            raise ValueError("not a progress record")
    except (ValueError, TypeError, AttributeError):
        raise _damaged(course_id) from None
    return record


def record(data_dir, course_id: str, lesson_id: str, step_id: str, result: str, *, review: bool = False,
           found: dict | None = None) -> dict:
    """Record one answer or visit and return the course's new progress.

    `right` completes an answered step and, in review, clears its mark; `wrong` marks it
    to review (a step already done stays done); `done` completes a step with nothing to
    answer (the caller has checked a do-it with the server first, and passes what its
    check `found`, kept as its kind and ID); `seen` only moves the place to continue from.
    """
    step = manifest.step(course_id, lesson_id, step_id)
    allowed = {"seen", *(("right", "wrong") if step["kind"] in manifest.ANSWERED else ("done",))}
    if result not in allowed:
        raise LabError("course_result_refused", f"A {step['kind']} step cannot be marked {result!r}.",
                       "Answer the step in the lesson.", status=422)
    with LOCK:
        current = _read_record(data_dir, course_id)
        key = f"{lesson_id}/{step_id}"
        steps = dict(current["steps"])
        now = _now()
        # The first time any step of a lesson is recorded is when the lesson was opened.
        lessons = dict(current.get("lessons") or {})
        lessons.setdefault(lesson_id, {"opened": now})
        if result != "seen":
            before = steps.get(key) or {"done": False, "missed": False}
            done = before["done"] or result in ("right", "done")
            missed = True if result == "wrong" else (False if review and result == "right" else before["missed"])
            steps[key] = {"done": done, "missed": missed, "at": now}
            kept = {"kind": found.get("kind"), "id": found.get("id")} if isinstance(found, dict) else before.get("found")
            if kept and all(isinstance(value, str) for value in kept.values()):
                steps[key]["found"] = kept
        saved = {"version": VERSION, "course": course_id, "steps": steps, "lessons": lessons,
                 "last": {"lesson": lesson_id, "step": step_id, "at": now}, "updated_at": now}
        folder = _folder(data_dir, create=True)
        with folder:
            folder.write(course_id + ".json", json.dumps(saved, indent=1, sort_keys=True).encode("utf-8"), durable=True)
    return {key: saved[key] for key in ("course", "steps", "last", "updated_at")}
