"""`/api/courses`: progress through the courses, and the checks behind do-it steps.

Nothing here contacts anything outside the lab, and a check only reads.
"""

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError

from . import checks, manifest, progress

router = APIRouter(prefix="/api/courses")


@router.get("/progress")
def every_course(request: Request) -> dict:
    """Each course's progress, empty for a course never started."""
    data_dir = request.app.state.data_dir
    return {"courses": {course["id"]: _read_or_damaged(data_dir, course["id"]) for course in manifest.courses()}}


def _read_or_damaged(data_dir, course_id: str) -> dict:
    """One course's progress; a file that cannot be read is reported on that course alone
    (`damaged`, with the way to delete it), so the other courses still open. The file is
    left as it is: only the person's deletion under Storage removes it."""
    try:
        return progress.read(data_dir, course_id)
    except LabError as error:
        if error.code != "course_progress_damaged":
            raise
        return {**progress.empty(course_id), "damaged": {"code": error.code, "message": error.message, "hint": error.hint}}


class StepResult(BaseModel):
    """One answer or visit: which step, and what happened."""

    model_config = ConfigDict(extra="forbid")
    lesson: str = Field(min_length=1, max_length=80)
    step: str = Field(min_length=1, max_length=80)
    result: Literal["seen", "done", "right", "wrong"]
    review: bool = False


def _check(request: Request, course_id: str, lesson_id: str, step_id: str, item: int | None = None) -> dict:
    step = manifest.step(course_id, lesson_id, step_id)
    if item is None:
        ref = step.get("check") if step["kind"] == "doit" else None
    else:
        listed = step.get("checklist") or []
        ref = listed[item] if 0 <= item < len(listed) else None
    if ref is None:
        raise LabError("course_step_not_checked", "This step has nothing for the lab to check there.", "Open the lesson again.", status=422)
    check = checks.CHECKS[ref["name"]]
    since = None
    if item is None and step.get("fresh"):
        # A build's do-it counts only what was made in its lesson (`checks.FRESH_GRACE`).
        data_dir = request.app.state.data_dir
        now = datetime.now(UTC)
        # A lesson opened while the clock ran ahead must not refuse work made once it is put right.
        opened = min(progress.lesson_opened(data_dir, course_id, lesson_id) or now, now)
        # Whole seconds: some items keep their time to the second only (a dataset's created_at).
        since = (opened - checks.FRESH_GRACE).replace(microsecond=0)
    return check.run(request.app.state, check.validate(ref["params"]), since)


@router.post("/{course_id}/steps")
def record_step(course_id: str, body: StepResult, request: Request) -> dict:
    """Record one step. A do-it step is marked done only if its check passes now, with what the check found."""
    step = manifest.step(course_id, body.lesson, body.step)
    found = None
    if step["kind"] == "doit" and body.result == "done":
        result = _check(request, course_id, body.lesson, body.step)
        if not result["passed"]:
            raise LabError("course_check_not_passed", result["says"], "Do the step in the lab, then check again.", status=409)
        found = result.get("found")
    return progress.record(request.app.state.data_dir, course_id, body.lesson, body.step, body.result, review=body.review, found=found)


@router.post("/{course_id}/{lesson_id}/{step_id}/check")
def check_step(course_id: str, lesson_id: str, step_id: str, request: Request, item: int | None = None) -> dict:
    """Run a do-it step's check (or line `item` of its checklist) against what the lab holds now. Records nothing."""
    return _check(request, course_id, lesson_id, step_id, item)
