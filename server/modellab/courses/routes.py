"""`/api/courses`: progress through the courses, and the checks behind do-it steps.

Nothing here contacts anything outside the lab, and a check only reads.
"""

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
    return {"courses": {course["id"]: progress.read(data_dir, course["id"]) for course in manifest.courses()}}


class StepResult(BaseModel):
    """One answer or visit: which step, and what happened."""

    model_config = ConfigDict(extra="forbid")
    lesson: str = Field(min_length=1, max_length=80)
    step: str = Field(min_length=1, max_length=80)
    result: Literal["seen", "done", "right", "wrong"]
    review: bool = False


def _check(request: Request, course_id: str, lesson_id: str, step_id: str) -> dict:
    step = manifest.step(course_id, lesson_id, step_id)
    if step["kind"] != "doit":
        raise LabError("course_step_not_checked", "This step has nothing for the lab to check.", "Answer it in the lesson.", status=422)
    check = checks.CHECKS[step["check"]["name"]]
    return check.run(request.app.state, check.validate(step["check"]["params"]))


@router.post("/{course_id}/steps")
def record_step(course_id: str, body: StepResult, request: Request) -> dict:
    """Record one step. A do-it step is marked done only if its check passes now."""
    step = manifest.step(course_id, body.lesson, body.step)
    if step["kind"] == "doit" and body.result == "done":
        result = _check(request, course_id, body.lesson, body.step)
        if not result["passed"]:
            raise LabError("course_check_not_passed", result["says"], "Do the step in the lab, then check again.", status=409)
    return progress.record(request.app.state.data_dir, course_id, body.lesson, body.step, body.result, review=body.review)


@router.post("/{course_id}/{lesson_id}/{step_id}/check")
def check_step(course_id: str, lesson_id: str, step_id: str, request: Request) -> dict:
    """Run a do-it step's check against what the lab holds now. Records nothing."""
    return _check(request, course_id, lesson_id, step_id)
