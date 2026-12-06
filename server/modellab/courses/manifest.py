"""The course manifest: which courses, lessons and steps exist, and what each do-it checks.

Generated from the web app's course content by `web/src/content/courses/courses.test.ts`
(`UPDATE_COURSE_MANIFEST=1`); a test there fails when it is out of date.
"""

import json
from functools import cache
from pathlib import Path

from modellab.errors import LabError

PATH = Path(__file__).with_name("manifest.json")
# What a step asks for: nothing (read), an answer (choose, several, order, fill), a
# prediction the lab then shows (predict), a live widget run once (try), or a task in
# the lab the server checks (doit).
KINDS = ("read", "choose", "several", "order", "fill", "predict", "try", "doit")
ANSWERED = ("choose", "several", "order", "fill")


@cache
def _manifest() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def courses() -> list[dict]:
    """Every course, in order, with its lessons and steps."""
    return _manifest()["courses"]


def facts() -> list[dict]:
    """Numbers authored exercises rely on, each named for the code constant it comes from."""
    return _manifest().get("facts", [])


def course(course_id: str) -> dict:
    """One course by id, or a 404 the screen can show."""
    found = next((entry for entry in courses() if entry["id"] == course_id), None)
    if found is None:
        raise LabError("course_not_found", f"There is no course {course_id!r}.", "Open one from Courses.", status=404)
    return found


def step(course_id: str, lesson_id: str, step_id: str) -> dict:
    """One step of one lesson, or a 404."""
    lesson = next((entry for entry in course(course_id)["lessons"] if entry["id"] == lesson_id), None)
    if lesson is None:
        raise LabError("course_lesson_not_found", f"The course has no lesson {lesson_id!r}.", "Open the course again.", status=404)
    found = next((entry for entry in lesson["steps"] if entry["id"] == step_id), None)
    if found is None:
        raise LabError("course_step_not_found", f"The lesson has no step {step_id!r}.", "Open the lesson again.", status=404)
    return found
