"""`/api/distil`: the distillation lesson's overview, teacher check, sets and students.

The routes take ids the server made and settings checked against strict models: no route
value names a file or reaches a command line (a set's or student's id must match the
server's own form before any folder is opened). Every refusal is in the lab's shape
(`code`, `message`, `hint`).

**What contacts Ollama**, each only as the direct result of a press on the page, and each
needing the header only the lab's own page sends (`hosts.require_page`): `POST
/teacher-check`, `POST /sets` and `POST /sets/{id}/resume`, and `POST
/students/{id}/evaluate`. Everything else reads or writes the lesson's files only:
opening the page, the overview, a plan (`POST /plan`, worked out by the lab's own code),
saved sets, their kept lines, one entry of their journals and students, Stop, Re-run cleaning, Save as a dataset and
training a student send nothing out of the lab.

Deleting a set (with the students made from it) or a student goes through Storage's
deletion question (`/api/deletions/distil-set/…`, `/api/deletions/distil-student/…`),
never a route here.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.hosts import require_page
from modellab.text_limits import DATASET_NAME

from . import task, topics
from .lab import DistilLab

router = APIRouter(prefix="/api/distil")
LABEL = "^(" + "|".join(task.LABELS) + ")$"
MAX_LINES_PAGE = 200
SET_ID = r"^s-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}$"
STUDENT_ID = r"^st-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}$"
SetPath = Annotated[str, Path(pattern=SET_ID)]
StudentPath = Annotated[str, Path(pattern=STUDENT_ID)]
Model = Annotated[str, Field(min_length=1, max_length=topics.MAX_MODEL_CHARACTERS, pattern=r"^[A-Za-z0-9._:/-]+$")]


class Strict(BaseModel):
    """A request body that refuses fields it does not name and values of the wrong type."""

    model_config = ConfigDict(extra="forbid", strict=True)


class TeacherCheck(Strict):
    """The model to check as the teacher (the lesson's teacher when left out)."""

    model: Model = topics.TEACHER


class SetPlan(Strict):
    """A set's plan; each field left out takes the lesson's default (`topics.DEFAULTS`), and `topics.settings` checks the rest."""

    model: Model | None = None
    repeats: int | None = None
    count: int | None = None
    seed: int | None = None
    template: Annotated[str, Field(max_length=4000)] | None = None
    temperature: float | int | None = None
    top_p: float | int | None = None
    num_predict: int | None = None


class Cleaning(Strict):
    """Re-run cleaning's switches; one left out keeps the lesson's default (`topics.CLEANING`)."""

    near_threshold: float | int | None = None
    relabel_filter: bool | None = None


class Dataset(Strict):
    """Save as a dataset: labelled lines or the queries alone, and a name (one is made when left out)."""

    form: Literal["labelled", "queries"] = "labelled"
    # The datasets' own limit for a name (`text_limits.DATASET_NAME`), checked here so a long name is
    # refused in the lab's shape before anything is written.
    name: Annotated[str, Field(min_length=1, max_length=DATASET_NAME.characters)] | None = None


class Student(Strict):
    """A student to train on a set; the candidate setting, updates, seeds and arms are optional."""

    set_id: Annotated[str, Field(pattern=SET_ID)]
    candidate: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    steps: int | None = None
    seeds: int | None = None
    arms: Literal["hard", "both"] | None = None


class Evaluate(Strict):
    """Scoring options: the two optional comparisons and `change`, the reason for scoring a student again."""

    include_teacher_general: bool = False
    include_small_reference: bool = False
    change: Annotated[str, Field(min_length=1, max_length=1000)] | None = None


def _lab(request: Request) -> DistilLab:
    return request.app.state.distil


def _given(body: BaseModel) -> dict:
    return {key: value for key, value in body.model_dump().items() if value is not None}


@router.get("/overview")
def overview(request: Request) -> dict:
    """The task, the plan's defaults, the candidates, the limits, what is kept and what is going. Contacts nothing."""
    return _lab(request).overview()


@router.post("/teacher-check", dependencies=[Depends(require_page)])
def teacher_check(body: TeacherCheck, request: Request) -> dict:
    """The teacher and the keyword rule on the authored development split (70 queries); the record is kept."""
    return _lab(request).teacher_check(body.model)


@router.get("/sets")
def sets(request: Request) -> list[dict]:
    """Every set, newest first, with its counts; damaged ones listed as damaged. Contacts nothing."""
    return _lab(request).list_sets()


@router.post("/plan")
def plan(body: SetPlan, request: Request) -> dict:
    """What a set with these settings would do (calls, call 1's exact text, time and disk), and why it cannot run.
    Contacts nothing."""
    return _lab(request).plan(_given(body))


@router.get("/sets/{set_id}/lines")
def set_lines(set_id: SetPath, request: Request, split: Literal["train", "held", "all"] = "train",
              label: Annotated[str | None, Query(pattern=LABEL)] = None,
              offset: Annotated[int, Query(ge=0, le=100_000)] = 0,
              limit: Annotated[int, Query(ge=1, le=MAX_LINES_PAGE)] = 50) -> dict:
    """A page of the set's kept lines with their labels. Contacts nothing."""
    return _lab(request).lines(set_id, split=split, label=label, offset=offset, limit=limit)


@router.get("/sets/{set_id}/entries/{kind}/{number}")
def set_entry(set_id: SetPath, kind: Literal["generate", "label"], request: Request,
              number: Annotated[int, Path(ge=1, le=100_000)]) -> dict:
    """One journal entry of the set: its exact request (rebuilt from the plan), the reply as received and, for a
    labelling call, the teacher's 20 tokens where the label starts. Contacts nothing."""
    return _lab(request).entry(set_id, kind, number)


@router.post("/sets", dependencies=[Depends(require_page)])
def start_set(body: SetPlan, request: Request) -> dict:
    """Check the plan, describe the teacher, and write the set in the background."""
    return _lab(request).start_set(_given(body))


@router.get("/sets/{set_id}")
def get_set(set_id: SetPath, request: Request) -> dict:
    """One set's plan and progress, with its funnel, saved datasets and students. Contacts nothing."""
    return _lab(request).get_set(set_id)


@router.post("/sets/{set_id}/stop")
def stop_set(set_id: SetPath, request: Request) -> dict:
    """Stop the set after the call in flight, which finishes and is journalled."""
    return _lab(request).sets.stop(set_id)


@router.post("/sets/{set_id}/resume", dependencies=[Depends(require_page)])
def resume_set(set_id: SetPath, request: Request) -> dict:
    """Resume a stopped, failed or left-running set in the background, if the teacher has not changed."""
    return _lab(request).resume_set(set_id)


@router.post("/sets/{set_id}/clean")
def clean_set(set_id: SetPath, body: Cleaning, request: Request) -> dict:
    """Run the funnel again on the set's journals with other switches. Contacts nothing."""
    return _lab(request).clean_set(set_id, _given(body))


@router.post("/sets/{set_id}/dataset")
def save_dataset(set_id: SetPath, body: Dataset, request: Request) -> dict:
    """Save the set's training lines as a lab dataset, through the lab's one dataset writer."""
    return _lab(request).save_dataset(set_id, body.form, body.name)


@router.get("/students")
def students(request: Request) -> list[dict]:
    """Every student, newest first; damaged ones listed as damaged. Contacts nothing."""
    return _lab(request).students.students()


@router.post("/students")
def start_student(body: Student, request: Request) -> dict:
    """Train a student on a set in the background. Contacts nothing."""
    return _lab(request).start_student(_given(body))


@router.get("/students/{student_id}")
def get_student(student_id: StudentPath, request: Request) -> dict:
    """One student's record, progress, scores and test reads. Contacts nothing."""
    return _lab(request).students.get(student_id)


@router.post("/students/{student_id}/stop")
def stop_student(student_id: StudentPath, request: Request) -> dict:
    """Stop the student's training between updates; the arm in flight is discarded, the finished ones kept."""
    return _lab(request).students.stop(student_id)


@router.post("/students/{student_id}/resume")
def resume_student(student_id: StudentPath, request: Request) -> dict:
    """Resume a stopped, failed or left-running student's training in the background. Contacts nothing."""
    return _lab(request).resume_student(student_id)


@router.post("/students/{student_id}/evaluate", dependencies=[Depends(require_page)])
def evaluate_student(student_id: StudentPath, body: Evaluate, request: Request) -> dict:
    """Score the student once on the authored test split; the teacher labels it in the person's Ollama."""
    return _lab(request).evaluate_student(student_id, _given(body))
