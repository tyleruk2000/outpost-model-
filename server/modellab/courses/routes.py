"""`/api/courses`: progress through the courses, and the checks behind do-it steps.

Nothing here contacts anything outside the lab, and a check only reads.
"""

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.chat.routes import Message, check_conversation, script_with_system
from modellab.tokenisers.store import read_ready_tokeniser
from modellab.training.runs import RunStore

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
    """Record one step. A do-it step is marked done only if its check passes now."""
    step = manifest.step(course_id, body.lesson, body.step)
    if step["kind"] == "doit" and body.result == "done":
        result = _check(request, course_id, body.lesson, body.step)
        if not result["passed"]:
            raise LabError("course_check_not_passed", result["says"], "Do the step in the lab, then check again.", status=409)
    return progress.record(request.app.state.data_dir, course_id, body.lesson, body.step, body.result, review=body.review)


@router.post("/{course_id}/{lesson_id}/{step_id}/check")
def check_step(course_id: str, lesson_id: str, step_id: str, request: Request, item: int | None = None) -> dict:
    """Run a do-it step's check (or line `item` of its checklist) against what the lab holds now. Records nothing."""
    return _check(request, course_id, lesson_id, step_id, item)


class ScriptRequest(BaseModel):
    """A system line and one message, laid out as the lab's chat lays them out for a run."""

    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(pattern="^[0-9a-f]{12}$")
    system: str = Field(default="", max_length=200)
    message: str = Field(min_length=1, max_length=200)


@router.post("/chat-script")
def chat_script(body: ScriptRequest, request: Request) -> dict:
    """The exact script the lab's chat (and its chat API, for a system message) gives the
    run for a system line and one message, with each token's id and text, which tokens
    are which line, and the tokeniser's unknown token's id (None for byte-pair, which has
    none): `chat.routes.script_with_system`, with the run's own tokeniser.
    Only tokenises: no model is loaded or run, and nothing is saved.
    """
    data_dir = request.app.state.data_dir
    # Only the tokeniser is read, as `POST /api/tokenisers/{id}/encode` reads it for any
    # tokeniser; the model, which could repeat private training text, is not loaded.
    run = RunStore(data_dir).get(body.run_id, measure=False)
    tokeniser_id = run.config.get("tokeniser_id")
    if run.kind != "gpt" or not tokeniser_id:
        raise LabError("course_script_unavailable", "This run has no tokeniser of its own to lay a chat out with.",
                       "Choose a GPT run trained in the lab.", status=422)
    tokeniser = read_ready_tokeniser(data_dir, str(tokeniser_id)).tokeniser
    messages = [Message(role="you", text=body.message)]
    check_conversation(messages)
    prompt, ids, segments = script_with_system(tokeniser, tokeniser.vocab_size, messages, [body.system])
    return {"run_id": run.id, "prompt": prompt, "tokens": [{"id": id_, "text": tokeniser.token_text(id_)} for id_ in ids],
            "segments": segments, "unknown_id": tokeniser.unknown_id}
