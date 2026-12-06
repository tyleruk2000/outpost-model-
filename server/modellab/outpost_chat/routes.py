"""Outpost chat through the lab: the context view, case sets and model comparison."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from modellab.errors import LabError
from modellab.hosts import require_page
from modellab.recorder.capture import ID

from . import store


class Route(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def guarded(request):
            try:
                return await handle(request)
            except FileNotFoundError:
                raise LabError("recorder_missing", "The saved recorder evidence could not be found.", status=404) from None
            except (ValueError, OSError) as error:
                raise LabError("recorder_evidence", "The local recorder evidence could not be opened safely.",
                               "Inspect the recorder folders before trying again.", status=409) from error

        return guarded


router = APIRouter(prefix="/api/outpost-chat", route_class=Route)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TurnRef(Strict):
    session_id: str
    turn_id: str

    @field_validator("session_id", "turn_id")
    @classmethod
    def identifier(cls, value):
        if not ID.fullmatch(value):
            raise ValueError("Invalid identifier.")
        return value


class NewSet(Strict):
    name: str = Field(min_length=1, max_length=120)
    turns: list[TurnRef] = Field(min_length=1, max_length=store.MAX_CASES)


class NewRun(Strict):
    models: list[str] = Field(min_length=1, max_length=4)
    warm_up: bool = False


class ConfirmSetDeletion(Strict):
    runs: list[str] = Field(max_length=1000)
    token: str = Field(max_length=200)  # a modellab.deletion token


class ConfirmRunDeletion(Strict):
    confirm: Literal[True]
    token: str = Field(max_length=200)  # a modellab.deletion token


class Grade(Strict):
    case_id: str = Field(max_length=16)
    model: str = Field(max_length=256)
    grade: Literal["right", "wrong", "declined"] | None
    note: str = Field(default="", max_length=2000)


def _service(request: Request):
    return request.app.state.outpost_chat


def _public_set(record):
    return {**record, "cases": [{k: v for k, v in case.items() if k != "request_base64"} for case in record["cases"]]}


@router.get("")
def overview(request: Request):
    service = _service(request)
    return {"sets": service.sets(), "runs": service.runs(), "active": service.active(),
            "ollama_address": service.address, "outpost_checkout": str(service.checkout),
            "kept_in": str(Path(service.data_dir).resolve() / store.ROOT)}


@router.get("/models", dependencies=[Depends(require_page)])
def models(request: Request):
    return _service(request).installed()


@router.get("/outpost-questions")
def outpost_questions(request: Request):
    found = _service(request).outpost_questions()
    return {**found, "questions": [{k: q[k] for k in ("id", "question", "answered_by", "why", "says", "must_not_say")}
                                   for q in found["questions"]]}


@router.get("/context/{sid}/{eid}")
def context(sid: str, eid: str, request: Request):
    return _service(request).context(sid, eid)


@router.post("/sets", status_code=201)
def make_set(body: NewSet, request: Request):
    return _public_set(_service(request).make_set(body.name.strip(), [t.model_dump() for t in body.turns]))


@router.get("/sets/{set_id}")
def get_set(set_id: str, request: Request):
    return _public_set(store.load_set(_service(request).data_dir, set_id))


@router.post("/sets/{set_id}/runs", status_code=202)
def start(set_id: str, body: NewRun, request: Request):
    return _service(request).start(set_id, body.models, body.warm_up)


@router.get("/runs/{run_id}")
def run(run_id: str, request: Request):
    service = _service(request)
    record = store.load_run(service.data_dir, run_id)
    active = service.active()
    return {**record, "progress": active if active and active["id"] == run_id else None}


@router.post("/runs/{run_id}/stop")
def stop(run_id: str, request: Request):
    active = _service(request).active()
    if not active or active["id"] != run_id:
        raise LabError("outpost_chat_not_running", "This comparison is not running.", status=409)
    return _service(request).stop()


@router.put("/runs/{run_id}/grades")
def grade(run_id: str, body: Grade, request: Request):
    return _service(request).grade(run_id, body.case_id, body.model, body.grade, body.note.strip())


@router.get("/runs/{run_id}/evidence/{index}/{kind}")
def evidence(run_id: str, index: int, kind: Literal["request", "response"], request: Request):
    data = store.read_evidence(_service(request).data_dir, run_id, f"{index}.{kind}", store.MAX_RECORD_BYTES)
    return Response(data, media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="comparison-{run_id[:8]}-{index}.{kind}"',
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/runs/{run_id}/warm-up/{n}/{kind}")
def warm_up_evidence(run_id: str, n: int, kind: Literal["request", "response"], request: Request):
    data = store.read_evidence(_service(request).data_dir, run_id, f"warmup-{n}.{kind}", store.MAX_RECORD_BYTES)
    return Response(data, media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="comparison-{run_id[:8]}-warm-up-{n}.{kind}"',
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


# Deleting is two steps, as elsewhere in the lab: a preview that changes nothing, then a
# confirmation that names exactly what the preview listed.

@router.get("/sets/{set_id}/delete-preview")
def set_deletion_preview(set_id: str, request: Request):
    return _service(request).set_deletion_preview(set_id)


@router.post("/sets/{set_id}/delete")
def delete_set(set_id: str, body: ConfirmSetDeletion, request: Request):
    _service(request).delete_set(set_id, body.runs, body.token)
    return {"deleted": True}


@router.get("/runs/{run_id}/delete-preview")
def run_deletion_preview(run_id: str, request: Request):
    return _service(request).run_deletion_preview(run_id)


@router.post("/runs/{run_id}/delete")
def delete_run(run_id: str, body: ConfirmRunDeletion, request: Request):
    _service(request).delete_run(run_id, body.token)
    return {"deleted": True}
