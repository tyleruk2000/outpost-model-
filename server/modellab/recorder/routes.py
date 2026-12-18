"""Local lab recorder API: only fixed session operations and validated saved evidence."""
import base64
import os
import re
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Query, Request
from fastapi.routing import APIRoute
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, field_validator

from modellab.errors import LabError
from .service import JS_WHITESPACE
from .capture import ID
from .worker import LIMIT, MODEL, encode


class RecorderRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def bounded(request):
            if request.method == "POST":
                raw = bytearray()
                async for part in request.stream():
                    if len(raw) + len(part) > LIMIT:
                        raise LabError("recorder_input_limit", "The recorder request exceeds 4 MiB.", status=413)
                    raw.extend(part)
                request._body = bytes(raw)  # FastAPI can now parse this already-bounded request.
            try:
                return await handle(request)
            except FileNotFoundError:
                raise LabError("recorder_missing", "The saved recorder evidence could not be found.", status=404) from None
            except (ValueError, OSError) as error:
                raise LabError("recorder_evidence", "The local recorder evidence could not be opened safely.",
                               "Inspect the recorder folders before trying again.", status=409) from error

        return bounded


router = APIRouter(prefix="/api/recorder", route_class=RecorderRoute)


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Start(Empty):
    model: str
    tools_enabled: bool = False

    @field_validator("model")
    @classmethod
    def tag(cls, value):
        if not MODEL.fullmatch(value) or ".." in value or "//" in value or value.endswith(":cloud"):
            raise ValueError("Supply the exact installed local model name including its tag.")
        return value


class Session(Empty):
    session_id: str


class Stop(Empty):
    session_id: str | None = None


def _text(value, max_units):
    if not value.strip(JS_WHITESPACE) or len(value.encode("utf-16-le")) > 2 * max_units:
        raise ValueError(f"Supply non-blank text within {max_units} UTF-16 code units.")
    return value


class Turn(Empty):
    text: str
    use_library: bool
    conversation_id: str | None = None

    @field_validator("text")
    @classmethod
    def question(cls, value):
        return _text(value, 16_000)

    @field_validator("conversation_id")
    @classmethod
    def conversation(cls, value):
        if value is not None and not ID.fullmatch(value):
            raise ValueError("Invalid conversation identifier.")
        return value


class Document(Empty):
    name: str
    text: str

    @field_validator("name")
    @classmethod
    def basename(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,160}\.(txt|md|markdown)", value, re.I | re.ASCII):
            raise ValueError("Supply a text or Markdown basename.")
        return value

    @field_validator("text")
    @classmethod
    def contents(cls, value):
        return _text(value, 1_048_576)


@router.get("")
def status(request: Request):
    return request.app.state.recorder.status()


@router.post("/prepare", status_code=202)
def prepare(request: Request, body: Empty | None = None):
    return {"operation": request.app.state.recorder.submit("prepare")}


@router.post("/model-assets", status_code=202)
def install_assets(request: Request, body: Empty | None = None):
    if request.query_params:
        raise LabError("recorder_model_assets", "The curated model download accepts no options.", status=422)
    return {"operation": request.app.state.recorder.submit("model_assets")}


@router.post("/model-assets/{operation_id}/cancel", status_code=202)
def cancel_assets(operation_id: str, request: Request, body: Empty | None = None):
    if request.query_params:
        raise LabError("recorder_model_assets", "Cancellation accepts only the running operation identity.", status=422)
    return {"operation": request.app.state.recorder.cancel_assets(operation_id)}


@router.post("/start", status_code=202)
def start(body: Start, request: Request):
    return {"operation": request.app.state.recorder.submit("start", **body.model_dump())}


@router.post("/check", status_code=202)
def check(body: Session, request: Request):
    return {"operation": request.app.state.recorder.submit("check", body.session_id)}


@router.post("/stop", status_code=202)
def stop(request: Request, body: Stop | None = None):
    return {"operation": request.app.state.recorder.submit("stop", body.session_id if body else None)}


@router.post("/sessions/{sid}/turns", status_code=202)
def turn(sid: str, body: Turn, request: Request):
    return {"operation": request.app.state.recorder.submit("turn", sid, **body.model_dump())}


@router.post("/sessions/{sid}/turns/{tid}/cancel", status_code=202)
def cancel(sid: str, tid: str, request: Request, body: Empty | None = None):
    return {"operation": request.app.state.recorder.cancel(sid, tid)}


@router.post("/sessions/{sid}/documents", status_code=202)
def document(sid: str, body: Document, request: Request):
    fields = body.model_dump()
    try:
        encode({"operation": "import", "payload": fields})
    except ValueError as error:
        raise LabError("recorder_input_limit", str(error), status=413) from error
    return {"operation": request.app.state.recorder.submit("import", sid, **fields)}


@router.get("/sessions/{sid}")
def detail(sid: str, request: Request):
    return request.app.state.recorder.detail(sid)


@router.get("/sessions/{sid}/turns/{tid}/result")
def observed_result(sid: str, tid: str, request: Request):
    return request.app.state.recorder.result(sid, tid)


# A saved capture is deleted through the shared preview and confirmation,
# `/api/deletions/recorder-session/<id>` (deletion_kinds.py), which keeps this router's
# refusals. The direct DELETE route, which skipped the preview, was removed on 18 December 2026.


class FileDownload(StreamingResponse):
    """Close our private file even if the browser disconnects before the first chunk."""
    def __init__(self, source, filename, media_type):
        self.source = source
        self.size = os.fstat(source.fileno()).st_size
        super().__init__(self._chunks(), media_type=media_type, headers={
            "Content-Length": str(self.size), "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    def _chunks(self) -> Iterator[bytes]:
        remaining = self.size
        while remaining:
            part = self.source.read(min(64 * 1024, remaining))
            if not part:
                break
            yield part
            remaining -= len(part)

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.source.close()


@router.get("/sessions/{sid}/export")
def export(sid: str, request: Request):
    source = request.app.state.recorder.export(sid)
    return FileDownload(source, "recorder-" + sid + ".zip", "application/zip")


@router.get("/sessions/{sid}/exchanges/{eid}/{kind}")
def raw(sid: str, eid: str, kind: Literal["request", "response"], request: Request,
        download: bool = False, limit: int = Query(default=64 * 1024, ge=1, le=256 * 1024)):
    source = request.app.state.recorder.body(sid, eid, kind)
    if download:
        return FileDownload(source, eid + "." + kind, "application/octet-stream")
    with source:
        total = os.fstat(source.fileno()).st_size
        data = source.read(min(limit, total))
    return {"total_bytes": total, "shown_bytes": len(data), "truncated": len(data) < total,
            "base64": base64.b64encode(data).decode("ascii")}
