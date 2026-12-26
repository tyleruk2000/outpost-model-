"""Explicit connect, search and preview requests. Merely opening the page sends none."""
import asyncio

from fastapi import APIRouter, Request
from modellab.catalogue.owner import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from modellab.datasets import outpost_mcp as mcp, outpost_mcp_receipts as receipts
from modellab.datasets.limits import readable_title
from modellab.errors import LabError

router = APIRouter(prefix="/api/datasets/outpost-mcp")


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    address: str = Field(max_length=256)


class Search(Address):
    query: str = Field(min_length=1, max_length=200)
    page: int = Field(default=1, ge=1, le=5)

    @field_validator("query")
    @classmethod
    def single_line(cls, value):
        value = value.strip(" ")
        # As `str.isprintable`, except that a zero-width joiner or non-joiner may stand
        # between two visible characters, as Persian and other scripts write words (lab-46x).
        if not value or not readable_title(value) or len(value.encode("utf-16-le")) > 400:
            raise ValueError("Enter up to 200 printable characters on one line.")
        return value


class Read(Address):
    passage_id: int = Field(ge=1, le=mcp.MAX_ID)


async def _body(request, schema):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise LabError("outpost_request", "Send this request as JSON.", status=415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 4096:
            raise LabError("outpost_request", "The Outpost request is too large.", "Use a shorter address or query.", 413)
        data.extend(chunk)
    try:
        fields = schema.model_validate_json(bytes(data))
    except ValidationError:
        raise LabError("outpost_request", "The Outpost request contains invalid fields.",
                       "Check the address, search words or passage number.", 422) from None
    return mcp.endpoint(fields.address), fields


async def _call(request, address, tool=None, arguments=None):
    state = request.app.state
    if not hasattr(state, "outpost_mcp_admission"):
        state.outpost_mcp_admission = mcp.Admission()
    with state.outpost_mcp_admission.enter():
        task = asyncio.create_task(mcp.rpc(address, tool, arguments))
        try:
            while not task.done():
                if await request.is_disconnected():
                    raise LabError("outpost_cancelled", "The Outpost request was cancelled.", status=499)
                await asyncio.wait([task], timeout=0.1)
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def _reply(value):
    return JSONResponse(value, headers={"Cache-Control": "no-store"})


@router.post("/connect")
async def connect(request: Request):
    address, _ = await _body(request, Address)
    return _reply(await _call(request, address))


@router.post("/search")
async def search(request: Request):
    address, fields = await _body(request, Search)
    text = await _call(request, address, "search_library", {"query": fields.query, "page": fields.page})
    return _reply(mcp.parse_search(text, fields.query, fields.page))


@router.post("/read")
async def read(request: Request):
    address, fields = await _body(request, Read)
    text = await _call(request, address, "read_passage", {"passage": fields.passage_id})
    # Keep the reset gate held until publication finishes, including on disconnect.
    try:
        preview = await run_in_threadpool(receipts.save, request.app.state.data_dir, address, fields.passage_id, text)
    except OSError:
        raise LabError("outpost_preview_storage", "The lab could not save this Outpost preview.",
                       "Check free space and write access to the lab data folder, then read the passage again.", 507) from None
    return _reply(preview)
