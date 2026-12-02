"""Shared limits on learner input at each runner boundary."""
import asyncio
import json
from uuid import UUID

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

ACTIONS = {"unlock", "run", "step", "next", "continue", "stop"}


class SessionId(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: UUID


class Run(SessionId):
    source: str = Field(min_length=1, max_length=32768)
    debug: StrictBool
    breakpoints: list[StrictInt] = Field(max_length=32)


def one(request, name):
    values = request.headers.getlist(name)
    return values[0] if len(values) == 1 else None


async def fields(request: Request, action: str):
    if action not in ACTIONS:
        raise HTTPException(404, "Unknown debugger command.")
    if (one(request, "content-type") or "").split(";")[0] != "application/json":
        raise HTTPException(415, "Send a JSON request.")
    limit = 210_000 if action == "run" else 1024
    if "content-length" in request.headers:
        length = one(request, "content-length") or ""
        if not length.isascii() or not length.isdigit():
            raise HTTPException(400, "Invalid request length.")
        if len(length) > 10 or int(length) > limit:
            raise HTTPException(413, "The request exceeds the size limit.")
    body = bytearray()
    try:
        async with asyncio.timeout(5):
            async for chunk in request.stream():
                if len(body) + len(chunk) > limit:
                    raise HTTPException(413, "The request exceeds the size limit.")
                body.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "The request took too long to arrive.") from None
    try:
        data = json.loads(body)
        if action == "unlock":
            if data != {}:
                raise ValueError
            return {}
        config = (Run if action == "run" else SessionId).model_validate(data)
        if isinstance(config, Run) and (len(config.source.encode()) > 32768 or
                any(line < 1 or line > len(config.source.splitlines()) for line in config.breakpoints)):
            raise ValueError
        return config.model_dump(mode="json")
    except (ValidationError, ValueError, UnicodeError, RecursionError):
        raise HTTPException(422, "Check the session, source and breakpoints.") from None
