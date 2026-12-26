"""`/api/agents/actors`: an agent that sleeps. Its folder, its mailbox and timers, and its wakes.

Only three things contact Ollama, each the person's button: Send and wake
(`POST .../messages` with `wake: true`), Deliver due timers (`POST .../deliver`) and
Wake to carry on (`POST .../wake`). Every GET reads local files only. A name is checked
against the actor name rule before any path is built from it.
"""

import json
from typing import Literal

from fastapi import APIRouter, Path, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import actor_state, actor_turn
from .actor_host import STARTUP_SECONDS, WAKE_SECONDS, ActorHost

router = APIRouter(prefix="/api/agents/actors")

NAME_PATTERN = "^" + actor_state.NAME.pattern.removesuffix(r"\Z") + "$"
ActorName = Path(pattern=NAME_PATTERN, min_length=2, max_length=32)
CrashAt = Literal["call:1", "call:2", "effect_key", "effect_done"] | None


class CreateRequest(BaseModel):
    """A new actor with the model chosen in Connect. Nothing is sent to Ollama."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=2, max_length=32, pattern=NAME_PATTERN)
    model: str = Field(min_length=3, max_length=256)
    digest: str = Field(pattern=r"^(?:sha256:)?[a-f0-9]{64}$")


class MessageRequest(BaseModel):
    """A message for the mailbox; with `wake` the actor is woken to handle it."""
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=actor_state.MAX_MESSAGE_CHARS)
    wake: bool
    crash_at: CrashAt = None


class WakeRequest(BaseModel):
    """Where the wake's process should end itself (SIGKILL), on a turn's first attempt only."""
    model_config = ConfigDict(extra="forbid")
    crash_at: CrashAt = None


def _host(request: Request) -> ActorHost:
    return request.app.state.actors


def limits() -> dict:
    return {"actors": actor_state.MAX_ACTORS, "message_chars": actor_state.MAX_MESSAGE_CHARS,
            "waiting": actor_state.MAX_WAITING, "memory": actor_state.MAX_MEMORY,
            "memory_chars": actor_state.MAX_MEMORY_CHARS, "timers": actor_state.MAX_TIMERS,
            "minutes": list(actor_state.MINUTES), "board_chars": actor_turn.MAX_BOARD_CHARS,
            "bytes": dict(actor_state.MAX_BYTES), "messages_per_wake": actor_turn.MAX_MESSAGES,
            "history": actor_turn.HISTORY, "budget": actor_turn.BUDGET, "num_ctx": actor_turn.NUM_CTX,
            "wake_seconds": WAKE_SECONDS, "startup_seconds": STARTUP_SECONDS}


@router.get("")
def overview(request: Request):
    """Every actor with its state, the limits, the crash points and the worked example. Reads files only."""
    host = _host(request)
    example = json.loads((actor_turn.FIXTURES / "actor_example.json").read_text(encoding="utf-8"))
    return {"actors": host.actors(), "held": host.held(), "limits": limits(),
            "crash_points": [p for p in actor_turn.POINTS if p is not None], "example": example}


@router.post("", status_code=201)
def create(request: Request, body: CreateRequest):
    return _host(request).create(body.name, body.model, body.digest)


@router.get("/{name}")
def state(request: Request, name: str = ActorName):
    return _host(request).state(name)


@router.get("/{name}/files/{file}")
def file(request: Request, name: str = ActorName,
         file: str = Path(min_length=1, max_length=40, pattern=r"^[a-z0-9.-]+$")):
    """One of the actor's files, as its bytes on disk."""
    return Response(_host(request).file(name, file), media_type="text/plain; charset=utf-8")


@router.post("/{name}/messages")
def message(request: Request, body: MessageRequest, name: str = ActorName):
    """Leave a message (201, nothing sent) or leave it and wake the actor (202)."""
    result = _host(request).send(name, body.text, wake=body.wake, crash_at=body.crash_at)
    return JSONResponse(result, status_code=202 if body.wake else 201)


@router.post("/{name}/deliver", status_code=202)
def deliver(request: Request, body: WakeRequest, name: str = ActorName):
    return _host(request).deliver(name, crash_at=body.crash_at)


@router.post("/{name}/wake", status_code=202)
def wake(request: Request, body: WakeRequest, name: str = ActorName):
    return _host(request).wake(name, crash_at=body.crash_at)


@router.delete("/{name}/process")
def stop(request: Request, name: str = ActorName):
    """Stop the process now: the wake's process group is ended."""
    return _host(request).stop(name)


@router.post("/{name}/discard")
def discard(request: Request, name: str = ActorName):
    return _host(request).discard(name)


@router.get("/{name}/check")
def check(request: Request, name: str = ActorName):
    """The worked example's code check, run on the actor's files now."""
    return _host(request).check(name)
