"""The OpenAI-compatible chat API, under `/v1`, so that another program on this machine
(Outpost's assistant, or any client that speaks the OpenAI chat format, as Ollama
also does) can talk to a model trained in the lab.

- `GET /v1/models` lists every run that has a checkpoint and can write text, as
  `lab-<run id>`; `GET /v1/models/{model}` gives one. A model is always the run's
  latest checkpoint or snapshot.
- `POST /v1/chat/completions` answers a conversation, in one completion object or,
  with `"stream": true`, as server-sent `chat.completion.chunk` events ending with
  `data: [DONE]`.

A run with training input marked private has a `privacy_warning` in the model
listing and lookup, including when only step 0 is saved. A completion for that
run requires `"confirm_private": true`. A model trained on the named dataset may
repeat parts of its writing word for word.

A conversation goes through exactly the path `/api/chat` takes (`prepare_chat`,
`reply_steps`, `reply_of`): "user" messages are "You" lines, "assistant" messages
"Model" lines, and system (or "developer") messages come first, as plain lines. The
model writes one line, so a reply ends at the first newline it writes. A script longer
than the model's context is not refused: as everywhere in the lab, the model reads
only its last `block_size` tokens and forgets the start; `usage.prompt_tokens` says
how many it read.

What a request may hold:

- Honoured: `model`, `messages` (content as text or as a list of `{"type": "text"}`
  parts), `stream`, `stream_options.include_usage`, `temperature` (0 to 100, as the
  lab's own screens take it), `max_tokens` or `max_completion_tokens` (more than the
  lab's limit of 500 is read as 500), `top_k` (as Ollama takes it), `seed` (without one,
  a random seed, as OpenAI's API does) and `stop` (one string or several; the reply
  ends before the first and leaves it out).
- Refused, since the lab cannot do them and ignoring them would give a client the
  wrong answer: `n` other than 1, `tools` and `functions`, a `tool_choice` or
  `function_call` that asks for a tool, `tool_calls` on a message, roles "tool" and
  "function", content that is null or holds parts other than text, `logprobs` or
  `top_logprobs`, and a `response_format` other than text.
- Anything else (`top_p`, `frequency_penalty`, `presence_penalty`, `logit_bias`,
  `user`, a message's `name`, ...) is accepted and ignored: clients send several of
  them with every request, and the lab's sampling has no such setting.

Every error on these routes, including a request FastAPI cannot read and a path
with nothing at it, is in OpenAI's shape, `{"error": {"message", "type", "param",
"code"}}`, which OpenAI's clients read. While the API is switched off (the
`openai_api` setting, off by default), every `/v1` route is refused with 403.

The loopback Host and Origin checks (`modellab.hosts`) cover these routes like any
other, so a web page cannot use them; a program with no `Origin` header passes. No
CORS headers are sent. Those checks answer before any route, in the lab's error shape,
which has the same `message` and `code`.

There is no queue and no lock. Requests run side by side, sharing the processor with
each other and with any training run, so each is slower while the others go on. A
model is opened with `load_adapter`, which keeps the two most recently used in memory
(a later request may get the same one rather than loading its checkpoint again), but
nothing a request does stays with the model: each writes with its own key-value
cache and its own random generator, so no state passes from one request to the next.
"""

import json
import logging
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from modellab import retention_host
from modellab.chat.routes import (
    MAX_NEW_TOKENS,
    MAX_SEED,
    GenerateOptions,
    Message,
    context,
    prepare_chat,
    reply_of,
    reply_steps,
)
from modellab.datasets.provenance import private_training_warning, require_private_training_confirmation
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.base import GeneratingAdapter
from modellab.generation_limits import GPT_LIMITS
from modellab.settings import read_settings
from modellab.training.runs import RunInfo, RunStore

logger = logging.getLogger("modellab")

# The lab tokenises the whole conversation before keeping its final context window.
# Bound the JSON buffered per completion while allowing text histories well beyond a window.
MAX_COMPLETION_BYTES = 1024 * 1024
MODEL_PREFIX = "lab-"
OWNER = "model-lab"
# What `/api/chat` writes when it is not told: the same here, so both give one reply.
DEFAULT_MAX_TOKENS = GenerateOptions.model_fields["max_new_tokens"].default
ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

SWITCHED_OFF = (
    "The lab's OpenAI-compatible chat API is switched off. Turn it on in the lab's Settings "
    "(the page at /settings), then try again."
)

# The `type` OpenAI's API gives an error, by its status.
ERROR_TYPES = {401: "authentication_error", 403: "permission_error", 429: "rate_limit_error"}


def openai_error(status: int, message: str, code: str, param: str | None = None) -> JSONResponse:
    """An error in OpenAI's shape, which its clients turn into their own exceptions."""
    kind = ERROR_TYPES.get(status, "server_error" if status >= 500 else "invalid_request_error")
    return JSONResponse(
        {"error": {"message": message, "type": kind, "param": param, "code": code}}, status_code=status
    )


def _lab_message(error: LabError) -> str:
    # OpenAI's shape has no hint, and a client shows only the message, so the hint
    # (what to do) follows it.
    return f"{error.message} {error.hint}" if error.hint else error.message


# A step in a validation error's location that names one type of a union (`str`,
# `list[ContentPart]`) rather than a field; no field of these requests has such a name.
UNION_MEMBER = re.compile(r"(str|int|float|bool|dict|list)(\[.*\])?")


def _param(location: tuple) -> str | None:
    """The field a validation error is about, as OpenAI names it: `("body", "messages",
    0, "content", "str")` becomes "messages.0.content"; the body itself is None."""
    parts = [str(part) for part in location[1:] if not (isinstance(part, str) and UNION_MEMBER.fullmatch(part))]
    return ".".join(parts) or None


class _CompletionBody(Request):
    """Limit what the ordinary JSON parser buffers, even without Content-Length."""

    async def stream(self) -> AsyncIterator[bytes]:
        limit = str(MAX_COMPLETION_BYTES)
        declared = self.headers.get("content-length", "").lstrip("0")
        too_large = HTTPException(413, f"The completion body exceeds {MAX_COMPLETION_BYTES:,} bytes. Shorten the message history.")
        if declared.isascii() and declared.isdecimal() and (len(declared), declared) > (len(limit), limit):
            raise too_large
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_COMPLETION_BYTES:
                raise too_large
            yield chunk


class OpenAIRoute(APIRoute):
    """A route that is refused while the API is switched off, and that gives every
    error in OpenAI's shape rather than the lab's."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            # Read on every request, so the switch takes effect at once.
            if not read_settings(request.app.state.data_dir)["openai_api"]:
                return openai_error(403, SWITCHED_OFF, "api_switched_off")
            try:
                if self.endpoint is chat_completions:
                    request = _CompletionBody(request.scope, request.receive)
                return await handler(request)
            except LabError as error:
                return openai_error(error.status, _lab_message(error), error.code, getattr(error, "param", None))
            except RequestValidationError as error:
                problems = error.errors()
                described = "; ".join(f"{_param(item['loc']) or 'body'}: {item['msg']}" for item in problems)
                param = _param(problems[0]["loc"]) if problems else None
                # OpenAI answers a request it cannot read with 400.
                return openai_error(400, f"The request was not valid ({described}).", "invalid_request", param)
            except HTTPException as error:
                code = "request_too_large" if error.status_code == 413 else "http_error"
                return openai_error(error.status_code, str(error.detail), code)
            except Exception as error:
                logger.error("Unexpected error answering %s %s", request.method, request.url.path, exc_info=error)
                return openai_error(
                    500,
                    f"Something went wrong in the lab's server ({type(error).__name__}). "
                    "The terminal running the lab shows the details.",
                    "internal_error",
                )

        return route


router = APIRouter(route_class=OpenAIRoute)
settings_router = APIRouter(prefix="/api/settings/chat", route_class=OpenAIRoute)


# --- Models ---------------------------------------------------------------------------


def _generates(run: RunInfo) -> bool:
    try:
        return "generate" in registry.get(run.kind).capabilities
    except LabError:
        return False  # a kind this lab no longer has


def _model_object(run: RunInfo) -> dict:
    model = {
        "id": f"{MODEL_PREFIX}{run.id}",
        "object": "model",
        # Seconds since 1970, as OpenAI gives it; the run's own time is ISO text.
        "created": int(datetime.fromisoformat(run.created_at).timestamp()),
        "owned_by": OWNER,
    }
    if warning := private_training_warning(run.config):
        model["privacy_warning"] = warning
    return model


def _model_not_found(model: str, reason: str = "") -> LabError:
    return LabError(
        "model_not_found",
        f"There is no model {model!r} here.{' ' + reason if reason else ''}",
        "GET /v1/models lists the lab's models: every run with a checkpoint whose model can write text.",
        status=404,
    )


def find_model(data_dir: Path, model: str) -> RunInfo:
    """The run that the model name `model` (`lab-<run id>`) stands for; raises
    `model_not_found` unless it is a run with a checkpoint whose kind writes text."""
    if not model.startswith(MODEL_PREFIX):
        raise _model_not_found(model, f"The lab's model names start with {MODEL_PREFIX!r}.")
    try:
        run = RunStore(data_dir).get(model.removeprefix(MODEL_PREFIX), measure=False)
    except LabError as error:
        raise _model_not_found(model) from error
    if not run.steps_available:
        raise _model_not_found(model, "Its run has no checkpoint yet.")
    if not _generates(run):
        raise _model_not_found(model, "Its model does not write text.")
    return run


@settings_router.get("/models")
@router.get("/v1/models")
def list_models(request: Request) -> dict:
    """Every run with a checkpoint whose model can write text, newest first."""
    runs = RunStore(request.app.state.data_dir).list()
    return {"object": "list", "data": [_model_object(run) for run in runs if run.steps_available and _generates(run)]}


@router.get("/v1/models/{model}")
def get_model(model: str, request: Request) -> dict:
    """One model, as the list gives it."""
    return _model_object(find_model(request.app.state.data_dir, model))


# --- Chat completions -----------------------------------------------------------------


class ContentPart(BaseModel):
    """One part of a message's content. Only text parts are read."""

    type: str
    text: str | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[ContentPart]
    tool_calls: list | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    """A chat completion request; see the module's docstring for each field."""

    model: str
    messages: list[ChatMessage]
    stream: bool = False
    stream_options: StreamOptions | None = None
    confirm_private: bool = Field(default=False, strict=True)
    # The same bounds as the lab's own chat (`generation_limits.py GPT_LIMITS`), except the
    # reply length. Named difference: a client may ask for thousands of tokens, as
    # OpenAI's API allows; the lab writes at most MAX_NEW_TOKENS (`_options`).
    temperature: float | None = GPT_LIMITS.temperature.field(None)
    max_tokens: int | None = Field(default=None, ge=GPT_LIMITS.max_new_tokens.minimum)
    max_completion_tokens: int | None = Field(default=None, ge=GPT_LIMITS.max_new_tokens.minimum)
    top_k: int | None = GPT_LIMITS.top_k.field(None)
    seed: int | None = GPT_LIMITS.seed.field(None)
    stop: str | list[str] | None = None
    # Read only to refuse what the lab cannot do.
    n: int | None = None
    tools: list | None = None
    tool_choice: str | dict | None = None
    functions: list | None = None
    function_call: str | dict | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    response_format: dict | None = None


class Unsupported(LabError):
    """A field asking for something the lab cannot do, named in `param` as OpenAI names it."""

    def __init__(self, message: str, param: str):
        super().__init__("unsupported_parameter", message, f"Leave out {param}; the lab's models cannot use it.")
        self.param = param


def _refuse_what_cannot_be_done(body: CompletionRequest) -> None:
    """Raise `Unsupported` for a field asking for something the lab cannot do.

    Each is refused rather than ignored: ignoring it would send back an answer that is
    not what the client asked for (one choice of several, text where a tool call or
    JSON was wanted) as though it were.
    """
    if body.n not in (None, 1):
        raise Unsupported(f"The lab writes one reply at a time, so n must be 1, not {body.n}.", "n")
    for name in ("tools", "functions"):
        if getattr(body, name):
            raise Unsupported(f"The lab's models cannot call tools, so the request cannot offer {name}.", name)
    for name in ("tool_choice", "function_call"):
        choice = getattr(body, name)
        if choice is not None and choice not in ("none", "auto"):
            raise Unsupported(f"The lab's models cannot call tools, so {name} must be \"none\" or \"auto\".", name)
    for name in ("logprobs", "top_logprobs"):
        if getattr(body, name):
            raise Unsupported(
                f"This API does not give log probabilities ({name}); the lab's Explore screens show them.", name
            )
    if body.response_format is not None and body.response_format.get("type") != "text":
        raise Unsupported("The lab's models write plain text only, so response_format must be text.", "response_format")
    for index, message in enumerate(body.messages):
        if message.tool_calls:
            raise Unsupported("The lab's models cannot call tools, so a message cannot hold tool_calls.", f"messages.{index}.tool_calls")
        if not isinstance(message.content, str):
            for part in message.content:
                if part.type != "text" or part.text is None:
                    raise Unsupported(
                        f"The lab's models read text only, not {part.type!r} content.", f"messages.{index}.content"
                    )


def _text(content: str | list[ContentPart]) -> str:
    if isinstance(content, str):
        return content
    # As vLLM does: one part per line (a newline inside a message becomes a space).
    # Every part is text: `_refuse_what_cannot_be_done` has refused any other.
    return "\n".join(part.text or "" for part in content)


def lab_conversation(messages: list[ChatMessage]) -> tuple[list[str], list[Message]]:
    """The system texts and the conversation, as the lab's chat takes them.

    System and developer messages are gathered, in order, wherever they are; user
    messages are yours and assistant messages the model's.
    """
    system, conversation = [], []
    for message in messages:
        text = _text(message.content)
        if message.role in ("system", "developer"):
            system.append(text)
        else:
            conversation.append(Message(role="you" if message.role == "user" else "model", text=text))
    return system, conversation


def _stops(stop: str | list[str] | None) -> list[str]:
    stops = [stop] if isinstance(stop, str) else stop or []
    return [text for text in stops if text]  # an empty stop would end every reply at once


def _first_stop(text: str, stops: list[str]) -> int | None:
    """Where the first stop sequence in `text` begins, or None if it holds none."""
    found = [index for index in (text.find(stop) for stop in stops) if index >= 0]
    return min(found) if found else None


def _ready(text: str, stops: list[str]) -> str:
    """The part of the reply so far that can be sent now.

    Held back: a "�" at the end, which may be half a character whose other half is in
    the next token, and any end of the text that could be the start of a stop sequence
    (which, if the next tokens finish it, is not part of the reply).
    """
    text = text.rstrip("�")
    longest = max((len(stop) for stop in stops), default=0)
    for start in range(max(0, len(text) - longest + 1), len(text)):
        if any(stop.startswith(text[start:]) for stop in stops):
            return text[:start]
    return text


@dataclass
class Finished:
    """The end of a reply: why it ended, and how many tokens the model wrote."""

    reason: Literal["stop", "length"]
    completion_tokens: int


def reply_pieces(
    adapter: GeneratingAdapter, ids: list[int], options: GenerateOptions, stops: list[str]
) -> Iterator[str | Finished]:
    """The reply to the script `ids`, piece by piece as the model writes it, then `Finished`.

    The pieces joined are exactly the reply `/api/chat` gives for the same script and
    options (unless `/api/chat` lowered its reply limit to fit the lab's multiply-add
    limit, which this route does not apply), cut before the first of `stops`; should the decoded text ever change
    under what was already sent, the rest is not sent (and a warning is logged). The reason is "stop" when the reply ended
    at a newline or a stop sequence, "length" when the model reached
    `options.max_new_tokens` first. Lazy: once nothing asks for the next piece, the
    model stops writing.
    """
    new_ids: list[int] = []
    sent = ""
    reply = ""
    reason: Literal["stop", "length"] = "length"
    # Set if the reply as decoded now no longer begins with what was sent. A piece once
    # sent cannot be taken back, so nothing more is sent: the client keeps a reply that
    # is shorter than the model's, rather than one that contradicts itself.
    diverged = False
    for step in reply_steps(adapter, ids, options):
        new_ids.append(step["token"]["id"])
        reply, _ = reply_of(adapter.tokeniser, new_ids)
        cut = _first_stop(reply, stops)
        if cut is not None:
            reply, reason = reply[:cut], "stop"
            break
        if diverged:
            continue  # still written to the end, so the finish reason and usage are right
        if not reply.startswith(sent):
            diverged = True
            logger.warning("A reply's text changed after part of it was sent; the rest of it is not sent.")
            continue
        ready = _ready(reply, stops)
        if len(ready) > len(sent):
            yield ready[len(sent) :]
            sent = ready
    if new_ids and "\n" in adapter.tokeniser.decode(new_ids[-1:]):
        reason = "stop"  # the model ended its line
    if not diverged and not reply.startswith(sent):
        # Only the stop cut above can get here: the final text no longer begins with
        # what was sent.
        diverged = True
        logger.warning("A reply's text changed after part of it was sent; the rest of it is not sent.")
    if not diverged and len(reply) > len(sent):
        yield reply[len(sent) :]
    yield Finished(reason, len(new_ids))


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _options(body: CompletionRequest, run_id: str) -> GenerateOptions:
    wanted = body.max_completion_tokens or body.max_tokens or DEFAULT_MAX_TOKENS
    return GenerateOptions(
        run_id=run_id,
        # A client may ask for thousands; the lab writes at most MAX_NEW_TOKENS.
        max_new_tokens=min(wanted, MAX_NEW_TOKENS),
        temperature=1.0 if body.temperature is None else body.temperature,
        top_k=body.top_k,
        # Without a seed each request samples afresh, as with OpenAI's API.
        seed=secrets.randbelow(MAX_SEED + 1) if body.seed is None else body.seed,
    )


# The lab's errors for a model that has gone between `find_model` and loading it.
GONE = {"run_not_found", "checkpoint_not_found", "kind_not_found", "not_a_generator"}


def _prepare_completion(
    request: Request, body: CompletionRequest
) -> tuple[GeneratingAdapter, list[int], GenerateOptions, int]:
    """Everything that can be wrong with the request, checked before anything is written.

    Also how many of the script's tokens the model reads: as in the lab's own chat
    (`context`), all of them up to its context length, and past it only the last
    `block_size`, the start being dropped.
    """
    _refuse_what_cannot_be_done(body)
    run = find_model(request.app.state.data_dir, body.model)
    if not body.confirm_private:
        require_private_training_confirmation(run.config)
    options = _options(body, run.id)
    system, conversation = lab_conversation(body.messages)
    try:
        adapter, _prompt, ids, segments = prepare_chat(request, options, conversation, system)
    except LabError as error:
        if error.code in GONE:
            raise _model_not_found(body.model, error.message) from error
        raise
    read = context(segments, adapter.describe()["block_size"])
    return adapter, ids, options, read["total"] - read["dropped"]


def _stream_error(error: Exception) -> str:
    # OpenAI's clients raise an error when a stream sends one.
    if isinstance(error, LabError):
        body = {"message": _lab_message(error), "type": "server_error", "param": None, "code": error.code}
    else:
        body = {
            "message": f"Generation stopped with an error: {error}",
            "type": "server_error",
            "param": None,
            "code": "generation_failed",
        }
    return _sse({"error": body})


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, allow_nan=False)}\n\n"


@settings_router.post("/completions")
@router.post("/v1/chat/completions")
async def chat_completions(body: CompletionRequest, request: Request) -> Response:
    """The model's reply to `messages`, whole or (with `stream`) as it is written."""
    # Loading a model reads files and can take a moment: off the event loop.
    adapter, ids, options, prompt_tokens = await retention_host.to_thread(_prepare_completion, request, body)
    stops = _stops(body.stop)
    completion_id = f"chatcmpl-{secrets.token_hex(12)}"
    created = int(time.time())
    pieces = reply_pieces(adapter, ids, options, stops)
    if body.stream:
        include_usage = body.stream_options is not None and body.stream_options.include_usage
        return StreamingResponse(
            _chunks(pieces, completion_id, created, body.model, prompt_tokens, include_usage),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    text, finished = "", None
    while True:
        # One step at a time on a worker thread, checking between steps whether the
        # client is still there: a client that leaves stops the model, as a stream does.
        piece = await retention_host.to_thread(next, pieces, None)
        if piece is None:
            break
        if isinstance(piece, Finished):
            finished = piece
        else:
            text += piece
        if await request.is_disconnected():
            pieces.close()
            return Response(status_code=499)  # nobody is there to read it
    assert finished is not None  # `reply_pieces` always ends with it
    return JSONResponse(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "logprobs": None,
                    "finish_reason": finished.reason,
                }
            ],
            "usage": _usage(prompt_tokens, finished.completion_tokens),
        }
    )


def _chunks(
    pieces: Iterator[str | Finished],
    completion_id: str,
    created: int,
    model: str,
    prompt_tokens: int,
    include_usage: bool,
) -> Iterator[str]:
    """The reply as OpenAI streams one: a chunk giving the role, one per piece of text,
    one with the finish reason, with `include_usage` one more with the usage, then [DONE].

    A plain iterator, so the response runs it in a worker thread a piece at a time; if
    the client goes, nothing asks for the next piece and the model stops writing.
    """

    def chunk(delta: dict, finish_reason: str | None = None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}],
        }
        if include_usage:
            payload["usage"] = None  # as OpenAI sends it: only the last chunk has usage
        return _sse(payload)

    yield chunk({"role": "assistant", "content": ""})
    try:
        finished = None
        for piece in pieces:
            if isinstance(piece, Finished):
                finished = piece
            else:
                yield chunk({"content": piece})
        assert finished is not None  # `reply_pieces` always ends with it
        yield chunk({}, finished.reason)
        if include_usage:
            yield _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [],
                    "usage": _usage(prompt_tokens, finished.completion_tokens),
                }
            )
        yield "data: [DONE]\n\n"
    except Exception as error:
        yield _stream_error(error)


# Last, so every route above is matched first: anything else under /v1 is a JSON 404,
# never the web app's page.
@router.api_route("/v1", methods=ALL_METHODS, include_in_schema=False)
@router.api_route("/v1/{rest:path}", methods=ALL_METHODS, include_in_schema=False)
def unknown(request: Request) -> None:
    raise LabError(
        "not_found",
        f"There is nothing at {request.method} {request.url.path}.",
        "This API has GET /v1/models, GET /v1/models/{model} and POST /v1/chat/completions.",
        status=404,
    )
