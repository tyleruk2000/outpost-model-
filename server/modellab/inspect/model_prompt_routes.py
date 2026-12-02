"""Explicit private prompt calculation and generation against exact saved sources."""

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from modellab.errors import LabError
from modellab.inspect.model_prompt_provider import run_prompt_observation
from modellab.inspect.model_prompt_scoring import ScoreMatched
from modellab.inspect.model_prompt_types import MAX_REQUEST_BYTES, GeneratePrompt, ObservePrompt

router = APIRouter(prefix="/api/model-prompt")
_HEADERS = {"Cache-Control": "no-store"}


async def _read(request: Request, schema: type[ObservePrompt] | type[GeneratePrompt] | type[ScoreMatched]) -> Response:
    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_REQUEST_BYTES:
                raise LabError("prompt_request_too_large", "The prompt request exceeds 32 KiB.",
                               "Shorten the input and try again.", status=413)
            raw.extend(chunk)
        body = schema.model_validate_json(raw)
        del raw
        result = await run_prompt_observation(request.app.state.prompt_work.admission, body, request.receive)
        return Response(content=result, media_type="application/json", headers=_HEADERS)
    except LabError as error:
        problem = error
    except ValidationError:
        problem = LabError("invalid_request", "The prompt request is not valid.",
                           "Check the saved source, input and requested values.", status=422)
    except ClientDisconnect:
        problem = LabError("prompt_cancelled", "The input ended before it could be read.",
                           "Calculate again when you are ready.", status=409)
    except Exception:
        # A native exception can contain private text or a host path.
        problem = LabError("prompt_failed", "The saved prompt calculation could not be finished.",
                           "Try again with a shorter input or another saved step.", status=503)
    return JSONResponse({"error": {"code": problem.code, "message": problem.message, "hint": problem.hint}},
                        status_code=problem.status, headers=_HEADERS)


@router.post("/observe")
async def observe(request: Request) -> Response:
    return await _read(request, ObservePrompt)


@router.post("/generate")
async def generate(request: Request) -> Response:
    return await _read(request, GeneratePrompt)


@router.post("/score-matched")
async def score_matched(request: Request) -> Response:
    return await _read(request, ScoreMatched)
