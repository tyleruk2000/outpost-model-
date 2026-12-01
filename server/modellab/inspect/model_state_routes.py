"""Prompt-free metadata for an explicitly selected saved model."""
from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from modellab.errors import LabError
from modellab.inspect.checkpoint import Manifest, Source, StateRequest, admission


class ModelStateRoute(APIRoute):
    """Bound bytes before JSON parsing and keep private refusals out of HTTP caches."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def respond(request):
            try:
                raw = bytearray()
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > 1024:
                        raise LabError("model_state_request_too_large", "The model selection exceeds 1,024 bytes.",
                                       "Send the step, optional revision and privacy choice.", status=413)
                    raw.extend(chunk)
                request._body = bytes(raw)
                response = await handler(request)
            except (LabError, RequestValidationError) as error:
                kind = LabError if isinstance(error, LabError) else RequestValidationError
                response = await request.app.exception_handlers[kind](request, error)
            except ClientDisconnect:
                error = LabError("model_state_cancelled", "The selection ended before all its bytes arrived.",
                                 "Choose the saved step again.", status=400)
                response = await request.app.exception_handlers[LabError](request, error)
            response.headers["Cache-Control"] = "no-store"
            return response

        return respond


router = APIRouter(route_class=ModelStateRoute)


@router.post("/api/runs/{run_id}/model-state")
async def model_state(run_id: str, body: StateRequest, request: Request) -> Manifest:
    with admission() as observe:
        manifest, = await run_in_threadpool(observe, request.app.state.data_dir, (Source(run_id, body),),
                                            lambda view: view.manifest)
    return manifest
