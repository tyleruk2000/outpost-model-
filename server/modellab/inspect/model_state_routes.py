"""Prompt-free metadata for an explicitly selected saved model."""
from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from modellab.retention_host import run_in_threadpool
from starlette.requests import ClientDisconnect

from modellab.errors import LabError
from modellab.inspect.checkpoint import Manifest, Source, StateRequest, admission
from modellab.inspect.checkpoint_frames import MAX_FRAMES_REQUEST_BYTES, Frames, FramesRequest, inventory


class ModelStateRoute(APIRoute):
    """Bound bytes before JSON parsing and keep private refusals out of HTTP caches."""

    body_limit = 1024
    limit_message = "The model selection exceeds 1,024 bytes."
    limit_hint = "Send the step, optional revision and privacy choice."

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def respond(request):
            try:
                raw = bytearray()
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > self.body_limit:
                        raise LabError("model_state_request_too_large", self.limit_message, self.limit_hint, status=413)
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


class ModelFramesRoute(ModelStateRoute):
    """Bound the larger, descriptor-only playback request."""

    body_limit = MAX_FRAMES_REQUEST_BYTES
    limit_message = "The saved-step playback selection is too large."
    limit_hint = "Choose no more than 120 saved steps."


frames_router = APIRouter(route_class=ModelFramesRoute)


@frames_router.post("/api/runs/{run_id}/model-frames")
async def model_frames(run_id: str, body: FramesRequest, request: Request) -> Frames:
    """Return descriptor stamps for one explicitly chosen group of actual saves."""
    with admission():
        return await run_in_threadpool(inventory, request.app.state.data_dir, run_id, body)


router.include_router(frames_router)
