"""Bounded scratch encoder evidence requests."""

from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from modellab.embeddings.scratch_inspect import (
    EvaluationRequest, InspectRequest, ReplayRequest, evaluate_saved, inspect_saved, replay_saved,
)
from modellab.errors import LabError

MAX_REQUEST_BYTES = 16 * 1024


class ScratchRoute(APIRoute):
    """Hold one app-wide inspection slot through validation, decoding and scoring."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def respond(request):
            lock = request.app.state.embedding_inspect_lock
            acquired = lock.acquire(blocking=False)
            try:
                if not acquired:
                    raise LabError("embedding_inspection_busy", "An encoder inspection is already running.",
                                   "Wait for it to finish and try again.", status=409)
                raw = bytearray()
                async for part in request.stream():
                    if len(raw) + len(part) > MAX_REQUEST_BYTES:
                        raise LabError("embedding_request_limit", "The encoder inspection input is too large.",
                                       "Shorten the text or compare saved items by ID.", status=413)
                    raw.extend(part)
                request._body = bytes(raw)
                response = await handler(request)
            except (LabError, RequestValidationError) as error:
                response = await request.app.exception_handlers[type(error) if not isinstance(error, LabError)
                                                                else LabError](request, error)
            except ClientDisconnect:
                error = LabError("embedding_request_cancelled", "The encoder request ended before all bytes arrived.",
                                 "Send the inspection request again.", status=400)
                response = await request.app.exception_handlers[LabError](request, error)
            finally:
                if acquired:
                    lock.release()
            response.headers["Cache-Control"] = "no-store"
            return response

        return respond


router = APIRouter(prefix="/api/runs/{run_id}/embedding", route_class=ScratchRoute)


@router.post("/inspect")
def inspect(run_id: str, body: InspectRequest, request: Request):
    return inspect_saved(request.app.state.worker.store, run_id, body)


@router.post("/next-update")
def next_update(run_id: str, body: ReplayRequest, request: Request):
    return replay_saved(request.app.state.worker.store, run_id, body)


@router.post("/evaluate")
def evaluate(run_id: str, body: EvaluationRequest, request: Request):
    return evaluate_saved(request.app.state.worker.store, run_id, body)
