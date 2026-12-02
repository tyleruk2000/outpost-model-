"""Explicit local knowledge-base routes, with bounded request bodies."""

from time import perf_counter_ns
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect
from starlette.responses import Response

from modellab.embeddings.store import strict_json
from modellab.errors import LabError

from .limits import MAX_REQUEST_BYTES
from .minilm_process import setup_status
from .practice_routes import add_practice_routes
from .types import Collection, Confirmation, DeleteRequest, EvidenceId, PrepareRequest, PreviewRequest, canonical_bytes


class KnowledgeRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def bounded(request):
            if request.method == "POST":
                body = bytearray()
                try:
                    async for part in request.stream():
                        if len(body) + len(part) > MAX_REQUEST_BYTES:
                            raise LabError("knowledge_request_limit", "This request exceeds 64 KiB.",
                                           "Send settings and saved record IDs only.", 413)
                        body.extend(part)
                except ClientDisconnect:
                    raise LabError("knowledge_request_cancelled", "The request ended before it was received.",
                                   "Try the operation again.", 400) from None
                if body:
                    try:
                        strict_json(bytes(body))
                    except LabError:
                        raise LabError("invalid_request", "The request must be a UTF-8 JSON object with unique fields.",
                                       "Correct the request and try again.", 422) from None
                request._body = bytes(body)
            response = await handler(request)
            response.headers["Cache-Control"] = "no-store"
            return response

        return bounded


router = APIRouter(prefix="/api/knowledge", route_class=KnowledgeRoute)
add_practice_routes(router)


@router.get("")
def catalogue(request: Request, snapshot_after: EvidenceId | None = None, search_after: EvidenceId | None = None,
              comparison_after: EvidenceId | None = None, limit: Annotated[int, Query(ge=1, le=50)] = 20):
    return request.app.state.knowledge.catalogue(snapshot_after=snapshot_after, search_after=search_after,
                                                 comparison_after=comparison_after, limit=limit)


@router.post("/preview")
def preview(body: PreviewRequest, request: Request):
    snapshot = request.app.state.knowledge.preview(body)
    return Response(canonical_bytes(snapshot), media_type="application/json")


@router.post("/prepare", status_code=202)
def prepare(body: PrepareRequest, request: Request):
    return request.app.state.knowledge.prepare(body)


@router.get("/work/{identifier}")
def work_status(identifier: EvidenceId, request: Request):
    return request.app.state.knowledge.status(identifier)


@router.delete("/work/{identifier}")
def stop_work(identifier: EvidenceId, request: Request):
    return request.app.state.knowledge.cancel(identifier)


@router.get("/minilm/setup")
def minilm_setup(request: Request):
    return setup_status(request.app.state.knowledge.data_dir)


@router.get("/{collection}/{identifier}")
def evidence(collection: Collection, identifier: EvidenceId, request: Request):
    entry = request.app.state.knowledge.store.load(collection, identifier)
    return Response(canonical_bytes(entry), media_type="application/json")


@router.post("/{collection}/{identifier}/export")
def export(collection: Collection, identifier: EvidenceId, body: Confirmation, request: Request):
    data = request.app.state.knowledge.store.export(collection, identifier, confirm_private=body.confirm_private)
    filename = f"knowledge-{collection}-{identifier}.json"
    return Response(data, media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/{collection}/{identifier}/delete-preview")
def deletion_plan(collection: Collection, identifier: EvidenceId, request: Request):
    plan = request.app.state.knowledge.deletion_plan(collection, identifier)
    return {"dependants": [{"collection": kind, "id": item} for kind, item in plan]}


@router.post("/{collection}/{identifier}/delete")
def delete(collection: Collection, identifier: EvidenceId, body: DeleteRequest, request: Request):
    request.app.state.knowledge.delete(collection, identifier, body.cascade)
    return {"deleted": True}


# These routes only run on explicit button actions. Listing the lab never calls a model service.
from contextlib import contextmanager
from dataclasses import asdict
from typing import Literal

from .generation_types import CompareRequest, Comparison, PromptRequest, Strict
from .retrieval import pin_encoder, search_snapshot
from .retrieval_types import SearchInput, SearchReceipt, RunId
from pydantic import Field
from .workflow import cancelled_comparison, expired_comparison, compare_work, prompt_preview
from modellab.inspect import checkpoint
from modellab.training.runs import RunStore


class PinRequest(Strict):
    kind: Literal["native", "scratch_encoder"]
    run_id: RunId
    step: int = Field(ge=0, le=10**18 - 1)
    confirm_private: bool = False


class ConnectRequest(Strict):
    pass


@contextmanager
def _encoder_slot(request):
    lock = request.app.state.embedding_inspect_lock
    if not lock.acquire(blocking=False):
        raise LabError("embedding_inspect_busy", "An encoder inspection is already running.",
                       "Wait for that calculation to finish and try again.", 409)
    try:
        yield
    finally:
        lock.release()


@router.post("/models/pin")
def pin_model(body: PinRequest, request: Request):
    service = request.app.state.knowledge
    def pin(check_stop):
        check_stop()
        if body.kind == "scratch_encoder":
            with _encoder_slot(request):
                result = pin_encoder(service.data_dir, body.run_id, body.step, body.confirm_private)
                check_stop()
                return result
        source = checkpoint.Source(body.run_id, checkpoint.StateRequest(step=body.step, confirm_private=body.confirm_private))
        def read(observation):
            value = observation.manifest
            return {**asdict(value), "kind": "native", "settings": value.settings.model_dump()}
        private = RunStore(service.data_dir).get(body.run_id, measure=False).config.get("trained_on", {}).get("dataset_private", True)
        result = checkpoint.observe(service.data_dir, (source,), read)[0]
        result["private"] = private is not False
        check_stop()
        return result
    return service.inspect(pin)


@router.post("/ollama/connect")
def connect_ollama(body: ConnectRequest, request: Request):
    return request.app.state.knowledge.inspect(
        lambda check_stop: request.app.state.knowledge_ollama.discover(check_stop=check_stop))


@router.post("/search", status_code=202)
def search(body: SearchInput, request: Request):
    service = request.app.state.knowledge
    def work(control):
        started = perf_counter_ns()
        snapshot = service.store.load("snapshots", body.snapshot_id)
        source_load_ms = (perf_counter_ns() - started) / 1_000_000
        if body.retrieval.kind == "scratch_encoder":
            control.enter_context(_encoder_slot(request))
        return search_snapshot(service.data_dir, snapshot, body, check_stop=control.check_stop,
                               progress=control.progress, source_load_ms=source_load_ms)
    return service.submit("search", work)


@router.post("/prompt")
@router.post("/prompt-preview")
def preview_prompt(body: PromptRequest, request: Request):
    service = request.app.state.knowledge
    return service.inspect(lambda check_stop: prompt_preview(service, request.app.state.knowledge_ollama,
                                                             body, check_stop=check_stop))


@router.post("/compare", status_code=202)
def compare(body: CompareRequest, request: Request):
    service = request.app.state.knowledge
    return service.submit("compare", lambda control: compare_work(service, request.app.state.knowledge_ollama,
                                                                  body, control), cancelled=cancelled_comparison, expired=expired_comparison)
