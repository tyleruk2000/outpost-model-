"""Fit, inspect and continue a saved N-gram lab model."""
import json
from typing import Annotated

from fastapi import APIRouter, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from modellab.datasets.provenance import require_private_training_confirmation
from modellab.errors import LabError
from modellab.ngram import limits, store
from modellab.generation_limits import NGRAM_LIMITS
from modellab.ngram.core import continuation
from modellab.text_limits import NGRAM_PROMPT, utf8_length
from modellab.ngram.evaluation import evaluate_saved
from modellab.ngram.service import limit
from modellab.tokenisers.prompt import prompt_ids

router = APIRouter(prefix="/api/ngram")
CatalogueId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Fit(Body):
    dataset_id: CatalogueId
    tokeniser_id: CatalogueId
    token_location_id: str = Field(default="local", pattern=r"^(local|[0-9a-f]{32})$")
    order: int = Field(default=2, ge=2, le=3)
    alpha: float = Field(default=1, gt=0)


class Reference(Body):
    run_id: CatalogueId
    step: int = Field(ge=0)


class Evaluate(Body):
    reference: Reference | None


class Prompt(Body):
    text: str | None = Field(default=None, max_length=NGRAM_PROMPT.bytes)
    ids: list[StrictInt] | None = Field(default=None, max_length=limits.MAX_PROMPT_IDS)


class Inspect(Prompt):
    candidate_id: int | None = Field(default=None, ge=0)


class Continue(Prompt):
    seed: int = NGRAM_LIMITS.seed.field()
    temperature: float = NGRAM_LIMITS.temperature.field()
    top_k: int | None = NGRAM_LIMITS.top_k.field()
    max_new_tokens: int = NGRAM_LIMITS.max_new_tokens.field()
    confirm_private: bool = False


def _prompt(saved, body):
    if body.text is not None:
        try:
            size = utf8_length(body.text)
        except UnicodeEncodeError:
            raise limit("The prompt contains an incomplete Unicode character.") from None
        if size > NGRAM_PROMPT.bytes:
            raise limit(f"The prompt exceeds {NGRAM_PROMPT.bytes:,} UTF-8 bytes.")
    return prompt_ids(saved.tokeniser, saved.model.vocab_size, body.text, body.ids)


@router.get("/models")
def models(request: Request):
    return {"models": request.app.state.ngram.models(), "limits": limits.advertised()}


@router.get("/models/{model_id}")
def model_detail(model_id: str, request: Request):
    return request.app.state.ngram.metadata(model_id)


@router.delete("/models/{model_id}")
def delete_model(model_id: str, request: Request):
    request.app.state.ngram.delete(model_id)
    return {"id": model_id, "deleted": True}


@router.get("/models/{model_id}/export")
def export_model(model_id: str, request: Request):
    svc = request.app.state.ngram
    with svc.use_model(model_id):
        raw = store.export(svc.data_dir, model_id)
    return Response(raw, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="ngram-{model_id}.json"'})


@router.post("/fit")
def fit(body: Fit, request: Request):
    return {"job_id": request.app.state.ngram.fit(body.model_dump())}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    return request.app.state.ngram.status(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request):
    return request.app.state.ngram.status(job_id, cancel=True)


@router.post("/models/{model_id}/evaluate")
def evaluate_model(model_id: str, body: Evaluate, request: Request):
    svc = request.app.state.ngram
    reference = body.reference.model_dump() if body.reference else None

    def work(job):
        result = evaluate_saved(svc.data_dir, model_id, reference, progress=job.progress, should_stop=job.stop.is_set)
        job.complete(result)

    return {"job_id": svc.start("opening_model", work, model_id=model_id)}


@router.post("/models/{model_id}/inspect")
def inspect_model(model_id: str, body: Inspect, request: Request):
    svc = request.app.state.ngram
    with svc.use_model(model_id):
        saved = store.read_model(svc.data_dir, model_id)
        ids = _prompt(saved, body)
        candidate = body.candidate_id
        if candidate is not None and candidate >= saved.model.vocab_size:
            raise LabError("bad_token", "The candidate ID is outside this vocabulary.", "Choose a vocabulary ID.")
        result = saved.model.inspect(ids, candidate if candidate is not None else 0)
        if candidate is None and result["candidates"][0]["id"] != 0:
            result = saved.model.inspect(ids, result["candidates"][0]["id"])
        result["tokens"] = [{"id": i, "text": saved.tokeniser.token_text(i)} for i in ids]
        result["candidate_text"] = saved.tokeniser.token_text(result["candidate_id"])
        for item in result["candidates"]:
            item["text"] = saved.tokeniser.token_text(item["id"])
        return result


def _event(event):
    return "data: " + json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n\n"


class _ContinuationResponse(StreamingResponse):
    """Release admission even when the connection ends before the first body chunk."""

    def __init__(self, events, lease):
        super().__init__(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        self.lease = lease

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.lease.__exit__(None, None, None)


@router.post("/models/{model_id}/continue")
def continue_model(model_id: str, body: Continue, request: Request):
    svc = request.app.state.ngram
    lease = svc.use_model(model_id)
    lease.__enter__()
    try:
        saved = store.read_model(svc.data_dir, model_id)
        if not body.confirm_private:
            require_private_training_confirmation({"trained_on": {**saved.metadata, "dataset_id": saved.input_evidence["dataset_id"]}})
        ids = _prompt(saved, body)
        options = body.model_dump(include={"seed", "temperature", "top_k", "max_new_tokens"})

        def events():
            try:
                yield _event({"prompt_ids": ids})
                joined = list(ids)
                for step in continuation(saved.model, saved.tokeniser, ids[-(saved.model.order-1):], **options):
                    joined.append(step["token"]["id"])
                    yield _event(step)
                before = saved.tokeniser.decode(ids)
                text = saved.tokeniser.decode(joined)
                # Adding UTF-8 bytes can complete the final character of the prompt.
                # The indices count Unicode characters. The client can apply this
                # edit to a longer transcript when it submitted only the last four IDs.
                shared = next((i for i, (old, new) in enumerate(zip(before, text)) if old != new),
                              min(len(before), len(text)))
                yield _event({"done": True, "text": text, "ids": joined,
                              "text_edit": {"remove_chars": len(before)-shared, "append_from": shared}})
            except (ValueError, RuntimeError) as exc:
                yield _event({"error": {"code": "ngram_generation", "message": str(exc),
                                        "hint": "Check the sampling settings and try again."}})

        return _ContinuationResponse(events(), lease)
    except BaseException:
        lease.__exit__(None, None, None)
        raise
