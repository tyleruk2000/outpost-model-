"""HTTP routes for Explore: inspect a prompt, map the vocabulary, find a token's neighbours."""

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from modellab.inspect import service, trace
from modellab.model.sampling import MAX_TEMPERATURE

router = APIRouter()

Part = Literal["embeddings", "attention_row", "attention_layer", "layers", "odds"]


class InspectRequest(BaseModel):
    """A prompt to run through one checkpoint, and which views of it to return."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    # The prompt, as text or as token ids (exactly one): ids are used as they are,
    # so tokens a model wrote are shown as it wrote them, not as the text re-encodes.
    text: str | None = None
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    parts: list[Part] = []
    layer: int = 0  # for attention_layer
    head: int = 0  # for attention_layer
    # Finite and at most MAX_TEMPERATURE: far beyond it every token is equally likely.
    temperature: float = Field(default=1.0, ge=0, le=MAX_TEMPERATURE, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=0)


class TraceRequest(BaseModel):
    """A prompt to follow through one checkpoint's forward pass, for one token and head."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    head: int = 0  # the head the attention steps show


class EncodeRequest(BaseModel):
    """Text to cut into tokens with a run's own tokeniser."""

    text: str
    step: int | None = None  # None: the latest checkpoint


class NeighboursRequest(BaseModel):
    """Which token to find the nearest neighbours of, at which checkpoint."""

    step: int | None = None
    token_id: int
    k: int = Field(default=service.DEFAULT_NEIGHBOURS, ge=1)  # more than 50 is cut to 50


@router.post("/api/inspect")
def inspect(body: InspectRequest, request: Request) -> dict:
    """Tokens, shape and the parts asked for, for one prompt on one checkpoint."""
    return service.inspect(
        request.app.state.data_dir,
        body.run_id,
        body.step,
        body.text,
        body.position,
        list(body.parts),
        ids=body.ids,
        layer=body.layer,
        head=body.head,
        temperature=body.temperature,
        top_k=body.top_k,
    )


@router.post("/api/inspect/trace")
def inspect_trace(body: TraceRequest, request: Request) -> dict:
    """`{tokens, position, steps, truncated}`: every operation of the forward pass for
    one token, with its numbers and its line of code (the Walkthrough)."""
    return trace.walkthrough(
        request.app.state.data_dir, body.run_id, body.step, body.text, body.ids, body.position, body.head
    )


@router.post("/api/runs/{run_id}/encode")
def encode(run_id: str, body: EncodeRequest, request: Request) -> dict:
    """`{tokens, unknown}`: the text as the run's model reads it, from its adapter's
    tokeniser, so this works for a model that brings its own tokeniser too."""
    return service.encode(request.app.state.data_dir, run_id, body.step, body.text)


@router.get("/api/runs/{run_id}/vocab")
def vocab(run_id: str, request: Request, step: int | None = None) -> list[dict]:
    """Every token of the run's model, in id order, from its adapter's tokeniser."""
    return service.vocab(request.app.state.data_dir, run_id, step)


@router.get("/api/runs/{run_id}/vocab-map")
def vocab_map(run_id: str, request: Request, step: int | None = None) -> list[dict]:
    """Every token of the vocabulary as a point in 2-D (PCA of the embedding table)."""
    return service.vocab_map(request.app.state.data_dir, run_id, step)


@router.post("/api/runs/{run_id}/neighbours")
def neighbours(run_id: str, body: NeighboursRequest, request: Request) -> list[dict]:
    """The tokens whose embeddings are most like `token_id`'s, most similar first."""
    return service.neighbours(request.app.state.data_dir, run_id, body.step, body.token_id, body.k)
