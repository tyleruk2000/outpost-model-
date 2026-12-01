"""HTTP routes for tokenisers."""

from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modellab.errors import LabError
from modellab.tokenisers.base import Token
from modellab.tokenisers.bpe import BPETokeniser, Merge
from modellab.tokenisers.compare import compare_saved
from modellab.tokenisers.lesson import MAX_BODY_BYTES, MAX_TEXT_CHARS, Lesson, tokeniser_lesson
from modellab.tokenisers.store import create_tokeniser, get_tokeniser, list_tokenisers, read_ready_tokeniser

router = APIRouter()
router.add_api_route("/api/tokenisers/compare", compare_saved, methods=["POST"])


class NewTokeniser(BaseModel):
    """What to train: a tokeniser of `type` on a dataset, to `vocab_size` for byte-pair."""

    dataset_id: str
    type: Literal["char", "bpe"]
    vocab_size: int | None = None


class EncodeRequest(BaseModel):
    """The text to cut into tokens."""

    text: str


class LessonRequest(BaseModel):
    """The tiny example to fit on, with optional new text to encode and decode."""

    model_config = ConfigDict(extra="forbid")
    corpus: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)


@router.post("/api/tokenisers/lesson")
async def run_lesson(request: Request) -> Lesson:
    """Fit two tiny tokenisers and return their lesson evidence without saving either."""
    too_large = LabError(
        "request_too_large", "The tokeniser lesson example is too large.",
        f"Keep each text to {MAX_TEXT_CHARS} characters or fewer.", status=413,
    )
    declared = request.headers.get("content-length", "").lstrip("0")
    limit = str(MAX_BODY_BYTES)
    if declared.isascii() and declared.isdecimal() and (len(declared), declared) > (len(limit), limit):
        raise too_large
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise too_large
        body.extend(chunk)
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if body and media_type != "application/json" and not media_type.endswith("+json"):
        raise LabError("unsupported_media_type", "The lesson needs a JSON request.", status=415)
    try:
        example = LessonRequest.model_validate_json(body)
    except ValidationError as error:
        raise RequestValidationError([{**item, "loc": ("body", *item["loc"])} for item in error.errors()]) from None
    return await run_in_threadpool(tokeniser_lesson, example.corpus, example.text)


@router.get("/api/tokenisers")
def tokenisers(request: Request) -> list[dict]:
    """Every tokeniser, newest first."""
    return [asdict(info) for info in list_tokenisers(request.app.state.data_dir)]


@router.post("/api/tokenisers")
def new_tokeniser(body: NewTokeniser, request: Request) -> dict:
    """Make a tokeniser; a byte-pair one comes back "training" and finishes in the background."""
    state = request.app.state
    return asdict(create_tokeniser(state.data_dir, state.bus, body.dataset_id, body.type, body.vocab_size))


@router.get("/api/tokenisers/{tokeniser_id}")
def tokeniser(tokeniser_id: str, request: Request) -> dict:
    """One tokeniser's description, including its status."""
    return asdict(get_tokeniser(request.app.state.data_dir, tokeniser_id))


@router.get("/api/tokenisers/{tokeniser_id}/vocab")
def vocab(tokeniser_id: str, request: Request, with_revision: bool = False) -> list[Token] | dict:
    """Every token in id order."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    tokens = [{"id": id, "text": tok.token_text(id)} for id in range(tok.vocab_size)]
    return {"revision": ready.sha256, "tokens": tokens} if with_revision else tokens


@router.get("/api/tokenisers/{tokeniser_id}/merges")
def merges(tokeniser_id: str, request: Request, with_revision: bool = False) -> list[Merge] | dict:
    """The merges a byte-pair tokeniser learned, in order; a character tokeniser learns none."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    rules = tok.merges if isinstance(tok, BPETokeniser) else []
    return {"revision": ready.sha256, "merges": rules} if with_revision else rules


@router.post("/api/tokenisers/{tokeniser_id}/encode")
def encode(tokeniser_id: str, body: EncodeRequest, request: Request, with_revision: bool = False) -> dict:
    """The tokens of `text`, and the positions (indexes into `tokens`) that are the unknown token."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    ids = tok.encode(body.text)
    result = {
        "tokens": [{"id": id, "text": tok.token_text(id)} for id in ids],
        "unknown": [position for position, id in enumerate(ids) if id == tok.unknown_id],
    }
    if with_revision:
        result["revision"] = ready.sha256
    return result
