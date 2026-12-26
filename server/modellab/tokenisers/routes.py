"""HTTP routes for tokenisers."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Request
from modellab.catalogue.owner import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from modellab.errors import LabError
from modellab.text_limits import TOKENISER_TEXT, within_bytes
from modellab.tokenisers.base import Token, TokeniserType
from modellab.tokenisers.bpe import BPETokeniser, Merge
from modellab.tokenisers.compare import compare_saved
from modellab.tokenisers.fitting_input import Digest, SavedId, verify
from modellab.tokenisers.lesson import MAX_BODY_BYTES, MAX_TEXT_CHARS, Lesson, tokeniser_lesson
from modellab.tokenisers import received_mark
from modellab.tokenisers.store import TokeniserInfo, create_tokeniser, get_tokeniser, list_tokenisers, read_ready_tokeniser
from modellab.tokenisers.word import WordTokeniser

router = APIRouter()
router.add_api_route("/api/tokenisers/compare", compare_saved, methods=["POST"])


class NewTokeniser(BaseModel):
    """What to fit on a dataset, with `vocab_size` for byte-pair or whole-word."""

    dataset_id: str
    type: TokeniserType
    vocab_size: int | None = None


def _tokeniser_text(text: str) -> str:
    if not within_bytes(text, TOKENISER_TEXT.bytes):
        raise ValueError(f"Keep the text to {TOKENISER_TEXT.bytes:,} UTF-8 bytes.")
    return text


class EncodeRequest(BaseModel):
    """The text to cut into tokens, at most TOKENISER_TEXT bytes (`text_limits.py`)."""

    text: Annotated[str, AfterValidator(_tokeniser_text)]


class FittingCheck(BaseModel):
    """Check the fitting input for the exact native vocabulary currently displayed."""

    model_config = ConfigDict(extra="forbid", strict=True)
    expected_revision: Digest
    confirm_private: bool = False


def _public_info(data_dir, info: TokeniserInfo) -> dict:
    """The tokeniser as the browser reads it: its stored record (without its fitting
    record) and `received_from`, the mark of a tokeniser a control lab sent to this
    machine or None (`received_mark.py`)."""
    summary = asdict(info)
    summary["received_from"] = received_mark.mark(data_dir, info.id)
    fitting = summary.pop("fitting_input")
    if info.status == "ready" and fitting is not None:
        summary["has_fitting_input"] = True
        if isinstance(fitting, dict) and fitting.get("private") is True:
            summary["fitting_input_private"] = True
    return summary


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
    data_dir = request.app.state.data_dir
    return [_public_info(data_dir, info) for info in list_tokenisers(data_dir)]


@router.post("/api/tokenisers")
def new_tokeniser(body: NewTokeniser, request: Request) -> dict:
    """Make a tokeniser; a byte-pair one comes back "training" and finishes in the background."""
    state = request.app.state
    return _public_info(state.data_dir, create_tokeniser(state.data_dir, state.bus, body.dataset_id, body.type, body.vocab_size))


@router.get("/api/tokenisers/{tokeniser_id}")
def tokeniser(tokeniser_id: str, request: Request) -> dict:
    """One tokeniser's description, including its status."""
    return _public_info(request.app.state.data_dir, get_tokeniser(request.app.state.data_dir, tokeniser_id))


@router.post("/api/tokenisers/{tokeniser_id}/fitting-input/verify")
def verify_fitting_input(tokeniser_id: SavedId, body: FittingCheck, request: Request) -> dict:
    """Return a local, bounded comparison against the selected tokeniser's fitting record."""
    return verify(request.app.state.data_dir, tokeniser_id, body.expected_revision, body.confirm_private)


@router.get("/api/tokenisers/{tokeniser_id}/vocab")
def vocab(tokeniser_id: str, request: Request, with_revision: bool = False) -> list[Token] | dict:
    """Every token in id order."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    tokens = [{"id": id, "text": tok.token_text(id)} for id in range(tok.vocab_size)]
    return {"revision": ready.sha256, "tokens": tokens} if with_revision else tokens


@router.get("/api/tokenisers/{tokeniser_id}/merges")
def merges(tokeniser_id: str, request: Request, with_revision: bool = False) -> list[Merge] | dict:
    """The merges learned by a byte-pair tokeniser, or an empty list for other types."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    rules = tok.merges if isinstance(tok, BPETokeniser) else []
    return {"revision": ready.sha256, "merges": rules} if with_revision else rules


@router.post("/api/tokenisers/{tokeniser_id}/encode")
def encode(tokeniser_id: str, body: EncodeRequest, request: Request, with_revision: bool = False) -> dict:
    """The tokens of `text` and their unknown positions, with source spans for whole words."""
    ready = read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    tok = ready.tokeniser
    spans = list(tok.encode_spans(body.text)) if isinstance(tok, WordTokeniser) else None
    ids = tok.encode(body.text) if spans is None else [id_ for id_, _, _ in spans]
    result = {
        "tokens": [{"id": id, "text": tok.token_text(id)} for id in ids],
        "unknown": [position for position, id in enumerate(ids) if id == tok.unknown_id],
    }
    if spans is not None:
        result["spans"] = [{"start": start, "end": end} for _, start, end in spans]
    if with_revision:
        result["revision"] = ready.sha256
    return result
