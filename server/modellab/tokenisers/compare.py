"""Compare two verified saved catalogue tokenisers on identical submitted text."""
import hashlib
import json
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal, NotRequired, TypedDict

from fastapi import Request
from modellab.catalogue.owner import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import ClientDisconnect

from modellab.errors import LabError
from modellab.ngram.limits import MAX_TOKENISER_BYTES
from modellab.ngram.store import checked_tokeniser
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.checked import CatalogueReceipt, catalogue_receipt, catalogue_versions, read_bounded_ready
from modellab.tokenisers.lesson import MAX_BODY_BYTES, MAX_TEXT_CHARS
from modellab.tokenisers.store import ReadyTokeniser
from modellab.tokenisers.word import WordTokeniser

MAX_TEXT_BYTES = 4 * MAX_TEXT_CHARS
MAX_RESPONSE_BYTES = 256 * 1024
_slot = BoundedSemaphore(1)
_BAD_CATALOGUE = (ValueError, KeyError, TypeError, OSError, RecursionError, OverflowError)


class Source(BaseModel):
    """A catalogue choice and its previous fitted-file revision, when available."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-f0-9]{12}$")
    expected_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class CompareRequest(BaseModel):
    """One exact string and the two catalogue entries that will encode it."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    text: str
    a: Source
    b: Source


class Piece(TypedDict):
    """A token and its half-open UTF-8 byte span in the original input."""

    id: int
    text: str
    byte_start: int
    byte_end: int
    kind: Literal["piece", "unknown", "partial_utf8"]
    bytes_hex: NotRequired[str]


class Arm(TypedDict):
    """The observed fitted file and the evidence produced from this input."""

    id: str
    type: str
    revision: str
    vocab_size: int
    unknown_id: int | None
    unknown_positions: list[int]
    decoded: str
    pieces: list[Piece]


class Input(TypedDict):
    """Counts and byte fingerprint shared by both encoders."""

    code_points: int
    utf8_bytes: int
    sha256: str


class Comparison(TypedDict):
    """The two verified encodings from one comparison."""

    input: Input
    a: Arm
    b: Arm


def _changed(side: str) -> LabError:
    return LabError("tokeniser_compare_changed", f"Tokeniser {side} changed or became unavailable.",
                    "Reload both selected entries before comparing again.", status=409)


def _text_too_large() -> LabError:
    return LabError("tokeniser_compare_text_too_large", "The comparison text is too long.",
                    f"Use up to {MAX_TEXT_CHARS} code points and {MAX_TEXT_BYTES} UTF-8 bytes.", status=413)


def _pin(data_dir: Path, source: Source, side: str) -> tuple[ReadyTokeniser, CatalogueReceipt]:
    try:
        ready, receipt = read_bounded_ready(data_dir, source.id, max_bytes=MAX_TOKENISER_BYTES, decode=checked_tokeniser)
    except _BAD_CATALOGUE as error:
        if source.expected_revision is not None:
            raise _changed(side) from error
        raise LabError("tokeniser_compare_unavailable", f"Tokeniser {side} could not be opened within the comparison limits.",
                       "Choose a ready saved tokeniser.", status=409) from error
    if source.expected_revision is not None and ready.sha256 != source.expected_revision:
        raise _changed(side)
    return ready, receipt


def _recheck(data_dir: Path, pair: tuple[tuple[str, str, CatalogueReceipt], ...]) -> None:
    try:
        for side, id_, receipt in pair:
            if catalogue_receipt(data_dir, id_, max_bytes=MAX_TOKENISER_BYTES) != receipt:
                raise _changed(side)
        # Finish the potentially slower digest reads before checking the
        # names again. A can change while B is being hashed.
        for side, id_, receipt in pair:
            if catalogue_versions(data_dir, id_) != (receipt.info_version, receipt.tokeniser_version):
                raise _changed(side)
    except _BAD_CATALOGUE as error:
        raise _changed(side) from error


def encode_arm(ready: ReadyTokeniser, text: str) -> Arm:
    """One side of a comparison of `text`: the tokeniser's tokens with their byte spans,
    where its unknown token stands, and the text decoded again."""
    tokeniser = ready.tokeniser
    if isinstance(tokeniser, WordTokeniser):
        encoded = ((id_, text[start:end].encode("utf-8")) for id_, start, end in tokeniser.encode_spans(text))
    else:
        ids = tokeniser.encode(text)
        if isinstance(tokeniser, BPETokeniser):
            data = (tokeniser._token_bytes(id_) for id_ in ids)
        else:
            # Character IDs consume one code point each. A replacement glyph can
            # have a different byte length from the unknown character it stands for.
            data = (character.encode("utf-8") for character in text)
        encoded = zip(ids, data, strict=True)
    ids = []
    pieces: list[Piece] = []
    unknown = []
    offset = 0
    for position, (id_, raw) in enumerate(encoded):
        ids.append(id_)
        piece = Piece(id=id_, text=tokeniser.token_text(id_), byte_start=offset, byte_end=offset + len(raw), kind="piece")
        if id_ == tokeniser.unknown_id:
            piece["kind"] = "unknown"
            unknown.append(position)
        elif isinstance(tokeniser, BPETokeniser):
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                piece["kind"] = "partial_utf8"
                piece["bytes_hex"] = raw.hex(" ")
        pieces.append(piece)
        offset = piece["byte_end"]
    return Arm(id=ready.id, type=tokeniser.type, revision=ready.sha256, vocab_size=tokeniser.vocab_size,
               unknown_id=tokeniser.unknown_id, unknown_positions=unknown, decoded=tokeniser.decode(ids), pieces=pieces)


def _compare(data_dir: Path, body: CompareRequest) -> Comparison:
    if len(body.text) > MAX_TEXT_CHARS:
        raise _text_too_large()
    try:
        submitted = body.text.encode("utf-8")
    except UnicodeEncodeError:
        raise LabError("invalid_tokeniser_comparison", "The comparison needs valid Unicode text.", status=422) from None
    if len(submitted) > MAX_TEXT_BYTES:
        raise _text_too_large()
    ready_a, receipt_a = _pin(data_dir, body.a, "A")
    ready_b, receipt_b = _pin(data_dir, body.b, "B")
    a = encode_arm(ready_a, body.text)
    b = encode_arm(ready_b, body.text)
    _recheck(data_dir, (("A", ready_a.id, receipt_a), ("B", ready_b.id, receipt_b)))
    return Comparison(input=Input(code_points=len(body.text), utf8_bytes=len(submitted),
                                  sha256=hashlib.sha256(submitted).hexdigest()), a=a, b=b)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated field in JSON.")
    return fields


async def _body(request: Request) -> CompareRequest:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json" and not media_type.endswith("+json"):
        raise LabError("unsupported_media_type", "The comparison needs a JSON request.", status=415)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BODY_BYTES:
            raise LabError("request_too_large", "The comparison request is too large.",
                           f"Keep the JSON request within {MAX_BODY_BYTES:,} bytes.", status=413)
        raw.extend(chunk)
    try:
        input_ = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
        return CompareRequest.model_validate(input_)
    except (ValueError, RecursionError):
        raise LabError("invalid_tokeniser_comparison", "The comparison needs valid Unicode text and two saved tokeniser choices.",
                       "Check the text and select two ready tokenisers.", status=422) from None


async def compare_saved(request: Request) -> JSONResponse:
    """Give both encodings or one structured error. Never cache submitted writing."""
    try:
        body = await _body(request)
        if not _slot.acquire(blocking=False):
            raise LabError("tokeniser_compare_busy", "Another tokeniser comparison is in progress.",
                           "Try again when it finishes.", status=409)
        try:
            result = await run_in_threadpool(_compare, request.app.state.data_dir, body)
        finally:
            _slot.release()
        response = JSONResponse(result)
        if len(response.body) > MAX_RESPONSE_BYTES:
            raise _text_too_large()
    except ClientDisconnect:
        error = LabError("tokeniser_compare_cancelled", "The comparison request ended early.", status=400)
        response = await request.app.exception_handlers[LabError](request, error)
    except LabError as error:
        response = await request.app.exception_handlers[LabError](request, error)
    response.headers["Cache-Control"] = "no-store"
    return response
