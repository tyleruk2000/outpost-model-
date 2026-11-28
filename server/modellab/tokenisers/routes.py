"""HTTP routes for tokenisers."""

from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from modellab.tokenisers.base import Token
from modellab.tokenisers.bpe import BPETokeniser, Merge
from modellab.tokenisers.store import create_tokeniser, get_tokeniser, list_tokenisers, load_tokeniser

router = APIRouter()


class NewTokeniser(BaseModel):
    """What to train: a tokeniser of `type` on a dataset, to `vocab_size` for byte-pair."""

    dataset_id: str
    type: Literal["char", "bpe"]
    vocab_size: int | None = None


class EncodeRequest(BaseModel):
    """The text to cut into tokens."""

    text: str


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
def vocab(tokeniser_id: str, request: Request) -> list[Token]:
    """Every token in id order."""
    tok = load_tokeniser(request.app.state.data_dir, tokeniser_id)
    return [{"id": id, "text": tok.token_text(id)} for id in range(tok.vocab_size)]


@router.get("/api/tokenisers/{tokeniser_id}/merges")
def merges(tokeniser_id: str, request: Request) -> list[Merge]:
    """The merges a byte-pair tokeniser learned, in order; a character tokeniser learns none."""
    tok = load_tokeniser(request.app.state.data_dir, tokeniser_id)
    return tok.merges if isinstance(tok, BPETokeniser) else []


@router.post("/api/tokenisers/{tokeniser_id}/encode")
def encode(tokeniser_id: str, body: EncodeRequest, request: Request) -> dict:
    """The tokens of `text`, and the positions (indexes into `tokens`) that are the unknown token."""
    tok = load_tokeniser(request.app.state.data_dir, tokeniser_id)
    ids = tok.encode(body.text)
    return {
        "tokens": [{"id": id, "text": tok.token_text(id)} for id in ids],
        "unknown": [position for position, id in enumerate(ids) if id == tok.unknown_id],
    }
