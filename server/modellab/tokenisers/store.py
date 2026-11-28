"""Train tokenisers from datasets and keep them under `<data>/tokenisers/<id>/`.

Each tokeniser directory holds `info.json` (a `TokeniserInfo`) and, once training has
finished, `tokeniser.json` (what the tokeniser's `to_json` returned). A tokeniser is
listed as soon as its `info.json` exists; its status says whether it can be used yet.
"""

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from modellab.datasets.store import get_dataset, load_split
from modellab.errors import LabError
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.char import CharTokeniser

TokeniserType = Literal["char", "bpe"]
Status = Literal["ready", "training", "failed"]

# How to rebuild each type from its `tokeniser.json`.
TOKENISER_CLASSES: dict[str, type[Tokeniser]] = {"char": CharTokeniser}

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")


class Publisher(Protocol):
    """Anything with the event bus's `publish`."""

    def publish(self, event: dict) -> None: ...


@dataclass
class TokeniserInfo:
    """A tokeniser's description: what it was trained on and whether it is ready to use."""

    id: str
    type: str
    dataset_id: str
    vocab_size: int
    status: Status
    created_at: str


def _tokenisers_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "tokenisers"


def _write_json(path: Path, value: dict) -> None:
    """Write through a temporary file and rename it into place, so a reader never sees half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _save_trained(data_dir: Path, bus: Publisher, info: TokeniserInfo, tokeniser: Tokeniser) -> TokeniserInfo:
    """Store a finished tokeniser, mark it ready and announce it.

    The tokeniser file is written before `info.json` says "ready", so a tokeniser that
    is listed as ready can always be loaded. A type that trains in the background
    writes its `info.json` as "training" first and calls this when it is done.
    """
    directory = _tokenisers_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "tokeniser.json", tokeniser.to_json())
    info = replace(info, vocab_size=tokeniser.vocab_size, status="ready")
    _write_json(directory / "info.json", asdict(info))
    bus.publish({"type": "tokeniser.ready", "tokeniser_id": info.id})
    return info


def create_tokeniser(
    data_dir: Path,
    bus: Publisher,
    dataset_id: str,
    type: TokeniserType,
    vocab_size: int | None,
) -> TokeniserInfo:
    """Train a new tokeniser of `type` on the training split of a dataset.

    Only the training split is used, so validation text stays unseen: characters that
    appear only there show up as unknown tokens, as they would in a new prompt.
    `vocab_size` is for types that are trained to a chosen size; a character tokeniser
    ignores it, since its size is the number of distinct characters in the text.
    """
    if type != "char":
        raise LabError(
            "bad_tokeniser_type",
            f"Tokenisers of type {type!r} cannot be made yet.",
            "Choose the character tokeniser.",
        )
    get_dataset(data_dir, dataset_id)  # raises dataset_not_found
    text = load_split(data_dir, dataset_id, "train")

    # A character tokeniser trains in a moment, so it is trained here, before replying.
    tokeniser = CharTokeniser.train(text)
    info = TokeniserInfo(
        id=uuid.uuid4().hex[:12],
        type=type,
        dataset_id=dataset_id,
        vocab_size=tokeniser.vocab_size,
        status="training",  # `_save_trained` marks it ready as it stores it
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return _save_trained(data_dir, bus, info, tokeniser)


def _tokeniser_dir(data_dir: Path, tokeniser_id: str) -> Path:
    """The directory of an existing tokeniser; ids that are not ours never reach the filesystem."""
    path = _tokenisers_dir(data_dir) / tokeniser_id
    if not _ID_PATTERN.fullmatch(tokeniser_id) or not (path / "info.json").is_file():
        raise LabError(
            "tokeniser_not_found",
            f"There is no tokeniser with the id {tokeniser_id!r}.",
            "Choose a tokeniser from the list, or make a new one.",
            status=404,
        )
    return path


def get_tokeniser(data_dir: Path, tokeniser_id: str) -> TokeniserInfo:
    """The description of the tokeniser with this id; raises `tokeniser_not_found` if there is none."""
    info = json.loads((_tokeniser_dir(data_dir, tokeniser_id) / "info.json").read_text(encoding="utf-8"))
    return TokeniserInfo(**info)


def list_tokenisers(data_dir: Path) -> list[TokeniserInfo]:
    """Every tokeniser, newest first."""
    tokenisers = _tokenisers_dir(data_dir)
    if not tokenisers.is_dir():
        return []
    found = [
        get_tokeniser(data_dir, path.name)
        for path in tokenisers.iterdir()
        if _ID_PATTERN.fullmatch(path.name) and (path / "info.json").is_file()
    ]
    return sorted(found, key=lambda info: info.created_at, reverse=True)


def load_tokeniser(data_dir: Path, tokeniser_id: str) -> Tokeniser:
    """The trained tokeniser with this id, ready to encode and decode."""
    info = get_tokeniser(data_dir, tokeniser_id)
    if info.status != "ready":
        raise LabError(
            "tokeniser_not_ready",
            f"The tokeniser {tokeniser_id!r} is {info.status}, so it cannot be used.",
            "Wait for training to finish, or make a new tokeniser.",
            status=409,
        )
    data = json.loads((_tokeniser_dir(data_dir, tokeniser_id) / "tokeniser.json").read_text(encoding="utf-8"))
    return TOKENISER_CLASSES[info.type].from_json(data)
