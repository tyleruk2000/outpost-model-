"""Bounded observations of the native catalogue files used by teaching views."""
import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import ReadyTokeniser

MAX_INFO_BYTES = 64 * 1024
Version = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class CatalogueReceipt:
    """Versions and byte digests for both files of one ready catalogue entry."""

    info_version: Version
    tokeniser_version: Version
    info_sha256: str
    tokeniser_sha256: str


def _version(node: os.stat_result) -> Version:
    return node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns


def _read_file(folder: Folder, name: str, limit: int, too_large: str) -> tuple[bytes, Version]:
    with folder.open(name, "rb") as file:
        before = _version(os.fstat(file.fileno()))
        size = before[2]
        if size > limit:
            raise ValueError(too_large)
        data = file.read(size + 1)
        if len(data) != size or _version(os.fstat(file.fileno())) != before:
            raise ValueError("The catalogue file changed while it was read.")
    return data, before


@contextmanager
def _saved_folder(data_dir: Path, tokeniser_id: str) -> Iterator[Folder]:
    with Folder.at(data_dir) as root, root.folder("tokenisers") as collection, collection.folder(tokeniser_id) as folder:
        yield folder


def _catalogue_files(data_dir: Path, tokeniser_id: str, max_bytes: int,
                     admit: Callable[[dict], None] | None = None) -> tuple[dict, bytes, CatalogueReceipt]:
    with _saved_folder(data_dir, tokeniser_id) as folder:
        metadata, info_version = _read_file(folder, "info.json", MAX_INFO_BYTES, "Oversized tokeniser description.")
        info = json.loads(metadata)
        if not isinstance(info, dict) or info["status"] != "ready" or info["id"] != tokeniser_id:
            raise ValueError("Choose a ready tokeniser.")
        if admit is not None:
            admit(info)
        raw, tokeniser_version = _read_file(folder, "tokeniser.json", max_bytes, "The tokeniser file is too large.")
    receipt = CatalogueReceipt(info_version, tokeniser_version, hashlib.sha256(metadata).hexdigest(),
                               hashlib.sha256(raw).hexdigest())
    return info, raw, receipt


def read_bounded_ready(data_dir: Path, tokeniser_id: str, *, max_bytes: int,
                       decode: Callable[[bytes], Tokeniser], admit: Callable[[dict], None] | None = None
                       ) -> tuple[ReadyTokeniser, CatalogueReceipt]:
    """Decode a ready file using the caller's checked vocabulary budget."""
    info, raw, receipt = _catalogue_files(data_dir, tokeniser_id, max_bytes, admit)
    tok = decode(raw)
    if info["type"] != tok.type or type(info["vocab_size"]) is not int or info["vocab_size"] != tok.vocab_size:
        raise ValueError("The vocabulary differs from its catalogue entry.")
    return ReadyTokeniser(tokeniser_id, raw, receipt.tokeniser_sha256, tok), receipt


def catalogue_receipt(data_dir: Path, tokeniser_id: str, *, max_bytes: int) -> CatalogueReceipt:
    """Reopen the current names and check their bounded bytes without rebuilding the vocabulary."""
    return _catalogue_files(data_dir, tokeniser_id, max_bytes)[2]


def catalogue_versions(data_dir: Path, tokeniser_id: str) -> tuple[Version, Version]:
    """Recheck both current plain file identities without reading their bytes."""
    with _saved_folder(data_dir, tokeniser_id) as folder:
        with folder.open("info.json", "rb") as info, folder.open("tokeniser.json", "rb") as tokeniser:
            return _version(os.fstat(info.fileno())), _version(os.fstat(tokeniser.fileno()))
