"""Pinned MiniLM assets and an explicit, descriptor-checked local import."""

import ctypes
import errno
import hashlib
import os
import secrets
import shutil
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


class AssetError(ValueError):
    """An import or load needs a complete original model in a plain local folder."""


@dataclass(frozen=True)
class Asset:
    path: str
    size: int
    algorithm: str
    digest: str

    def hasher(self):
        if self.algorithm == "git-blob-sha1":
            return hashlib.sha1(f"blob {self.size}\0".encode("ascii"), usedforsecurity=False)
        return hashlib.sha256()


@dataclass(frozen=True)
class Manifest:
    repository: str
    revision: str
    licence: str
    files: tuple[Asset, ...]


# Pinned upstream tree. README.md is the model card, with the original licence notice.
BASE = Manifest(
    repository="sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    licence="Apache-2.0",
    files=(
        Asset("config.json", 612, "git-blob-sha1", "72b987fd805cfa2b58c4c8c952b274a11bfd5a00"),
        Asset("tokenizer.json", 466_247, "git-blob-sha1", "cb202bfe2e3c98645018a6d12f182a434c9d3e02"),
        Asset("tokenizer_config.json", 350, "git-blob-sha1", "c79f2b6a0cea6f4b564fed1938984bace9d30ff0"),
        Asset("special_tokens_map.json", 112, "git-blob-sha1", "e7b0375001f109a6b8873d756ad4f7bbb15fbaa5"),
        Asset("vocab.txt", 231_508, "git-blob-sha1", "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
        Asset("sentence_bert_config.json", 53, "git-blob-sha1", "59d594003bf59880a884c574bf88ef7555bb0202"),
        Asset("config_sentence_transformers.json", 116, "git-blob-sha1", "fd1b291129c607e5d49799f87cb219b27f98acdf"),
        Asset("modules.json", 349, "git-blob-sha1", "952a9b81c0bfd99800fabf352f69c7ccd46c5e43"),
        Asset("1_Pooling/config.json", 190, "git-blob-sha1", "d1514c3162bbe87b343f565fadc62e6c06f04f03"),
        Asset("README.md", 10_502, "git-blob-sha1", "44af2e3b0fa3a0b6239e48422972bf755f28fde0"),
        Asset("model.safetensors", 90_868_376, "sha256",
              "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"),
    ),
)

XENOVA_TOKENISER = Manifest(
    repository="Xenova/all-MiniLM-L6-v2",
    revision="751bff37182d3f1213fa05d7196b954e230abad9",
    licence="Apache-2.0",
    files=(
        Asset("tokenizer.json", 711_661, "sha256",
              "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
        Asset("tokenizer_config.json", 366, "sha256",
              "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3"),
    ),
)

BASE_ID = f"all-minilm-l6-v2-{BASE.revision}"
CHUNK = 1024 * 1024
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class AssetReceipt:
    repository: str
    revision: str
    licence: str
    total_bytes: int
    sha256: dict[str, str]


@contextmanager
def _directory(path: Path):
    """Open every component without following links, including the selected root."""
    path = path.expanduser().absolute()
    if ".." in path.parts:
        raise AssetError("Use a plain local folder path without parent references.")
    descriptor = os.open(path.anchor, DIRECTORY_FLAGS)
    try:
        for name in path.parts[1:]:
            parent = descriptor
            descriptor = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
            os.close(parent)
        yield descriptor
    finally:
        os.close(descriptor)


def _check_names(directory: int, names: set[str]) -> None:
    remaining = names.copy()
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name not in remaining:
                raise AssetError("The model folder has unexpected files. Use a complete copy with only the pinned assets.")
            remaining.remove(entry.name)
    if remaining:
        raise AssetError(f"The model folder is incomplete. Restore {', '.join(sorted(remaining))} from the pinned revision.")


def _file_identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _file_open(directory: int, asset: Asset) -> BinaryIO:
    name = Path(asset.path).name
    try:
        found = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if stat.S_ISREG(found.st_mode) and found.st_nlink == 1:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            return os.fdopen(os.open(name, flags, dir_fd=directory), "rb")
    except OSError as error:
        raise AssetError(f"{asset.path} could not be opened as a plain file. Restore the pinned copy.") from error
    raise AssetError(f"{asset.path} is not a plain single-link file. Restore the pinned copy.")


def _read_asset(
    directory: int, asset: Asset, *, retain: bool, destination: int | None,
) -> tuple[str, bytes | None]:
    with _file_open(directory, asset) as stream:
        start = os.fstat(stream.fileno())
        if not stat.S_ISREG(start.st_mode) or start.st_nlink != 1 or start.st_size != asset.size:
            raise AssetError(f"{asset.path} is not the pinned regular file of {asset.size:,} bytes. Restore the original.")
        upstream = asset.hasher()
        raw = hashlib.sha256() if asset.algorithm == "git-blob-sha1" else upstream
        left = asset.size
        payload = stream.read(left) if retain else None
        if payload is not None:
            upstream.update(payload)
            if raw is not upstream:
                raw.update(payload)
            left -= len(payload)
            if left:
                raise AssetError(f"{asset.path} shrank during the read. Restore the pinned copy.")
        while left:
            block = stream.read(min(left, CHUNK))
            if not block:
                raise AssetError(f"{asset.path} shrank during the read. Restore the pinned copy.")
            upstream.update(block)
            if raw is not upstream:
                raw.update(block)
            if destination is not None:
                _write_all(destination, block)
            left -= len(block)
        if stream.read(1) or _file_identity(os.fstat(stream.fileno())) != _file_identity(start):
            raise AssetError(f"{asset.path} changed during the read. Restore the pinned copy.")
        if upstream.hexdigest() != asset.digest:
            raise AssetError(f"{asset.path} differs from the pinned revision. Restore the original.")
        return raw.hexdigest(), payload


def _write_all(descriptor: int, block: bytes) -> None:
    remaining = memoryview(block)
    while remaining:
        written = os.write(descriptor, remaining)
        if written == 0:
            raise OSError(errno.EIO, "The verified model copy could not be written")
        remaining = remaining[written:]


def _visit(
    source: int, files: tuple[Asset, ...], depth: int, *,
    retain: bool, output: int | None, digests: dict[str, str], data: dict[str, bytes],
) -> None:
    by_entry: dict[str, list[Asset]] = {}
    for asset in files:
        by_entry.setdefault(asset.path.split("/")[depth], []).append(asset)
    _check_names(source, set(by_entry))
    for name, assets in by_entry.items():
        if len(assets[0].path.split("/")) > depth + 1:
            child = os.open(name, DIRECTORY_FLAGS, dir_fd=source)
            target = None
            try:
                if output is not None:
                    os.mkdir(name, mode=0o700, dir_fd=output)
                    target = os.open(name, DIRECTORY_FLAGS, dir_fd=output)
                _visit(child, tuple(assets), depth + 1, retain=retain, output=target,
                       digests=digests, data=data)
                if target is not None:
                    os.fsync(target)
            finally:
                os.close(child)
                if target is not None:
                    os.close(target)
            continue
        target_file = None
        try:
            if output is not None:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                target_file = os.open(name, flags, mode=0o400, dir_fd=output)
            digest, payload = _read_asset(source, assets[0], retain=retain, destination=target_file)
            if target_file is not None:
                os.fsync(target_file)
        finally:
            if target_file is not None:
                os.close(target_file)
        digests[assets[0].path] = digest
        if payload is not None:
            data[assets[0].path] = payload
    _check_names(source, set(by_entry))


def _read(
    source: int, manifest: Manifest, *, retain: bool = False, output: int | None = None,
) -> tuple[AssetReceipt, dict[str, bytes]]:
    digests: dict[str, str] = {}
    data: dict[str, bytes] = {}
    _visit(source, manifest.files, 0, retain=retain, output=output, digests=digests, data=data)
    receipt = AssetReceipt(manifest.repository, manifest.revision, manifest.licence,
                           sum(asset.size for asset in manifest.files), digests)
    return receipt, data


def verify_base(path: Path) -> AssetReceipt:
    """Return a receipt after hashing all pins, without retaining their contents."""
    try:
        with _directory(path) as source:
            return _read(source, BASE)[0]
    except OSError as error:
        raise AssetError("Use a complete plain local model folder without links.") from error


def read_base_tokeniser(path: Path) -> dict[str, bytes]:
    """Verify the pinned tokeniser before a consumer preflights model work."""
    required = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"}
    try:
        with _directory(path) as source:
            return {asset.path: _read_asset(source, asset, retain=True, destination=None)[1]
                    for asset in BASE.files if asset.path in required}
    except OSError as error:
        raise AssetError("Use a complete plain local model folder without links.") from error


def read_verified(path: Path, manifest: Manifest) -> tuple[AssetReceipt, dict[str, bytes]]:
    """Give consumers only the bytes actually checked, with no later path reopen."""
    try:
        with _directory(path) as source:
            return _read(source, manifest, retain=True)
    except OSError as error:
        raise AssetError("Use a complete plain local model folder without links.") from error


def _publish(store: int, temporary: str, destination: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename, flag = getattr(libc, "renameat2", None), 1  # RENAME_NOREPLACE
    else:
        rename, flag = None, 0
    if rename is None:
        raise AssetError("Choose a local filesystem that supports exclusive folder publication.")
    if rename(store, os.fsencode(temporary), store, os.fsencode(destination), flag):
        number = ctypes.get_errno()
        if number in {errno.EEXIST, errno.ENOTEMPTY}:
            raise AssetError("This pinned model already exists in the lab store. Verify it or choose a new store.")
        raise OSError(number, os.strerror(number))


def import_base(source: Path, store: Path) -> Path:
    """Copy an exact source into an existing store and publish its immutable ID."""
    try:
        with _directory(source) as origin, _directory(store) as target:
            temporary = f".minilm-{secrets.token_hex(16)}"
            os.mkdir(temporary, mode=0o700, dir_fd=target)
            try:
                staging = os.open(temporary, DIRECTORY_FLAGS, dir_fd=target)
                try:
                    _read(origin, BASE, output=staging)
                    os.fsync(staging)
                finally:
                    os.close(staging)
                _publish(target, temporary, BASE_ID)
            except BaseException:
                shutil.rmtree(temporary, dir_fd=target)
                raise
    except OSError as error:
        raise AssetError("Use complete plain local folders without links. Check the lab store's space and permissions.") from error
    return store.expanduser().absolute() / BASE_ID
