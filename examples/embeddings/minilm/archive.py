"""Bounded, descriptor-relative reads and exclusive publication in a private store."""

import hashlib
import json
import os
import secrets
import stat
from contextlib import contextmanager
from pathlib import Path

from safetensors import SafetensorError
from safetensors.torch import load

from assets import _directory, _file_identity, _publish, _write_all
from inputs import SHA

MAX_ARCHIVE = 320 * 1024**2
MAX_HEADER = 1024**2


class ArchiveError(ValueError):
    """A saved MiniLM file could not be verified."""


def require(condition, field):
    if not condition:
        raise ArchiveError(f"Invalid MiniLM {field}.")


def same_json(actual, expected, field):
    from inputs import _canonical

    require(_canonical(actual) == _canonical(expected), field)


@contextmanager
def private_directory(path):
    with _directory(Path(path)) as fd:
        info = os.fstat(fd)
        require(info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0, "private folder permissions")
        yield fd


def check_directory_path(fd, path):
    with private_directory(path) as current:
        require(os.path.samestat(os.fstat(fd), os.fstat(current)), "unchanged private directory")


def member_name(name):
    require(
        isinstance(name, str) and name not in {"", ".", ".."} and "/" not in name and "\0" not in name, "file name"
    )
    return name


def snapshot(directory, name, limit, check_header=None, check_record=None):
    """Read exactly one stable single-link inode, after checking its bounded header."""
    member_name(name)
    initial = os.stat(name, dir_fd=directory, follow_symlinks=False)
    require(stat.S_ISREG(initial.st_mode) and initial.st_nlink == 1, "single-link file")
    require(0 < initial.st_size <= limit, "file size")
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), "rb") as stream:
        identity = _file_identity(initial)
        require(_file_identity(os.fstat(stream.fileno())) == identity, "file identity")
        if check_header:
            n = int.from_bytes(stream.read(8), "little")
            require(1 < n <= min(MAX_HEADER, initial.st_size - 8), "archive header length")
            header = parse_json(stream.read(n))
            require(type(header) is dict, "archive header")
            check_header(header)
            check_layout(header, initial.st_size - 8 - n)
            if check_record:
                offsets = header["record.json"]["data_offsets"]
                stream.seek(8 + n + offsets[0])
                check_record(stream.read(offsets[1] - offsets[0]), header)
            stream.seek(0)
        raw = stream.read(initial.st_size)
        require(
            len(raw) == initial.st_size
            and not stream.read(1)
            and _file_identity(os.fstat(stream.fileno())) == identity
            and _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False)) == identity,
            "unchanged file identity",
        )
        return raw


def parse_json(raw):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), "duplicate JSON keys")
        return result

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (UnicodeError, RecursionError, ValueError) as error:
        raise ArchiveError("Invalid MiniLM JSON.") from error


def check_layout(header, size):
    """Exclude holes, overlaps and aliases before decoding the complete file."""
    spans = []
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        require(type(spec) is dict and spec.keys() == {"dtype", "shape", "data_offsets"}, "tensor header")
        shape, offsets = spec["shape"], spec["data_offsets"]
        require(
            type(shape) is list and len(shape) <= 3 and all(type(x) is int and 0 < x <= MAX_ARCHIVE for x in shape),
            "tensor dimensions",
        )
        require(
            type(offsets) is list and len(offsets) == 2 and all(type(x) is int and 0 <= x <= size for x in offsets),
            "tensor offsets",
        )
        width = {"F32": 4, "I64": 8, "U8": 1}.get(spec["dtype"])
        require(width is not None, "tensor type")
        for dim in shape:
            width *= dim
        require(offsets[1] - offsets[0] == width, "tensor extent")
        spans.append(offsets)
    cursor = 0
    for start, end in sorted(spans):
        require(start == cursor, "tensor layout")
        cursor = end
    require(cursor == size, "total tensor extent")


def check_digest(digest, expected):
    if expected is not None:
        require(isinstance(expected, str) and SHA.fullmatch(expected) and digest == expected, "file digest")


def tensors_from_bytes(raw):
    try:
        return load(raw)
    except (SafetensorError, RuntimeError, ValueError, OverflowError) as error:
        raise ArchiveError("Invalid MiniLM safetensors layout.") from error


def checked_archive(path, check_header, *, expected_sha256=None, check_record=None):
    path = Path(path)
    with private_directory(path.parent) as directory:
        raw = snapshot(directory, path.name, MAX_ARCHIVE, check_header, check_record)
        check_directory_path(directory, path.parent)
    digest = hashlib.sha256(raw).hexdigest()
    check_digest(digest, expected_sha256)
    return tensors_from_bytes(raw), digest, len(raw)


def matches(directory, name, fd):
    try:
        found = os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(found, os.fstat(fd))


def publish_file(path, raw):
    """Sync, then exclusively rename. Keep an ambiguous replacement for inspection."""
    path = Path(path)
    name = member_name(path.name)
    with private_directory(path.parent) as directory:
        try:
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ArchiveError("Choose a fresh MiniLM output path.")
        stage = ".minilm-" + secrets.token_hex(16)
        fd = os.open(stage, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            _write_all(fd, raw)
            os.fsync(fd)
            require(matches(directory, stage, fd) and os.fstat(fd).st_nlink == 1, "staging file identity")
            check_directory_path(directory, path.parent)
            _publish(directory, stage, name)
            require(matches(directory, name, fd), "published file identity")
            os.fsync(directory)
            os.lseek(fd, 0, os.SEEK_SET)
            opened = os.fstat(fd)
            require(opened.st_size == len(raw) and opened.st_nlink == 1, "published size or link count")
            # Compare the bytes actually published while holding the writer's inode.
            view = memoryview(raw)
            for offset in range(0, len(raw), 1024**2):
                block = view[offset : offset + 1024**2]
                require(os.read(fd, len(block)) == block, "published checkpoint bytes")
            require(
                _file_identity(os.fstat(fd)) == _file_identity(opened) and matches(directory, name, fd),
                "unchanged published file",
            )
            check_directory_path(directory, path.parent)
        finally:
            # A pathname unlink cannot be conditioned on this open inode.
            # Leave a private stage after failure, including any competing entry.
            os.close(fd)
