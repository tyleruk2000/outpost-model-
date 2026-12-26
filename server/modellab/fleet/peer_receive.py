"""A machine receiving a dataset export and a tokeniser from a control lab, by identity.

The design's section "Data: what is sent, how a machine gets data it lacks, privacy" and
the operation table's `datasets` and `tokenisers` rows. What a control lab sends is
treated as any dataset source the machine's own person adds by hand: the export ZIP is
checked with the document import's own bounds (`formats.checked_archive`), only the
members `write_export` makes are accepted, and the dataset is made by the ordinary
asynchronous build of an export (`builds.build_received_export`), with its reader in
the build child, its byte cap, its disk checks and its privacy rule. Nothing received
runs: the export is Parquet and JSON, the tokeniser JSON.

Where it is kept, and the rules that clear it:

- An announced upload is held in memory only (nothing is written) for `UPLOAD_SECONDS`.
- Its ZIP streams to `<data>/fleet/incoming/<upload>/upload.zip` (folders `0700`, file
  `0600`). A stream that does not end verified (late, cut off, another hash) removes the
  file at once and the upload may be tried again until it expires. Any refusal of the
  archive removes the whole folder and the upload.
- The accepted ZIP is unpacked into `export/` there (the manifest and the Parquet
  shards, the only members the build reads) and removed; `export/` is removed when the
  build has ended, by the build's own thread.
- An expired upload, or one still marked as streaming `STREAM_SECONDS` after its stream
  began, is dropped with its folder at the next request that touches uploads; the whole
  `incoming` folder is removed when the lab starts (`clear_incoming`), since no upload
  outlives the process that announced it.
- At most `MAX_RECEIVING` uploads are in progress at once (announced, streaming, or
  building), and each needs `DISK_FLOOR` plus twice its size free, counting the others
  in progress, before it is accepted and again before its bytes are written.

The received dataset is an ordinary dataset of the machine, marked as received by the file
`received.json` in its folder (`datasets/received_mark.py`; never in its `info.json`),
which its Datasets screen shows as "Received from …"; its person deletes it there, and
Delete lab data and Storage cover it (`datasets/`) and the staging (`fleet/`). At most
`MAX_RECEIVED_DATASETS_PER_LAB` are kept from one control lab and `MAX_RECEIVED_DATASETS`
from all of them, uploads still to arrive included (`fleet_datasets_full` at announce,
before anything is written).

A received tokeniser is marked the same way, by `received.json` in its folder
(`tokenisers/received_mark.py`), shown as "Received from …" on the Tokenisers screen and
in Storage. At most `MAX_RECEIVED_TOKENISERS_PER_LAB` are kept from one control lab and
`MAX_RECEIVED_TOKENISERS` from all of them (`fleet_tokenisers_full` beyond); a tokeniser
the machine already holds with the same bytes on that dataset, its person's own or one
received, is given back unchanged and takes no place. A control lab never deletes or
replaces a tokeniser.
"""

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import anyio

from modellab.datasets.export_read import MARKER
from modellab.datasets.extract import Unreadable
from modellab.datasets.formats import MAX_INPUT, MAX_MEMBER, checked_archive, member_chunks
from modellab.errors import LabError
from modellab.fleet import protocol
from modellab.fleet.text import clean_text
from modellab.hardware import gigabytes

logger = logging.getLogger("modellab")

UPLOAD_SECONDS = 600
"""An announced upload not completed within this many seconds is dropped."""
STREAM_SECONDS = 180
"""A stream still marked as arriving after this long is abandoned (its request may take at
most `peer_auth.UPLOAD_DEADLINE_S`, 120 s, to arrive, then is unpacked and checked)."""
DISK_FLOOR = 1024**3
"""Free disk a machine keeps beyond twice the size of what it receives."""
MAX_RECEIVING = 2
"""Uploads in progress at once on one machine: announced, streaming or building."""
MAX_RECEIVED_DATASETS_PER_LAB = 16
"""Received datasets a machine keeps from one control lab, counting its uploads still to
arrive. Like the tokenisers' count, it keeps one control lab from using the whole total;
against a key holder, who can claim any control lab's identity, only the total bounds
anything."""
MAX_RECEIVED_DATASETS = 48
"""Received datasets a machine keeps from every control lab together, counting uploads
still to arrive: at most 48 builds and Datasets rows a key holder can leave, each also
held to the disk floor. A place is freed only when the machine's person deletes one."""
MAX_TOKENISER_BYTES = 8 * 1024**2
MAX_RECEIVED_TOKENISERS_PER_LAB = 16
"""Received tokenisers a machine keeps from one control lab. One send carries at most one
tokeniser, and a machine that holds it already is sent none, so this is sixteen different
tokenisers (several kinds and sizes on a few datasets, say) before the machine's person
deletes some. It keeps one control lab from using the whole total, but it bounds nothing
against a key holder, who can claim any control lab's identity: the total does that."""
MAX_RECEIVED_TOKENISERS = 48
"""Received tokenisers a machine keeps from every control lab together: at most
`MAX_TOKENISER_BYTES` each, 384 MiB of tokenisers in all, on top of the disk floor. A
place is freed only when the machine's person deletes a received tokeniser."""
MAX_TEXT_CHARS = 2 * MAX_MEMBER
"""The most characters a received export may say it holds: in a real export each split's
plain text is one member of at most `MAX_MEMBER` bytes, and a character is at least one
byte. The build reads exactly the characters the manifest states, so this bounds the text
a few kilobytes of Parquet (whose dictionary stores a repeated passage once) can build."""
NAME_LIMIT = 80
MESSAGE_LIMIT = 300
REFUSED_KEPT = 256
"""How many refused received datasets are remembered, so their status can be asked."""
DIGESTS_KEPT = 4096

INCOMING = ("fleet", "incoming")
ZIP_NAME = "upload.zip"
EXPORT_FOLDER = "export"
SHARD = re.compile(r"data/(train|validation)-([0-9]{5})-of-([0-9]{5})\.parquet")
UNREAD_MEMBERS = frozenset({"README.md", "train.txt", "validation.txt", "train.jsonl", "validation.jsonl"})
"""Members `write_export` makes that the build does not read: accepted, never unpacked."""

_clock = time.monotonic
"""The clock uploads expire by (a test replaces it)."""


def _free_bytes(data_dir: Path) -> int:
    """Free space on the disk holding the data folder (a test replaces it)."""
    return shutil.disk_usage(data_dir).free


# ---------------------------------------------------------------- refusals


def _refusal(code: str, message: str, hint: str, status: int) -> LabError:
    return LabError(code, message, hint, status=status)


def _upload_unknown() -> LabError:
    return _refusal("fleet_upload_unknown", "This machine holds no such upload for the control lab asking.",
                    f"Announce the dataset again; an upload is kept for {UPLOAD_SECONDS // 60} minutes.", 404)


def _too_large(size: int) -> LabError:
    return _refusal("fleet_data_too_large",
                    f"The export is {size:,} bytes; this machine accepts at most {MAX_INPUT:,} bytes.",
                    "Send a smaller dataset.", 413)


def _invalid(detail: str) -> LabError:
    return _refusal("invalid_request", f"The request was not valid ({detail}).",
                    "This lab and the control lab may run different versions; update the older one.", 422)


def _names_refused(detail: str) -> LabError:
    return _refusal("fleet_export_names", f"The ZIP is not a Model lab dataset export as this lab writes one ({detail}).",
                    "Send the export again from the control lab; do not change the ZIP.", 400)


def _archive_refused(detail: str) -> LabError:
    return _refusal("invalid_archive", f"The ZIP could not be read: {detail}",
                    "Send the export again from the control lab.", 400)


# ---------------------------------------------------------------- disk


def _check_disk(data_dir: Path, size: int, reserved: int) -> None:
    """`disk_low` (507) unless the disk keeps `DISK_FLOOR` plus twice `size` free beyond
    `reserved`, what the other uploads in progress may still write."""
    free = _free_bytes(data_dir)
    needed = DISK_FLOOR + 2 * size + reserved
    if free >= needed:
        return
    others = f", with {gigabytes(reserved)} for other data being received" if reserved else ""
    raise _refusal(
        "disk_low",
        f"There is not room on this machine to receive {size:,} bytes: it keeps {gigabytes(DISK_FLOOR)} free plus "
        f"twice what it receives{others}, so it needs {gigabytes(needed)}, and the disk has {gigabytes(free)} free.",
        "Free some space on the machine's disk, or send a smaller dataset.",
        507,
    )


# ---------------------------------------------------------------- digests, cached by file identity


def _identity(path: Path) -> tuple | None:
    """What identifies a file's bytes without reading them; None for anything but a
    plain file. A write changes the size or the change time, a replacement the inode."""
    try:
        found = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(found.st_mode):
        return None
    return (found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns)


class _Digests:
    """SHA-256 of files the lab never changes once ready (an older dataset's split text,
    a tokeniser's rules), remembered by path and keyed by the file's identity, so a
    second `have` reads no file body and a changed or replaced file is read again."""

    def __init__(self, limit: int = DIGESTS_KEPT):
        self._limit = limit
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[tuple, str]] = OrderedDict()

    def get(self, path: Path, compute: Callable[[], str]) -> str:
        key = _identity(path)
        if key is None:
            return compute()
        name = str(path)
        with self._lock:
            held = self._entries.get(name)
            if held is not None and held[0] == key:
                self._entries.move_to_end(name)
                return held[1]
        value = compute()
        if _identity(path) == key:  # unchanged while it was read
            with self._lock:
                self._entries[name] = (key, value)
                self._entries.move_to_end(name)
                while len(self._entries) > self._limit:
                    self._entries.popitem(last=False)
        return value


_digests = _Digests()


def split_digests(data_dir: Path, info) -> tuple[str, str]:
    """(train, validation) text hashes of a ready dataset. A dataset with records keeps
    them in its manifest; an older one's text files are hashed once per file version."""
    from modellab.catalogue import runtime as catalogue_runtime
    from modellab.datasets.store import dataset_dir, split_text_sha256

    if info.format_version >= 2 or catalogue_runtime.reading(data_dir):
        return split_text_sha256(data_dir, info, "train"), split_text_sha256(data_dir, info, "val")
    folder = dataset_dir(data_dir, info.id).resolve()
    return tuple(_digests.get(folder / f"{split}.txt", lambda split=split: split_text_sha256(data_dir, info, split))
                 for split in ("train", "val"))


def tokeniser_digest(data_dir: Path, tokeniser_id: str) -> str:
    """The hash of a ready tokeniser's `tokeniser.json`, read once per file version."""
    from modellab.catalogue import runtime as catalogue_runtime
    from modellab.tokenisers.store import tokeniser_dir, tokeniser_sha256

    if catalogue_runtime.reading(data_dir):
        return tokeniser_sha256(data_dir, tokeniser_id)
    path = tokeniser_dir(data_dir, tokeniser_id).resolve() / "tokeniser.json"
    return _digests.get(path, lambda: tokeniser_sha256(data_dir, tokeniser_id))


def ready_holders(data_dir: Path, wanted: set[tuple[str, str]]) -> dict[tuple[str, str], list]:
    """The ready datasets whose (train, validation) hashes are in `wanted`, newest first."""
    from modellab.datasets.store import list_datasets

    holders: dict[tuple[str, str], list] = {}
    if not wanted:
        return holders
    for info in list_datasets(data_dir):
        if info.status != "ready":
            continue
        try:
            splits = split_digests(data_dir, info)
        except (LabError, OSError, ValueError, KeyError, TypeError):
            continue  # one unreadable dataset does not hide the others
        if splits in wanted:
            holders.setdefault(splits, []).append(info)
    return holders


def fitted(data_dir: Path, dataset_ids: set[str]) -> dict[str, dict[str, str]]:
    """For each of `dataset_ids`: {tokeniser hash: id} of the ready tokenisers fitted on it."""
    from modellab.tokenisers.store import list_tokenisers

    found: dict[str, dict[str, str]] = {}
    for tokeniser in list_tokenisers(data_dir):
        if tokeniser.status != "ready" or tokeniser.dataset_id not in dataset_ids:
            continue
        try:
            digest = tokeniser_digest(data_dir, tokeniser.id)
        except (LabError, OSError, ValueError):
            continue
        found.setdefault(tokeniser.dataset_id, {}).setdefault(digest, tokeniser.id)
    return found


# ---------------------------------------------------------------- uploads in progress


@dataclass
class _Upload:
    id: str
    controller: str
    controller_name: str
    name: str
    train: str
    validation: str
    private: bool
    size: int
    expires: float
    state: str = "announced"  # "announced", "streaming", then "building" with its dataset id
    dataset_id: str | None = None
    streaming_until: float = 0.0  # a stream that has not ended by then was abandoned


class _Receiving:
    """The uploads of one data folder, and the received datasets refused after their build."""

    def __init__(self):
        self.lock = threading.Lock()
        self.uploads: dict[str, _Upload] = {}
        self.refused: OrderedDict[str, tuple[str, dict]] = OrderedDict()  # dataset id -> (controller, error)


_registries: dict[Path, _Receiving] = {}
_registries_lock = threading.Lock()
_settling = threading.Lock()
_unpacking = threading.Lock()
"""One received ZIP is read at a time: its manifest is parsed in this process, and up to
16 MiB of JSON can take about 480 MB (measured), so two at once must not double it."""


def _registry(data_dir: Path) -> _Receiving:
    key = Path(data_dir).resolve()
    with _registries_lock:
        return _registries.setdefault(key, _Receiving())


def _building(dataset_id: str) -> bool:
    from modellab.datasets import builds

    return builds.is_building(dataset_id)


def _sweep(data_dir: Path, registry: _Receiving) -> None:
    """Drop expired uploads that are not streaming, and forget finished ones once expired.
    Call with `registry.lock` held."""
    now = _clock()
    for upload in list(registry.uploads.values()):
        if upload.state == "streaming" and upload.streaming_until <= now:
            # Its request ended without releasing it (the server cancelled it): abandoned.
            del registry.uploads[upload.id]
            _remove_upload_folder(data_dir, upload.id)
            continue
        if upload.expires > now or upload.state == "streaming":
            continue
        if upload.state == "building" and upload.dataset_id is not None and _building(upload.dataset_id):
            continue
        del registry.uploads[upload.id]
        if upload.state == "announced":
            _remove_upload_folder(data_dir, upload.id)


def _in_progress(registry: _Receiving, *, but: str | None = None) -> list[_Upload]:
    return [upload for upload in registry.uploads.values() if upload.id != but and (
        upload.state in ("announced", "streaming")
        or (upload.state == "building" and upload.dataset_id is not None and _building(upload.dataset_id)))]


def _reserved(uploads: list[_Upload]) -> int:
    """What uploads still to arrive may write: twice each one's size, as for a new one."""
    return sum(2 * upload.size for upload in uploads if upload.state in ("announced", "streaming"))


# ---------------------------------------------------------------- the incoming folder


def _incoming(data_dir: Path) -> Path:
    return Path(data_dir).joinpath(*INCOMING)


def _private_folder(path: Path, *, fresh: bool = False) -> None:
    """Make `path` a folder only this user can open (or check it is one): never a link."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        if fresh:
            raise
    unsafe = LabError("fleet_storage_unsafe", f"{path.name} in the data folder is not a folder this lab made.",
                      "Remove it from the data folder, then send the data again.", status=500)
    try:  # opened, never followed: checked and made private through the open folder itself
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise unsafe from None
    try:
        found = os.fstat(descriptor)
        if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid():
            raise unsafe
        if stat.S_IMODE(found.st_mode) & 0o077:
            os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)


def _upload_folder(data_dir: Path, upload: str) -> Path:
    """`<data>/fleet/incoming/<upload>/`, made fresh."""
    if protocol.IDENTITY.fullmatch(upload) is None:
        raise ValueError("not an upload id")
    path = Path(data_dir)
    for part in INCOMING:
        path = path / part
        _private_folder(path)
    path = path / upload
    _private_folder(path, fresh=True)
    return path


def _remove_tree(path: Path) -> None:
    """Remove `path` without following a link inside it (or `path` itself, if a link)."""
    try:
        found = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(found.st_mode):
        path.unlink(missing_ok=True)
        return
    shutil.rmtree(path, ignore_errors=True)
    if path.exists() or path.is_symlink():
        logger.warning("Could not remove the received data at %s", path)


def _not_linked(data_dir: Path) -> bool:
    """Whether `fleet/` and `fleet/incoming/` are not links: removing inside them stays in the data folder."""
    return not any(Path(data_dir).joinpath(*INCOMING[:depth]).is_symlink() for depth in (1, 2))


def _remove_upload_folder(data_dir: Path, upload: str) -> None:
    if protocol.IDENTITY.fullmatch(upload) is not None and _not_linked(data_dir):
        _remove_tree(_incoming(data_dir) / upload)


def clear_incoming(data_dir: Path) -> None:
    """For when the lab starts: no upload outlives the process that announced it, so
    everything under `<data>/fleet/incoming/` and every half-written received tokeniser
    is removed. Nothing else is touched."""
    from modellab.tokenisers.store import clear_receiving

    if not (Path(data_dir) / INCOMING[0]).is_symlink():  # never follow a link out of the data folder
        _remove_tree(_incoming(data_dir))
    clear_receiving(data_dir)


# ---------------------------------------------------------------- announce


def _hex64(value, field: str) -> str:
    if type(value) is not str or protocol.HEX64.fullmatch(value) is None:
        raise _invalid(f"{field} must be 64 lowercase hex")
    return value


def _name(value, field: str) -> str:
    if type(value) is not str:
        raise _invalid(f"{field} must be text")
    cleaned = clean_text(value, NAME_LIMIT).strip()
    if not cleaned:
        raise _invalid(f"{field} must not be empty")
    return cleaned


ANNOUNCE_FIELDS = frozenset({"train", "validation", "name", "private", "bytes", "controller_name"})


def announce(data_dir: Path, asking: str, body: object) -> dict:
    """`POST datasets`: a held ready dataset's id, or a new upload to send it as."""
    if type(body) is not dict or body.keys() != ANNOUNCE_FIELDS:
        raise _invalid("the body must be train, validation, name, private, bytes and controller_name")
    train, validation = _hex64(body["train"], "train"), _hex64(body["validation"], "validation")
    name, controller_name = _name(body["name"], "name"), _name(body["controller_name"], "controller_name")
    private, size = body["private"], body["bytes"]
    if type(private) is not bool:
        raise _invalid("private must be true or false")
    if type(size) is not int or size < 1:
        raise _invalid("bytes must be a positive whole number")
    if size > MAX_INPUT:
        raise _too_large(size)
    held = ready_holders(data_dir, {(train, validation)}).get((train, validation))
    if held:
        return {"dataset_id": held[0].id, "status": "ready"}
    registry = _registry(data_dir)
    with registry.lock:
        _sweep(data_dir, registry)
        for upload in registry.uploads.values():
            if (upload.controller, upload.train, upload.validation) != (asking, train, validation):
                continue
            if upload.state == "building" and upload.dataset_id is not None and _building(upload.dataset_id):
                raise _refusal("fleet_dataset_building", "This machine is already building that dataset from your "
                               "earlier upload.", "Ask for the dataset's status until it is ready.", 409)
            if upload.state in ("announced", "streaming") and (upload.private, upload.size) == (private, size):
                return {"upload": upload.id}  # the same announcement again: the same upload
        others = _in_progress(registry)
        if len(others) >= MAX_RECEIVING:
            raise _refusal("fleet_receive_busy", f"This machine is already receiving {len(others)} datasets, the most "
                           "it receives at once.", "Try again when they have been built, or in a few minutes.", 409)
        _room_for_dataset(data_dir, asking, others)
        _check_disk(data_dir, size, _reserved(others))
        upload = _Upload(id=os.urandom(16).hex(), controller=asking, controller_name=controller_name, name=name,
                         train=train, validation=validation, private=private, size=size,
                         expires=_clock() + UPLOAD_SECONDS)
        registry.uploads[upload.id] = upload
    return {"upload": upload.id}


def _room_for_dataset(data_dir: Path, asking: str, others: list[_Upload]) -> None:
    """`fleet_datasets_full` unless one more received dataset may be kept: the datasets
    with a mark (`received_mark.counts`) and the uploads still to arrive, which have no
    folder yet. Call with the registry's lock held, so two announcements are counted one
    after the other. (A dataset whose build has just begun may briefly count twice, as
    an upload and as a folder: one refusal too early, never one too late.)"""
    from modellab.datasets import received_mark

    by_lab, total = received_mark.counts(data_dir)
    for upload in others:
        if upload.state in ("announced", "streaming"):
            by_lab[upload.controller] = by_lab.get(upload.controller, 0) + 1
            total += 1
    hint = "The person at this machine can delete received datasets on its Datasets screen or in Storage; then send again."
    if by_lab.get(asking, 0) >= MAX_RECEIVED_DATASETS_PER_LAB:
        raise _refusal("fleet_datasets_full", f"This machine already holds {by_lab[asking]:,} datasets received from your "
                       f"control lab, the most it keeps from one control lab ({MAX_RECEIVED_DATASETS_PER_LAB:,}).",
                       hint, 409)
    if total >= MAX_RECEIVED_DATASETS:
        raise _refusal("fleet_datasets_full", f"This machine already holds {total:,} received datasets, the most it keeps "
                       f"from all control labs together ({MAX_RECEIVED_DATASETS:,}).", hint, 409)


# ---------------------------------------------------------------- upload


@dataclass(frozen=True)
class Claim:
    upload: _Upload
    repeat: bool  # already received: the body is read and dropped, and the same answer given


def claim_upload(data_dir: Path, asking: str, upload_id: str, declared: int) -> Claim:
    """Before a byte of the body is read: the upload, marked streaming, with its folder."""
    registry = _registry(data_dir)
    with registry.lock:
        _sweep(data_dir, registry)
        upload = registry.uploads.get(upload_id) if protocol.IDENTITY.fullmatch(upload_id) else None
        if upload is None or upload.controller != asking:
            raise _upload_unknown()
        if upload.state == "building":
            return Claim(upload, repeat=True)
        if upload.state == "streaming":
            raise _refusal("fleet_upload_in_progress", "This upload is already being received.",
                           "Wait for it to finish, then ask for the dataset's status.", 409)
        if declared > upload.size:
            raise _too_large(declared)
        _check_disk(data_dir, declared, _reserved(_in_progress(registry, but=upload.id)))
        _remove_upload_folder(data_dir, upload.id)  # anything left by an earlier, cut-off attempt
        _upload_folder(data_dir, upload.id)
        upload.state = "streaming"
        upload.streaming_until = _clock() + STREAM_SECONDS
    return Claim(upload, repeat=False)


def release(data_dir: Path, upload: _Upload, *, drop: bool) -> None:
    """An upload that did not become a dataset: its folder goes, and it is dropped (a
    refusal) or may be sent again until it expires (a stream that did not end verified)."""
    registry = _registry(data_dir)
    with registry.lock:
        _remove_upload_folder(data_dir, upload.id)
        if registry.uploads.get(upload.id) is upload:
            if drop:
                del registry.uploads[upload.id]
            elif upload.state == "streaming":
                upload.state = "announced"


async def stream_to_staging(data_dir: Path, upload: _Upload, chunks) -> None:
    """Write the body, as it is read (and hashed by the middleware), to `upload.zip`."""
    path = _incoming(data_dir) / upload.id / ZIP_NAME
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "wb") as file:
        async for chunk in chunks:
            if chunk:
                await anyio.to_thread.run_sync(file.write, chunk)


def _shard_names(names: list[str], marker: dict) -> None:
    """Every name one `write_export` makes, each Parquet shard of a complete numbered set
    whose count the manifest states; refused otherwise."""
    counts = marker.get("shards")
    if type(counts) is not dict or counts.keys() != {"train", "validation"}:
        raise _names_refused("its manifest does not count the shards of both splits")
    found: dict[str, set[tuple[int, int]]] = {"train": set(), "validation": set()}
    for name in names:
        match = SHARD.fullmatch(name)
        if match:
            found[match[1]].add((int(match[2]), int(match[3])))
    for split, count in counts.items():
        if type(count) is not int or not 1 <= count <= 99_999 or found[split] != {(i, count) for i in range(count)}:
            raise _names_refused(f"the {split} shards are not the numbered set its manifest names")


def _write_member(archive, info, target: Path) -> None:
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "wb") as file:
        for piece in member_chunks(archive, info):
            file.write(piece)


def _text_bounded(marker: dict) -> None:
    """`fleet_data_too_large` for a manifest stating more text than a real export holds."""
    files = marker.get("files")
    if type(files) is not list or not all(type(item) is dict for item in files):
        raise _archive_refused("its manifest does not list its documents.")
    chars = [item.get("chars") for item in files]
    if not all(type(count) is int and count >= 0 for count in chars):
        raise _archive_refused("its manifest does not count its documents' characters.")
    if sum(chars) > MAX_TEXT_CHARS:
        raise _refusal("fleet_data_too_large",
                       f"The export says it holds {sum(chars):,} characters of text; this machine accepts at most "
                       f"{MAX_TEXT_CHARS:,}, as much as an export's text files can hold.",
                       "Send a smaller dataset.", 413)


def _marker(archive, info) -> dict:
    raw = b"".join(member_chunks(archive, info))
    try:
        marker = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _archive_refused("its manifest is not JSON.") from None
    if type(marker) is not dict or type(marker.get("private")) is not bool:
        raise _archive_refused("its manifest does not say whether the dataset is private.")
    return marker


def unpack(data_dir: Path, upload: _Upload) -> Path:
    """Check the received ZIP and unpack the members the build reads into `export/`;
    the ZIP is removed. Raises the refusal for anything else."""
    with _unpacking:
        return _unpack(data_dir, upload)


def _unpack(data_dir: Path, upload: _Upload) -> Path:
    folder = _incoming(data_dir) / upload.id
    zipped = folder / ZIP_NAME
    descriptor = os.open(zipped, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as file:
        data = file.read(MAX_INPUT + 1)
    if len(data) > MAX_INPUT:
        raise _too_large(len(data))
    export = folder / EXPORT_FOLDER
    try:
        with checked_archive(data) as archive:
            members = archive.infolist()
            names = [info.orig_filename for info in members]
            for info in members:
                name = info.orig_filename
                if info.is_dir():
                    if name != "data/":
                        raise _names_refused(f"it holds the folder {clean_text(name, 80)!r}")
                elif name != MARKER and name not in UNREAD_MEMBERS and SHARD.fullmatch(name) is None:
                    raise _names_refused(f"it holds the file {clean_text(name, 80)!r}")
            if MARKER not in names:
                raise _names_refused(f"it has no {MARKER}")
            marker = _marker(archive, archive.getinfo(MARKER))
            if marker["private"] != upload.private:
                raise _refusal(
                    "fleet_private_differs",
                    f"The export is marked {'private' if marker['private'] else 'not private'}, but it was announced "
                    f"as {'private' if upload.private else 'not private'}.",
                    "Send it again from the control lab; the announcement must say what the export says.", 409)
            _shard_names(names, marker)
            _text_bounded(marker)
            _private_folder(export, fresh=True)
            _private_folder(export / "data", fresh=True)
            for info in members:
                if info.orig_filename == MARKER:
                    _write_member(archive, info, export / MARKER)
                elif SHARD.fullmatch(info.orig_filename):
                    _write_member(archive, info, export / "data" / info.orig_filename.removeprefix("data/"))
    except Unreadable as error:
        raise _archive_refused(str(error)) from None
    finally:
        del data
        zipped.unlink(missing_ok=True)
    return export


def build(data_dir: Path, upload: _Upload, export: Path, bus) -> str:
    """Start the ordinary build of the unpacked export; the dataset's id."""
    from modellab.datasets.builds import build_received_export

    received_from = {"controller": upload.controller, "controller_name": upload.controller_name,
                     "at": datetime.now(UTC).isoformat(timespec="seconds"),
                     "train": upload.train, "validation": upload.validation}

    def ended(dataset_id: str) -> None:  # on the build's thread, once it has read the export
        _remove_upload_folder(data_dir, upload.id)
        settle(data_dir, dataset_id)

    info = build_received_export(data_dir, export, name=upload.name, private=upload.private,
                                 received_from=received_from, bus=bus, after=ended)
    registry = _registry(data_dir)
    with registry.lock:
        upload.state, upload.dataset_id = "building", info.id
        upload.expires = max(upload.expires, _clock() + UPLOAD_SECONDS)  # a repeated upload finds it
    return info.id


# ---------------------------------------------------------------- after the build


def _mismatch() -> dict:
    return {"code": "fleet_data_mismatch",
            "message": "The dataset built from the export does not have the text hashes the control lab announced, "
                       "so it was deleted.",
            "hint": "Send the dataset again; if it is refused again, the export changed after it was measured."}


def settle(data_dir: Path, dataset_id: str) -> None:
    """Once a received dataset is ready: compare its split hashes with the announced
    ones, and delete it through the ordinary deletion if they differ."""
    from modellab.datasets import received_mark
    from modellab.datasets.store import delete_dataset, read_dataset, split_text_sha256

    with _settling:
        try:
            info = read_dataset(data_dir, dataset_id)
        except LabError:
            return
        received = received_mark.mark(data_dir, dataset_id)
        if info.status != "ready" or received is None:  # not received, or its mark cannot be read: kept as it is
            return
        try:
            splits = (split_text_sha256(data_dir, info, "train"), split_text_sha256(data_dir, info, "val"))
        except (LabError, OSError, ValueError, KeyError, TypeError):
            splits = None
        if splits == (received.get("train"), received.get("validation")):
            return
        registry = _registry(data_dir)
        with registry.lock:
            registry.refused[dataset_id] = (received.get("controller"), _mismatch())
            while len(registry.refused) > REFUSED_KEPT:
                registry.refused.popitem(last=False)
        try:
            delete_dataset(data_dir, dataset_id)
        except LabError as error:  # in use already: kept, refused, and deleted at the next status
            logger.warning("A received dataset %s did not match its announcement and could not be deleted yet: %s",
                           dataset_id, error.message)


def _shown(data_dir: Path, text, limit: int) -> str | None:
    if type(text) is not str:
        return None
    return clean_text(text.replace(str(Path(data_dir).resolve()), "the data folder").replace(str(data_dir),
                                                                                             "the data folder"), limit)


def dataset_status(data_dir: Path, asking: str, dataset_id: str) -> dict:
    """`GET datasets/{dataset_id}`, for a dataset received from the control lab asking."""
    from modellab.datasets import received_mark
    from modellab.datasets.store import read_dataset

    unknown = _refusal("fleet_dataset_unknown", "This machine holds no dataset with that id received from you.",
                       "Send the dataset again.", 404)
    if protocol.RUN_ID.fullmatch(dataset_id) is None:
        raise unknown
    settle(data_dir, dataset_id)
    try:
        info = read_dataset(data_dir, dataset_id)
    except LabError:
        info = None
    registry = _registry(data_dir)
    with registry.lock:
        refused = registry.refused.get(dataset_id)
    if refused is not None and refused[0] == asking:
        return {"status": "refused", "error": refused[1], "train": None, "validation": None}
    received = received_mark.mark(data_dir, dataset_id) if info is not None else None
    if info is None or received is None or received["controller"] != asking:
        raise unknown
    answer = {"status": info.status, "error": None, "train": None, "validation": None}
    if info.status == "ready":
        answer.update(train=received["train"], validation=received["validation"])
    elif info.status == "failed":
        error = info.error if type(info.error) is dict else {}
        code = error.get("code")
        answer["error"] = {
            "code": code if type(code) is str and re.fullmatch(r"[a-z0-9_]{1,64}", code) else "dataset_failed",
            "message": _shown(data_dir, error.get("message"), MESSAGE_LIMIT) or "The dataset could not be made.",
            "hint": _shown(data_dir, error.get("hint"), MESSAGE_LIMIT),
        }
    return answer


# ---------------------------------------------------------------- the tokeniser


def _tokenisers_full(message: str) -> LabError:
    return _refusal("fleet_tokenisers_full", message,
                    "The person at this machine can delete received tokenisers on its Tokenisers screen or in "
                    "Storage; then send again.", 409)


def _room_for_tokeniser(data_dir: Path, asking: str) -> None:
    """`fleet_tokenisers_full` unless one more received tokeniser may be kept. Called by
    the store with its receiving lock held, so the count cannot change meanwhile."""
    from modellab.tokenisers import received_mark

    by_lab, total = received_mark.counts(data_dir)
    if by_lab.get(asking, 0) >= MAX_RECEIVED_TOKENISERS_PER_LAB:
        raise _tokenisers_full(f"This machine already holds {by_lab[asking]:,} tokenisers received from your control "
                               f"lab, the most it keeps from one control lab ({MAX_RECEIVED_TOKENISERS_PER_LAB:,}).")
    if total >= MAX_RECEIVED_TOKENISERS:
        raise _tokenisers_full(f"This machine already holds {total:,} received tokenisers, the most it keeps from all "
                               f"control labs together ({MAX_RECEIVED_TOKENISERS:,}).")


def _sender_name(data_dir: Path, asking: str, dataset_mark: dict) -> str:
    """The name the control lab `asking` gave itself: on the dataset it sent, else on the
    latest run it sent here, else none (the tokeniser request carries no name)."""
    from modellab.fleet import received

    if dataset_mark.get("controller") == asking and type(dataset_mark.get("controller_name")) is str:
        return clean_text(dataset_mark["controller_name"], NAME_LIMIT)
    return received.latest_name(data_dir, asking)


def receive_tokeniser(data_dir: Path, asking: str, *, tokeniser: str, train: str, validation: str,
                      raw: bytes) -> dict:
    """`PUT tokenisers`: keep the tokeniser, fitted on the ready dataset of those hashes."""
    from modellab.datasets import received_mark
    from modellab.tokenisers.store import receive_tokeniser as keep

    if hashlib.sha256(raw).hexdigest() != tokeniser:
        raise _refusal("fleet_tokeniser_mismatch", "The tokeniser's bytes do not have the hash the control lab stated.",
                       "Send the tokeniser again.", 400)
    missing = _refusal("fleet_dataset_missing", "This machine holds no ready dataset with those text hashes.",
                       "Send the dataset first and wait until it is ready.", 409)
    holders = ready_holders(data_dir, {(train, validation)}).get((train, validation))
    if not holders:
        raise missing
    for dataset_id, digests in fitted(data_dir, {info.id for info in holders}).items():
        if tokeniser in digests:
            return {"tokeniser_id": digests[tokeniser]}
    _check_disk(data_dir, len(raw), 0)
    # Fitted on the dataset this control lab sent, when it sent one.
    marks = {info.id: received_mark.mark(data_dir, info.id) or {} for info in holders}
    mine = [info for info in holders if marks[info.id].get("controller") == asking]
    dataset = (mine or holders)[0]
    mark = {"controller": asking, "controller_name": _sender_name(data_dir, asking, marks[dataset.id]),
            "at": datetime.now(UTC).isoformat(timespec="seconds"), "tokeniser": tokeniser, "train": train,
            "validation": validation}
    try:
        kept = keep(data_dir, raw, dataset_id=dataset.id, mark=mark,
                    before_keeping=lambda: _room_for_tokeniser(data_dir, asking))
    except ValueError:
        raise _refusal("fleet_tokeniser_invalid", "The tokeniser could not be loaded by this lab.",
                       "Send a tokeniser made by Model lab, unchanged.", 422) from None
    except LabError as error:
        if error.code in ("dataset_not_found", "dataset_not_ready"):
            raise missing from None
        raise
    return {"tokeniser_id": kept.id}
