"""Preflight the lab's native torch.save archive before materialising CPU tensors.

File size alone does not bound expanded ZIP entries, pickle metadata or a tensor's
declared shape. Inspect only the lab's uncompressed dense float32/byte format.
The CPU loader receives a fresh container made solely from verified records.
"""
import io
import pickle
import re
import shutil
import struct
import zipfile
from dataclasses import dataclass

import torch

from modellab.errors import LabError
from modellab.inspect import checkpoint_metadata as header
from modellab.training.gpt_rng import MAX_CPU_RNG_BYTES

MAX_FILE_BYTES = 96 * 1024**2
MAX_METADATA_BYTES = header.MAX_METADATA_BYTES
MAX_RECORDS = 1024
_RECORD = re.compile(r"[^/]+/(data/[0-9]+|data\.pkl|byteorder|version|\.format_version|\.storage_alignment|\.data/serialization_id)")


def unreadable() -> LabError:
    return LabError("checkpoint_unreadable", "The saved step does not contain a supported lab checkpoint.",
                    "Choose another saved GPT step.", status=409)


def too_large() -> LabError:
    return LabError("checkpoint_too_large", "The saved step exceeds the size or work limit for inspection.",
                    "Choose a smaller saved step.", status=413)


@dataclass(frozen=True)
class CheckedArchive:
    data: bytes
    metadata: dict
    members: tuple[str, ...]


def _record_end(data: bytes, entry: zipfile.ZipInfo, offset: int) -> int:
    """Require one contiguous sequence of local records with matching header and descriptor."""
    if offset != entry.header_offset or data[offset:offset + 4] != zipfile.stringFileHeader:
        raise unreadable()
    flags, method = struct.unpack_from("<HH", data, offset + 6)
    name_length, extra_length = struct.unpack_from("<HH", data, offset + 26)
    if flags != entry.flag_bits or method != entry.compress_type:
        raise unreadable()
    end = offset + 30 + name_length + extra_length + entry.compress_size
    if flags & 8:  # the native streaming writer appends sizes and CRC after each record
        descriptor = struct.unpack_from("<4sIII", data, end)
        if descriptor != (b"PK\x07\x08", entry.CRC, entry.compress_size, entry.file_size):
            raise unreadable()
        end += 16
    return end


def _metadata(data: bytes) -> CheckedArchive:
    """Match each declared storage with its actual native ZIP member size."""
    stream = io.BytesIO(data)
    # ZipFile allocates one Python object per entry when constructed. Inspect
    # the small end record (including native PyTorch ZIP64) before it does so.
    end = zipfile._EndRecData(stream)
    if (end is None or not data.startswith(zipfile.stringFileHeader) or end[zipfile._ECD_COMMENT_SIZE]
            or data[-22:-18] != zipfile.stringEndArchive):
        raise unreadable()
    if end[zipfile._ECD_SIZE] > 128 * 1024 or end[zipfile._ECD_ENTRIES_TOTAL] > MAX_RECORDS:
        raise too_large()
    sizes = {}
    with zipfile.ZipFile(stream) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_RECORDS:
            raise too_large()
        prefix = None
        names = set()
        metadata = None
        total = 0
        offset = 0
        members = []
        for entry in entries:
            match = _RECORD.fullmatch(entry.orig_filename)
            if (not match or entry.orig_filename in names or entry.compress_type != zipfile.ZIP_STORED
                    or entry.flag_bits & 1 or entry.compress_size != entry.file_size):
                raise unreadable()
            root, name = entry.orig_filename.split("/", 1)
            if prefix is not None and root != prefix:
                raise unreadable()
            offset = _record_end(data, entry, offset)
            prefix = root
            names.add(entry.orig_filename)
            total += entry.file_size
            if total > len(data):
                raise unreadable()
            if name.startswith("data/"):
                sizes[name.removeprefix("data/")] = entry.file_size
                members.append(entry.orig_filename)
            elif name == "data.pkl":
                if entry.file_size > MAX_METADATA_BYTES:
                    raise too_large()
                metadata = archive.read(entry)
                members.append(entry.orig_filename)
            elif entry.file_size > 256:
                raise unreadable()
            elif name in ("version", "byteorder"):
                expected = (b"3\n",) if name == "version" else (b"little", b"big")
                if archive.read(entry) not in expected:
                    raise unreadable()
                members.append(entry.orig_filename)
        if (not sizes or metadata is None or offset != archive.start_dir or archive.start_dir != end[zipfile._ECD_OFFSET]
                or not {f"{prefix}/version", f"{prefix}/byteorder"} <= names):
            raise unreadable()
        directory_end = archive.start_dir + end[zipfile._ECD_SIZE]
        footer = len(data) - directory_end
        if footer != 22 and not (footer == 98 and data[directory_end:directory_end + 4] == zipfile.stringEndArchive64
                                  and data[directory_end + 56:directory_end + 60] == zipfile.stringEndArchive64Locator):
            raise unreadable()
        saved = header.parse(metadata, sizes)
        if archive.testzip() is not None:
            raise unreadable()
        if not isinstance(saved.get("model"), dict) or type(saved.get("config")) is not dict:
            raise unreadable()
        return CheckedArchive(data, saved, tuple(members))


def metadata(data: bytes) -> CheckedArchive:
    """Read bounded settings and shapes without executing serialised constructors."""
    try:
        return _metadata(data)
    except header.MetadataLimit as error:
        raise too_large() from error
    except (EOFError, OSError, ValueError, RuntimeError, pickle.UnpicklingError, zipfile.BadZipFile,
            TypeError, AttributeError, KeyError, IndexError, OverflowError, struct.error, RecursionError) as error:
        raise unreadable() from error


def _cpu_load(checked: CheckedArchive, include_optimiser: bool) -> tuple[dict[str, torch.Tensor], object]:
    """Feed only certified metadata and corresponding storage members to the native loader."""
    try:
        with io.BytesIO() as native:
            # torch.load and ZipFile choose formats and offsets differently. Never dispatch the
            # source container to Torch. Give every verified member a new header and directory,
            # using the same immutable bytes and ZipFile interpretation used by preflight.
            with zipfile.ZipFile(io.BytesIO(checked.data)) as source, zipfile.ZipFile(native, "w") as dest:
                for member in checked.members:
                    name = "archive/" + member.split("/", 1)[1]
                    with source.open(member) as original, dest.open(name, "w") as target:
                        shutil.copyfileobj(original, target, length=64 * 1024)
            native.seek(0)
            saved = torch.load(native, weights_only=True, map_location="cpu")
            return saved["model"], saved.get("optimiser") if include_optimiser else None
    except torch.OutOfMemoryError:
        raise
    except (EOFError, OSError, ValueError, RuntimeError, pickle.UnpicklingError, TypeError, AttributeError,
            KeyError, IndexError, OverflowError, struct.error, RecursionError) as error:
        raise unreadable() from error



def cpu_weights(checked: CheckedArchive) -> dict[str, torch.Tensor]:
    """Keep only the validated CPU model weights on the ordinary observation path."""
    return _cpu_load(checked, include_optimiser=False)[0]


def cpu_weights_and_optimiser(checked: CheckedArchive) -> tuple[dict[str, torch.Tensor], object]:
    """Opt in to checking AdamW's mapping. Keep RNG and other saved objects out of the view."""
    return _cpu_load(checked, include_optimiser=True)


def cpu_batch_rng(checked: CheckedArchive) -> bytes | None:
    """Read the saved CPU batch generator state."""
    return cpu_generator_state(checked, "batch_rng")


def cpu_generator_state(checked: CheckedArchive, field: str) -> bytes | None:
    """Read a bounded checked byte member for a known native generator."""
    if field not in {"batch_rng", "cpu_rng"}:
        raise ValueError("Unknown saved CPU generator.")
    state = checked.metadata.get(field)
    # The metadata parser already requires an offset of zero, a contiguous
    # stride and a tensor whose shape owns its entire storage.
    if (not isinstance(state, header.Tensor) or state.storage.item_bytes != 1 or state.storage.device != "cpu"
            or state.shape != (state.storage.elements,) or not 1 <= state.storage.elements <= MAX_CPU_RNG_BYTES):
        return None
    leaf = f"data/{state.storage.key}"
    name = next((member for member in checked.members if member.split("/", 1)[1] == leaf), None)
    if name is None:
        raise unreadable()
    try:
        with zipfile.ZipFile(io.BytesIO(checked.data)) as archive, archive.open(name) as stream:
            raw = stream.read(state.storage.elements + 1)
        if len(raw) != state.storage.elements:
            raise unreadable()
        return raw
    except (EOFError, OSError, ValueError, zipfile.BadZipFile) as error:
        raise unreadable() from error
