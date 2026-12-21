"""Read a picture's kind and size from its first bytes, without decoding it.

The lab's server has no Pillow, so before a person's picture is written anywhere this
small parser reads only its header: a PNG's `IHDR` chunk (checked against its CRC) or the
JPEG's frame header (`SOF0` to `SOF15`, except the `DHT`, `JPG` and `DAC` markers, which
share those numbers but are not frames), read up to the start of the scan. Anything else,
a header cut short, a JPEG scan before any frame header, a second frame header, no scan
or a frame with no height is refused as unreadable. The
model process checks again with Pillow before it decodes a pixel (`clipseg_segment.open_picture`).
"""

from __future__ import annotations

import struct
import zlib
from typing import Literal

from modellab.errors import LabError

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_START = b"\xff\xd8"
# SOF0 to SOF15 are 0xC0 to 0xCF; 0xC4 (DHT), 0xC8 (JPG) and 0xCC (DAC) are not frames.
_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
# Markers that stand alone, with no length after them: TEM and RST0 to RST7.
_STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})
_START_OF_SCAN, _END_OF_IMAGE = 0xDA, 0xD9

PictureKind = Literal["png", "jpeg"]
CONTENT_TYPES: dict[PictureKind, str] = {"png": "image/png", "jpeg": "image/jpeg"}


def unreadable() -> LabError:
    return LabError("hub_picture_unreadable", "The picture is not a PNG or JPEG file the lab can read.",
                    "Choose a PNG or JPEG picture, or save it again as one.", status=422)


def _png(data: bytes) -> tuple[PictureKind, int, int]:
    # signature, then the first chunk: length 13, "IHDR", 13 bytes, CRC
    if len(data) < 33:
        raise unreadable()
    length, kind = struct.unpack(">I4s", data[8:16])
    body, (crc,) = data[16:29], struct.unpack(">I", data[29:33])
    if length != 13 or kind != b"IHDR" or zlib.crc32(kind + body) != crc:
        raise unreadable()
    width, height = struct.unpack(">II", body[:8])
    if width == 0 or height == 0:
        raise unreadable()
    return "png", width, height


def _jpeg(data: bytes) -> tuple[PictureKind, int, int]:
    position = 2
    size: tuple[int, int] | None = None
    while True:
        # A marker is 0xFF, any number of 0xFF fill bytes, then its code.
        if position >= len(data) or data[position] != 0xFF:
            raise unreadable()
        while position < len(data) and data[position] == 0xFF:
            position += 1
        if position >= len(data):
            raise unreadable()
        code = data[position]
        position += 1
        if code in _STANDALONE:
            continue
        if code == _START_OF_SCAN and size is not None:
            return "jpeg", *size  # the pixels start after exactly one frame header
        if code in (0x00, _START_OF_SCAN, _END_OF_IMAGE, 0xD8):
            raise unreadable()  # pixels, or the end, before any frame header
        if position + 2 > len(data):
            raise unreadable()
        (length,) = struct.unpack(">H", data[position:position + 2])
        if length < 2 or position + length > len(data):
            raise unreadable()
        if code in _FRAMES:
            # A second frame header is refused: Pillow takes the last one before the scan.
            if length < 8 or size is not None:
                raise unreadable()
            height, width = struct.unpack(">HH", data[position + 3:position + 7])
            if width == 0 or height == 0:
                raise unreadable()
            size = (width, height)
        position += length


def picture_header(data: bytes) -> tuple[PictureKind, int, int]:
    """`("png" | "jpeg", width, height)` from the picture's first bytes; raises
    `LabError("hub_picture_unreadable")` (422) for anything else."""
    if data.startswith(PNG_SIGNATURE):
        return _png(data)
    if data.startswith(JPEG_START):
        return _jpeg(data)
    raise unreadable()
