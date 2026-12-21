"""The server's own picture header parser (`hub_lesson/picture_header.py`): it reads a PNG's
IHDR or a JPEG's first frame header and refuses everything else, before any byte is written."""

import struct
import zlib

import pytest

from modellab.errors import LabError
from modellab.hub_lesson.picture_header import picture_header


def png(width: int, height: int, *, crc_ok: bool = True) -> bytes:
    body = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    crc = zlib.crc32(b"IHDR" + body) ^ (0 if crc_ok else 1)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + body + struct.pack(">I", crc) + b"\0" * 20


def segment(code: int, payload: bytes) -> bytes:
    return bytes([0xFF, code]) + struct.pack(">H", len(payload) + 2) + payload


def jpeg(width: int, height: int, *, frame: int = 0xC0, before: bytes = b"") -> bytes:
    exif = segment(0xE1, b"Exif\0\0" + b"\x11" * 300)
    sof = segment(frame, struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x22\x00" * 3)
    return b"\xff\xd8" + before + exif + sof + segment(0xDA, b"\0" * 10) + b"\xff\xd9"


def refused(data: bytes) -> None:
    with pytest.raises(LabError) as caught:
        picture_header(data)
    assert caught.value.code == "hub_picture_unreadable"
    assert caught.value.status == 422


def test_picture_header_reads_png_and_jpeg_sizes():
    assert picture_header(png(640, 480)) == ("png", 640, 480)
    assert picture_header(jpeg(640, 427)) == ("jpeg", 640, 427)
    # progressive (SOF2), with a fill byte and a restart marker before it
    assert picture_header(jpeg(10, 20, frame=0xC2, before=b"\xff\xd0")) == ("jpeg", 10, 20)
    # a DHT segment (0xC4) is skipped, not read as a frame
    assert picture_header(jpeg(3, 4, before=segment(0xC4, b"\0" * 20))) == ("jpeg", 3, 4)


@pytest.mark.parametrize("cut", [8, 20, 32])
def test_a_truncated_png_header_is_refused(cut):
    refused(png(640, 480)[:cut])


@pytest.mark.parametrize("cut", [2, 3, 6, 40, 330])
def test_a_truncated_jpeg_header_is_refused(cut):
    refused(jpeg(640, 480)[:cut])


def test_gif_webp_and_other_bytes_are_refused():
    refused(b"GIF89a" + b"\0" * 40)
    refused(b"RIFF\x24\0\0\0WEBPVP8 " + b"\0" * 40)
    refused(b"")
    refused(b"<svg xmlns='http://www.w3.org/2000/svg'/>")


def test_a_png_with_a_bad_crc_or_no_size_is_refused():
    refused(png(640, 480, crc_ok=False))
    refused(png(0, 480))


def test_a_jpeg_scan_before_any_frame_or_a_frame_with_no_height_is_refused():
    refused(b"\xff\xd8" + segment(0xDA, b"\0" * 10))
    refused(jpeg(640, 0))
    refused(b"\xff\xd8\xff\xd9")
    refused(b"\xff\xd8\x00\x00")
