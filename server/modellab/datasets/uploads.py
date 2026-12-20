"""Files a person uploads, kept until a dataset is made from them.

Uploads are streamed to `<data>/uploads/<id>/<safe name>` as they arrive, so a file
over the limit is refused once the limit is passed, never held whole in memory; beside
it `.upload.json` describes it (a safe name never starts with a dot, so the two cannot
meet). Uploads not used for 24 hours are cleared when the lab starts (a dataset keeps
its own copy).
"""

import json
import re
import shutil
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from modellab.datasets.limits import UPLOAD_FILE_BYTES
from modellab.datasets.sources import resolve_inside, safe_file_name
from modellab.errors import LabError

UPLOAD_KEEP = timedelta(hours=24)
UPLOAD_INFO = ".upload.json"  # an upload's description, beside the file
_ID_PATTERN = re.compile(r"[0-9a-f]{12}")


# ---------------------------------------------------------------- uploads


@dataclass
class UploadInfo:
    """An uploaded file waiting to be made into a dataset."""

    id: str
    name: str
    bytes: int
    created_at: str
    last_used_at: str
    archive_name: str | None = None
    archive_path: str | None = None


def _uploads_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "uploads"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _too_large(what: str) -> LabError:
    return LabError(
        "upload_too_large",
        f"{what} is larger than the limit of {UPLOAD_FILE_BYTES / 1_000_000:g} MB.",
        "Split it into smaller files, or put it in a folder and add the folder as a source.",
        status=413,
    )


class _UploadWriter:
    """Receives the parts of one multipart upload, writing the file part to disk as it arrives."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.id = uuid.uuid4().hex[:12]
        # Written under a hidden name and renamed into place when complete, so a cut-off
        # upload is never offered; one left by a crash is cleared at the next start.
        self.staging = _uploads_dir(data_dir) / f".staging-{self.id}"
        self.header_field = bytearray()
        self.header_value = bytearray()
        self.headers: dict[str, bytes] = {}
        self.file = None
        self.name: str | None = None
        self.size = 0
        self.writing = False  # the part being received is the file
        self.complete = False  # the file's part has ended (its closing boundary arrived)

    # The callbacks `python_multipart` calls as it parses.
    def on_part_begin(self) -> None:
        self.headers = {}

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.header_field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.header_value += data[start:end]

    def on_header_end(self) -> None:
        self.headers[self.header_field.decode("latin-1").lower()] = bytes(self.header_value)
        self.header_field, self.header_value = bytearray(), bytearray()

    def on_headers_finished(self) -> None:
        from python_multipart.multipart import parse_options_header

        _, options = parse_options_header(self.headers.get("content-disposition", b""))
        filename = options.get(b"filename")
        self.writing = filename is not None
        if not self.writing:
            return  # a plain form field: not wanted, and not kept
        if self.file is not None:
            raise LabError("upload_one_file", "Only one file can be sent at a time.", "Send each file on its own.")
        self.name = safe_file_name(filename.decode("utf-8", errors="replace"))
        self.staging.mkdir(parents=True)
        self.file = resolve_inside(self.staging, self.name).open("xb")

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if not self.writing:
            return
        self.size += end - start
        if self.size > UPLOAD_FILE_BYTES:
            raise _too_large("The file")
        self.file.write(data[start:end])

    def on_part_end(self) -> None:
        if self.writing:
            self.complete = True
        self.writing = False

    def finish(self) -> UploadInfo:
        if self.file is None:
            raise LabError("upload_no_file", "The request held no file.", "Choose a file to upload.")
        if not self.complete:
            raise LabError("upload_malformed", "The upload was cut short.", "Try sending it again.")
        self.file.close()
        now = _now()
        info = UploadInfo(id=self.id, name=self.name, bytes=self.size, created_at=now, last_used_at=now)
        (self.staging / UPLOAD_INFO).write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        self.staging.rename(_uploads_dir(self.data_dir) / self.id)
        return info

    def abort(self) -> None:
        if self.file is not None:
            self.file.close()
        shutil.rmtree(self.staging, ignore_errors=True)


async def receive_upload(
    data_dir: Path, content_type: str, content_length: str | None, chunks: AsyncIterator[bytes]
) -> UploadInfo:
    """Store the one file in a multipart request body as an upload, as its bytes arrive.

    The body is read a chunk at a time and the file written as it comes, so memory holds
    only the chunk in hand; once the file passes `UPLOAD_FILE_BYTES` the rest is not read.
    Raises `upload_too_large` (413), `upload_not_multipart`, `upload_one_file`,
    `upload_no_file` or `upload_malformed`.
    """
    from python_multipart.exceptions import FormParserError
    from python_multipart.multipart import MultipartParser, parse_options_header

    media_type, options = parse_options_header(content_type)
    boundary = options.get(b"boundary")
    if media_type != b"multipart/form-data" or not boundary:
        raise LabError(
            "upload_not_multipart",
            "An upload must be sent as a multipart form (multipart/form-data) holding one file.",
            "Send the file as a form field of type file.",
        )
    # The rest of the body (field names, part headers, the boundary) is small; allow for it.
    body_limit = UPLOAD_FILE_BYTES + 64 * 1024
    if content_length and content_length.isdecimal() and int(content_length) > body_limit:
        raise _too_large("The upload")  # said so up front: refused without reading it

    writer = _UploadWriter(data_dir)
    callbacks = {name: getattr(writer, name) for name in (
        "on_part_begin", "on_header_field", "on_header_value", "on_header_end",
        "on_headers_finished", "on_part_data", "on_part_end",
    )}  # fmt: skip
    parser = MultipartParser(boundary, callbacks)
    received = 0
    try:
        async for chunk in chunks:
            received += len(chunk)
            if received > body_limit:
                raise _too_large("The upload")
            parser.write(chunk)
        parser.finalize()
        return writer.finish()
    except FormParserError as error:
        writer.abort()
        raise LabError("upload_malformed", f"The upload could not be read ({error}).", "Try sending it again.") from error
    except BaseException:
        writer.abort()
        raise


def _upload_dir(data_dir: Path, upload_id: str) -> Path:
    """The folder of an existing upload; ids that are not ours never reach the filesystem."""
    path = _uploads_dir(data_dir) / upload_id
    if not _ID_PATTERN.fullmatch(upload_id) or not (path / UPLOAD_INFO).is_file():
        raise LabError(
            "upload_not_found",
            f"There is no upload with the id {upload_id!r}.",
            "Upload the file again: uploads not used for 24 hours are cleared when the lab starts.",
        )
    return path


def get_upload(data_dir: Path, upload_id: str) -> UploadInfo:
    """The upload with this id; raises `upload_not_found` if there is none."""
    path = _upload_dir(data_dir, upload_id) / UPLOAD_INFO
    try:
        return UploadInfo(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        raise LabError("upload_not_found", f"The upload {upload_id!r} cannot be read.", "Upload the file again.") from error


def use_upload(data_dir: Path, upload_id: str) -> tuple[UploadInfo, Path]:
    """The upload's description and its file, marked as used now (which keeps it 24 hours more)."""
    info = get_upload(data_dir, upload_id)
    directory = _upload_dir(data_dir, upload_id)
    path = resolve_inside(directory, info.name)
    info.last_used_at = _now()
    # A name of its own, so two datasets made from one upload at once do not collide.
    temporary = directory / f".{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
    temporary.replace(directory / UPLOAD_INFO)
    return info, path


def clear_stale_uploads(data_dir: Path, now: datetime | None = None) -> list[str]:
    """Delete uploads not used for `UPLOAD_KEEP`, and uploads a crash cut short; for start-up.

    Only folders this module made (a 12-character id, or `.staging-<id>`) are touched;
    a dataset made from an upload holds its own copy, so nothing is lost.
    """
    uploads = _uploads_dir(data_dir)
    if not uploads.is_dir():
        return []
    now = now or datetime.now(UTC)
    removed = []
    for path in uploads.iterdir():
        if not path.is_dir() or path.is_symlink():
            continue
        if path.name.startswith(".staging-") and _ID_PATTERN.fullmatch(path.name.removeprefix(".staging-")):
            stale = True
        elif _ID_PATTERN.fullmatch(path.name):
            try:
                info = json.loads((path / UPLOAD_INFO).read_text(encoding="utf-8"))
                stale = now - datetime.fromisoformat(info["last_used_at"]) > UPLOAD_KEEP
            except (OSError, ValueError, TypeError, KeyError):
                stale = now - datetime.fromtimestamp(path.stat().st_mtime, UTC) > UPLOAD_KEEP
        else:
            continue
        if stale:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path.name)
    return removed
