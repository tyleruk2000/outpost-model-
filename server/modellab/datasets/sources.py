"""Where a dataset's text comes from, and how each kind of file becomes plain text.

A dataset is made from any mixture of sources (`Source`): a folder on this machine, a
file the person uploaded, text they pasted, the built-in sample, a web address, or one
of a few well-known public texts (`PUBLIC_TEXTS`). This module reads each into text;
`store.py` splits and stores it.

- **Extraction.** Plain text must be UTF-8 (or the encoding a web server names). HTML
  keeps the text of the page and drops markup, scripts and styles, with a line break for
  each block element. PDF text is extracted with `pypdf`; a PDF with no text layer (a
  scan) is skipped with that reason. Anything that is not text is skipped with a reason.
- **Uploads** are streamed to `<data>/uploads/<id>/<safe name>` as they arrive, so a
  file over the limit is refused once the limit is passed, never held whole in memory;
  beside it `.upload.json` describes it (a safe name never starts with a dot, so the two
  cannot meet). Uploads not used for 24 hours are cleared when the lab starts (a dataset
  keeps its own copy).
- **Fetching** a web address happens only because the person asked for that address in
  a new dataset. It is defensive, because a pasted address must not become a way to read
  this machine or the home network: http and https only; the name is looked up and every
  address it gives must be a public one (not loopback, private, link-local or otherwise
  reserved), and the connection goes to the address that was checked, so a second
  lookup cannot swap in another; each redirect (at most 5) is checked the same way; the
  size limit is counted as the bytes arrive, whatever the server says the length is; and
  the whole fetch, redirects included, has 30 seconds. Proxy settings are not used, so
  the checked address is the one connected to.
"""

import html.parser
import http.client
import ipaddress
import json
import logging
import re
import shutil
import socket
import ssl
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal
from urllib.parse import quote, urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from modellab.errors import LabError

logger = logging.getLogger(__name__)

MAX_BYTES = 50_000_000  # the largest upload or download: "50 MB" in every message
FETCH_TIMEOUT_SECONDS = 30.0  # for the whole fetch, redirects included
MAX_REDIRECTS = 5
UPLOAD_KEEP = timedelta(hours=24)
CHUNK = 64 * 1024  # bytes read from a connection, or written to disk, at a time

# Extensions a folder source reads unless told otherwise; `extensions` adds to these.
DEFAULT_EXTENSIONS = (".md", ".txt", ".html", ".htm", ".pdf")
HTML_SUFFIXES = {".html", ".htm", ".xhtml"}

Kind = Literal["text", "html", "pdf"]

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
UPLOAD_INFO = ".upload.json"  # an upload's description, beside the file
_EXTENSION_PATTERN = re.compile(r"\.?[A-Za-z0-9_+-]{1,16}")

# Tests only. The fetch tests serve pages from this machine (127.0.0.1), which the
# address check refuses; they add their fixture server's (address, port) here. Nothing
# else sets it: it is not read from a request, a setting or the environment.
ALLOWED_PRIVATE_ENDPOINTS: set[tuple[str, int]] = set()


# ---------------------------------------------------------------- the sources a request names


class _Source(BaseModel):
    # An unknown field is refused, not ignored, so a request cannot carry options
    # (an address-check override, say) that look as if they were honoured.
    model_config = ConfigDict(extra="forbid")


class FolderSource(_Source):
    """Every readable file under a folder on this machine; the folder is only read."""

    type: Literal["folder"]
    path: str = Field(min_length=1)
    extensions: list[str] | None = None  # read as plain text, as well as the defaults

    @field_validator("extensions")
    @classmethod
    def _normalise(cls, extensions: list[str] | None) -> list[str] | None:
        if extensions is None:
            return None
        normalised = []
        for extension in extensions:
            if not _EXTENSION_PATTERN.fullmatch(extension):
                raise ValueError(f"{extension!r} is not a file extension such as .py or .csv")
            normalised.append("." + extension.lstrip(".").lower())
        return normalised


class UploadSource(_Source):
    """A file sent to `POST /api/uploads`, by the id that returned."""

    type: Literal["upload"]
    id: str


class TextSource(_Source):
    """Text pasted into the form."""

    type: Literal["text"]
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=MAX_BYTES)


class SampleSource(_Source):
    """The built-in sample text."""

    type: Literal["sample"]


class UrlSource(_Source):
    """One page or file from the web, fetched once when the dataset is made."""

    type: Literal["url"]
    url: str = Field(min_length=1, max_length=2000)


class PublicSource(_Source):
    """One of `PUBLIC_TEXTS`, by its id, fetched once when the dataset is made."""

    type: Literal["public"]
    id: str


Source = Annotated[
    FolderSource | UploadSource | TextSource | SampleSource | UrlSource | PublicSource,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------- safe names and paths


def resolve_inside(root: Path, relative: str) -> Path:
    """`root / relative`, resolved, or `path_outside` if that leaves `root`.

    Every path built from something a request carries goes through here, so a `..` or a
    link cannot reach outside the lab's own folder.
    """
    base = Path(root).resolve()
    try:
        path = (base / relative).resolve()
    except (OSError, ValueError) as error:
        raise LabError("path_outside", f"{relative!r} is not a usable file name.", "Rename the file and try again.") from error
    if path == base or not path.is_relative_to(base):
        raise LabError(
            "path_outside",
            f"{relative!r} would be stored outside the lab's own folder.",
            "Rename the file and try again.",
        )
    return path


def safe_file_name(name: str, fallback: str = "upload") -> str:
    """A file name that is safe to store: the last part of `name` with no folders, no
    control characters, no leading dots and at most 100 characters."""
    last = re.split(r"[\\/]", name)[-1]
    cleaned = re.sub(r"[^\w.\- ]", "_", last, flags=re.UNICODE).strip(" .")
    cleaned = cleaned[:100].strip(" .")
    return cleaned or fallback


# ---------------------------------------------------------------- turning bytes into text


class Unreadable(Exception):
    """A file that gives no text, and why (shown to the person as the skip reason)."""


def kind_for_name(name: str, extra_extensions: set[str] | None = None) -> Kind | None:
    """How to read a file by its name: HTML, PDF or plain text; None when it is not read.

    With `extra_extensions` None every other name is read as plain text (an upload: the
    person chose the file); otherwise only `.md`, `.txt` and the extras are.
    """
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in HTML_SUFFIXES:
        return "html"
    if suffix == ".pdf":
        return "pdf"
    if extra_extensions is None or suffix in {".md", ".txt"} | extra_extensions:
        return "text"
    return None


def decode_text(data: bytes, encoding: str = "utf-8") -> str:
    """`data` as text, exactly as written; `Unreadable` if it is not text."""
    # A NUL byte is valid UTF-8 but never appears in text: this is a binary file.
    if b"\x00" in data:
        raise Unreadable("Looks like binary data, not text (it holds NUL bytes).")
    try:
        return data.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        raise Unreadable("Not UTF-8 text." if encoding == "utf-8" else f"Not text in {encoding}, as it claims.") from None


# Elements whose content is not text a reader sees.
_SKIPPED_ELEMENTS = {"head", "script", "style", "noscript", "template", "svg", "math", "iframe", "object"}
# Elements that start a new line of text.
_BLOCK_ELEMENTS = {
    "address", "article", "aside", "blockquote", "br", "caption", "dd", "details", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hgroup", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "summary", "table", "tbody", "td",
    "tfoot", "th", "thead", "tr", "ul",
}  # fmt: skip


class _TextOfPage(html.parser.HTMLParser):
    """Collects the text a reader of a page sees: markup, scripts and styles dropped."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)  # "&amp;" arrives as "&"
        self.pieces: list[str] = []
        self.skipping: list[str] = []  # the skipped elements we are inside, innermost last
        self.in_pre = 0

    def _new_line(self) -> None:
        if self.pieces and not self.pieces[-1].endswith("\n"):
            self.pieces.append("\n")

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "body" and "head" in self.skipping:
            self.skipping.remove("head")  # a page that never closed its head
        if tag in _SKIPPED_ELEMENTS:
            self.skipping.append(tag)
        if tag == "pre":
            self.in_pre += 1
        if tag in _BLOCK_ELEMENTS:
            self._new_line()

    def handle_endtag(self, tag: str) -> None:
        if tag in self.skipping:
            # Drop it and anything left open inside it.
            del self.skipping[len(self.skipping) - 1 - self.skipping[::-1].index(tag) :]
        if tag == "pre" and self.in_pre:
            self.in_pre -= 1
        if tag in _BLOCK_ELEMENTS:
            self._new_line()

    def handle_data(self, data: str) -> None:
        if self.skipping:
            return
        if not self.in_pre:
            # Outside <pre>, a browser shows any run of spaces and line breaks as one space.
            data = re.sub(r"\s+", " ", data)
            if not self.pieces or self.pieces[-1].endswith("\n"):
                data = data.lstrip(" ")
        if data:
            self.pieces.append(data)


def html_to_text(page: str) -> str:
    """The text of an HTML page: one line per block element, at most one blank line between."""
    parser = _TextOfPage()
    parser.feed(page)
    parser.close()
    text = "".join(parser.pieces)
    text = re.sub(r"[ \t]+\n", "\n", text)  # spaces left at the end of a line
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def pdf_to_text(data: bytes) -> str:
    """The text layer of a PDF, a blank line between pages; `Unreadable` if it has none."""
    from pypdf import PdfReader  # imported here: only a PDF needs it
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise Unreadable("The PDF is locked with a password.")
        pages = [(page.extract_text() or "").strip("\n") for page in reader.pages]
    except Unreadable:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, OSError) as error:
        raise Unreadable(f"Could not be read as a PDF ({type(error).__name__}).") from None
    text = "\n\n".join(page for page in pages if page.strip())
    if not text.strip():
        raise Unreadable("No text layer; this looks like a scan.")
    return text


def extract(data: bytes, kind: Kind, encoding: str = "utf-8") -> str:
    """The text of a file's bytes, read as `kind`; `Unreadable` when it gives none."""
    if kind == "pdf":
        text = pdf_to_text(data)
    elif kind == "html":
        text = html_to_text(decode_text(data, encoding))
        if not text.strip():
            raise Unreadable("No text was left once the markup was removed.")
    else:
        text = decode_text(data, encoding)
    if not text:
        raise Unreadable("The file is empty.")
    return text


# ---------------------------------------------------------------- folders


def find_files(folder: Path, extra_extensions: list[str] | None) -> list[tuple[str, Path, Kind]]:
    """Every readable file under `folder`, as (relative path, path, kind), sorted by path."""
    extras = set(extra_extensions or [])
    wanted = set(DEFAULT_EXTENSIONS) | extras
    found = []
    for path in folder.rglob("*"):
        if path.suffix.lower() not in wanted or not path.is_file():
            continue
        relative = path.relative_to(folder).as_posix()
        found.append((relative, path, kind_for_name(relative, extras) or "text"))
    return sorted(found)


# ---------------------------------------------------------------- uploads


@dataclass
class UploadInfo:
    """An uploaded file waiting to be made into a dataset."""

    id: str
    name: str
    bytes: int
    created_at: str
    last_used_at: str


def _uploads_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "uploads"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _too_large(what: str) -> LabError:
    return LabError(
        "upload_too_large",
        f"{what} is larger than the limit of 50 MB.",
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
        if self.size > MAX_BYTES:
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
    only the chunk in hand; once the file passes `MAX_BYTES` the rest is not read.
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
    body_limit = MAX_BYTES + 64 * 1024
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


def use_upload(data_dir: Path, upload_id: str) -> tuple[UploadInfo, bytes]:
    """The upload's description and bytes, marked as used now (which keeps it 24 hours more)."""
    info = get_upload(data_dir, upload_id)
    directory = _upload_dir(data_dir, upload_id)
    data = resolve_inside(directory, info.name).read_bytes()
    info.last_used_at = _now()
    # A name of its own, so two datasets made from one upload at once do not collide.
    temporary = directory / f".{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
    temporary.replace(directory / UPLOAD_INFO)
    return info, data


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


# ---------------------------------------------------------------- fetching a web address


@dataclass
class Fetched:
    """What one fetch brought back, and where from."""

    url: str  # the address asked for
    final_url: str  # where it ended up, after redirects
    fetched_at: str
    content_type: str  # e.g. "text/html"
    charset: str | None
    data: bytes


class FetchStopped(Exception):
    """A fetch given up because the lab is stopping."""


_REDIRECTS = {301, 302, 303, 307, 308}


def _fetch_failed(url: str, reason: str, hint: str | None = None) -> LabError:
    return LabError(
        "fetch_failed",
        f"Could not fetch {url}: {reason}.",
        hint or "Check the address in a browser; if it works there, try again later.",
    )


def _is_public(address: str) -> bool:
    """True for an address on the public internet; False for loopback, private,
    link-local, shared, multicast, reserved and unspecified ones."""
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone ("fe80::1%eth0")
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped  # "::ffff:127.0.0.1" is 127.0.0.1
    return ip.is_global and not ip.is_multicast


@dataclass
class _Target:
    """An address checked and ready to connect to."""

    scheme: str
    host: str
    port: int
    path: str  # with its query, as it goes on the request line
    addresses: list[str]  # what `host` resolved to, every one checked


def check_url(url: str, asked: str | None = None, resolve: bool = True) -> _Target:
    """Check that `url` may be fetched, and (with `resolve`) what to connect to.

    `asked` is the address the person gave, for messages, when `url` is a redirect.
    Without `resolve` only what the address itself says is checked (its form, and an
    address written as numbers): quick, for refusing a bad address before any work.
    """
    asked = asked or url
    via = "" if url == asked else f"it redirected to {url}, and "
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise _fetch_failed(asked, f"{via}that is not a web address", "Give an address starting with http:// or https://.") from None
    if parts.scheme not in ("http", "https"):
        raise _fetch_failed(asked, f"{via}only http and https addresses can be fetched", "Give an address starting with http:// or https://.")
    if not parts.hostname:
        raise _fetch_failed(asked, f"{via}the address names no server", "Give an address such as https://example.org/page.")
    if parts.username is not None or parts.password is not None:
        raise _fetch_failed(asked, f"{via}addresses with a user name or password are not fetched", "Give the address without the part before @.")
    host = parts.hostname
    port = port or (443 if parts.scheme == "https" else 80)
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=-._~?")

    refused_hint = (
        "The lab fetches only from the public internet, so that a pasted address cannot be used "
        "to reach this machine or others on your network. Download the file yourself and upload it instead."
    )

    def check(address: str) -> None:
        if not _is_public(address) and (address, port) not in ALLOWED_PRIVATE_ENDPOINTS:
            raise _fetch_failed(asked, f"{via}{host} is at {address}, which is not a public internet address", refused_hint)

    try:
        literal = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None:
        check(host)
        return _Target(parts.scheme, host, port, path, [host])
    if not resolve:
        return _Target(parts.scheme, host, port, path, [])
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as error:
        raise _fetch_failed(asked, f"{via}the name {host} could not be found ({error})") from None
    addresses = list(dict.fromkeys(entry[4][0] for entry in found))
    # Every address must pass, not just one: the connection could go to any of them.
    for address in addresses:
        check(address)
    return _Target(parts.scheme, host, port, path, addresses)


class _PinnedConnection(http.client.HTTPConnection):
    """An HTTP(S) connection to one checked address, naming the host in its request (and,
    for https, checking the host's certificate), so no second lookup is made."""

    def __init__(self, target: _Target, address: str, timeout: float) -> None:
        super().__init__(target.host, target.port, timeout=timeout)
        self.address = address
        self.tls = ssl.create_default_context() if target.scheme == "https" else None
        self.default_port = 443 if self.tls else 80  # so the Host header leaves out a default port
        # Kept here too: `http.client` lets go of `sock` once a response that ends the
        # connection arrives, but the timeout must still be set while it is read.
        self.raw: socket.socket | None = None

    def connect(self) -> None:
        self.sock = socket.create_connection((self.address, self.port), self.timeout)
        if self.tls is not None:
            self.sock = self.tls.wrap_socket(self.sock, server_hostname=self.host)
        self.raw = self.sock


def _remaining(deadline: float, asked: str) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise _fetch_failed(asked, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds")
    return left


def _open(target: _Target, deadline: float, asked: str) -> tuple[_PinnedConnection, http.client.HTTPResponse]:
    """Connect to the first of the target's addresses that answers and send the request."""
    last_error: OSError | None = None
    for address in target.addresses:
        connection = _PinnedConnection(target, address, _remaining(deadline, asked))
        try:
            connection.request(
                "GET",
                target.path,
                headers={
                    "User-Agent": "Model lab (a local teaching tool)",
                    "Accept": "text/html, text/plain, text/markdown, application/pdf, text/*;q=0.9, */*;q=0.5",
                    "Accept-Encoding": "identity",
                },
            )
            connection.raw.settimeout(_remaining(deadline, asked))
            return connection, connection.getresponse()
        except ssl.SSLCertVerificationError:
            connection.close()
            raise
        except OSError as error:
            connection.close()
            last_error = error
            if isinstance(error, TimeoutError):
                raise
    raise last_error or OSError("no address to connect to")


def fetch(
    url: str,
    on_progress: Callable[[int, int | None], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Fetched:
    """Fetch one page or file, following at most `MAX_REDIRECTS` redirects.

    `on_progress(done, total)` is called as bytes arrive (`total` is None when the server
    does not say). `should_stop()` is asked between chunks; if true, `FetchStopped`.
    Every failure is `LabError("fetch_failed")` naming the address and the reason.
    """
    deadline = time.monotonic() + FETCH_TIMEOUT_SECONDS
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        target = check_url(current, asked=url)
        try:
            connection, response = _open(target, deadline, url)
        except LabError:
            raise
        except TimeoutError:
            raise _fetch_failed(url, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds") from None
        except ssl.SSLCertVerificationError as error:
            raise _fetch_failed(url, f"the server's certificate could not be checked ({error.verify_message})") from None
        except ssl.SSLError as error:
            raise _fetch_failed(url, f"the secure connection failed ({error.reason or error})") from None
        except http.client.HTTPException as error:
            raise _fetch_failed(url, f"the server's answer was not valid HTTP ({type(error).__name__})") from None
        except OSError as error:
            raise _fetch_failed(url, f"could not connect to {target.host} ({error.strerror or error})") from None
        try:
            if response.status in _REDIRECTS:
                location = response.getheader("Location")
                if not location:
                    raise _fetch_failed(url, f"the server answered {response.status} but said nowhere to go")
                current = urljoin(current, location.strip())
                continue
            if response.status != 200:
                raise _fetch_failed(url, f"the server answered {response.status} {response.reason}".rstrip())
            encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
            if encoding != "identity":
                raise _fetch_failed(url, f"the server sent it compressed ({encoding}), which the lab does not unpack")
            media_type, _, parameters = (response.getheader("Content-Type") or "").partition(";")
            charset = re.search(r"charset\s*=\s*\"?([\w.:-]+)", parameters, re.IGNORECASE)
            data = _read_capped(connection, response, deadline, url, on_progress, should_stop)
            return Fetched(
                url=url,
                final_url=current,
                fetched_at=_now(),
                content_type=media_type.strip().lower(),
                charset=charset.group(1).lower() if charset else None,
                data=data,
            )
        except TimeoutError:
            raise _fetch_failed(url, f"it took longer than {FETCH_TIMEOUT_SECONDS:g} seconds") from None
        except (http.client.HTTPException, OSError) as error:
            raise _fetch_failed(url, f"the connection broke while reading ({type(error).__name__})") from None
        finally:
            connection.close()
    raise _fetch_failed(url, f"it redirected more than {MAX_REDIRECTS} times")


def _read_capped(connection, response, deadline: float, asked: str, on_progress, should_stop) -> bytes:
    """The response body, read a chunk at a time and refused once it passes `MAX_BYTES`.

    The server's Content-Length is used to refuse early and to show progress, never to
    decide how much to accept: the count of bytes that actually arrived decides.
    """
    total = response.length  # None when the server does not say
    too_large = f"it is larger than the limit of {MAX_BYTES // 1_000_000} MB"
    if total is not None and total > MAX_BYTES:
        raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
    received = bytearray()
    while True:
        if should_stop is not None and should_stop():
            raise FetchStopped
        if response.isclosed():
            return bytes(received)  # all of it has arrived (and `http.client` closed the socket)
        connection.raw.settimeout(_remaining(deadline, asked))
        # `read1` returns whatever has arrived (up to CHUNK), so a server sending a byte
        # at a time still lets the deadline and the stop flag be looked at between bytes.
        chunk = response.read1(CHUNK)
        if not chunk:
            return bytes(received)
        received += chunk
        if len(received) > MAX_BYTES:
            raise _fetch_failed(asked, too_large, "Download a smaller file, or split it and upload the parts.")
        if on_progress is not None:
            on_progress(len(received), total)


def fetched_kind(fetched: Fetched) -> Kind:
    """How to read a fetched file: by the type the server gave, else by its address."""
    media = fetched.content_type
    if media in ("text/html", "application/xhtml+xml"):
        return "html"
    if media == "application/pdf":
        return "pdf"
    if media.startswith("text/"):
        return "text"
    # A server that gives no useful type: the address's extension, else the bytes.
    by_name = kind_for_name(urlsplit(fetched.final_url).path, set())
    if by_name is not None and by_name != "text":
        return by_name
    return "pdf" if fetched.data.startswith(b"%PDF-") else "text"


_META_CHARSET = re.compile(rb"<meta[^>]+charset\s*=\s*[\"']?([\w.:-]+)", re.IGNORECASE)


def fetched_text(fetched: Fetched) -> str:
    """The text of what was fetched; `fetch_failed` naming the reason when it is not text.

    The encoding is the one the server names; for a page that names none, the one its
    own `<meta charset>` names near the top; else UTF-8.
    """
    kind = fetched_kind(fetched)
    charset = fetched.charset
    if charset is None and kind == "html":
        declared = _META_CHARSET.search(fetched.data[:4096])
        charset = declared.group(1).decode("ascii").lower() if declared else None
    try:
        return extract(fetched.data, kind, charset or "utf-8")
    except Unreadable as error:
        what = f" (the server called it {fetched.content_type})" if fetched.content_type else ""
        raise _fetch_failed(
            fetched.url,
            f"what came back{what} gave no text: {str(error).rstrip('.')}",
            "The lab reads plain text, Markdown, HTML and PDF. Check the address leads to one of those.",
        ) from None


# ---------------------------------------------------------------- well-known public texts

# Each address and licence below was checked when the list was written (2026-11-29):
# fetched, its size measured, and its licence read at its source. `bytes` is the
# size of the download then.
PUBLIC_TEXTS: list[dict] = [
    {
        "id": "tiny-shakespeare",
        "title": "Tiny Shakespeare",
        "about": "About 40,000 lines from Shakespeare's plays, speaker by speaker: the text "
        "character-level models are classically first trained on.",
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "bytes": 1_115_394,
        "licence": "Public domain (Shakespeare's plays); collected in the char-rnn repository, MIT licence",
        "source": "Andrej Karpathy's char-rnn repository on GitHub",
    },
    {
        "id": "pride-and-prejudice",
        "title": "Pride and Prejudice",
        "about": "Jane Austen's novel (1813), as one web page, with the edition's front and back matter.",
        "url": "https://standardebooks.org/ebooks/jane-austen/pride-and-prejudice/text/single-page",
        "bytes": 861_844,
        "licence": "Public domain in the USA; this edition dedicated to the public domain (CC0 1.0)",
        "source": "Standard Ebooks",
    },
    {
        "id": "frankenstein",
        "title": "Frankenstein",
        "about": "Mary Shelley's novel (1818), as one web page, with the edition's front and back matter.",
        "url": "https://standardebooks.org/ebooks/mary-shelley/frankenstein/text/single-page",
        "bytes": 542_583,
        "licence": "Public domain in the USA; this edition dedicated to the public domain (CC0 1.0)",
        "source": "Standard Ebooks",
    },
    {
        "id": "tinystories-valid",
        "title": "TinyStories (validation part)",
        "about": "About 22,000 very short stories in simple words, written by GPT-3.5 and GPT-4 for "
        "training small models (Eldan and Li, 2023). The smaller of the dataset's two files.",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        "bytes": 19_447_282,
        "licence": "CDLA-Sharing-1.0",
        "source": "The roneneldan/TinyStories dataset on Hugging Face",
    },
    {
        "id": "names",
        "title": "Names",
        "about": "32,000 first names, one per line (the commonest US baby names of 2018): "
        "short, so a small model learns their shape quickly.",
        "url": "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt",
        "bytes": 228_145,
        "licence": "MIT licence (the makemore repository); names from the US Social Security Administration",
        "source": "Andrej Karpathy's makemore repository on GitHub",
    },
]


def public_text(text_id: str) -> dict:
    """The entry of `PUBLIC_TEXTS` with this id; `public_text_not_found` if there is none."""
    for entry in PUBLIC_TEXTS:
        if entry["id"] == text_id:
            return entry
    raise LabError(
        "public_text_not_found",
        f"There is no public text with the id {text_id!r}.",
        "Choose one from the list of public texts.",
    )


# ---------------------------------------------------------------- statistics

_WORD = re.compile(r"\w+(?:['’]\w+)*")
TOP = 20  # how many of the commonest characters and words are kept
_STATS_SLICE = 1_000_000  # characters counted at a time, so a big text is never copied whole
_SPACE = re.compile(r"\s")


def _slices(text: str):
    """`text` in pieces of about `_STATS_SLICE` characters, each cut at whitespace so no
    word is split between two."""
    start = 0
    while start < len(text):
        end = start + _STATS_SLICE
        if end < len(text):
            space = _SPACE.search(text, end)
            end = space.end() if space else len(text)
        yield text[start:end]
        start = end


def text_stats(texts: list[str]) -> dict:
    """Counts over the texts a dataset was made from (not its blank-line joins).

    A word is a run of letters, digits or underscores (with an apostrophe inside, as in
    "don't"), counted without regard to case; a line is what a line break ends (the
    last line need not end in one).
    """
    characters: Counter[str] = Counter()
    words: Counter[str] = Counter()
    total_chars = total_words = total_lines = 0
    for text in texts:
        total_chars += len(text)
        if text:
            total_lines += text.count("\n") + (0 if text.endswith("\n") else 1)
        for piece in _slices(text):
            characters.update(piece)
            found = _WORD.findall(piece.casefold())
            total_words += len(found)
            words.update(found)
    return {
        "chars": total_chars,
        "words": total_words,
        "lines": total_lines,
        "top_chars": [[char, count] for char, count in characters.most_common(TOP)],
        "top_words": [[word, count] for word, count in words.most_common(TOP)],
        "distinct_chars": len(characters),
    }
