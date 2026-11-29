"""How each kind of file becomes plain text: plain text, HTML and PDF.

Plain text must be UTF-8 (or the encoding a web server names). HTML keeps the text of
the page and drops markup, scripts and styles, with a line break for each block element.
PDF text is extracted with `pypdf`; a PDF with no text layer (a scan) is refused with
that reason. Anything that is not text is refused with a reason (`Unreadable`), which
the dataset lists as the reason the file was skipped.
"""

import codecs
import html.parser
import re
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Literal

# Extensions a folder source reads unless told otherwise; `extensions` adds to these.
DEFAULT_EXTENSIONS = (".md", ".txt", ".html", ".htm", ".pdf")
HTML_SUFFIXES = {".html", ".htm", ".xhtml"}

Kind = Literal["text", "html", "pdf"]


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


# Byte-order marks, longest first (a UTF-32 mark begins with the UTF-16 one).
_BOMS = [
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
]


def decode_text(data: bytes, encoding: str = "utf-8") -> str:
    """`data` as text, exactly as written; `Unreadable` if it is not text.

    The encoding is the one a byte-order mark shows, else `encoding` (UTF-8 unless a web
    server named another). A UTF-8 mark is kept as written; a UTF-16 or UTF-32 one is
    how those are read.
    """
    for mark, marked in _BOMS:
        if data.startswith(mark):
            encoding = marked
            break
    unknown = Unreadable(f"It claims to be in {encoding}, which is not an encoding the lab knows.")
    try:
        found = codecs.lookup(encoding)
    except LookupError:
        raise unknown from None
    # Python also has codecs that are not text encodings (base64, hex, rot13, zlib):
    # a server naming one as its charset is not describing text.
    if not getattr(found, "_is_text_encoding", True):
        raise unknown
    codec = found.name
    binary = Unreadable("Looks like binary data, not text (it holds NUL bytes).")
    # A NUL byte is valid UTF-8 (and most other one-byte encodings) but never appears in
    # text; in UTF-16 and UTF-32 it is part of nearly every character.
    if not codec.startswith(("utf-16", "utf-32")) and b"\x00" in data:
        raise binary
    try:
        text = data.decode(codec)
    except LookupError:
        raise unknown from None
    except UnicodeDecodeError:
        raise Unreadable("Not UTF-8 text." if codec == "utf-8" else f"Not text in {encoding}, as it claims.") from None
    if "\x00" in text:
        raise binary
    return text


def decode_stream(path: Path, encoding: str = "utf-8", block_bytes: int = 8 * 1024**2):
    """The text of a large file, a piece at a time (about `block_bytes` of it each),
    decoded exactly as `decode_text` decodes a whole file, never held whole; `Unreadable`
    as soon as a piece shows it is not text (so read it through once first if nothing
    may be counted before that is known)."""
    with open(path, "rb") as file:
        start = file.read(block_bytes)
        for mark, marked in _BOMS:
            if start.startswith(mark):
                encoding = marked
                break
        unknown = Unreadable(f"It claims to be in {encoding}, which is not an encoding the lab knows.")
        try:
            found = codecs.lookup(encoding)
        except LookupError:
            raise unknown from None
        if not getattr(found, "_is_text_encoding", True):
            raise unknown
        codec = found.name
        wide = codec.startswith(("utf-16", "utf-32"))
        decoder = codecs.getincrementaldecoder(codec)()
        block = start
        while True:
            following = file.read(block_bytes) if block else b""
            if not wide and b"\x00" in block:
                raise Unreadable("Looks like binary data, not text (it holds NUL bytes).")
            try:
                text = decoder.decode(block, final=not following)
            except UnicodeDecodeError:
                raise Unreadable("Not UTF-8 text." if codec == "utf-8" else f"Not text in {encoding}, as it claims.") from None
            if wide and "\x00" in text:
                raise Unreadable("Looks like binary data, not text (it holds NUL bytes).")
            if text:
                yield text
            if not following:
                return
            block = following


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
