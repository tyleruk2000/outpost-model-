"""How each kind of file becomes plain text.

Plain text must be UTF-8 (or the encoding a web server names). HTML keeps the text of
the page and drops markup, scripts and styles, with a line break for each block element.
PDF text is extracted with `pypdf`; a PDF with no text layer (a scan) is refused with
that reason. Anything that is not text is refused with a reason (`Unreadable`), which
the dataset lists as the reason the file was skipped.
"""

import codecs
import html.parser
import os
import stat
import re
from contextlib import ExitStack, contextmanager, nullcontext
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

# Extensions a folder source reads unless told otherwise; `extensions` adds to these.
DEFAULT_EXTENSIONS = (".md", ".txt", ".html", ".htm", ".pdf", ".org", ".rst", ".tex", ".epub", ".docx", ".odt", ".csv", ".jsonl",
                      ".json", ".parquet")
# Tables: one chosen column (or field) of each row is the text; every other column is ignored.
TABLE_KINDS = {"csv", "jsonl", "json", "parquet"}
HTML_SUFFIXES = {".html", ".htm", ".xhtml"}

Kind = Literal["text", "html", "pdf", "epub", "docx", "odt", "csv", "jsonl", "json", "parquet"]


# ---------------------------------------------------------------- turning bytes into text


class Unreadable(Exception):
    """A file that gives no text, and why (shown to the person as the skip reason)."""


def kind_for_name(name: str, extra_extensions: set[str] | None = None) -> Kind | None:
    """How to read a file by its name; None when it is not read.

    With `extra_extensions` None every other name is read as plain text (an upload: the
    person chose the file); folders include the default extensions and any extras.
    """
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in HTML_SUFFIXES:
        return "html"
    if suffix in {".pdf", ".docx", ".odt", ".epub", ".csv", ".jsonl", ".json", ".parquet"}:
        return suffix[1:]
    if extra_extensions is None or suffix in DEFAULT_EXTENSIONS or suffix in extra_extensions:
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


def decode_stream(path: Path | BinaryIO, encoding: str = "utf-8", block_bytes: int = 8 * 1024**2, *, size: int | None = None):
    """The text of a large file, a piece at a time (about `block_bytes` of it each),
    decoded exactly as `decode_text` decodes a whole file, never held whole; `Unreadable`
    as soon as a piece shows it is not text (so read it through once first if nothing
    may be counted before that is known)."""
    # All passes over a discovered document use the same open file description.
    with (nullcontext(path) if hasattr(path, "read") else open(path, "rb")) as file:
        file.seek(0)
        remaining = size

        def read_block():
            nonlocal remaining
            if remaining is None:
                return file.read(block_bytes)
            block = file.read(min(block_bytes, remaining + 1))
            if len(block) > remaining or (not block and remaining):
                raise LabError("source_changed", "The file changed size while the dataset was being read.",
                               "Retry after the source files have finished changing.")
            remaining -= len(block)
            return block

        start = read_block()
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
            following = read_block() if block else b""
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

    def __init__(self, skip_navigation: bool = False) -> None:
        super().__init__(convert_charrefs=True)  # "&amp;" arrives as "&"
        self.skip_navigation = skip_navigation
        self.article_depth = 0
        self.pieces: list[str] = []
        self.skipping: list[str] = []  # the skipped elements we are inside, innermost last
        self.in_pre = 0

    def _new_line(self) -> None:
        if self.pieces and not self.pieces[-1].endswith("\n"):
            self.pieces.append("\n")

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "body" and "head" in self.skipping:
            self.skipping.remove("head")  # a page that never closed its head
        if tag == "article":
            self.article_depth += 1
        navigation = self.skip_navigation and (
            tag == "nav" or (tag in {"header", "footer"} and not self.article_depth)
            or (dict(attrs).get("role") or "").lower() == "navigation"
        )
        if tag in _SKIPPED_ELEMENTS or navigation or (self.skip_navigation and tag in self.skipping):
            self.skipping.append(tag)
        if tag == "pre":
            self.in_pre += 1
        if tag in _BLOCK_ELEMENTS:
            self._new_line()

    def handle_endtag(self, tag: str) -> None:
        if tag == "article" and self.article_depth:
            self.article_depth -= 1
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


def html_to_text(page: str, *, skip_navigation: bool = False) -> str:
    """The text of an HTML page: one line per block element, at most one blank line between."""
    parser = _TextOfPage(skip_navigation)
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


# [excerpt: dataset_reader]
def extract(data: bytes, kind: Kind, encoding: str = "utf-8", *, text_column: str = "text") -> str:
    """The text of a file's bytes, read as `kind`; `Unreadable` when it gives none."""
    if kind in {"docx", "odt", "epub"}:
        from modellab.datasets.formats import book_text

        return book_text(data, kind)
    if kind in TABLE_KINDS:
        from modellab.datasets.formats import table_text

        return table_text(data, kind, encoding, text_column)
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
# [/excerpt]


# ---------------------------------------------------------------- folders


MAX_FOLDER_ENTRIES = 25_000
MAX_FOLDER_DEPTH = 64
MAX_FOLDER_NAMES = 4_000_000  # characters of paths in one worker result


def _identity(st):
    return [st.st_dev, st.st_ino]


def discover_files(folder: Path, extensions: list[str] | None, identity: list[int], *, quick: bool = False) -> list[dict] | None:
    """List inputs relative to a pinned root, with bounded traversal and metadata.

    A quick scan stops after 128 entries. Its caller can schedule a full scan in
    a cancellable child. File symlinks within the root are pinned by target name
    and identity. Directory links are never traversed.
    """
    extra = set(extensions or [])
    wanted = set(DEFAULT_EXTENSIONS) | extra
    entries, visited, names = [], 0, 0

    def walk(directory: Folder, relative: Path, depth: int) -> bool:
        nonlocal visited, names
        if depth > MAX_FOLDER_DEPTH:
            raise LabError("folder_too_large", f"The folder is more than {MAX_FOLDER_DEPTH} levels deep.", "Select a smaller subfolder.")
        with directory.scan() as children:
            for child in children:
                visited += 1
                if quick and visited > 128:
                    return False
                if visited > MAX_FOLDER_ENTRIES:
                    raise LabError("folder_too_large", f"The folder contains more than {MAX_FOLDER_ENTRIES:,} entries.", "Select a smaller subfolder.")
                name = relative / child.name
                try:
                    metadata = child.stat(follow_symlinks=False)
                    if stat.S_ISDIR(metadata.st_mode):
                        if child.name.startswith(".modellab-"):
                            continue
                        with directory.folder(child.name) as nested:
                            if not walk(nested, name, depth + 1):
                                return False
                        continue
                    if name.suffix.lower() not in wanted:
                        continue
                    target = name
                    if stat.S_ISLNK(metadata.st_mode):
                        resolved = (folder / name).resolve(strict=True)
                        if not resolved.is_relative_to(folder):
                            continue
                        target = resolved.relative_to(folder)
                        metadata = resolved.lstat()
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                        continue
                except (OSError, RuntimeError):
                    continue
                names += len(str(name)) + len(str(target))
                if names > MAX_FOLDER_NAMES:
                    raise LabError("folder_too_large", "The selected folder’s filenames exceed the reading limit.", "Select a smaller subfolder.")
                entries.append({"path": name.as_posix(), "relative": target.as_posix(), "size": metadata.st_size,
                                "identity": _identity(metadata), "kind": kind_for_name(name.as_posix(), extra) or "text"})
        return True

    with Folder.anchored(folder) as root:
        if _identity(root.stat()) != identity:
            raise LabError("source_changed", "The selected folder was replaced before it could be read.", "Select the folder again.")
        complete = walk(root, Path(), 0)
    return sorted(entries, key=lambda entry: entry["path"]) if complete else None


@contextmanager
def open_discovered(entry):
    """Open the discovered plain file without following names changed since selection."""
    relative = Path(entry["relative"])
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise OSError("Invalid discovered path")
    with ExitStack() as opened:
        directory = opened.enter_context(Folder.anchored(Path(entry["root"])))
        if _identity(directory.stat()) != entry["root_identity"]:
            raise OSError("The selected folder was replaced")
        for component in relative.parts[:-1]:
            directory = opened.enter_context(directory.folder(component))
        handle = opened.enter_context(directory.open(relative.name, "rb"))
        if _identity(os.fstat(handle.fileno())) != entry["identity"]:
            raise OSError("The selected file was replaced")
        yield handle


def find_files(folder: Path, extra_extensions: list[str] | None) -> list[tuple[str, Path, Kind]]:
    """The bounded folder listing as (display name, canonical path, reader)."""
    root = folder.resolve()
    entries = discover_files(root, extra_extensions, _identity(root.stat()))
    return [(entry["path"], root / entry["relative"], entry["kind"]) for entry in entries]
