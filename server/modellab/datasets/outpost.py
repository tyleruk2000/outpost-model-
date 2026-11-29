"""Read the selected parts of Outpost's local library, exported notes and a ZIM.

Outpost stores originals under a storage location, and caches extracted sections
under its data directory even while the original drive is disconnected. Its notes
export is Markdown, one page per file, with attachments under _attachments.
Collection files use a storage marker and a read-only snapshot of the document
index to find their caches. No path in that index is followed.
"""

import json
import os
import shutil
import stat
import sqlite3
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path, PurePosixPath

from modellab.datasets.extract import Unreadable, extract, kind_for_name
from modellab.datasets.sources import MAX_BYTES, max_dataset_bytes
from modellab.errors import LabError

Document = tuple[str, str, str]  # relative display name, extracted text, format
MAX_ENTRIES = 50_000
MAX_DATABASE_BYTES = 512 * 1024**2
MAX_MAP_BYTES = 16 * 1024**2
MAX_DEPTH = 64
MAX_ARTICLES = 2000
MAX_LISTING = 256 * 1024**2
MAX_LINE = 16 * 1024
ORIGINAL_SUFFIXES = {".md", ".txt", ".html", ".htm", ".epub", ".pdf", ".docx", ".odt"}


def _limit():
    return LabError("source_too_large", "The selected Outpost content exceeds a reading limit.",
                    "Choose a smaller set of documents, notes or articles.")


class _Budget:
    def __init__(self, limit, on_bytes):
        self.limit = max_dataset_bytes() if limit is None else limit
        self.raw = self.text = self.entries = 0
        self.on_bytes = on_bytes

    def allowance(self):
        return min(MAX_BYTES, self.limit - self.raw)

    def read(self, file, size=None):
        room = self.allowance()
        if room < 0 or (size is not None and size > room):
            raise _limit()
        data = file.read(room + 1)
        if len(data) > room:
            raise _limit()
        self.raw += len(data)
        if self.on_bytes is not None:
            self.on_bytes(len(data))
        return data

    def document(self, name, text, fmt):
        self.text += len(text.encode("utf-8"))
        if self.text > self.limit:
            raise _limit()
        return name, text, fmt


def _invalid(message):
    return LabError("bad_outpost_source", message,
                    "Choose the Outpost data or storage folder and, if needed, a Markdown notes export inside it.")


def _require_descriptors():
    # A path-only fallback can follow an intermediate link swapped after it was checked.
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd:
        raise _invalid("Reading this library safely requires directory descriptors on Linux or macOS.")


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _subdirectory(root, parts):
    with ExitStack() as stack:
        directory = root
        for part in parts:
            directory = stack.enter_context(_directory(part, directory))
        yield directory


@contextmanager
def _selected_directory(path):
    # The API resolves the chosen path before queuing the build. Re-open its
    # ancestors by descriptor so a later link swap cannot change which tree is read.
    path = Path(path).absolute()
    if ".." in path.parts:
        raise _invalid("Choose a folder by its full path.")
    with _directory(path.anchor) as anchor, _subdirectory(anchor, path.parts[1:]) as directory:
        yield directory


@contextmanager
def _file(parent, name, *, same_as=None):
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise _invalid("The selected library file must be a regular file with a single link.")
        if same_as is not None and not os.path.samestat(info, os.fstat(same_as.fileno())):
            raise _invalid("The selected archive changed while its articles were being read.")
        yield file, info.st_size


def _walk(directory, prefix, budget, *, skip_attachments=False, recurse=True, depth=0):
    """Sort each bounded directory, traversing only directories opened without following links."""
    if depth > MAX_DEPTH:
        raise _limit()
    with os.scandir(directory) as entries:
        names = []
        for entry in entries:
            budget.entries += 1
            if budget.entries > MAX_ENTRIES:
                raise _limit()
            if entry.is_symlink() or (skip_attachments and entry.name == "_attachments"):
                continue
            if (recurse and entry.is_dir(follow_symlinks=False)) or entry.is_file(follow_symlinks=False):
                names.append((entry.name, entry.is_dir(follow_symlinks=False)))
    for name, is_dir in sorted(names):
        relative = prefix / name
        if is_dir:
            with _directory(name, directory) as child:
                yield from _walk(child, relative, budget, skip_attachments=skip_attachments, depth=depth + 1)
        else:
            yield directory, relative


def _read_file(directory, name, budget):
    with _file(directory, name) as (file, size):
        return budget.read(file, size)


def _cached_text(data, identifier):
    value = json.loads(data)
    if (not isinstance(value, dict) or value.get("version") != 1 or value.get("documentId") != identifier
            or not isinstance(value.get("sections"), list)):
        raise _invalid("A cached Outpost document has an unknown format.")
    paragraphs = []
    for section in value["sections"]:
        if not isinstance(section, dict) or not isinstance(section.get("text"), str):
            raise _invalid("A cached Outpost section has an unknown format.")
        for field in ("heading", "text"):
            part = section.get(field)
            if isinstance(part, str) and part.strip():
                paragraphs.append(part)
    return "\n\n".join(paragraphs)


def _quiescent(root):
    for name in ("outpost.db-wal", "outpost.db-journal"):
        try:
            info = os.stat(name, dir_fd=root, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if info.st_size or not stat.S_ISREG(info.st_mode):
            raise LabError("outpost_database_busy", "Outpost has a database journal.",
                           "Close Outpost cleanly or use a checkpointed copy of its data folder.")


def _document_index(snapshot, location):
    # Only actual document rows are needed. No view, virtual table, function,
    # attachment or column other than the three that identify their files is used.
    uri = snapshot.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
        db.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW, False)
        db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 256 * 1024)
        db.execute("PRAGMA query_only=ON")
        steps = 0

        def bound_query():
            nonlocal steps
            steps += 1000
            return steps > 5_000_000

        db.set_progress_handler(bound_query, 1000)
        schema = db.execute("SELECT sql FROM main.sqlite_schema WHERE name='documents' AND type='table'").fetchone()
        if not schema or not schema[0].upper().startswith("CREATE TABLE "):
            raise _invalid("The Outpost index has no ordinary documents table.")

        def read_documents(action, table, column, database, origin):
            allowed = action == sqlite3.SQLITE_SELECT or (
                action == sqlite3.SQLITE_READ and database == "main" and table == "documents"
                and column in {"id", "location_id", "rel_path"} and origin is None)
            return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

        db.set_authorizer(read_documents)
        result = {}
        total = 0
        for index, (name, identifier) in enumerate(db.execute(
            "SELECT rel_path, id FROM main.documents WHERE location_id=? LIMIT ?", (location, MAX_ENTRIES + 1)
        )):
            if index >= MAX_ENTRIES or not isinstance(name, str) or not isinstance(identifier, str):
                raise _invalid("The Outpost document index is too large or has invalid records.")
            if not name.startswith(("collections/books/", "collections/files/")):
                continue
            # Database paths only match names found by the directory walk. The
            # cache ID only matches names already found under extracted/.
            if (not identifier or len(identifier) > 240 or "/" in identifier or "\\" in identifier
                    or not identifier.isprintable() or len(name) > 4096 or name in result):
                raise _invalid("The Outpost document index contains an invalid or ambiguous file record.")
            total += len(name.encode()) + len(identifier.encode())
            if total > MAX_MAP_BYTES:
                raise _limit()
            result[name] = identifier
        return result


def _collection_ids(root, base, work_dir, source_path):
    try:
        with _subdirectory(root, base.parts) as location, _file(location, ".outpost-location.json") as (marker, size):
            if size > 8192:
                raise _limit()
            record = json.loads(marker.read(8193))
    except FileNotFoundError:
        return {}
    if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not 0 < len(record["id"]) <= 240:
        raise _invalid("The Outpost storage marker has an invalid location ID.")
    with ExitStack() as stack:
        try:
            file, size = stack.enter_context(_file(root, "outpost.db"))
        except FileNotFoundError:
            return {}
        if size > MAX_DATABASE_BYTES:
            raise _invalid("The Outpost document index is larger than the 512 MiB metadata limit.")
        _quiescent(root)
        before = os.fstat(file.fileno())
        # Some SQLite VFS implementations resolve /dev/fd before they open it.
        # Copy a bounded, pinned input into private build staging first. SQLite
        # can then neither re-open a changed source path nor create sidecars there.
        scratch = Path(work_dir or tempfile.gettempdir()).resolve()
        if scratch.is_relative_to(source_path):
            raise _invalid("The temporary build folder must be outside the Outpost source folder.")
        private = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=scratch)))
        snapshot = private / "outpost.db"
        with snapshot.open("xb") as target:
            remaining = size
            while remaining:
                block = file.read(min(1024**2, remaining))
                if not block:
                    raise _invalid("The Outpost database changed while it was being read.")
                target.write(block)
                remaining -= len(block)
        if file.read(1) or os.fstat(file.fileno()).st_ctime_ns != before.st_ctime_ns:
            raise _invalid("The Outpost database changed while it was being read.")
        _quiescent(root)
        return _document_index(snapshot, record["id"])


def _originals(root, budget, cache_directory, remaining_cache, work_dir, source_path):
    # Default internal location, or a storage location the person selected directly.
    # Document directories name their own IDs. Match these first, so the
    # catalogue is only consulted for caches the file layout cannot identify.
    collection_ids = {}
    for collection in ("documents", "collections/books", "collections/files"):
        for base in (PurePosixPath("library"), PurePosixPath()):
            prefix = base / collection
            with ExitStack() as stack:
                try:
                    directory = stack.enter_context(_subdirectory(root, prefix.parts))
                except FileNotFoundError:
                    continue
                for parent, relative in _walk(directory, prefix, budget):
                    suffix = relative.suffix.lower()
                    if suffix not in ORIGINAL_SUFFIXES:
                        continue
                    parts = relative.relative_to(prefix).parts
                    identifier = parts[0] if collection == "documents" and len(parts) == 2 else None
                    if remaining_cache and collection != "documents":
                        if base not in collection_ids:
                            collection_ids[base] = _collection_ids(root, base, work_dir, source_path)
                        identifier = collection_ids[base].get(str(relative.relative_to(base)))
                    cached_path = remaining_cache.pop(identifier, None)
                    text = ""
                    if cached_path is not None and suffix in {".pdf", ".epub"}:
                        try:
                            cached = _read_file(cache_directory, cached_path.name, budget)
                        except FileNotFoundError:
                            pass
                        else:
                            text = _cached_text(cached, identifier)
                    if not text:
                        data = _read_file(parent, relative.name, budget)
                        text = extract(data, kind_for_name(relative.name))
                    yield budget.document(str(relative), text, suffix[1:])


def _library(root, budget, work_dir, source_path):
    remaining_cache = {}
    with ExitStack() as stack:
        try:
            directory = stack.enter_context(_directory("extracted", root))
        except FileNotFoundError:
            directory = None
        if directory is not None:
            for _, relative in _walk(directory, PurePosixPath("extracted"), budget, recurse=False):
                if relative.suffix == ".json" and not relative.name.endswith(".ocr.json"):
                    remaining_cache[relative.stem] = relative
        yield from _originals(root, budget, directory, remaining_cache, work_dir, source_path)
        for identifier, relative in remaining_cache.items():
            text = _cached_text(_read_file(directory, relative.name, budget), identifier)
            if text:
                yield budget.document(str(relative), text, "outpost-extracted")


def _notes(root, name, budget):
    from modellab.datasets.formats import checked_archive, member_chunks

    if not name or "\\" in name or ":" in name or "\x00" in name or any(
        part in {"", ".", ".."} for part in name.split("/")
    ):
        raise _invalid("The notes export must be a relative path inside the selected folder.")
    relative = PurePosixPath(name)
    with _subdirectory(root, relative.parts[:-1]) as parent:
        mode = os.stat(relative.name, dir_fd=parent, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode):
            with _directory(relative.name, parent) as folder:
                for directory, file in _walk(folder, relative, budget, skip_attachments=True):
                    if file.suffix.lower() == ".md":
                        data = _read_file(directory, file.name, budget)
                        yield budget.document(str(file), extract(data, "text"), "md")
            return
        if not stat.S_ISREG(mode):
            raise _invalid("The notes export must be a regular file or a folder.")
        data = _read_file(parent, relative.name, budget)
    if relative.suffix.lower() == ".md":
        yield budget.document(str(relative), extract(data, "text"), "md")
    elif relative.suffix.lower() == ".zip":
        with checked_archive(data) as archive:
            for info in archive.infolist():
                file = PurePosixPath(info.filename)
                if not info.is_dir() and file.suffix.lower() == ".md" and "_attachments" not in file.parts:
                    if info.file_size > budget.limit - budget.text:
                        raise _limit()
                    text = extract(b"".join(member_chunks(archive, info)), "text")
                    yield budget.document(f"{relative}/{file}", text, "md")
    else:
        raise _invalid("Choose a Markdown page, an exported notes ZIP or its unpacked folder.")


def read_outpost(path: Path, *, notes_export: str | None = None, byte_limit: int | None = None,
                 on_bytes: Callable[[int], None] | None = None, work_dir: Path | None = None) -> Iterator[Document]:
    """Read local originals and extracted text, plus the explicitly chosen notes export."""
    _require_descriptors()
    budget = _Budget(byte_limit, on_bytes)
    try:
        with _selected_directory(path) as root:
            yield from _library(root, budget, work_dir, Path(path).absolute())
            if notes_export is not None:
                yield from _notes(root, notes_export, budget)
    except (OSError, ValueError, RecursionError, Unreadable, sqlite3.Error) as error:
        reason = str(error) if isinstance(error, Unreadable) else type(error).__name__
        raise _invalid(f"Could not read the selected Outpost source ({reason}).") from None


def _selection(count, prefix, titles):
    if sum(value is not None for value in (count, prefix, titles)) != 1:
        raise _invalid("Choose exactly one article count, title prefix or list of article titles.")
    if count is not None and (type(count) is not int or not 1 <= count <= MAX_ARTICLES):
        raise _invalid(f"Choose between 1 and {MAX_ARTICLES} articles.")
    if titles is not None and (not isinstance(titles, list) or not 1 <= len(titles) <= MAX_ARTICLES):
        raise _invalid(f"Choose between 1 and {MAX_ARTICLES} article titles.")
    for text in [prefix] if prefix is not None else titles or []:
        if not isinstance(text, str) or not text.strip() or len(text) > 512 or not text.isprintable():
            raise _invalid("Choose a readable article title or title prefix of at most 512 characters.")


@contextmanager
def _zimdump(binary, file, *args):
    # The helper inherits only the archive's pinned descriptor. It cannot be
    # redirected by replacing the filename after the lab has inspected it.
    path = f"/dev/fd/{file.fileno()}"
    with subprocess.Popen([binary, *args, "--", path], pass_fds=(file.fileno(),),
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                child.kill()


def _success(child):
    if child.wait() != 0:
        raise _invalid("zimdump could not read this archive with the installed version of zim-tools.")


def _entries(child):
    """Read upstream zimdump list --details records in order, discarding redirect entries."""
    total = 0

    def line(label=None):
        nonlocal total
        data = child.stdout.readline(MAX_LINE + 1)
        total += len(data)
        if len(data) > MAX_LINE or total > MAX_LISTING:
            raise _limit()
        if not data and label is None:
            return None
        prefix = (label or "path").encode() + b": "
        if not data.startswith(prefix) or not data.endswith(b"\n"):
            raise _invalid("zimdump returned an unfamiliar article listing.")
        return data[len(prefix):-1].lstrip(b" ").decode("utf-8")

    while line() is not None:
        title, index, entry_type = line("* title"), line("* idx"), line("* type")
        if not index.isascii() or not index.isdecimal() or len(index) > 10:
            raise _invalid("zimdump returned an invalid article index.")
        if entry_type == "redirect":
            line("* redirect index")
            continue
        if entry_type != "item":
            raise _invalid("zimdump returned an unknown article type.")
        mime, size = line("* mime-type"), line("* item size")
        if not size.isascii() or not size.isdecimal() or len(size) > 20:
            raise _invalid("zimdump returned an invalid article size.")
        if mime in {"text/html", "application/xhtml+xml", "text/plain"}:
            yield title, index, "text" if mime == "text/plain" else "html", int(size)
    _success(child)


def read_zim(path: Path, *, article_count: int | None = None, title_prefix: str | None = None,
             titles: list[str] | None = None, byte_limit: int | None = None,
             on_bytes: Callable[[int], None] | None = None) -> Iterator[Document]:
    """Read selected articles using a local zimdump executable, in archive order."""
    _selection(article_count, title_prefix, titles)
    _require_descriptors()
    path = Path(path)
    if path.suffix.lower() != ".zim":
        raise _invalid("Choose one local .zim archive.")
    binary = shutil.which("zimdump")
    if not binary:
        raise LabError("zimdump_missing", "The zimdump program is missing.",
                       "Install zim-tools on the computer running the lab, then try again.")
    wanted = set(titles or [])
    budget = _Budget(byte_limit, on_bytes)
    found = 0
    try:
        with _selected_directory(path.parent) as parent, _file(parent, path.name) as (file, _):
            with _zimdump(binary, file, "list", "--details") as listing:
                for title, index, kind, size in _entries(listing):
                    if (titles is not None and title not in wanted) or (title_prefix and not title.startswith(title_prefix)):
                        continue
                    if found >= MAX_ARTICLES or size > budget.allowance():
                        raise _limit()
                    # On macOS /dev/fd shares the passed file's offset. Each
                    # reader needs its own open description of the pinned archive.
                    with (_file(parent, path.name, same_as=file) as (article_file, _),
                          _zimdump(binary, article_file, "show", f"--idx={index}") as article):
                        data = budget.read(article.stdout, size)
                        _success(article)
                    if len(data) != size:
                        raise _invalid("An article differs from the size zimdump reported.")
                    found += 1
                    yield budget.document(f"{path.name}/{title} [entry {index}]", extract(data, kind), f"zim-{kind}")
                    wanted.discard(title)
                    if found == article_count or (titles is not None and not wanted):
                        break
        if wanted or not found:
            raise _invalid("The archive does not contain the requested article titles or prefix.")
    except (OSError, Unreadable, UnicodeError) as error:
        raise _invalid(f"Could not read the selected ZIM archive ({type(error).__name__}).") from None
