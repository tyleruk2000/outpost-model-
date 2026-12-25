"""Read the text members of book archives and the chosen column of local tables.

Archive names are looked up in memory. XML is fed to Expat in bounded pieces,
without a document tree, a DTD or an external resource resolver.
"""

import csv
import json
import posixpath
import re
import stat
import struct
import zlib
from contextlib import contextmanager
from io import BytesIO, StringIO
from urllib.parse import unquote, urlsplit
from xml.parsers import expat
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from modellab.datasets.extract import Unreadable, decode_text
from modellab.text_limits import PASTED_TEXT

MAX_INPUT = PASTED_TEXT.bytes  # the upload limit (`limits.UPLOAD_FILE_BYTES`), also enforced for direct calls
MAX_ENTRIES = 2048
MAX_DIRECTORY = 1024**2
MAX_MEMBER = 16 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_RATIO = 200
MAX_ELEMENTS = 250_000
MAX_DEPTH = 96
MAX_XML_TOKEN = 256 * 1024  # bound the buffer Expat keeps for unfinished tags
MAX_OUTPUT = 16 * 1024**2  # characters, including separators and ODT's counted spaces
MAX_RECORD = 256 * 1024  # characters of CSV/JSON input before decoding one record
_CHUNK = 64 * 1024

_OD = 'urn:oasis:names:tc:opendocument:xmlns:'
_OFFICE = _OD + 'office:1.0}'
_TEXT = _OD + 'text:1.0}'
_WORD = ('http://schemas.openxmlformats.org/wordprocessingml/2006/main}',
         'http://purl.oclc.org/ooxml/wordprocessingml/main}')
_CONTAINER = 'urn:oasis:names:tc:opendocument:xmlns:container}'
_OPF = 'http://www.idpf.org/2007/opf}'
_XHTML = 'http://www.w3.org/1999/xhtml}'


def _check_directory(data):
    # ZipFile allocates one ZipInfo per actual directory record. Bound that work
    # before opening it, including when the stated count is smaller than the directory.
    at = data.rfind(b'PK\x05\x06', max(0, len(data) - 65557))
    if at < 0 or at + 22 > len(data):
        raise Unreadable('The ZIP directory is missing.')
    disk, start_disk, on_disk, entries, size, start, comment = struct.unpack_from('<4H2IH', data, at + 4)
    if disk or start_disk or on_disk != entries or start + size != at or at + 22 + comment != len(data):
        raise Unreadable('The ZIP directory is damaged or unsupported.')
    if at >= 20 and data[at - 20:at - 16] == b'PK\x06\x07':
        raise Unreadable('ZIP64 book archives are unsupported.')
    if entries > MAX_ENTRIES or size > MAX_DIRECTORY:
        raise Unreadable('The ZIP directory exceeds the size or entry count limit.')
    offset = start
    for _ in range(entries):
        if offset + 46 > at or data[offset:offset + 4] != b'PK\x01\x02':
            raise Unreadable('The ZIP directory is damaged.')
        offset += 46 + sum(struct.unpack_from('<3H', data, offset + 28))
    if offset != at:
        raise Unreadable('The ZIP directory has an inconsistent entry count.')


def _forbid_dtd(*_):
    raise Unreadable('XML with a DTD or an entity declaration cannot be read.')


def _check_members(archive):
    declared = 0
    names = set()
    offsets = set()
    for info in archive.infolist():
        name = info.orig_filename
        if (name != info.filename or name in names or '\\' in name or '\0' in name or ':' in name
                or any(part in {'', '.', '..'} for part in name.removesuffix('/').split('/'))):
            raise Unreadable('The ZIP contains an unsafe or duplicate entry name.')
        if info.header_offset + 30 + info.compress_size > archive.start_dir:
            raise Unreadable('A ZIP member points outside the data area.')
        if info.header_offset in offsets:
            raise Unreadable('The ZIP directory contains overlapping entries.')
        offsets.add(info.header_offset)
        names.add(name)
        mode = stat.S_IFMT(info.external_attr >> 16)
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise Unreadable('The ZIP contains a link or another special entry.')
        if info.flag_bits & 1 or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise Unreadable('The ZIP uses encryption or an unsupported compression method.')
        declared += info.file_size
        if info.file_size > MAX_MEMBER or declared > MAX_EXPANDED:
            raise Unreadable('The expanded ZIP exceeds the size limit.')
        if info.file_size > MAX_RATIO * info.compress_size:
            raise Unreadable('The ZIP compression ratio exceeds the limit.')


class _Archive(ZipFile):
    """ZIP directory plus the shared reading budget for every use of its members."""

    def __init__(self, data):
        super().__init__(BytesIO(data))
        self.members_read = 0
        self.bytes_expanded = 0


@contextmanager
def checked_archive(data: bytes):
    """Open a bounded, read-only ZIP with safe names and supported compression methods."""
    if len(data) > MAX_INPUT:
        raise Unreadable('The ZIP exceeds the input size limit.')
    _check_directory(data)
    try:
        with _Archive(data) as archive:
            _check_members(archive)
            yield archive
    except (BadZipFile, UnicodeError, NotImplementedError, OSError, EOFError, struct.error, zlib.error):
        raise Unreadable('The ZIP package is damaged or unsupported.') from None


def _expanded_chunks(compressed, method):
    """Yield (plain bytes, compressed bytes consumed so far), bounded on both sides."""
    if method == ZIP_STORED:
        for start in range(0, len(compressed), _CHUNK):
            piece = bytes(compressed[start:start + _CHUNK])
            yield piece, start + len(piece)
        return

    decoder = zlib.decompressobj(-zlib.MAX_WBITS)  # ZIP members use raw deflate
    supplied = 0
    while not decoder.eof:
        block = decoder.unconsumed_tail
        if not block and supplied < len(compressed):
            block = compressed[supplied:supplied + _CHUNK]
            supplied += len(block)
        piece = decoder.decompress(block, _CHUNK)
        tail = decoder.unused_data if decoder.eof else decoder.unconsumed_tail
        if piece:
            yield piece, supplied - len(tail)
        elif not block and not decoder.eof:
            raise Unreadable('The compressed ZIP entry ends before its stream is complete.')
    if supplied - len(decoder.unused_data) != len(compressed):
        raise Unreadable('The compressed ZIP entry differs from its stated size.')


def member_chunks(archive, info):
    """Inflate a validated entry while enforcing actual size, ratio and checksum."""
    # ZipFile.open checks the local name, flags and member boundaries. ZipExtFile
    # itself stops at the advertised output length and hides how much input zlib
    # consumed, so inflate just the verified slice with an explicit output ceiling.
    archive.members_read += 1
    if archive.members_read > MAX_ENTRIES:
        raise Unreadable('The ZIP entry count exceeds the reading limit.')
    with archive.open(info):
        contents = archive.fp.getbuffer()
        filename, extra = struct.unpack_from('<2H', contents, info.header_offset + 26)
        start = info.header_offset + 30 + filename + extra
        compressed = contents[start:start + info.compress_size]
    expanded = checksum = 0
    for piece, consumed in _expanded_chunks(compressed, info.compress_type):
        expanded += len(piece)
        archive.bytes_expanded += len(piece)
        if archive.bytes_expanded > MAX_EXPANDED:
            raise Unreadable('The expanded ZIP exceeds the reading limit.')
        if expanded > min(MAX_MEMBER, info.file_size):
            raise Unreadable('An expanded ZIP entry exceeds its size limit.')
        if expanded > consumed * MAX_RATIO:
            raise Unreadable('The ZIP compression ratio exceeds the limit during reading.')
        checksum = zlib.crc32(piece, checksum)
        yield piece
    if expanded != info.file_size or checksum != info.CRC:
        raise Unreadable('An expanded ZIP entry differs from its stated size or checksum.')


class _Book:
    def __init__(self, archive):
        self.archive = archive
        self.elements = 0

    def xml(self, name):
        """Yield SAX events for one member, counting actual bytes and work across the book."""
        try:
            info = self.archive.getinfo(name)
        except KeyError:
            raise Unreadable('The book is missing a document listed in its package.') from None
        parser = expat.ParserCreate(namespace_separator='}')
        parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = parser.ExternalEntityRefHandler = _forbid_dtd
        def namespace(prefix, uri):
            # Expanded names repeat the namespace URI for every prefixed name.
            if len(uri or '') > 1024 or len(prefix or '') > 256:
                raise Unreadable('An XML namespace exceeds the name limit.')

        parser.StartNamespaceDeclHandler = namespace
        depth = 0
        fed = 0
        events = []

        def start(tag, attrs):
            nonlocal depth
            self.elements += 1
            depth += 1
            if self.elements > MAX_ELEMENTS or depth > MAX_DEPTH:
                raise Unreadable('The XML element count or nesting exceeds the limit.')
            events.append(('start', tag, attrs))

        def end(tag):
            nonlocal depth
            depth -= 1
            events.append(('end', tag, None))

        parser.StartElementHandler = start
        parser.EndElementHandler = end
        parser.CharacterDataHandler = lambda value: events.append(('text', '', value))
        for block in member_chunks(self.archive, info):
            fed += len(block)
            parser.Parse(block, False)
            if fed - parser.CurrentByteIndex > MAX_XML_TOKEN:
                raise Unreadable('An unfinished XML token exceeds the size limit.')
            yield from events
            events.clear()
        parser.Parse(b'', True)
        yield from events


class _Output:
    def __init__(self):
        self.stream = StringIO()
        self.pending = False

    def add(self, text):
        if not text:
            return
        separator = '\n\n' if self.pending and self.stream.tell() else ''
        if self.stream.tell() + len(separator) + len(text) > MAX_OUTPUT:
            raise Unreadable('The extracted text exceeds the size limit.')
        self.stream.write(separator)
        self.stream.write(text)
        self.pending = False

    def paragraph(self):
        self.pending = True

    def result(self):
        text = self.stream.getvalue()
        if not text.strip():
            raise Unreadable('The document contains no readable text.')
        return text


def _word(events, out):
    stack = []
    for event, name, value in events:
        if event == 'text':
            if stack and stack[-1] == 't' and 'p' in stack and 'body' in stack:
                out.add(value)
            continue
        tag = name.split('}', 1)[-1] if name.startswith(_WORD) else None
        if event == 'start':
            stack.append(tag)
            if 'p' in stack and 'body' in stack:
                if tag == 'tab':
                    out.add('\t')
                elif tag in {'br', 'cr'}:
                    out.add('\n')
        else:
            if tag == 'p':
                out.paragraph()
            stack.pop()


def _odt(events, out):
    stack = []
    for event, name, value in events:
        if event == 'start':
            stack.append(name)
        in_paragraph = (_OFFICE + 'text' in stack and (_TEXT + 'p' in stack or _TEXT + 'h' in stack)
                        and _OFFICE + 'annotation' not in stack)
        if in_paragraph:
            if event == 'text':
                out.add(value)
            elif event == 'start':
                if name == _TEXT + 's':
                    count = int(value.get(_TEXT + 'c', '1'))
                    if not 1 <= count <= MAX_RECORD:
                        raise Unreadable('The ODT space count exceeds the limit.')
                    out.add(' ' * count)
                elif name == _TEXT + 'tab':
                    out.add('\t')
                elif name == _TEXT + 'line-break':
                    out.add('\n')
            elif name in {_TEXT + 'h', _TEXT + 'p'}:
                out.paragraph()
        if event == 'end':
            stack.pop()


def _reference(base, value):
    url = urlsplit(value)
    path = unquote(url.path, errors='strict')
    joined = posixpath.normpath(posixpath.join(base, path))
    if (not path or url.scheme or url.netloc or url.query or path.startswith('/') or '\\' in path or ':' in path
            or joined == '..' or joined.startswith('../') or any(ord(ch) < 32 for ch in value + path)):
        raise Unreadable('An EPUB document reference points outside its package or is malformed.')
    return joined


def _xhtml(events, out):
    from modellab.datasets.extract import _BLOCK_ELEMENTS, _SKIPPED_ELEMENTS

    stack = []
    have_word = space = False
    for event, name, value in events:
        if event == 'text':
            if 'body' not in stack or any(tag is None or tag in _SKIPPED_ELEMENTS for tag in stack):
                continue
            if 'pre' in stack:
                out.add(value)
                continue
            collapsed = re.sub(r'\s+', ' ', value)
            words = collapsed.strip(' ')
            if words:
                if have_word and (space or collapsed.startswith(' ')):
                    out.add(' ')
                out.add(words)
                have_word = True
            space = collapsed.endswith(' ')
            continue
        tag = name.removeprefix(_XHTML) if '}' not in name or name.startswith(_XHTML) else None
        if event == 'start':
            stack.append(tag)
        if tag in _BLOCK_ELEMENTS and 'body' in stack and not any(t is None or t in _SKIPPED_ELEMENTS for t in stack):
            out.paragraph()
            have_word = space = False
        if event == 'end':
            stack.pop()
    out.paragraph()


def _epub(book, out):
    rootfile = None
    for event, name, attrs in book.xml('META-INF/container.xml'):
        if event == 'start' and name == _CONTAINER + 'rootfile' and rootfile is None:
            rootfile = _reference('', attrs.get('full-path', ''))
    if rootfile is None:
        raise Unreadable('The EPUB has no package document.')
    manifest, spine = {}, []
    for event, name, attrs in book.xml(rootfile):
        if event != 'start':
            continue
        if name == _OPF + 'item':
            key = attrs.get('id')
            if not key or key in manifest or len(manifest) >= MAX_ENTRIES:
                raise Unreadable('The EPUB manifest is ambiguous or exceeds the entry limit.')
            manifest[key] = (attrs.get('media-type'), attrs.get('href', ''))
        elif name == _OPF + 'itemref':
            if len(spine) >= MAX_ENTRIES:
                raise Unreadable('The EPUB spine exceeds the entry limit.')
            spine.append(attrs.get('idref'))
    for key in spine:
        if key not in manifest:
            raise Unreadable('The EPUB spine refers to a missing manifest item.')
        media_type, href = manifest[key]
        if media_type in ('application/xhtml+xml', 'text/html'):
            chapter = _reference(posixpath.dirname(rootfile), href)
            _xhtml(book.xml(chapter), out)


def book_text(data: bytes, kind: str) -> str:
    """Read an EPUB in spine order, or the main document of a DOCX or ODT."""
    out = _Output()
    try:
        with checked_archive(data) as archive:
            book = _Book(archive)
            if kind == 'docx':
                _word(book.xml('word/document.xml'), out)
            elif kind == 'odt':
                _odt(book.xml('content.xml'), out)
            else:
                _epub(book, out)
    except (expat.ExpatError, ValueError, LookupError):
        raise Unreadable(f'The {kind.upper()} package or its XML is damaged or unsupported.') from None
    return out.result()


class _RecordLines:
    """csv.reader may request several physical lines for one quoted record."""
    def __init__(self, text):
        self.stream = StringIO(text, newline='')
        self.used = 0

    def __iter__(self):
        return self

    def __next__(self):
        line = self.stream.readline(MAX_RECORD - self.used + 1)
        if not line:
            raise StopIteration
        self.used += len(line)
        if self.used > MAX_RECORD:
            raise Unreadable('A table record exceeds the size limit.')
        return line


def _csv(lines, column):
    rows = csv.reader(lines, strict=True)
    header = next(rows, [])
    if header.count(column) != 1:
        raise Unreadable('The chosen CSV column is missing or appears more than once.')
    index = header.index(column)
    lines.used = 0
    for row in rows:
        lines.used = 0
        if not row:
            continue
        if len(row) != len(header):
            raise Unreadable('A CSV record has a different number of fields from its header.')
        yield row[index]


def _json_cell(row, column):
    """The chosen field of one JSON record as text ("" for null); `Unreadable` otherwise."""
    from modellab.datasets.hub_rows import flatten

    if not isinstance(row, dict) or column not in row:
        raise Unreadable('A JSON record has no chosen text field.')
    cell = row[column]
    if cell is None:
        return ''
    if isinstance(cell, str):
        text = cell
    elif isinstance(cell, list) and all(isinstance(x, str) for x in cell):
        text = flatten(cell, 'strings')
    elif isinstance(cell, list) and all(isinstance(x, dict) and isinstance(x.get('content'), str)
                                        and isinstance(x.get('role'), str) for x in cell):
        text = flatten(cell, 'chat')
    else:
        raise Unreadable('The chosen JSON field contains a value other than text.')
    if '\0' in text:
        raise Unreadable('The chosen JSON field contains a NUL character.')
    text.encode('utf-8')  # refusal for an unpaired surrogate in a JSON escape
    return text


def _jsonl(lines, column):
    for line in lines:
        lines.used = 0
        if not line.strip():
            continue
        yield _json_cell(json.loads(line), column)


def _json_records(lines, column):
    """A JSON file holding one array of records: the chosen field of each. The whole file
    is parsed at once (it is at most `MAX_INPUT` bytes, checked before decoding)."""
    rows = json.loads(lines.stream.getvalue())
    if not isinstance(rows, list):
        raise Unreadable('A JSON table must be one array of records, such as [{"text": "..."}].')
    for row in rows:
        yield _json_cell(row, column)


def _arrow_rule(kind):
    """How an Arrow column type is read as text (the rules of `hub_rows.describe_column`):
    "string", "strings", "chat", or None when it is not text."""
    import pyarrow.types as types

    if types.is_string(kind) or types.is_large_string(kind):
        return 'string'
    if types.is_list(kind) or types.is_large_list(kind):
        item = kind.value_type
        if types.is_string(item) or types.is_large_string(item):
            return 'strings'
        if types.is_struct(item):
            names = {item.field(i).name: item.field(i).type for i in range(item.num_fields)}
            if all(name in names and (types.is_string(names[name]) or types.is_large_string(names[name]))
                   for name in ('role', 'content')):
                return 'chat'
    return None


# [excerpt: parquet_table_reader]
def _parquet(data, column, out):
    """The chosen column of a Parquet file, a row at a time, into `out`.

    A Parquet file is columnar: its footer lists each row group and, inside it, each
    column's compressed and unpacked size. The footer is read first, so a file that is
    not Parquet, lacks the column, holds no text in it, or says one part unpacks to more
    than `MAX_EXPANDED` is refused before any row is decoded. Rows are then decoded a
    batch at a time, only the chosen column."""
    import pyarrow
    import pyarrow.parquet

    from modellab.datasets.hub_rows import chosen_chunks, flatten

    try:
        with pyarrow.parquet.ParquetFile(BytesIO(data)) as table:
            schema = table.schema_arrow
            if column not in schema.names:
                raise Unreadable(f'The Parquet file has no column {column!r}.')
            rule = _arrow_rule(schema.field(column).type)
            if rule is None:
                raise Unreadable(f'The Parquet column {column!r} is not text ({schema.field(column).type}).')
            metadata = table.metadata
            chunks = chosen_chunks(schema, {column}, metadata.num_columns)
            for group in range(metadata.num_row_groups):
                row_group = metadata.row_group(group)
                checked = range(row_group.num_columns) if chunks is None else chunks
                if max(row_group.column(index).total_uncompressed_size for index in checked) > MAX_EXPANDED:
                    raise Unreadable('A part of the Parquet file would unpack to more than the lab reads at a time.')
            for batch in table.iter_batches(batch_size=256, columns=[column]):
                for value in batch.column(0).to_pylist():
                    text = flatten(value, rule)
                    if text:
                        out.add(text)
                        out.paragraph()
    except (pyarrow.ArrowException, OSError, ValueError, IndexError):
        raise Unreadable('The Parquet file is damaged or is not a Parquet file.') from None
# [/excerpt: parquet_table_reader]


def table_text(data: bytes, kind: str, encoding: str, column: str) -> str:
    """Return the selected field of each row, with a blank line between non-empty cells."""
    if len(data) > MAX_INPUT:
        raise Unreadable('The table exceeds the input size limit.')
    if kind == 'parquet':
        out = _Output()
        _parquet(data, column, out)
        return out.result()
    lines = _RecordLines(decode_text(data, encoding).removeprefix('\ufeff'))
    out = _Output()
    try:
        reader = {'csv': _csv, 'jsonl': _jsonl, 'json': _json_records}[kind]
        for cell in reader(lines, column):
            if cell:
                out.add(cell)
                out.paragraph()
    except (csv.Error, ValueError, RecursionError):
        raise Unreadable(f'The {kind.upper()} contains a damaged or oversized record.') from None
    return out.result()
