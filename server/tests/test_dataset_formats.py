"""Read small, in-memory documents through the same dispatch used by the build child."""

from io import BytesIO
import json
import random
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from modellab.datasets.extract import Unreadable, extract, find_files, kind_for_name


W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
OD = 'urn:oasis:names:tc:opendocument:xmlns:'


def archive(parts):
    stream = BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as package:
        for name, contents in parts.items():
            package.writestr(name, contents)
    return stream.getvalue()


def epub(chapter='two.xhtml'):
    return archive({
        'META-INF/container.xml': '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="Book/book.opf"/></rootfiles></container>',
        'Book/book.opf': '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
            f'<item id="b" href="{chapter}" media-type="application/xhtml+xml"/>'
            '<item id="a" href="../front%20matter.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="a"/><itemref idref="b"/></spine></package>',
        'Book/two.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>hidden</title></head>'
            '<body><p>A <em>second</em> chapter.</p><script>hidden</script>'
            '<svg xmlns="http://www.w3.org/2000/svg"><script>hidden</script></svg></body></html>',
        'front matter.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<h1>Licence</h1><p>You may share.</p></body></html>',
        'unused.xhtml': '<html><body>This is outside the spine.</body></html>',
    })


def test_epub_follows_the_spine_and_keeps_licence_and_paragraphs():
    assert extract(epub(), 'epub') == 'Licence\n\nYou may share.\n\nA second chapter.'


@pytest.mark.parametrize('href', ['../../outside.xhtml', 'https://example.org/page.xhtml', 'file:///document', '/absolute'])
def test_epub_refuses_references_outside_the_archive(href):
    with pytest.raises(Unreadable, match='reference'):
        extract(epub(href), 'epub')


def test_docx_preserves_paragraphs_and_runs_but_omits_field_instructions():
    document = f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>Chapter</w:t></w:r></w:p>' \
        '<w:p><w:r><w:t xml:space="preserve">Hello </w:t></w:r><w:r><w:t>there.</w:t>' \
        '<w:instrText>hidden</w:instrText></w:r></w:p></w:body></w:document>'
    assert extract(archive({'word/document.xml': document}), 'docx') == 'Chapter\n\nHello there.'


def test_odt_keeps_headings_paragraphs_and_explicit_spaces():
    document = f'<office:document-content xmlns:office="{OD}office:1.0" xmlns:text="{OD}text:1.0">' \
        '<office:body><office:text><text:h>A heading</text:h><text:p>My<text:s text:c="2"/>' \
        '<text:span>notes</text:span></text:p></office:text></office:body></office:document-content>'
    assert extract(archive({'content.xml': document}), 'odt') == 'A heading\n\nMy  notes'


def test_book_refuses_dtd_in_utf16_xml():
    document = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE document><document/>'.encode('utf-16')
    with pytest.raises(Unreadable, match='DTD'):
        extract(archive({'word/document.xml': document}), 'docx')


def test_book_refuses_high_expansion_even_for_an_unused_entry():
    data = archive({'word/document.xml': '<document/>', 'unused': b'A' * 100_000})
    with pytest.raises(Unreadable, match='ratio'):
        extract(data, 'docx')


@pytest.mark.parametrize(('data', 'kind', 'column', 'want'), [
    (b'name,note\r\nA,"Hello,\nworld!"\r\nB,Bye\r\n', 'csv', 'note', 'Hello,\nworld!\n\nBye'),
    (b'{"body":"One","id":0}\n{"body":"Two"}\n', 'jsonl', 'body', 'One\n\nTwo'),
])
def test_structured_documents_select_the_named_text(data, kind, column, want):
    assert extract(data, kind, text_column=column) == want


@pytest.mark.parametrize(('data', 'kind'), [
    (b'other\nhello', 'csv'), (b'text,text\na,b', 'csv'), (b'text\n"unfinished', 'csv'),
    (b'{"other":"hidden"}', 'jsonl'), (b'{"text":123}', 'jsonl'), (b'{"text":"\\ud801"}', 'jsonl'),
    (b'{"text":"hello"}\n{', 'jsonl'),
])
def test_invalid_structured_documents_are_refused_as_one_file(data, kind):
    with pytest.raises(Unreadable):
        extract(data, kind)


def test_folder_discovers_notes_books_and_structured_documents(tmp_path):
    for extension in ['org', 'rst', 'tex', 'epub', 'docx', 'odt', 'csv', 'jsonl']:
        (tmp_path / ('read.' + extension)).touch()
    assert {name: kind for name, _, kind in find_files(tmp_path, None)} == {
        'read.org': 'text', 'read.rst': 'text', 'read.tex': 'text', 'read.epub': 'epub',
        'read.docx': 'docx', 'read.odt': 'odt', 'read.csv': 'csv', 'read.jsonl': 'jsonl',
    }


@pytest.mark.parametrize('kind', ['epub', 'docx', 'odt', 'csv', 'jsonl', 'org', 'rst', 'tex'])
def test_bounded_random_binary_files_have_a_clean_skip_reason(kind):
    rng = random.Random(36)
    for size in range(1, 150, 5):
        junk = b'\x80' + rng.randbytes(size)
        with pytest.raises(Unreadable) as refused:
            extract(junk, kind_for_name('sample.' + kind))
        assert str(refused.value)


@pytest.mark.parametrize(('kind', 'member'), [
    ('epub', 'META-INF/container.xml'), ('epub', 'Book/book.opf'), ('epub', 'Book/two.xhtml'),
    ('docx', 'word/document.xml'), ('odt', 'content.xml'),
])
def test_bounded_random_malformed_xml_inside_valid_zip_members(kind, member):
    parts = {}
    if kind == 'epub':
        with ZipFile(BytesIO(epub())) as book:
            parts = {name: book.read(name) for name in book.namelist()}
    rng = random.Random(36)
    for size in range(1, 150, 5):
        # An unclosed element with variable character data, then invalid bytes.
        for content in (b'<document>' + rng.randbytes(size).hex().encode(), rng.randbytes(size) + b'\x00'):
            with pytest.raises(Unreadable) as refused:
                extract(archive({**parts, member: content}), kind)
            assert str(refused.value)


@pytest.mark.parametrize('kind', ['csv', 'jsonl'])
def test_bounded_random_structured_records_reject_damage_after_valid_rows(kind):
    rng = random.Random(36)
    for size in range(1, 150, 5):
        # Vary the content (including quotes, escaped newlines, punctuation and Unicode)
        # and the number of completed rows before an unfinished final cell or object.
        count = rng.randint(1, 3)
        value = 'entry ' + ''.join(rng.choices('abr ,;"\\\n\t冬', k=size))
        if kind == 'csv':
            cell = '"' + value.replace('"', '""') + '"'
            complete = 'text\n' + (cell + '\n') * count
            damaged = complete + '"unfinished ' + value.replace('"', '""')
        else:
            record = json.dumps({'text': value}, ensure_ascii=False)
            complete = (record + '\n') * count
            damaged = complete + record[:-1]
        assert extract(complete.encode(), kind) == '\n\n'.join([value] * count)
        with pytest.raises(Unreadable) as refused:
            extract(damaged.encode(), kind)
        assert str(refused.value)


def test_folder_ignores_links_outside_the_selected_root_and_special_files(tmp_path):
    import os

    folder = tmp_path / 'books'
    folder.mkdir()
    (folder / 'real.txt').write_text('yes')
    (tmp_path / 'private.txt').write_text('outside')
    (folder / 'outside.txt').symlink_to(tmp_path / 'private.txt')
    (folder / 'broken.txt').symlink_to(tmp_path / 'absent.txt')
    os.mkfifo(folder / 'pipe.txt')
    assert [name for name, _, _ in find_files(folder, None)] == ['real.txt']


@pytest.mark.parametrize(('limit', 'value', 'reason'), [
    ('MAX_ENTRIES', 1, 'entry count'),
    ('MAX_MEMBER', 64, 'size limit'),
    ('MAX_EXPANDED', 200, 'size limit'),
    ('MAX_DEPTH', 2, 'nesting'),
    ('MAX_ELEMENTS', 3, 'element count'),
    ('MAX_OUTPUT', 9, 'text exceeds'),
])
def test_small_book_limits_are_enforced_when_reading(limit, value, reason, monkeypatch):
    from modellab.datasets import formats

    monkeypatch.setattr(formats, limit, value)
    with pytest.raises(Unreadable, match=reason):
        extract(epub(), 'epub')


def test_oversized_xml_tokens_and_namespace_names_are_refused(monkeypatch):
    from modellab.datasets import formats

    monkeypatch.setattr(formats, 'MAX_XML_TOKEN', 256, raising=False)
    monkeypatch.setattr(formats, '_CHUNK', 128)
    for xml in ['<doc label="' + ('a' * 1000) + '"/>', '<doc xmlns="urn:' + ('a' * 3000) + '"/>']:
        with pytest.raises(Unreadable, match='XML.*limit'):
            extract(archive({'word/document.xml': xml}), 'docx')


def test_table_record_size_includes_all_lines_of_a_quoted_csv_field(monkeypatch):
    from modellab.datasets import formats

    monkeypatch.setattr(formats, 'MAX_RECORD', 16)
    with pytest.raises(Unreadable, match='size limit'):
        extract(b'text\n"seven77\nseven77\nseven77"', 'csv')


@pytest.mark.parametrize('extension', ['org', 'rst', 'tex'])
def test_plain_notes_preserve_markup_and_blank_lines(extension, tmp_path):
    raw = b'Title\r\n=====\r\n\r\nContents.\r\n'
    (tmp_path / ('source.' + extension)).write_bytes(raw)
    (entry,) = find_files(tmp_path, None)
    assert extract(entry[1].read_bytes(), entry[2]) == raw.decode('ascii')


def test_ratio_is_checked_while_inflating_even_if_the_whole_entry_has_a_low_ratio(monkeypatch):
    from modellab.datasets import formats

    monkeypatch.setattr(formats, '_CHUNK', 128)
    monkeypatch.setattr(formats, 'MAX_RATIO', 8)
    contents = bytes(4096) + random.Random(36).randbytes(8192)
    with formats.checked_archive(archive({'notes.txt': contents})) as package:
        info = package.getinfo('notes.txt')
        assert info.file_size < 2 * info.compress_size
        with pytest.raises(Unreadable, match='ratio'):
            list(formats.member_chunks(package, info))


def test_spine_repeats_count_against_the_actual_expanded_byte_limit(monkeypatch):
    from modellab.datasets import formats

    with ZipFile(BytesIO(epub())) as package:
        parts = {name: package.read(name) for name in package.namelist()}
    parts['Book/book.opf'] = parts['Book/book.opf'].replace(b'</spine>', b'<itemref idref="b"/>' * 5 + b'</spine>')
    monkeypatch.setattr(formats, 'MAX_EXPANDED', sum(map(len, parts.values())))
    with pytest.raises(Unreadable, match='reading limit'):
        extract(archive(parts), 'epub')


def test_epub_and_uploaded_csv_build_with_the_selected_column(lab, tmp_path):
    from test_datasets import post_sources, upload, wait_built

    folder = tmp_path / 'documents'
    folder.mkdir()
    (folder / 'book.epub').write_bytes(epub())
    table = upload(lab, 'notes.csv', b'id,body\n1,Keep this field.')
    result = post_sources(lab, [{'type': 'folder', 'path': str(folder)},
                                {'type': 'upload', 'id': table['id'], 'text_column': 'body'}])
    assert result.status_code == 200, result.text
    assert result.json()['status'] == 'building'
    finished = wait_built(lab, result.json()['id'])
    assert finished.status == 'ready', finished.error
    assert finished.preview == 'Licence\n\nYou may share.\n\nA second chapter.\n\nKeep this field.'


def test_repeated_spine_members_are_subject_to_the_read_entry_limit(monkeypatch):
    from modellab.datasets import formats

    with ZipFile(BytesIO(epub())) as package:
        parts = {name: package.read(name) for name in package.namelist()}
    parts['Book/book.opf'] = parts['Book/book.opf'].replace(b'</spine>', b'<itemref idref="b"/>' * 2 + b'</spine>')
    monkeypatch.setattr(formats, 'MAX_ENTRIES', len(parts))
    with pytest.raises(Unreadable, match='entry count'):
        extract(archive(parts), 'epub')


@pytest.mark.parametrize('changed', ['size', 'count'])
def test_inconsistent_zip_directory_signals_a_clean_refusal(changed):
    import struct
    from modellab.datasets import formats

    data = bytearray(archive({'note': 'Hello'}))
    if changed == 'size':
        directory = data.index(b'PK\x01\x02')
        struct.pack_into('<I', data, directory + 24, 4)
    else:
        trailer = data.rindex(b'PK\x05\x06')
        struct.pack_into('<2H', data, trailer + 8, 0, 0)
    with pytest.raises(Unreadable, match='size|count'):
        with formats.checked_archive(bytes(data)) as package:
            b''.join(formats.member_chunks(package, package.getinfo('note')))


def test_out_of_range_member_offset_is_rejected_before_any_read():
    import struct
    from modellab.datasets import formats

    data = bytearray(archive({'note': 'Hello'}))
    directory = data.index(b'PK\x01\x02')
    struct.pack_into('<I', data, directory + 42, 123456)
    with pytest.raises(Unreadable, match='outside'):
        with formats.checked_archive(bytes(data)):
            pass
