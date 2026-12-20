"""Outpost's on-disk formats, independent of a running Outpost installation."""

import json
import os
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from modellab.datasets import outpost
from modellab.errors import LabError


def put(root, path, data):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data if isinstance(data, bytes) else data.encode())


def tree(root):
    return {path.relative_to(root): (path.lstat().st_mtime_ns, path.lstat().st_size)
            for path in [root, *root.rglob("*")]}


def cache(identifier, text):
    return json.dumps({"version": 1, "documentId": identifier,
                       "sections": [{"heading": "Introduction", "text": text}]})


def notes_zip(entries):
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for name, text in entries:
            archive.writestr(name, text)
    return data.getvalue()


def test_outpost_only_reads_real_content_paths_without_writes(tmp_path):
    root = tmp_path / "outpost"
    put(root, "outpost.db", b"Should never be opened")
    put(root, "library/documents/a/saved.md", "---\nsource: https://example.org\n---\nSaved page")
    put(root, "library/collections/books/guide/introduction.html", "<p>Hello</p><script>no</script>")
    put(root, "extracted/a.json", cache("a", "Duplicate cache"))
    put(root, "extracted/b.json", cache("b", "Words from an offline book"))
    put(root, "extracted/b.ocr.json", "Partial OCR")
    put(root, "backups/old.md", "Old version")
    put(root, "exports/outpost-notes.zip", notes_zip([
        ("Home.md", "# Home"), ("Home/Child.md", "# Child"), ("_attachments/file.md", "Attachment"),
    ]))
    put(tmp_path, "outside/secret.txt", "outside")
    (root / "library/documents/x").symlink_to(tmp_path / "outside")
    (root / "library/documents/a/secret.txt").symlink_to(tmp_path / "outside/secret.txt")
    before = tree(root)
    documents = list(outpost.read_outpost(root, notes_export="exports/outpost-notes.zip"))
    assert tree(root) == before
    assert {text for _, text, _ in documents} == {
        "---\nsource: https://example.org\n---\nSaved page", "Hello", "Introduction\n\nWords from an offline book",
        "# Home", "# Child",
    }
    assert all(not name.startswith("/") for name, _, _ in documents)
    assert "# Child" not in [text for _, text, _ in outpost.read_outpost(root)]


def test_single_page_and_unpacked_notes(tmp_path):
    put(tmp_path, "pages/_attachments/drop.md", "drop")
    put(tmp_path, "pages/Home.md", "# Home\n\nWords")
    assert [row[1] for row in outpost.read_outpost(tmp_path, notes_export="pages")] == ["# Home\n\nWords"]
    assert [row[1] for row in outpost.read_outpost(tmp_path, notes_export="pages/Home.md")] == ["# Home\n\nWords"]


@pytest.mark.parametrize("name", ["../secret.md", "/secret.md", "folder/../secret.md", "C:\\secrets.md"])
def test_refuse_note_path_escape(tmp_path, name):
    with pytest.raises(LabError):
        list(outpost.read_outpost(tmp_path, notes_export=name))


def test_refuse_invalid_archive_and_bound_all_input(tmp_path):
    put(tmp_path, "notes.zip", notes_zip([("../secret.md", "outside")]))
    with pytest.raises(LabError):
        list(outpost.read_outpost(tmp_path, notes_export="notes.zip"))
    put(tmp_path, "library/documents/a/one.txt", "12345")
    put(tmp_path, "library/documents/b/two.txt", "67890")
    charges = []
    with pytest.raises(LabError, match="limit"):
        list(outpost.read_outpost(tmp_path, byte_limit=9, on_bytes=charges.append))
    assert sum(charges) <= 9


def test_refuse_special_file_and_symlink_as_selected_notes(tmp_path):
    os.mkfifo(tmp_path / "pipe.md")
    (tmp_path / "link.md").symlink_to(tmp_path / "pipe.md")
    for name in ("pipe.md", "link.md"):
        with pytest.raises(LabError):
            list(outpost.read_outpost(tmp_path, notes_export=name))


@pytest.fixture
def zim(tmp_path, monkeypatch):
    archive = tmp_path / "small.zim"
    archive.write_bytes(b"local fixture")
    executable = tmp_path / "zimdump"
    executable.write_text("""#!/usr/bin/python3
import os, pathlib, sys
command, option, separator, archive = sys.argv[1:]
assert separator == '--'
# Opening /dev/fd/N shares the file offset on macOS. Exercise that on Linux too.
with os.fdopen(os.dup(int(pathlib.Path(archive).name)), 'rb') as source:
    assert source.read() == b'local fixture'
items = [(1, 'Picture', 'image/png', b'bad'), (2, 'Alpha', 'text/html', b'<p>First</p>'),
         (3, 'Beta', 'text/plain', b'Second'), (4, 'Alphabet', 'text/html', b'<p>Third</p>'),
         # Joined with a zero-width non-joiner (Persian) and zero-width joiners (an emoji family).
         (5, 'Mi\\u200cKhaham \\u0645\\u06cc\\u200c\\u062e\\u0648\\u0627\\u0647\\u0645', 'text/plain', b'Persian'),
         (6, 'Family \\U0001f468\\u200d\\U0001f469\\u200d\\U0001f467', 'text/plain', b'Emoji')]
sys.stdout.reconfigure(encoding='utf-8')
if command == 'list' and option == '--details':
    for idx, title, mime, data in items:
        print(f'path: folder/{idx}\\n* title:          {title}\\n* idx:            {idx}\\n* type:           item')
        print(f'* mime-type:      {mime}\\n* item size:      {len(data)}')
elif command == 'show':
    sys.stdout.buffer.write(next(data for idx, _, _, data in items if option == f'--idx={idx}'))
else:
    sys.exit(1)
""")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    return archive


@pytest.mark.parametrize(("selection", "expected"), [
    ({"article_count": 1}, ["First"]),
    ({"title_prefix": "Alph"}, ["First", "Third"]),
    ({"titles": ["Beta"]}, ["Second"]),
    # lab-5dj: titles with U+200C and U+200D can be chosen, by title and by prefix.
    ({"titles": ["Family \U0001f468‍\U0001f469‍\U0001f467", "Mi‌Khaham می‌خواهم"]},
     ["Persian", "Emoji"]),
    ({"title_prefix": "Mi‌K"}, ["Persian"]),
])
def test_local_zim_selects_by_actual_title_and_reads_article_bytes_only(zim, selection, expected):
    before = tree(zim.parent)
    assert [row[1] for row in outpost.read_zim(zim, **selection)] == expected
    assert tree(zim.parent) == before


def test_zim_choice_and_resource_bounds(zim):
    for selection in ({}, {"article_count": 0}, {"titles": []}, {"title_prefix": ""},
                      {"article_count": 2, "titles": ["Alpha"]}, {"article_count": 2001}):
        with pytest.raises(LabError):
            list(outpost.read_zim(zim, **selection))
    with pytest.raises(LabError, match="limit"):
        list(outpost.read_zim(zim, article_count=2, byte_limit=4))
    with pytest.raises(LabError):
        list(outpost.read_zim(zim, titles=["No such page"]))


def test_article_reader_requires_the_archive_held_by_the_listing(tmp_path):
    for name in ("selected.zim", "other.zim"):
        (tmp_path / name).write_bytes(b"same bytes")
    with (outpost._selected_directory(tmp_path) as parent,
          outpost._file(parent, "selected.zim") as (selected, _)):
        with pytest.raises(LabError, match="selected archive changed"):
            with outpost._file(parent, "other.zim", same_as=selected):
                pytest.fail("A different archive was handed to the article reader")


def test_missing_zim_tool_explains_install_without_connecting(zim, monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(LabError) as error:
        list(outpost.read_zim(zim, article_count=1))
    assert "zim-tools" in error.value.hint


def test_a_cached_book_is_read_without_opening_its_large_original(tmp_path):
    book = tmp_path / "library/documents/book/field-guide.pdf"
    book.parent.mkdir(parents=True)
    with book.open("wb") as file:
        file.truncate(outpost.MAX_BYTES + 1)
    put(tmp_path, "extracted/book.json", cache("book", "Outpost OCR"))
    result = list(outpost.read_outpost(tmp_path))
    assert result == [("library/documents/book/field-guide.pdf", "Introduction\n\nOutpost OCR", "pdf")]


def test_hard_link_in_notes_and_intermediate_link_at_root_are_refused(tmp_path):
    put(tmp_path, "elsewhere/source/pages/home.md", "private")
    chosen = tmp_path / "chosen"
    chosen.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(LabError):
        list(outpost.read_outpost(chosen / "source", notes_export="pages"))
    os.link(tmp_path / "elsewhere/source/pages/home.md", tmp_path / "linked.md")
    with pytest.raises(LabError):
        list(outpost.read_outpost(tmp_path, notes_export="linked.md"))


def test_only_top_level_extracted_json_is_inspected(tmp_path, monkeypatch):
    put(tmp_path, "extracted/deep/unknown/a.json", cache("a", "unrelated"))
    monkeypatch.setattr(outpost, "MAX_ENTRIES", 1)
    assert list(outpost.read_outpost(tmp_path)) == []


def test_malformed_zim_sizes_and_overlong_listing_are_refused(zim, monkeypatch):
    helper = zim.parent / "zimdump"
    helper.write_text(helper.read_text().replace("{len(data)}", "{1}"))
    with pytest.raises(LabError):
        list(outpost.read_zim(zim, article_count=1))
    monkeypatch.setattr(outpost, "MAX_LISTING", 10)
    with pytest.raises(LabError, match="limit"):
        list(outpost.read_zim(zim, article_count=1))


def catalogue_fixture(root):
    put(root, "library/.outpost-location.json", json.dumps({"id": "internal", "name": "Internal", "createdAt": 1700000000}))
    chapter = "collections/books/guide/01.md"
    book = "collections/files/reference.epub"
    put(root, "library/" + chapter, "# A chapter")
    put(root, "library/" + book, b"")
    with (root / "library" / book).open("wb") as file:
        file.truncate(outpost.MAX_BYTES + 1)
    # Both are imported in place. Outpost keys its cache by document ID.
    put(root, "extracted/id-book.json", cache("id-book", "Cached book"))
    put(root, "extracted/id-chapter.json", cache("id-chapter", "Cached version of chapter"))
    with closing(sqlite3.connect(root / "outpost.db")) as db, db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("CREATE TABLE documents(id TEXT PRIMARY KEY, location_id TEXT NOT NULL, rel_path TEXT NOT NULL)")
        db.executemany("INSERT INTO documents VALUES (?, ?, ?)", [
            ("id-chapter", "internal", chapter), ("id-book", "internal", book), ("other-location", "external", chapter),
        ])
    return chapter, book


def test_catalogue_documents_map_to_cached_text_once_without_writing(tmp_path):
    root, staging = tmp_path / "Data", tmp_path / "work"
    staging.mkdir()
    chapter, book = catalogue_fixture(root)
    before = tree(root)
    assert list(outpost.read_outpost(root, work_dir=staging)) == [
        ("library/" + chapter, "# A chapter", "md"),
        ("library/" + book, "Introduction\n\nCached book", "epub"),
    ]
    assert tree(root) == before
    assert list(staging.iterdir()) == []


def test_catalogue_records_are_never_used_to_open_arbitrary_names(tmp_path):
    root = tmp_path / "Data"
    _, book = catalogue_fixture(root)
    with closing(sqlite3.connect(root / "outpost.db")) as db, db:
        db.execute("UPDATE documents SET id=? WHERE rel_path=?", ("../../outside", book))
    before = tree(root)
    with pytest.raises(LabError, match="invalid or ambiguous"):
        list(outpost.read_outpost(root))
    assert tree(root) == before


def test_catalogue_needs_a_quiescent_snapshot(tmp_path):
    root = tmp_path / "Data"
    catalogue_fixture(root)
    put(root, "outpost.db-wal", b"uncheckpointed")
    before = tree(root)
    with pytest.raises(LabError) as error:
        list(outpost.read_outpost(root))
    assert "Outpost" in error.value.hint and "close" in error.value.hint.lower()
    assert tree(root) == before


def test_distinct_zim_paths_with_the_same_title_keep_their_provenance(zim):
    helper = zim.parent / "zimdump"
    helper.write_text(helper.read_text().replace("'Beta'", "'Alpha'"))
    rows = list(outpost.read_zim(zim, article_count=2))
    assert [row[1] for row in rows] == ["First", "Second"]
    assert rows[0][0] != rows[1][0]
    assert "Alpha" in rows[0][0] and "Alpha" in rows[1][0]



def test_mixed_build_counts_each_collection_document_once_under_its_own_source(lab, tmp_path):
    from test_datasets import wait_built

    root = tmp_path / "Outpost"
    chapter, book = catalogue_fixture(root)
    before = tree(root)
    response = lab.client.post("/api/datasets", json={"name": "Mixed", "sources": [
        {"type": "text", "title": "Pasted", "text": "Another source"},
        {"type": "outpost", "path": str(root)},
    ]})
    response.raise_for_status()
    result = wait_built(lab, response.json()["id"])
    assert result.status == "ready", result.error
    assert [(row["path"], row["source"]) for row in result.files] == [
        ("Pasted", 0), ("library/" + chapter, 1), ("library/" + book, 1),
    ]
    assert tree(root) == before


def test_an_untrusted_catalogue_cannot_supply_a_view_in_place_of_documents(tmp_path):
    root = tmp_path / "Data"
    catalogue_fixture(root)
    with closing(sqlite3.connect(root / "outpost.db")) as db, db:
        db.executescript("""
            ALTER TABLE documents RENAME TO original;
            CREATE VIEW documents AS SELECT rel_path, id, location_id FROM original;
        """)
    before = tree(root)
    with pytest.raises(LabError, match="ordinary documents table"):
        list(outpost.read_outpost(root))
    assert tree(root) == before


@pytest.mark.parametrize("cache_state", ["empty", "ocr-only", "covered"])
def test_library_reads_without_inspecting_a_live_catalogue_when_cache_ids_are_accounted_for(tmp_path, cache_state):
    root = tmp_path / "Data"
    put(root, "library/.outpost-location.json", json.dumps({"id": "internal"}))
    put(root, "library/collections/books/guide/chapter.md", "Chapter")
    (root / "extracted").mkdir()
    expected = ["Chapter"]
    if cache_state == "ocr-only":
        put(root, "extracted/partial.ocr.json", "incomplete")
    if cache_state == "covered":
        put(root, "library/documents/page/page.md", "Original page")
        put(root, "extracted/page.json", cache("page", "Cached page"))
        expected.insert(0, "Original page")
    with closing(sqlite3.connect(root / "outpost.db")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE documents(id TEXT, location_id TEXT, rel_path TEXT)")
        assert (root / "outpost.db-wal").stat().st_size > 0
        before = tree(root)
        assert [text for _, text, _ in outpost.read_outpost(root)] == expected
        assert tree(root) == before
