"""The append-only journal a generation job writes after each model call (lab-asr.4, phase 2)."""

import json

import pytest

from modellab.distil import journal
from modellab.downloads.safefs import Folder


@pytest.fixture
def opener(tmp_path):
    (tmp_path / "set").mkdir()
    return lambda: Folder.at(tmp_path / "set")


def make(opener, **limits):
    return journal.Journal(opener, "journal.jsonl", max_bytes=limits.get("max_bytes", 10_000),
                           max_line_bytes=limits.get("max_line_bytes", 1_000))


def test_entries_are_read_back_in_the_order_they_were_written(opener, tmp_path):
    book = make(opener)
    assert book.entries() == [] and book.size() == 0
    book.append({"call": 1, "reply": "a"})
    book.append({"call": 2, "reply": "b"})
    assert [entry["call"] for entry in book.entries()] == [1, 2]
    raw = (tmp_path / "set" / "journal.jsonl").read_bytes()
    assert raw.count(b"\n") == 2 and raw.endswith(b"\n")
    assert book.size() == len(raw)


def test_a_line_a_crash_cut_short_is_not_read_and_the_next_entry_starts_a_new_line(opener, tmp_path):
    book = make(opener)
    book.append({"call": 1})
    path = tmp_path / "set" / "journal.jsonl"
    path.write_bytes(path.read_bytes() + b'{"call": 2, "rep')  # the lab stopped mid-write
    assert [entry["call"] for entry in book.entries()] == [1]
    book.append({"call": 3})
    assert [entry["call"] for entry in book.entries()] == [1, 3]
    assert book.unreadable() == 1


def test_an_entry_over_its_line_limit_is_refused_and_nothing_is_written(opener, tmp_path):
    book = make(opener, max_line_bytes=50)
    with pytest.raises(journal.EntryTooLarge):
        book.append({"reply": "x" * 100})
    assert not (tmp_path / "set" / "journal.jsonl").exists() or book.size() == 0


def test_an_entry_that_would_pass_the_journals_limit_is_refused(opener):
    book = make(opener, max_bytes=60, max_line_bytes=50)
    book.append({"reply": "x" * 20})  # 33 bytes with its newline
    with pytest.raises(journal.JournalFull):
        book.append({"reply": "y" * 20})
    assert len(book.entries()) == 1


def test_reading_stops_at_the_byte_limit(opener, tmp_path):
    path = tmp_path / "set" / "journal.jsonl"
    path.write_bytes(b"".join(json.dumps({"call": i}).encode() + b"\n" for i in range(100)))
    book = make(opener, max_bytes=60)
    assert len(book.entries()) == 5  # each line is 12 bytes; a sixth would pass 60


def test_a_line_that_is_not_an_object_is_skipped(opener, tmp_path):
    path = tmp_path / "set" / "journal.jsonl"
    path.write_bytes(b'[1, 2]\nnot json\n{"call": 7}\n')
    book = make(opener)
    assert book.entries() == [{"call": 7}] and book.unreadable() == 2


def test_a_link_in_place_of_the_journal_is_refused(opener, tmp_path):
    (tmp_path / "elsewhere").write_text("{}\n")
    (tmp_path / "set" / "journal.jsonl").symlink_to(tmp_path / "elsewhere")
    book = make(opener)
    with pytest.raises(OSError):
        book.append({"call": 1})
    assert (tmp_path / "elsewhere").read_text() == "{}\n"
