"""Parquet and JSON tables brought by the person: read as a table, one chosen column.

Every file here is authored in the test. Nothing is fetched. A table file is untrusted:
a damaged file, a column of numbers, a part that says it unpacks to more than the lab
reads at a time and a file that is not Parquet at all are each refused with a reason,
and the refusal never reads past the limits.
"""

import io
import json

import pyarrow
import pyarrow.parquet
import pytest

from modellab.datasets import formats
from modellab.datasets.extract import Unreadable, extract, find_files, kind_for_name


def parquet(table: dict, **options) -> bytes:
    buffer = io.BytesIO()
    pyarrow.parquet.write_table(pyarrow.table(table), buffer, **options)
    return buffer.getvalue()


def test_parquet_and_json_are_tables_by_their_names():
    assert kind_for_name("rows.parquet") == "parquet"
    assert kind_for_name("rows.json") == "json"
    assert kind_for_name("rows.parquet", set()) == "parquet"  # a folder reads them by default


def test_folder_discovers_parquet_and_json(tmp_path):
    (tmp_path / "a.parquet").write_bytes(parquet({"text": ["x"]}))
    (tmp_path / "b.json").write_text('[{"text": "y"}]')
    assert {name: kind for name, _, kind in find_files(tmp_path, None)} == {"a.parquet": "parquet", "b.json": "json"}


def test_parquet_reads_the_chosen_column_row_by_row():
    data = parquet({"id": [1, 2, 3], "text": ["Falcon has 3 servers.", None, "The mast faces north east."]})
    assert extract(data, "parquet", text_column="text") == "Falcon has 3 servers.\n\nThe mast faces north east."


def test_parquet_lists_and_conversations_are_read_as_in_hub_rows():
    data = parquet({"lines": [["one", "two"]], "chat": [[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]]})
    assert extract(data, "parquet", text_column="lines") == "one\ntwo"
    assert extract(data, "parquet", text_column="chat") == "user: Hi\nassistant: Hello"


def test_json_array_of_records_reads_the_chosen_field():
    data = json.dumps([{"title": "a", "text": "First."}, {"title": "b", "text": "Second."}]).encode()
    assert extract(data, "json", text_column="text") == "First.\n\nSecond."


@pytest.mark.parametrize(("data", "reason"), [
    (b"PAR1 not really parquet PAR1", "damaged"),
    (b"\x00\x01\x02", "damaged"),
])
def test_damaged_parquet_is_refused(data, reason):
    with pytest.raises(Unreadable, match=reason):
        extract(data, "parquet", text_column="text")


def test_missing_or_numeric_parquet_column_is_refused():
    data = parquet({"id": [1, 2], "text": ["a", "b"]})
    with pytest.raises(Unreadable, match="no column 'body'"):
        extract(data, "parquet", text_column="body")
    with pytest.raises(Unreadable, match="not text"):
        extract(data, "parquet", text_column="id")


def test_parquet_part_larger_than_the_limit_is_refused_before_reading(monkeypatch):
    monkeypatch.setattr(formats, "MAX_EXPANDED", 1000)
    data = parquet({"text": ["x" * 5000]})
    with pytest.raises(Unreadable, match="unpack"):
        extract(data, "parquet", text_column="text")


def test_parquet_output_is_bounded(monkeypatch):
    monkeypatch.setattr(formats, "MAX_OUTPUT", 100)
    data = parquet({"text": ["x" * 60, "y" * 60]})
    with pytest.raises(Unreadable, match="size limit"):
        extract(data, "parquet", text_column="text")


@pytest.mark.parametrize("data", [b'{"text": "a"}', b"[1, 2]", b'[{"other": "a"}]', b"[", b'[{"text": 3}]'])
def test_json_that_is_not_an_array_of_records_with_text_is_refused(data):
    with pytest.raises(Unreadable):
        extract(data, "json", text_column="text")


def test_uploaded_parquet_builds_with_the_selected_column(lab):
    from test_datasets import post_sources, upload, wait_built

    table = upload(lab, "log.parquet", parquet({"id": [1, 2], "body": ["Keep this row.", "And this one."]}))
    result = post_sources(lab, [{"type": "upload", "id": table["id"], "text_column": "body"}])
    assert result.status_code == 200, result.text
    finished = wait_built(lab, result.json()["id"])
    assert finished.status == "ready", finished.error
    assert finished.preview == "Keep this row.\n\nAnd this one."
