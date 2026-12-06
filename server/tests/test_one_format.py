"""The one-format lesson: one real row from each source of each dataset, all in the
same six columns, read back from the saved Parquet files."""

import io

import pyarrow
import pyarrow.parquet

from test_datasets import post_sources, upload, wait_built


def make(lab, name, sources, private=False):
    answer = lab.client.post("/api/datasets", json={"name": name, "private": private, "sources": sources})
    assert answer.status_code == 200, answer.text
    finished = wait_built(lab, answer.json()["id"])
    assert finished.status == "ready", finished.error
    return answer.json()["id"]


def parquet(table):
    buffer = io.BytesIO()
    pyarrow.parquet.write_table(pyarrow.table(table), buffer)
    return buffer.getvalue()


def test_empty_lab_has_no_rows(lab):
    body = lab.client.get("/api/datasets/one-format").json()
    assert body["datasets"] == [] and body["columns"] == []


def test_every_source_lands_in_the_same_columns(lab):
    table = upload(lab, "log.parquet", parquet({"id": [1], "body": ["Falcon has 3 servers."]}))
    first = make(lab, "Mixed", [
        {"type": "text", "title": "Pasted note", "text": "The mast faces north east.\n\nWater is filtered twice."},
        {"type": "upload", "id": table["id"], "text_column": "body"},
    ])
    body = lab.client.get("/api/datasets/one-format").json()
    assert [column["name"] for column in body["columns"]] == ["text", "source", "doc", "doc_index", "position", "chars"]
    assert body["same_columns"] is True
    (dataset,) = body["datasets"]
    assert dataset["id"] == first and dataset["file"] == "data/train-00000-of-00001.parquet"
    rows = {item["type"]: item for item in dataset["sources"]}
    assert set(rows) == {"text", "upload"}
    assert rows["text"]["row"]["text"].startswith("The mast faces north east.")
    assert rows["text"]["row"]["position"] == 0 and rows["text"]["row"]["source"] == 0
    # The training file holds the first 90% of each document: 19 of the 21 characters
    # (the last tenth, rounded down to whole characters, is held back for validation).
    assert rows["upload"]["row"] == {"text": "Falcon has 3 server", "text_cut": False, "source": 1, "doc": "log.parquet",
                                     "doc_index": 1, "position": 0, "chars": 19}


def test_private_dataset_text_is_not_shown(lab):
    make(lab, "Secret", [{"type": "text", "title": "Diary", "text": "Private words."}], private=True)
    (dataset,) = lab.client.get("/api/datasets/one-format").json()["datasets"]
    assert dataset["private"] is True
    row = dataset["sources"][0]["row"]
    assert row["text"] is None and row["chars"] == 13  # the training part: 14 characters less the last tenth, 1
