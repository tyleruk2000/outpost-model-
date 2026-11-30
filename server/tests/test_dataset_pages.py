"""Page through saved data using the public route on a private test lab."""
import json

from test_data_locations import dataset, location


def _data(lab, texts):
    response = lab.client.post("/api/datasets", json={
        "name": "A page at a time", "private": True,
        "sources": [{"type": "text", "title": str(i), "text": s} for i, s in enumerate(texts)],
    })
    assert response.status_code == 200, response.text
    return response.json()


def _page(lab, made, split="train", cursor=None):
    params = {"split": split}
    if cursor is not None:
        params["cursor"] = cursor
    return lab.client.get(f"/api/datasets/{made['id']}/data", params=params)


def test_records_rejoin_exactly_across_pages_and_document_separators(lab, monkeypatch):
    from modellab.datasets import records
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 50)
    monkeypatch.setattr(records, "PIECE_BYTES", 500)
    texts = ["é" * 567, "🌙\n\n燕" * 180, "Z"]
    made = _data(lab, texts)
    assert sum(f["split"] == "train" for f in made["data_files"]) > 1
    for split in ("train", "val"):
        cuts = [len(t) - int(len(t) * 0.1) for t in texts]
        expected = "\n\n".join(t[:cut] if split == "train" else t[cut:] for t, cut in zip(texts, cuts))
        cursor, start = None, 0
        while True:
            response = _page(lab, made, split, cursor)
            assert response.status_code == 200, response.text
            page = response.json()
            assert page["start"] == start
            assert page["text"] == expected[start:start + 512]
            start += len(page["text"])
            cursor = page["next"]
            if not cursor:
                break
            assert start < len(expected)
        assert start == len(expected)


def test_legacy_byte_cursor_preserves_unicode_crlf_and_rejects_stale_or_invalid_cursor(lab):
    made = _data(lab, ["x" * 800])
    directory = lab.data_dir / "datasets" / made["id"]
    text = "🌙" * 511 + "\r\n終"
    (directory / "info.json").write_text(json.dumps({**made, "format_version": 1, "train_chars": len(text), "val_chars": 0}))
    source = directory / "train.txt"
    source.write_bytes(text.encode())
    (directory / "val.txt").touch()
    first = _page(lab, made)
    assert first.status_code == 200, first.text
    cursor = first.json()["next"]
    assert first.json()["text"] == text[:512]
    assert _page(lab, made, cursor=cursor).json() == {"start": 512, "text": text[512:], "next": None}
    assert _page(lab, made, "val").json() == {"start": 0, "text": "", "next": None}
    assert _page(lab, made, "val", cursor).status_code == 409
    assert _page(lab, made, cursor="../val.txt").status_code == 409
    assert _page(lab, made, "../val.txt").status_code == 422
    source.write_bytes(("a" * len(text)).encode())
    assert _page(lab, made, cursor=cursor).status_code == 409


def test_linked_dataset_rechecks_source_before_returning_a_later_page(lab, tmp_path):
    drive = tmp_path / "drive"
    place = location(lab, drive)
    books = drive / "books"
    books.mkdir()
    document = books / "one.txt"
    document.write_text("🌙" * 800)
    made = dataset(lab, place, "in_place")
    first = _page(lab, made)
    assert first.status_code == 200, first.text
    assert first.json()["text"] == "🌙" * 512
    document.write_text("changed" * 110)
    stale = _page(lab, made, cursor=first.json()["next"])
    assert stale.status_code == 409 and stale.json()["error"]["hint"]


def test_saved_reader_rejects_missing_split_and_manifest_path_outside_its_dataset(lab):
    made = _data(lab, ["x" * 800])
    directory = lab.data_dir / "datasets" / made["id"]
    made["data_files"][0]["path"] = "../outside.parquet"
    (directory / "info.json").write_text(json.dumps(made))
    response = _page(lab, made)
    assert response.status_code == 409 and response.json()["error"]["hint"]
    made["data_files"] = []
    (directory / "info.json").write_text(json.dumps(made))
    assert _page(lab, made).status_code == 409


def test_record_cursor_detects_replacement_of_same_sized_open_shard(lab):
    made = _data(lab, ["x" * 1200])
    cursor = _page(lab, made).json()["next"]
    assert cursor
    directory = lab.data_dir / "datasets" / made["id"]
    entry = next(file for file in made["data_files"] if file["split"] == "train")
    path = directory / entry["path"]
    replacement = path.with_suffix(".restored")
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    refused = _page(lab, made, cursor=cursor)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "data_page_changed"
    assert _page(lab, made).status_code == 200


def test_missing_manifest_field_has_a_recoverable_response(lab):
    made = _data(lab, ["x" * 1200])
    del made["data_files"][0]["sha256"]
    directory = lab.data_dir / "datasets" / made["id"]
    (directory / "info.json").write_text(json.dumps(made))
    response = _page(lab, made)
    assert response.status_code == 409 and response.json()["error"]["code"] == "split_unavailable"
