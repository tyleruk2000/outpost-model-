"""The exact source lookup follows stored text and binds each continuation to it."""

import json

import pytest

from modellab.datasets import records, search


def _dataset(lab, *texts):
    response = lab.client.post("/api/datasets", json={
        "name": "Exact search examples", "private": True,
        "sources": [{"type": "text", "title": "Chapter", "text": text} for text in texts],
    })
    assert response.status_code == 200, response.text
    return response.json()


def _lookup(lab, info, query, **body):
    return lab.client.post(f"/api/datasets/{info['id']}/search", json={
        "query": query, "match_case": True, **body,
    })


def _page(response):
    assert response.status_code == 200, response.text
    return response.json()


def _directory(lab, info):
    return lab.data_dir / "datasets" / info["id"]


def _write_manifest(lab, info):
    (_directory(lab, info) / "info.json").write_text(json.dumps(info), encoding="utf-8")


def _stale(response):
    assert response.status_code == 409, response.text
    error = response.json()["error"]
    assert error["code"] == "search_page_changed"
    assert "Start" in error["hint"]


def test_exact_search_keeps_unicode_whitespace_overlaps_and_source_identity(lab):
    tail = "tail " * 8
    info = _dataset(lab, "Éé e\u0301  �🙂 aaa " + tail, "é  �🙂 " + tail)

    for query, want in [
        ("é", [(0, 0, 1), (1, 1, 0)]),
        ("e\u0301", [(0, 0, 3)]),
        ("  ", [(0, 0, 5), (1, 1, 1)]),
        ("�🙂", [(0, 0, 7), (1, 1, 3)]),
        ("aa", [(0, 0, 10), (0, 0, 11)]),
    ]:
        page = _page(_lookup(lab, info, query))
        assert set(page) == {"matches", "count", "exact_next", "position_unit"}
        assert page["count"] == len(want) and page["exact_next"] is None
        assert page["position_unit"] == "character"
        assert [
            (match["source_index"], match["doc_index"], match["position"])
            for match in page["matches"]
        ] == want
        assert all(match["document"] == "Chapter" and match["match"] == query for match in page["matches"])

    default = _page(lab.client.post(f"/api/datasets/{info['id']}/search", json={"query": "é"}))
    assert set(default) == {"matches", "count", "next", "position_unit"}
    assert [entry["match"] for entry in default["matches"]] == ["É", "é", "é"]
    assert all(set(entry) == {"before", "match", "after", "document", "position"} for entry in default["matches"])


def test_exact_search_owns_each_cross_group_start_once_and_never_joins_documents(lab, monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 12)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 12)
    info = _dataset(lab, "12345678Needle and NEEDLE and Needle " + "tail " * 8)
    query = "Needle"
    page = _page(_lookup(lab, info, query))
    assert page["count"] == 1 and page["matches"][0]["position"] == 8
    assert page["matches"][0]["before"] == "12345678"
    assert page["exact_next"]
    positions = []
    for _ in range(20):
        positions.extend(match["position"] for match in page["matches"])
        assert page["count"] == len(page["matches"])
        if page["exact_next"] is None:
            break
        page = _page(_lookup(lab, info, query, exact_cursor=page["exact_next"]))
    assert positions == [8, 30]
    assert page["exact_next"] is None

    pair = _dataset(lab, "abc", "def")
    for query in ("cdef", "c\n\ndef"):
        assert _page(_lookup(lab, pair, query))["count"] == 0


def test_exact_cursor_is_bound_to_query_dataset_split_representation_and_manifest(lab, monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 8)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 8)
    info = _dataset(lab, "HereOne! " + "rest " * 10)
    other = _dataset(lab, "HereOne! " + "rest " * 10)
    cursor = _page(_lookup(lab, info, "HereOne!"))["exact_next"]
    assert isinstance(cursor, str) and 0 < len(cursor) <= 512
    assert "HereOne!" not in cursor and ".parquet" not in cursor

    for target, query, split in [
        (info, "hereOne!", "train"),
        (info, "HereOne!", "val"),
        (other, "HereOne!", "train"),
    ]:
        _stale(_lookup(lab, target, query, split=split, exact_cursor=cursor))
    _stale(_lookup(lab, info, "HereOne!", exact_cursor=("0" if cursor[0] != "0" else "1") + cursor[1:]))
    _stale(_lookup(lab, info, "HereOne!", exact_cursor=cursor + " "))

    changed = [{**entry, "sha256": "0" * 64} if entry["split"] == "train" else entry for entry in info["data_files"]]
    _write_manifest(lab, {**info, "data_files": changed})
    _stale(_lookup(lab, info, "HereOne!", exact_cursor=cursor))
    _write_manifest(lab, {**info, "format_version": 1})
    _stale(_lookup(lab, info, "HereOne!", exact_cursor=cursor))


def test_exact_cursor_detects_same_size_replacement_of_the_next_shard(lab, monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 8)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 8)
    monkeypatch.setattr(records, "PIECE_BYTES", 8)
    info = _dataset(lab, "abcdefgh" * 8)
    page = _page(_lookup(lab, info, "h"))
    assert page["count"] == 1 and page["exact_next"]
    train = [entry for entry in info["data_files"] if entry["split"] == "train"]
    assert len(train) > 1

    next_path = _directory(lab, info) / train[1]["path"]
    replacement = next_path.with_suffix(".tmp")
    replacement.write_bytes(next_path.read_bytes())
    replacement.replace(next_path)
    _stale(_lookup(lab, info, "h", exact_cursor=page["exact_next"]))


def test_exact_legacy_search_uses_byte_offsets_and_guards_the_file(lab):
    info = _dataset(lab, "old split")
    text = "z" * (search.PAGE_BYTES - 1) + "ééé🙂"
    directory = _directory(lab, info)
    _write_manifest(lab, {**info, "format_version": 1, "train_chars": len(text), "val_chars": 0})
    (directory / "train.txt").write_bytes(text.encode("utf-8"))
    (directory / "val.txt").touch()

    first = _page(_lookup(lab, info, "éé"))
    assert first["count"] == 1 and first["exact_next"]
    next_page = _page(_lookup(lab, info, "éé", exact_cursor=first["exact_next"]))
    assert next_page["count"] == 1 and next_page["exact_next"] is None
    assert [page["matches"][0]["position"] for page in [first, next_page]] == [search.PAGE_BYTES - 1, search.PAGE_BYTES + 1]
    for page in (first, next_page):
        assert page["position_unit"] == "byte"
        assert set(page["matches"][0]) == {"before", "match", "after", "document", "position"}
    assert _page(_lookup(lab, info, "éé", split="val")) == {
        "matches": [], "count": 0, "exact_next": None, "position_unit": "byte",
    }

    replacement = directory / "replacement.txt"
    replacement.write_bytes(text.encode("utf-8"))
    replacement.replace(directory / "train.txt")
    _stale(_lookup(lab, info, "éé", exact_cursor=first["exact_next"]))


def test_exact_search_finishes_a_valid_empty_modern_split(lab):
    info = _dataset(lab, "small")
    no_validation_files = [entry for entry in info["data_files"] if entry["split"] == "train"]
    _write_manifest(lab, {**info, "data_files": no_validation_files, "val_chars": 0})
    assert _page(_lookup(lab, info, "small", split="val")) == {
        "matches": [], "count": 0, "exact_next": None, "position_unit": "character",
    }
    _write_manifest(lab, {**info, "data_files": no_validation_files, "val_chars": 1})
    response = _lookup(lab, info, "small", split="val")
    assert response.status_code == 400 and response.json()["error"]["code"] == "search_page_missing"


@pytest.mark.parametrize("extra", [
    {"match_case": True, "cursor": {}},
    {"match_case": True, "cursor": {"file": 0, "group": 0}, "exact_cursor": "x"},
    {"match_case": False, "exact_cursor": "x"},
    {"exact_cursor": "x"},
    {"match_case": True, "exact_cursor": "x" * 513},
])
def test_search_rejects_mixed_cursor_contracts_and_oversize_exact_cursor(lab, extra):
    info = _dataset(lab, "hello")
    response = lab.client.post(f"/api/datasets/{info['id']}/search", json={"query": "hello", **extra})
    assert response.status_code == 422, response.text
