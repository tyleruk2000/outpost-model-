"""The explorer measures stored dataset text, including search across page boundaries."""

import json

from modellab.datasets import records
from modellab.datasets.sources import TextStats


def test_line_lengths_and_word_ranks_cover_the_whole_text_in_pieces():
    def measured(streamed):
        stats = TextStats()
        pieces = ["a\n\n", "bb", "bb\n", "ccc"]
        if streamed:
            stats.add_stream(iter(pieces))
        else:
            stats.add("".join(pieces))
        stats.add("a")
        return stats.result()

    result = measured(True)
    assert result == measured(False)
    hist = result["line_lengths"]
    assert hist["min"] == 0 and hist["max"] == 4 and sum(hist["counts"]) == 5
    assert hist["counts"][0] == 1 and hist["counts"][-1] == 1
    assert result["word_ranks"] == [[1, 2], [2, 1], [3, 1]]
    many = TextStats()
    many.add(" ".join(f"word{i}" for i in range(2000)))
    ranks = many.result()["word_ranks"]
    assert ranks[0] == [1, 1] and ranks[-1] == [2000, 1] and len(ranks) <= 160


def dataset(lab, text):
    return lab.client.post("/api/datasets", json={"name": "Book", "private": True,
        "sources": [{"type": "text", "title": "Chapter", "text": text}]}).json()


def test_search_crosses_record_and_page_boundaries_without_duplicates(lab, monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 12)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 12)
    info = dataset(lab, "12345678Needle and NEEDLE here. " + "tail " * 10)
    path = f"/api/datasets/{info['id']}/search"
    request = {"query": "needle", "split": "train"}
    matches, count = [], 0
    pages = 0
    while pages < 20:
        response = lab.client.post(path, json=request)
        assert response.status_code == 200, response.text
        page = response.json()
        matches.extend(page["matches"])
        count += page["count"]
        pages += 1
        if not page["next"]:
            break
        request["cursor"] = page["next"]
    assert pages > 1
    assert count == 2
    assert [m["match"] for m in matches] == ["Needle", "NEEDLE"]
    assert all(m["document"] == "Chapter" for m in matches)
    assert matches[0]["before"].endswith("12345678")
    assert [m["position"] for m in matches] == [8, 19]
    # No look-behind before this search page. Preserve the actual available
    # prefix rather than implying that the whole document starts here.
    assert matches[1]["before"] == "le and "


def test_search_is_literal_scoped_to_document_and_handles_legacy(lab):
    made = lab.client.post("/api/datasets", json={"name": "Two", "sources": [
        {"type": "text", "title": "A", "text": "abc."},
        {"type": "text", "title": "B", "text": "def."}
    ]}).json()
    path = f"/api/datasets/{made['id']}/search"
    for term, expected in [(".", 2), ("c.d", 0)]:
        page = lab.client.post(path, json={"query": term}).json()
        assert page["count"] == expected and page["next"] is None
    directory = lab.data_dir / "datasets" / made["id"]
    (directory / "val.txt").write_text("A café in York.", encoding="utf-8")
    (directory / "info.json").write_text(json.dumps({**made, "format_version": 1}), encoding="utf-8")
    page = lab.client.post(path, json={"query": "café", "split": "val"}).json()
    assert page["matches"] == [{"before": "A ", "match": "café", "after": " in York.", "document": "val.txt", "position": 2}]
    assert page["next"] is None


def test_search_rejects_empty_queries_and_missing_datasets(lab):
    path = "/api/datasets/123456789abc/search"
    assert lab.client.post(path, json={"query": ""}).status_code == 422
    assert lab.client.post(path, json={"query": "sky"}).status_code == 404


def test_utf8_pages_return_each_overlapping_match_and_detect_unsafe_files(lab, monkeypatch):
    from modellab.datasets import search
    from modellab.downloads.safefs import UnsafeFile

    import pytest

    info = dataset(lab, "a small book")
    folder = lab.data_dir / "datasets" / info["id"]
    (folder / "train.txt").write_text("πéééé🙂é", encoding="utf-8")
    monkeypatch.setattr(search, "PAGE_BYTES", 3)
    cursor = {"file": 0, "group": 0}
    offsets = []
    while cursor:
        page = search.search_page(folder, [], "train", cursor, "éé", True)
        assert page["position_unit"] == "byte"
        offsets.extend(m["position"] for m in page["matches"])
        cursor = page["next"]
    assert offsets == [2, 4, 6]
    (folder / "val.txt").symlink_to(folder / "train.txt")
    with pytest.raises(UnsafeFile):
        search.search_page(folder, [], "val", {"file": 0, "group": 0}, "π", True)


def test_records_search_counts_all_matches_but_limits_contexts_and_checks_readiness(lab):
    info = dataset(lab, "x" * 100)
    path = f"/api/datasets/{info['id']}/search"
    result = lab.client.post(path, json={"query": "xx"}).json()
    assert result["count"] == 89 and len(result["matches"]) == 20
    directory = lab.data_dir / "datasets" / info["id"]
    (directory / "info.json").write_text(json.dumps({**info, "status": "building"}))
    res = lab.client.post(path, json={"query": "xx"})
    assert res.status_code == 409 and res.json()["error"]["code"] == "dataset_not_ready"


def test_search_damaged_record_names_the_local_search_problem(lab):
    info = dataset(lab, "some text")
    directory = lab.data_dir / "datasets" / info["id"]
    path = directory / info["data_files"][0]["path"]
    path.write_bytes(b"x" * path.stat().st_size)
    response = lab.client.post(f"/api/datasets/{info['id']}/search", json={"query": "text"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "search_page_missing"


def test_unbroken_word_across_the_stream_limit_marks_only_possible_fragments(monkeypatch):
    from modellab.datasets import sources

    monkeypatch.setattr(sources, "_LONGEST_CARRY", 5)
    exact, fragmented = TextStats(), TextStats()
    exact.add_stream(["abcde", " ", "fghij"])
    assert exact.result()["words"] == 2 and exact.result()["word_fragments"] is False
    fragmented.add_stream(["abcde", "fg", "hij"])
    result = fragmented.result()
    assert result["word_fragments"] and result["words"] == 2
    assert result["chars"] == 10 and result["line_lengths"] == {"min": 10, "max": 10, "counts": [1]}
