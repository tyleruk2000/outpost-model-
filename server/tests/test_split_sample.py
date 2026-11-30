"""Stored train and validation samples through the public dataset route."""
import json

import pytest
from test_data_locations import dataset, location

from modellab.datasets import store


@pytest.mark.parametrize("mode", ["copy", "in_place"])
def test_samples_are_exact_clean_split_prefixes(lab, tmp_path, mode):
    drive = tmp_path / "drive"
    location_id = location(lab, drive)
    folder = drive / "books"
    folder.mkdir()
    text = "🌙éabc" * 130 + "終🌅" * 70
    (folder / "story.txt").write_text(text)
    made = dataset(lab, location_id, mode)
    path = f"/api/datasets/{made['id']}/sample"
    cut = len(text) - len(text) // 10
    for split, expected in [("train", text[:cut]), ("val", text[cut:])]:
        for n in (1, 7, len(expected), len(expected) + 1):
            response = lab.client.get(path, params={"split": split, "chars": n})
            assert response.status_code == 200, response.text
            assert response.json() == dict(dataset_id=made["id"], split=split, text=expected[:n], truncated=n < len(expected))
    for params in ({"split": "test"}, {"chars": 0}, {"chars": 4097}):
        assert lab.client.get(path, params=params).status_code == 422
    if mode == "in_place":
        drive.rename(tmp_path / "away")
        response = lab.client.get(path)
        assert response.status_code == 409 and response.json()["error"]["hint"]


def test_small_sample_stops_reading_once_truncation_is_known(tmp_path, monkeypatch):
    def pieces(source, piece_chars):
        assert piece_chars <= 5
        yield "🌙abc"
        yield "d"
        pytest.fail("read past the first extra character")
    monkeypatch.setattr(store, "iter_source", pieces)
    store._read_sample([], tmp_path, None, source={}, chars=4)
    assert json.loads((tmp_path / "result.json").read_text()) == {"text": "🌙abc", "truncated": True}


def test_validation_sample_does_not_scan_linked_original_to_find_the_cut(lab, tmp_path, monkeypatch):
    from modellab.datasets import builds

    drive = tmp_path / "drive"
    location_id = location(lab, drive)
    books = drive / "books"
    books.mkdir()
    text = "A great big training passage. " * 2000 + "Held back. " * 700
    (books / "story.txt").write_text(text)
    made = dataset(lab, location_id, "in_place")
    launch = builds.read_split_in_child
    def stored_only(worker, options, **kwargs):
        assert options["source"]["kind"] == "stored" and options["source"]["files"]
        return launch(worker, options, **kwargs)
    monkeypatch.setattr(builds, "read_split_in_child", stored_only)
    found = lab.client.get(f"/api/datasets/{made['id']}/sample?split=val&chars=5")
    assert found.status_code == 200 and found.json()["text"] == text[-(len(text) // 10):][:5]

def test_sample_uses_cleaned_records_and_legacy_text_without_newline_conversion(lab):
    made = lab.client.post("/api/datasets", json={
        "name": "Cleaned", "sources": [{"type": "text", "title": "One", "text": "e\u0301🌙 " * 40}],
        "cleaning": [{"name": "nfc"}],
    }).json()
    path = f"/api/datasets/{made['id']}/sample"
    assert lab.client.get(path + "?split=train&chars=4").json()["text"] == "é🌙 é"

    directory = lab.data_dir / "datasets" / made["id"]
    (directory / "info.json").write_text(json.dumps({**made, "format_version": 1}))
    (directory / "val.txt").write_bytes("🌙\r\né".encode())
    for size in (1, 2, 3, 4):
        val = lab.client.get(path, params={"split": "val", "chars": size}).json()
        assert val["text"] == "🌙\r\né"[:size] and val["truncated"] == (size < 4)
    (directory / "val.txt").unlink()
    refused = lab.client.get(path)
    assert refused.status_code == 409 and refused.json()["error"]["hint"]


def _sample_reader_failure(manifest, out, progress, **options):
    raise MemoryError("simulated reader failure")


def test_sample_parquet_decode_is_isolated_and_the_server_survives_reader_failure(lab, monkeypatch):
    import os
    from modellab.datasets import build_process

    made = store.create_dataset(lab.data_dir, "Sample", None)
    path = f"/api/datasets/{made.id}/sample?split=val&chars=3"
    start = build_process.start
    children = []
    def start_reader(manifest, out, read, options, cpu_seconds):
        assert 0 < cpu_seconds <= 8
        target = read if children else _sample_reader_failure
        process, queue = start(manifest, out, target, options, cpu_seconds)
        children.append(process)
        return process, queue
    monkeypatch.setattr(build_process, "start", start_reader)
    first = lab.client.get(path)
    assert first.status_code == 503, first.text
    assert lab.client.get("/api/system").status_code == 200
    assert lab.client.get(path).status_code == 200
    assert len(children) == 2
    assert all(child.pid != os.getpid() and not child.is_alive() for child in children)


def test_sample_limits_concurrent_readers_and_releases_the_slots(lab, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from modellab.datasets import builds

    made = store.create_dataset(lab.data_dir, "Sample", None)
    path = f"/api/datasets/{made.id}/sample?chars=3"
    entered = threading.Barrier(3)
    release = threading.Event()
    def held(*args, **kwargs):
        entered.wait(3)
        assert release.wait(5)
        return {"text": "abc", "truncated": True}
    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(builds, "_read_in_child", held)
        pending = [pool.submit(lab.client.get, path) for _ in range(2)]
        try:
            entered.wait(3)
            assert lab.client.get(path).status_code == 409
            search = lab.client.post(f"/api/datasets/{made.id}/search", json={"query": "sky"})
            assert search.status_code == 409 and search.json()["error"]["code"] == "search_busy"
            assert lab.client.get("/api/system").status_code == 200
        finally:
            release.set()
        assert all(request.result().status_code == 200 for request in pending)
    assert lab.client.get(path).status_code == 200
