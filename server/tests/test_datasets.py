import asyncio
import json
import time
import tracemalloc
from pathlib import Path

import pytest

from modellab.config import REPO_ROOT
from modellab.datasets.store import create_dataset, get_dataset, list_datasets, load_split, read_dataset
from modellab.errors import LabError


def make_source(tmp_path: Path, files: dict[str, bytes | str]) -> Path:
    """A source folder beside (not around) the lab's data directory."""
    source = tmp_path / "src"
    source.mkdir()
    for relative, content in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8", newline="")
        else:
            path.write_bytes(content)
    return source


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in sorted(folder.rglob("*"))
    }


def test_split_holds_back_last_tenth_of_each_file(lab, tmp_path):
    source = make_source(tmp_path, {"one.txt": "a" * 900 + "b" * 100, "two.md": "a" * 900 + "b" * 100})
    info = create_dataset(lab.data_dir, "t", str(source))
    assert info.train_chars == 1802 and info.val_chars == 202  # includes the "\n\n" joins
    assert "b" not in load_split(lab.data_dir, info.id, "train")
    assert load_split(lab.data_dir, info.id, "val") == "b" * 100 + "\n\n" + "b" * 100


def test_files_are_recursive_sorted_and_kept_as_written(lab, tmp_path):
    source = make_source(
        tmp_path,
        {
            "b.md": "# B\r\nline\r\n" * 10,
            "a/z.txt": "zz" * 50,
            "a/notes.unknown": "not read",
            "image.png": b"\x89PNG",
        },
    )
    info = create_dataset(lab.data_dir, "t", str(source))
    assert [f["path"] for f in info.files] == ["a/z.txt", "b.md"]
    assert [f["chars"] for f in info.files] == [100, 110]
    whole = load_split(lab.data_dir, info.id, "train") + load_split(lab.data_dir, info.id, "val")
    assert "\r\n" in whole and "# B" in whole
    assert info.preview == "zz" * 50 + "\n\n" + "# B\r\nline\r\n" * 10  # whole files, joined
    assert info.source_dir == str(source.resolve())


def test_preview_is_first_500_characters(lab, tmp_path):
    source = make_source(tmp_path, {"long.txt": "x" * 2000})
    info = create_dataset(lab.data_dir, "t", str(source))
    assert info.preview == "x" * 500


def test_source_folder_is_untouched(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "hello " * 100, "sub/b.txt": "world " * 100, "bad.txt": b"\xff\xfe\xfa"})
    before = snapshot(source)
    create_dataset(lab.data_dir, "t", str(source))
    assert snapshot(source) == before


def test_source_holding_the_data_dir_is_refused(lab, tmp_path):
    # The lab's data directory is tmp_path/data, so tmp_path holds it.
    (tmp_path / "top.txt").write_text("top " * 100, encoding="utf-8")
    for source in [tmp_path, lab.data_dir]:
        with pytest.raises(LabError) as caught:
            create_dataset(lab.data_dir, "t", str(source))
        assert caught.value.code == "source_contains_data" and "MODELLAB_DATA" in caught.value.hint
    datasets = lab.data_dir / "datasets"
    assert not datasets.exists() or list(datasets.iterdir()) == []


def test_source_dir_is_stored_resolved(lab, tmp_path, monkeypatch):
    source = make_source(tmp_path, {"a.md": "hello " * 100})
    monkeypatch.chdir(tmp_path)
    info = create_dataset(lab.data_dir, "t", "./src/../src")
    assert info.source_dir == str(source.resolve())


def test_corrupt_info_is_skipped_in_list(lab, tmp_path):
    good = create_dataset(lab.data_dir, "good", None)
    broken = lab.data_dir / "datasets" / "0123456789ab"
    broken.mkdir()
    (broken / "info.json").write_text("{not json", encoding="utf-8")
    odd = lab.data_dir / "datasets" / "ba9876543210"
    odd.mkdir()
    (odd / "info.json").write_text('{"id": "ba9876543210"}', encoding="utf-8")
    assert [d.id for d in list_datasets(lab.data_dir)] == [good.id]
    assert [d["id"] for d in lab.client.get("/api/datasets").json()] == [good.id]


def test_missing_folder_is_a_lab_error(lab, tmp_path):
    with pytest.raises(LabError) as caught:
        create_dataset(lab.data_dir, "t", str(tmp_path / "nowhere"))
    assert caught.value.code == "source_not_found" and caught.value.hint


def test_empty_folder_is_a_lab_error(lab, tmp_path):
    source = make_source(tmp_path, {"picture.png": b"\x89PNG"})
    with pytest.raises(LabError) as caught:
        create_dataset(lab.data_dir, "t", str(source))
    assert caught.value.code == "source_empty" and caught.value.hint


def test_non_utf8_file_is_skipped_and_listed(lab, tmp_path):
    source = make_source(tmp_path, {"bad.txt": b"caf\xe9 " * 50, "good.md": "fine " * 50})
    info = create_dataset(lab.data_dir, "t", str(source))
    assert info.skipped[0]["path"].endswith("bad.txt") and info.skipped[0]["reason"]
    assert [f["path"] for f in info.files] == ["good.md"]


def test_only_undecodable_files_is_empty(lab, tmp_path):
    source = make_source(tmp_path, {"bad.txt": b"\xff\xfe\xfa"})
    with pytest.raises(LabError) as caught:
        create_dataset(lab.data_dir, "t", str(source))
    assert caught.value.code == "source_empty"


def test_list_and_get(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "hello " * 100})
    first = create_dataset(lab.data_dir, "one", str(source))
    second = create_dataset(lab.data_dir, "two", None)
    assert first.id != second.id
    assert {d.id for d in list_datasets(lab.data_dir)} == {first.id, second.id}
    assert get_dataset(lab.data_dir, first.id) == first


def test_unknown_dataset_is_a_lab_error(lab):
    for dataset_id in ["nope", "../etc"]:
        with pytest.raises(LabError) as caught:
            get_dataset(lab.data_dir, dataset_id)
        assert caught.value.code == "dataset_not_found" and caught.value.status == 404
    with pytest.raises(LabError):
        load_split(lab.data_dir, "nope", "train")


def test_sample_dataset_needs_no_folder(lab):
    r = lab.client.post("/api/datasets", json={"name": "s", "source_dir": None})
    assert r.status_code == 200
    body = r.json()
    assert body["source_dir"] is None
    assert [f["path"] for f in body["files"]] == ["sample.txt"]
    assert body["files"][0]["chars"] > 15_000
    assert body["train_chars"] > 9 * body["val_chars"] - 10
    assert len(body["preview"]) == 500


def test_routes_list_get_and_errors(lab, tmp_path):
    created = lab.client.post("/api/datasets", json={"name": "s", "source_dir": None}).json()
    assert [d["id"] for d in lab.client.get("/api/datasets").json()] == [created["id"]]
    assert lab.client.get(f"/api/datasets/{created['id']}").json() == created

    missing = lab.client.get("/api/datasets/nope")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "dataset_not_found"

    r = lab.client.post("/api/datasets", json={"name": "s", "source_dir": str(tmp_path / "nowhere")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "source_not_found"


def test_default_source(lab):
    body = lab.client.get("/api/datasets/default-source").json()
    expected = REPO_ROOT.parent / "outpost" / "docs"
    assert body == {"path": str(expected), "exists": expected.is_dir()}


def test_a_source_folder_inside_the_data_folder_is_refused(lab, tmp_path):
    # One dataset first, so <data>/datasets exists and holds text an earlier dataset made.
    create_dataset(lab.data_dir, "first", None)
    inside = lab.data_dir / "datasets"
    before = sorted(path.name for path in inside.iterdir())
    with pytest.raises(LabError) as caught:
        create_dataset(lab.data_dir, "t", str(inside))
    assert caught.value.code == "source_contains_data"
    assert "is inside the lab's own data folder" in caught.value.message
    assert sorted(path.name for path in inside.iterdir()) == before


# ---------------------------------------------------------------- more sources (uploads, pasted text, HTML, PDF)


def post_sources(lab, sources: list[dict], name: str = "d"):
    return lab.client.post("/api/datasets", json={"name": name, "sources": sources})


def upload(lab, name: str, data: bytes) -> dict:
    r = lab.client.post("/api/uploads", files={"file": (name, data, "application/octet-stream")})
    assert r.status_code == 200, r.text
    return r.json()


def whole_text(lab, dataset_id: str) -> str:
    return load_split(lab.data_dir, dataset_id, "train") + load_split(lab.data_dir, dataset_id, "val")


def test_a_folder_an_upload_and_pasted_text_make_three_sources(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "alpha " * 100, "sub/b.txt": "beta " * 100})
    uploaded = upload(lab, "notes.txt", ("gamma " * 50).encode())
    r = post_sources(
        lab,
        [
            {"type": "folder", "path": str(source), "extensions": None},
            {"type": "upload", "id": uploaded["id"]},
            {"type": "text", "title": "Pasted", "text": "delta " * 30},
        ],
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready"
    assert [(s["type"], s["label"], s["files"], s["chars"]) for s in body["sources"]] == [
        ("folder", str(source.resolve()), 2, 1100),
        ("upload", "notes.txt", 1, 300),
        ("text", "Pasted", 1, 180),
    ]
    assert [(f["path"], f["source"]) for f in body["files"]] == [("a.md", 0), ("sub/b.txt", 0), ("notes.txt", 1), ("Pasted", 2)]
    assert body["source_dir"] == str(source.resolve())
    # Each file still gives its last 10% to validation.
    assert body["val_chars"] == 60 + 50 + 30 + 18 + 3 * 2  # a tenth of each of four, and three joins
    assert load_split(lab.data_dir, body["id"], "val").endswith("delta " * 3)
    # The uploaded and pasted text are kept with the dataset; the folder is not copied.
    kept = lab.data_dir / "datasets" / body["id"] / "sources"
    assert sorted(path.name for path in kept.iterdir()) == ["2-notes.txt", "3-Pasted.txt"]
    assert (kept / "3-Pasted.txt").read_text(encoding="utf-8") == "delta " * 30


def test_html_markup_and_script_text_are_not_in_the_dataset(lab, tmp_path):
    page = "<html><head><style>p{}</style></head><body><p>Readable words</p><script>var hidden = 1;</script></body></html>"
    source = make_source(tmp_path, {"page.html": page, "old.htm": "<p>Also read</p>"})
    info = create_dataset(lab.data_dir, "t", str(source))
    train = load_split(lab.data_dir, info.id, "train")
    assert "Readable" in train and "Also" in train
    assert "<" not in train and "hidden" not in train and "p{}" not in train


def wait_built(lab, dataset_id: str, timeout: float = 30.0):
    """The dataset once it is no longer building."""
    deadline = time.monotonic() + timeout
    while (info := read_dataset(lab.data_dir, dataset_id)).status == "building":
        assert time.monotonic() < deadline, "the dataset did not finish building"
        time.sleep(0.02)
    return info


def test_a_text_pdf_is_read_and_a_scan_is_skipped_with_the_reason(lab, tmp_path):
    from test_sources import make_pdf

    source = make_source(tmp_path, {"paper.pdf": make_pdf("Words in a PDF"), "scan.pdf": make_pdf(None)})
    made = create_dataset(lab.data_dir, "t", str(source))
    assert made.status == "building"  # a PDF is never read in the request
    info = wait_built(lab, made.id)
    assert [f["path"] for f in info.files] == ["paper.pdf"]
    assert info.skipped == [{"path": "scan.pdf", "reason": "No text layer; this looks like a scan.", "source": 0}]
    assert whole_text(lab, info.id) == "Words in a PDF"


def test_a_binary_file_named_txt_is_skipped(lab, tmp_path):
    source = make_source(tmp_path, {"fake.txt": b"\x89PNG\r\n\x1a\n\x00\x00\x00", "real.txt": "real " * 20})
    info = create_dataset(lab.data_dir, "t", str(source))
    assert [f["path"] for f in info.files] == ["real.txt"]
    assert info.skipped[0]["path"] == "fake.txt" and "binary" in info.skipped[0]["reason"]
    # An uploaded one is skipped the same way, and a dataset of nothing else is refused.
    uploaded = upload(lab, "photo.txt", b"\x00\x01\x02\x03")
    r = post_sources(lab, [{"type": "upload", "id": uploaded["id"]}])
    assert r.status_code == 400 and r.json()["error"]["code"] == "source_empty"
    assert "photo.txt" in r.json()["error"]["message"] and "binary" in r.json()["error"]["message"]


def test_other_extensions_are_read_only_when_named(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "markdown " * 20, "tool.py": "print('hi')\n" * 10, "data.LOG": "a,b\n1,2\n"})
    plain = post_sources(lab, [{"type": "folder", "path": str(source), "extensions": None}]).json()
    assert [f["path"] for f in plain["files"]] == ["a.md"]
    named = post_sources(lab, [{"type": "folder", "path": str(source), "extensions": ["py", ".log"]}]).json()
    assert [f["path"] for f in named["files"]] == ["a.md", "data.LOG", "tool.py"]
    assert named["sources"][0]["extensions"] == [".py", ".log"]
    r = post_sources(lab, [{"type": "folder", "path": str(source), "extensions": ["../x"]}])
    assert r.status_code == 422


def test_folder_sources_keep_the_two_way_rule_and_are_only_read(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "hello " * 100, "page.html": "<p>hi</p>"})
    before = snapshot(source)
    post_sources(lab, [{"type": "folder", "path": str(source)}, {"type": "sample"}])
    assert snapshot(source) == before
    for folder in [tmp_path, lab.data_dir / "datasets"]:
        r = post_sources(lab, [{"type": "sample"}, {"type": "folder", "path": str(folder)}])
        assert r.status_code == 400 and r.json()["error"]["code"] == "source_contains_data"


def test_the_old_request_body_still_works(lab, tmp_path):
    source = make_source(tmp_path, {"a.md": "hello " * 100})
    body = lab.client.post("/api/datasets", json={"name": "old", "source_dir": str(source)}).json()
    assert body["status"] == "ready" and body["source_dir"] == str(source.resolve())
    assert [(s["type"], s["files"], s["chars"]) for s in body["sources"]] == [("folder", 1, 600)]
    sample = lab.client.post("/api/datasets", json={"name": "old"}).json()
    assert [(s["type"], s["label"]) for s in sample["sources"]] == [("sample", "The built-in sample")]
    # `source_dir` beside `sources` is read first.
    both = lab.client.post(
        "/api/datasets", json={"name": "both", "source_dir": str(source), "sources": [{"type": "text", "title": "t", "text": "x" * 10}]}
    ).json()
    assert [s["type"] for s in both["sources"]] == ["folder", "text"]
    assert lab.client.post("/api/datasets", json={"name": "none", "sources": []}).status_code == 422


def test_a_dataset_made_before_sources_still_loads(lab):
    made = create_dataset(lab.data_dir, "s", None)
    path = lab.data_dir / "datasets" / made.id / "info.json"
    old = json.loads(path.read_text())
    for key in ["sources", "stats", "status", "error"]:
        del old[key]
    path.write_text(json.dumps(old))
    info = get_dataset(lab.data_dir, made.id)
    assert (info.sources, info.stats, info.status) == ([], None, "ready")
    assert load_split(lab.data_dir, made.id, "train")


def test_stats_are_right_on_a_known_text(lab):
    body = post_sources(lab, [{"type": "text", "title": "t", "text": "One fish, two fish.\nRed fish, blue fish.\n"}]).json()
    stats = body["stats"]
    assert (stats["chars"], stats["words"], stats["lines"]) == (41, 8, 2)
    assert stats["top_words"][0] == ["fish", 4]
    assert sorted(stats["top_words"][1:]) == [["blue", 1], ["one", 1], ["red", 1], ["two", 1]]
    assert stats["distinct_chars"] == len(set("One fish, two fish.\nRed fish, blue fish.\n"))
    assert stats["top_chars"][0] == [" ", 6]
    assert {char: count for char, count in stats["top_chars"]}.items() >= {"f": 4, "i": 4, "s": 4, "h": 4}.items()


def test_an_unknown_upload_is_refused(lab):
    r = post_sources(lab, [{"type": "upload", "id": "0123456789ab"}])
    assert r.status_code == 400 and r.json()["error"]["code"] == "upload_not_found"
    r = post_sources(lab, [{"type": "upload", "id": "../../etc"}])
    assert r.json()["error"]["code"] == "upload_not_found"


def _asgi_upload(lab, size: int, content_length: bool) -> tuple[int, int, int, int]:
    """Send an upload of `size` bytes straight to the app, 64 KiB at a time, as a browser
    would; returns (status, bytes the app read, bytes offered, peak memory traced)."""
    boundary = "lab-test-boundary"
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.txt\"\r\n"
        "Content-Type: text/plain\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    chunk = b"a" * 65536
    offered = len(head) + size + len(tail)

    def body():
        yield head
        left = size
        while left:
            yield chunk[: min(len(chunk), left)]
            left -= min(len(chunk), left)
        yield tail

    parts = body()
    read = 0

    async def receive():
        nonlocal read
        piece = next(parts, None)
        if piece is None:
            return {"type": "http.request", "body": b"", "more_body": False}
        read += len(piece)
        return {"type": "http.request", "body": piece, "more_body": True}

    sent = []

    async def send(message):
        sent.append(message)

    headers = [(b"host", b"testserver"), (b"content-type", f"multipart/form-data; boundary={boundary}".encode())]
    if content_length:
        headers.append((b"content-length", str(offered).encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/api/uploads", "raw_path": b"/api/uploads", "query_string": b"",
        "root_path": "", "headers": headers, "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
    }  # fmt: skip
    # Warm the app first with an upload refused up front (it reads and stores nothing).
    # FastAPI builds its table of included routes on the first request an app serves, and
    # that one-off cost grows with every lesson's routes (measured 28 December 2026: a
    # 2 MB upload as the app's first request peaked at 2.30 MB, as its second at 0.19 MB);
    # it is not memory the upload holds, so it is kept out of the measurement.
    async def nothing():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def ignore(message):
        pass

    warm_headers = [*headers[:2], (b"content-length", b"999999999")]
    asyncio.run(lab.app({**scope, "headers": warm_headers}, nothing, ignore))
    tracemalloc.start()
    try:
        asyncio.run(lab.app(scope, receive, send))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    status = next(message["status"] for message in sent if message["type"] == "http.response.start")
    return status, read, offered, peak


def test_a_51_mb_upload_is_refused_without_being_held_in_memory(lab):
    status, read, offered, peak = _asgi_upload(lab, 51_000_000, content_length=False)
    assert status == 413
    assert read < offered  # it stopped reading once the limit was passed
    assert read <= 50_000_000 + 2 * 65536
    assert peak < 5_000_000  # far less than the upload: it was never held whole
    uploads = lab.data_dir / "uploads"
    assert not uploads.exists() or list(uploads.iterdir()) == []  # the part written is gone
    # Said up front, it is refused before a byte of the body is read.
    status, read, _, _ = _asgi_upload(lab, 51_000_000, content_length=True)
    assert (status, read) == (413, 0)


def test_an_upload_just_under_the_limit_is_kept(lab):
    status, _, _, peak = _asgi_upload(lab, 2_000_000, content_length=True)
    assert status == 200 and peak < 2_000_000
    [stored] = (lab.data_dir / "uploads").iterdir()
    assert (stored / "big.txt").stat().st_size == 2_000_000
