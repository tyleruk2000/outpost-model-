"""New sources through the ordinary dataset request and its child processes."""

import pytest

from modellab.datasets import builds, store
from test_datasets import upload, wait_built


def test_chosen_fields_and_format_shares_in_a_mixed_dataset(lab, tmp_path, child_reads):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "writing.csv").write_text('title,body\nOne,red\nTwo,blue\n')
    uploaded = upload(lab, "lines.jsonl", b'{"entry":"green","id":1}\n')
    body = {"sources": [
        {"type": "folder", "path": str(folder), "text_column": "body"},
        {"type": "upload", "id": uploaded["id"], "text_column": "entry"},
        {"type": "text", "title": "Pasted", "text": "ink"},
    ], "name": "Three sources"}
    made = lab.client.post("/api/datasets", json=body)
    assert made.status_code == 200, made.text
    assert made.json()["status"] == "building"
    info = wait_built(lab, made.json()["id"])
    assert info.status == "ready", info.error
    assert info.preview == "red\n\nblue\n\ngreen\n\nink"
    assert info.stats["by_format"] == [
        {"format": "csv", "chars": 9, "share": 9 / 17},
        {"format": "jsonl", "chars": 5, "share": 5 / 17},
        {"format": "text", "chars": 3, "share": 3 / 17},
    ]
    assert info.stats["by_source"] == [
        {"source": index, "chars": count, "share": count / 17} for index, count in enumerate((9, 5, 3))
    ]


@pytest.mark.parametrize("extension", ["epub", "docx", "odt", "rst", "org", "tex", "csv", "jsonl"])
def test_new_suffixes_always_plan_a_child(lab, tmp_path, extension):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / f"small.{extension}").write_bytes(b"x")
    checked = builds.check_sources(lab.data_dir, str(tmp_path / "work"), None)
    assert builds.needs_background(lab.data_dir, checked)


def test_site_and_zim_request_validation_happens_before_a_build(lab):
    for source in [
        {"type": "site", "start_url": "https://example.org", "same_host_only": False},
        {"type": "site", "start_url": "https://example.org", "max_pages": 2001},
        {"type": "zim", "path": "/archive.zim"},
        {"type": "zim", "path": "/archive.zim", "title_prefix": "A", "article_count": 1},
    ]:
        assert lab.client.post("/api/datasets", json={"name": "d", "sources": [source]}).status_code == 422
    assert store.list_datasets(lab.data_dir) == []


def test_sites_and_library_paths_checked_without_reading(lab, tmp_path):
    for source, code in [
        ({"type": "site", "start_url": "http://127.0.0.1/private"}, "fetch_failed"),
        ({"type": "outpost", "path": str(lab.data_dir)}, "source_contains_data"),
        ({"type": "export", "path": str(tmp_path / "missing")}, "source_not_found"),
    ]:
        response = lab.client.post("/api/datasets", json={"name": "d", "sources": [source]})
        assert response.json()["error"]["code"] == code, response.text
    assert store.list_datasets(lab.data_dir) == []


def test_export_restores_rows_and_private_mark_through_the_dataset_api(lab, tmp_path):
    from modellab.datasets import records

    created = lab.client.post("/api/datasets", json={"name": "Diary", "private": True, "sources": [
        {"type": "text", "title": "Opening", "text": "One.\r\n\r\nTwo longer thoughts.\n\nThree."},
        {"type": "text", "title": "Closing", "text": "Go."},
    ]}).json()
    folder = tmp_path / "portable"
    exported = lab.client.post(f"/api/datasets/{created['id']}/export", json={"folder": str(folder), "confirm_private": True})
    assert exported.status_code == 200, exported.text

    def rows(info):
        datadir = lab.data_dir / "datasets" / info.id
        return [list(records.iter_rows(records.split_files(datadir, info.data_files, split))) for split in records.FILE_SPLITS]

    simply = lab.client.post("/api/datasets", json={"name": "Read again", "source_dir": str(folder)})
    assert simply.json()["status"] == "building"
    restored = wait_built(lab, simply.json()["id"])
    assert restored.status == "ready", restored.error
    assert rows(restored) == rows(store.get_dataset(lab.data_dir, created["id"]))
    assert restored.private
    assert [(entry["label"], entry["chars"]) for entry in restored.sources] == [("Opening", 36), ("Closing", 3)]

    mixed = lab.client.post("/api/datasets", json={"name": "Mixed", "sources": [
        {"type": "sample"}, {"type": "export", "path": str(folder)}, {"type": "text", "title": "End", "text": "End"},
    ]})
    info = wait_built(lab, mixed.json()["id"])
    assert info.status == "ready", info.error
    assert info.private and [entry["source"] for entry in info.files] == [0, 1, 2, 3]
    assert [entry["label"] for entry in info.sources[1:]] == ["Opening", "Closing", "End"]


def test_outpost_build_reports_progress_and_only_reads_named_library(lab, tmp_path):
    from test_dataset_builds import Recorder
    from modellab.datasets.sources import OutpostSource

    library = tmp_path / "outpost"
    path = library / "library" / "documents" / "work" / "saved.txt"
    path.parent.mkdir(parents=True)
    path.write_text("A preserved document.")
    before = {p: p.stat().st_mtime_ns for p in library.rglob("*")}
    bus = Recorder()
    made = store.create_dataset(lab.data_dir, "Outpost", sources=[OutpostSource(type="outpost", path=str(library))], bus=bus)
    assert made.status == "building"
    info = wait_built(lab, made.id)
    assert info.status == "ready", info.error
    assert info.preview == "A preserved document."
    assert before == {p: p.stat().st_mtime_ns for p in library.rglob("*")}
    assert any(e.get("stage") == "documents" and e["done"] == 1 for e in bus.events)


def test_fetch_uses_structured_text_format_before_generic_text_type():
    from modellab.datasets.fetch import Fetched, fetched_kind

    for media, url, kind in [
        ("text/csv", "https://example.org/table", "csv"),
        ("application/x-ndjson", "https://example.org/lines", "jsonl"),
        ("text/plain", "https://example.org/book.csv", "csv"),
        ("application/epub+zip", "https://example.org/book", "epub"),
        ("text/html", "https://example.org/table.csv", "html"),
    ]:
        assert fetched_kind(Fetched(url, url, "", media, None, b"")) == kind


def test_cancelling_a_zim_build_reaps_the_helper(lab, tmp_path, monkeypatch):
    import os
    import time

    if not hasattr(os, "killpg"):
        pytest.skip("Process groups require POSIX")
    archive = tmp_path / "selected.zim"
    archive.write_bytes(b"Fixture")
    started = tmp_path / "started"
    helper = tmp_path / "zimdump"
    helper.write_text("#!/usr/bin/python3\nimport os, pathlib, time\n"
                      "pathlib.Path(os.environ['FIXTURE_PID_FILE']).write_text(str(os.getpid()))\n"
                      "time.sleep(60)\n")
    helper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("FIXTURE_PID_FILE", str(started))
    response = lab.client.post("/api/datasets", json={
        "name": "Cancellable", "sources": [{"type": "zim", "path": str(archive), "article_count": 1}],
    })
    created = response.json()
    assert created["status"] == "building"
    deadline = time.monotonic() + 10
    while not started.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert started.is_file(), store.read_dataset(lab.data_dir, created["id"]).error
    pid = int(started.read_text())
    assert lab.client.post(f"/api/datasets/{created['id']}/cancel").json()["status"] == "failed"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        pytest.fail("zimdump continued running after the build was cancelled")


def test_statistics_include_sources_whose_documents_were_skipped(lab, tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    (folder / "unreadable.txt").write_bytes(b"\x00")
    body = {"name": "Two sources", "sources": [
        {"type": "folder", "path": str(folder)}, {"type": "text", "title": "T", "text": "Kept"},
    ]}
    info = lab.client.post("/api/datasets", json=body).json()
    assert info["stats"]["by_source"] == [
        {"source": 0, "chars": 0, "share": 0}, {"source": 1, "chars": 4, "share": 1},
    ]


@pytest.mark.parametrize("name", ["small.csv", "large.txt"])
def test_folder_files_are_bound_to_the_selected_folder_at_read_time(lab, tmp_path, monkeypatch, name):
    from modellab.datasets import build_process
    from test_dataset_builds import Recorder

    folder = tmp_path / "selected"
    folder.mkdir()
    outer = tmp_path / "unselected"
    outer.mkdir()
    (folder / name).write_text("text\noriginal\n")
    (outer / name).write_text("text\nother text\n")
    checked = builds.check_sources(lab.data_dir, str(folder), None)
    stage = tmp_path / "staging"
    stage.mkdir()
    manifest, _ = builds._gather(lab.data_dir, "test", checked, stage, Recorder(), lambda: False)
    folder.rename(tmp_path / "old")
    folder.symlink_to(outer, target_is_directory=True)
    monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 1)
    result = build_process.read_files(manifest, stage)
    assert result["files"] == [] and result["skipped"][0]["path"] == name
    assert result["preview"] == ""


def test_folder_discovery_bounds_ignored_files_and_allows_an_internal_file_link(tmp_path, monkeypatch):
    from modellab.datasets import extract
    from modellab.errors import LabError

    plain = tmp_path / "chosen.txt"
    plain.write_text("A single file.")
    (tmp_path / "alias.md").symlink_to(plain)
    assert [name for name, _, _ in extract.find_files(tmp_path, None)] == ["alias.md", "chosen.txt"]
    monkeypatch.setattr(extract, "MAX_FOLDER_ENTRIES", 2, raising=False)
    (tmp_path / "ignored.bin").write_bytes(b"")
    with pytest.raises(LabError, match="entries"):
        extract.find_files(tmp_path, None)


def test_streaming_keeps_the_original_open_file_between_passes(lab, tmp_path, monkeypatch):
    from modellab.datasets import build_process
    from test_dataset_builds import Recorder

    folder = tmp_path / "notes"
    folder.mkdir()
    source = folder / "book.txt"
    original = "Continuous text " * 40
    source.write_text(original)
    elsewhere = tmp_path / "second.txt"
    elsewhere.write_text("Different content. " * 40)
    checked = builds.check_sources(lab.data_dir, str(folder), None)
    stage = tmp_path / "build"
    stage.mkdir()
    manifest, _ = builds._gather(lab.data_dir, "test", checked, stage, Recorder(), lambda: False)
    read = build_process.decode_stream
    passes = 0

    def swapped_after_first_pass(file, *args, **kwargs):
        nonlocal passes
        yield from read(file, *args, **kwargs)
        passes += 1
        if passes == 1:
            source.rename(folder / "moved")
            source.symlink_to(elsewhere)

    monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 1)
    monkeypatch.setattr(build_process, "decode_stream", swapped_after_first_pass)
    result = build_process.read_files(manifest, stage)
    assert passes == 3 and result["preview"] == original[:build_process.PREVIEW_CHARS]
    assert result["files"][0]["chars"] == len(original)


def test_discovery_skips_hardlinked_files_and_bounds_quick_planning(lab, tmp_path):
    import os

    folder = tmp_path / "posts"
    folder.mkdir()
    outside = tmp_path / "external.txt"
    outside.write_text("a separate file")
    os.link(outside, folder / "linked.txt")
    for index in range(130):
        (folder / f"{index}.unknown").touch()
    (folder / "small.txt").write_text("Readable")
    response = lab.client.post("/api/datasets", json={"name": "Capped discovery", "source_dir": str(folder)})
    assert response.json()["status"] == "building"
    info = wait_built(lab, response.json()["id"])
    assert info.preview == "Readable" and len(info.files) == 1


def test_small_local_file_is_ready_after_reading_in_a_child(lab, child_reads, tmp_path, monkeypatch):
    import dataset_children

    folder = tmp_path / "writing"
    folder.mkdir()
    (folder / "text.md").write_text("A small document.")
    monkeypatch.setattr(builds, "READ", dataset_children.read_require_child)
    # Whether the folder is listed within the request's quick look is a matter of how
    # busy the machine is, not what this test is about: the next test covers a slow look.
    monkeypatch.setattr(builds, "QUICK_SCAN_SECONDS", builds.BUILD_SECONDS)
    info = store.create_dataset(lab.data_dir, "Small file", source_dir=str(folder))
    assert info.status == "ready" and info.preview == "A small document."
    assert store.create_dataset(lab.data_dir, "Sample").status == "ready"


def test_a_folder_not_listed_within_the_quick_look_is_built_in_the_background(lab, child_reads, tmp_path, monkeypatch):
    folder = tmp_path / "writing"
    folder.mkdir()
    (folder / "text.md").write_text("A small document.")
    monkeypatch.setattr(builds, "QUICK_SCAN_SECONDS", 0.0)
    info = store.create_dataset(lab.data_dir, "Small file", source_dir=str(folder))
    assert info.status == "building"
    built = wait_built(lab, info.id)
    assert built.status == "ready" and built.preview == "A small document.", built.error


@pytest.mark.parametrize("change", ["same_size", "growth"])
def test_streaming_rejects_a_document_edited_in_place_between_passes(tmp_path, monkeypatch, change):
    from modellab.datasets import build_process
    from modellab.errors import LabError

    path = tmp_path / "mutable.txt"
    path.write_bytes(b"original " * 100)
    manifest = [{"file": str(path), "kind": "text", "source": 0, "path": "mutable.txt"}]
    original_reader = build_process.decode_stream
    passes = 0

    def edit(file, *args, **kwargs):
        nonlocal passes
        yield from original_reader(file, *args, **kwargs)
        passes += 1
        if passes == 1:
            path.write_bytes(b"modified " * (100 if change == "same_size" else 500))

    monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 1)
    monkeypatch.setattr(build_process, "PIECE_BYTES", 100)
    monkeypatch.setattr(build_process, "decode_stream", edit)
    with pytest.raises(LabError, match="changed"):
        build_process.read_files(manifest, tmp_path / "built")
    assert not (tmp_path / "built" / "result.json").exists()
