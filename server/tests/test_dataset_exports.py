"""Dataset export through the API and bounded, read-only reconstruction of its documents."""

import errno
import io
import json
import os
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from modellab.datasets import records


@pytest.fixture
def separate_export_filesystem(monkeypatch):
    from modellab.downloads.safefs import Folder

    rename = Folder.rename_exclusive

    def cross_device(self, name, destination, target):
        if self.path.name.startswith("modellab-export-") and name == "export":
            raise OSError(errno.EXDEV, "Cross-device rename")
        return rename(self, name, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", cross_device)


def notes(lab, **extra):
    return lab.client.post("/api/datasets", json={
        "name": "April notes",
        "sources": [{"type": "text", "title": title, "text": text}
                    for title, text in [("Snow", "Cold snow.\r\n\r\nBlue skies. 雪"), ("Rain", "Wet.")]],
        **extra,
    }).json()


def test_portable_folder_rebuilds_documents_and_split_rows(lab, tmp_path):
    info = notes(lab)
    folder = tmp_path / "book"
    reply = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(folder)})
    assert reply.status_code == 200, reply.text
    from modellab.datasets.export_read import read_export

    restored = read_export(folder, tmp_path / "restored", max_bytes=100_000)
    assert [doc["path"] for doc in restored["files"]] == ["Snow", "Rain"]
    assert [Path(doc["file"]).read_bytes().decode() for doc in restored["files"]] == ["Cold snow.\r\n\r\nBlue skies. 雪", "Wet."]
    assert restored["sources"] == info["sources"]
    assert [doc["source"] for doc in restored["files"]] == [0, 1]
    original = lab.data_dir / "datasets" / info["id"]
    for short, split in records.FILE_SPLITS.items():
        paths = sorted((folder / "data").glob(f"{split}-*.parquet"))
        assert [p.name for p in paths] == [f"{split}-00000-of-00001.parquet"]
        expected = list(records.iter_rows(records.split_files(original, info["data_files"], short)))
        assert list(records.iter_rows(paths)) == expected
        assert pq.ParquetFile(paths[0]).metadata.row_group(0).column(0).compression != "UNCOMPRESSED"
        assert [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()] == expected
        assert (folder / f"{split}.txt").read_bytes().decode() == records.read_split_text(paths)
    card = (folder / "README.md").read_text()
    for s in ["April notes", "Snow", "Rain", "10%", "Licence", 'load_dataset("parquet"', "Model lab"]:
        assert s in card
    assert lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(folder)}).status_code == 409


def test_private_export_requires_confirmation_and_names_dataset(lab, tmp_path):
    info = notes(lab, private=True)
    endpoint = f"/api/datasets/{info['id']}/export"
    target = tmp_path / "notes"
    for body in ({}, {"folder": str(target)}):
        reply = lab.client.post(endpoint, json=body)
        assert reply.status_code == 409, reply.text
        assert "April notes" in reply.json()["error"]["message"]
    assert not target.exists()
    reply = lab.client.post(endpoint, json={"confirm_private": True})
    assert reply.status_code == 200, reply.text
    with zipfile.ZipFile(io.BytesIO(reply.content)) as zipped:
        card = zipped.read("README.md").decode()
        assert "private" in card.lower() and "April notes" in card
        assert json.loads(zipped.read("model-lab-export.json"))["private"] is True


def test_fresh_folder_only_and_symlink_parent_refused(lab, tmp_path):
    info = notes(lab)
    url = f"/api/datasets/{info['id']}/export"
    outside = tmp_path / "outside"
    outside.mkdir()
    linked = tmp_path / "via-link"
    linked.symlink_to(outside, target_is_directory=True)
    for destination in (outside, linked, linked / "new"):
        assert lab.client.post(url, json={"folder": str(destination)}).is_error
    assert list(outside.iterdir()) == []


def test_export_readback_refuses_redirected_shard_and_expansion(lab, tmp_path):
    from modellab.datasets.export_read import read_export
    from modellab.errors import LabError

    info = notes(lab)
    target = tmp_path / "export"
    assert lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(target)}).is_success
    with pytest.raises(LabError):
        read_export(target, tmp_path / "small", 4)
    shard = next((target / "data").glob("train-*.parquet"))
    elsewhere = tmp_path / "elsewhere"
    shard.rename(elsewhere)
    shard.symlink_to(elsewhere)
    with pytest.raises(LabError):
        read_export(target, tmp_path / "bad", 100_000)


def test_legacy_text_dataset_exports_without_conversion(lab, tmp_path):
    from test_records import make_old_form
    from modellab.datasets.export_read import read_export

    info = notes(lab)
    make_old_form(lab, info["id"])
    source = lab.data_dir / "datasets" / info["id"]
    original = (source / "info.json").read_bytes()
    target = tmp_path / "old"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(target)})
    assert response.status_code == 200, response.text
    restored = read_export(target, tmp_path / "files", 100_000)["files"]
    assert [Path(f["file"]).read_bytes().decode() for f in restored] == ["Cold snow.\r\n\r\nBlue skies. 雪", "Wet."]
    assert (source / "info.json").read_bytes() == original
    assert not (source / "data").exists()


@pytest.mark.parametrize("damage", ["manifest", "shard_path", "legacy_link"])
def test_tampered_dataset_cannot_export_an_external_file(lab, tmp_path, damage):
    from test_records import make_old_form

    info = notes(lab)
    source = lab.data_dir / "datasets" / info["id"]
    dest = tmp_path / "saved"
    outside = tmp_path / "outside"
    if damage == "manifest":
        (source / "info.json").rename(outside)
        (source / "info.json").symlink_to(outside)
    elif damage == "shard_path":
        first = info["data_files"][0]
        (source / first["path"]).rename(outside)
        first["path"] = str(outside)
        (source / "info.json").write_text(json.dumps(info))
    else:
        make_old_form(lab, info["id"])
        (source / "train.txt").rename(outside)
        os.link(outside, source / "train.txt")
    original = outside.read_bytes()
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(dest)})
    assert response.is_error and not dest.exists()
    assert outside.read_bytes() == original


@pytest.mark.parametrize("exchange", ["parent", "stage"])
def test_exchange_at_publication_preserves_replacement(lab, tmp_path, monkeypatch, exchange, separate_export_filesystem):
    from modellab.datasets import export_routes

    info = notes(lab)
    public = tmp_path / "public"
    public.mkdir()
    moved = tmp_path / "moved"
    leaf = "new"
    real = export_routes._check_binding
    swapped = False

    def swap(directory, name, stage):
        nonlocal swapped
        if not swapped and directory.path == public and name.startswith(".modellab-export-"):
            swapped = True
            old = public if exchange == "parent" else public / name
            old.rename(moved)
            old.mkdir()
            (old / "keep").write_text("untouched")
        real(directory, name, stage)

    monkeypatch.setattr(export_routes, "_check_binding", swap)
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(public / leaf)})
    assert swapped
    assert response.is_error and not (public / leaf).exists()
    assert next(public.rglob("keep")).read_text() == "untouched"
    assert not (moved / leaf).exists()


def test_export_checks_archive_and_destination_free_space(lab, tmp_path, monkeypatch):
    from modellab.downloads.safefs import Folder

    info = notes(lab)
    target = tmp_path / "full"
    monkeypatch.setattr(Folder, "free_bytes", lambda self: 1)
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(target)})
    assert response.status_code == 507 and not target.exists()


def test_compressed_shards_roll_over_and_preserve_order(lab, tmp_path, monkeypatch):
    from modellab.datasets import export
    from modellab.datasets.export_read import read_export

    info = notes(lab)
    dataset = lab.data_dir / "datasets" / info["id"]
    monkeypatch.setattr(export, "SHARD_BYTES", 4)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 1)
    identity = dataset.stat()
    export.write_export([], tmp_path, lambda *_: None, dataset=dataset, info=info,
                        identity=(identity.st_dev, identity.st_ino), zipped=False)
    target = tmp_path / "export"
    pieces = sorted((target / "data").glob("train-*.parquet"))
    assert len(pieces) >= 2
    assert [p.name for p in pieces] == [f"train-{i:05d}-of-{len(pieces):05d}.parquet" for i in range(len(pieces))]
    assert list(records.iter_rows(pieces)) == list(records.iter_rows(records.split_files(dataset, info["data_files"], "train")))
    restored = read_export(target, tmp_path / "files", 100_000)
    assert restored["files"][0]["chars"] == info["files"][0]["chars"]


@pytest.mark.parametrize("convert", [False, True])
def test_historical_missing_document_lengths_preserve_split_text(lab, tmp_path, convert):
    from test_records import make_old_form
    from modellab.datasets.export_read import read_export

    info = notes(lab)
    make_old_form(lab, info["id"])
    source = lab.data_dir / "datasets" / info["id"]
    path = source / "info.json"
    old = json.loads(path.read_bytes())
    old["files"] = []
    path.write_text(json.dumps(old))
    if convert:
        assert lab.client.post(f"/api/datasets/{info['id']}/convert").is_success
    target = tmp_path / "export"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(target)})
    assert response.status_code == 200, response.text
    for short, name in records.FILE_SPLITS.items():
        assert (target / f"{name}.txt").read_bytes() == (source / f"{short}.txt").read_bytes()
    (doc,) = read_export(target, tmp_path / "files", 100_000)["files"]
    assert doc["train_chars"] == old["train_chars"]
    assert "original document boundaries were unavailable" in (target / "README.md").read_text()


@pytest.mark.parametrize("provenance", ["folder", "missing", "mixed"])
def test_legacy_origin_survives_export_and_reimport(lab, tmp_path, provenance):
    from test_dataset_builds import wait_built
    from test_records import make_old_form

    info = notes(lab)
    make_old_form(lab, info["id"])
    manifest = lab.data_dir / "datasets" / info["id"] / "info.json"
    old = json.loads(manifest.read_bytes())
    if provenance == "mixed":
        # The two sources remain known, but the rows can no longer be attributed
        # to either one because this old manifest has no document boundaries.
        old["files"] = []
        index = len(old["sources"])
    else:
        del old["sources"]
        for doc in old["files"]:
            del doc["source"]
        old["source_dir"] = "/previous/computer/notes" if provenance == "folder" else None
        index = 0
    manifest.write_text(json.dumps(old))
    dest = tmp_path / "export"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(dest)})
    assert response.status_code == 200, response.text
    marker = json.loads((dest / "model-lab-export.json").read_bytes())
    assert len(marker["sources"]) == index + 1
    source = marker["sources"][index]
    if provenance == "folder":
        assert source["type"] == "folder" and source["path"] == old["source_dir"]
    else:
        assert source["type"] == "unknown" and "not recorded" in source["label"]
    assert source["label"] in (dest / "README.md").read_text()
    if provenance == "mixed":
        assert marker["sources"][:index] == old["sources"]
    for split in records.FILE_SPLITS.values():
        assert {r["source"] for r in records.iter_rows(sorted((dest / "data").glob(f"{split}-*.parquet")))} == {index}
    made = lab.client.post("/api/datasets", json={"name": "Restored", "sources": [{"type": "folder", "path": str(dest)}]})
    assert made.is_success, made.text
    rebuilt = wait_built(lab, made.json()["id"])
    assert rebuilt.status == "ready", rebuilt.error
    assert {d["source"] for d in rebuilt.files} == {index}
    assert rebuilt.sources[index]["type"] == source["type"]
    if provenance == "folder":
        assert rebuilt.sources[index]["path"] == old["source_dir"]


@pytest.mark.parametrize("convert", [False, True])
def test_legacy_plausible_lengths_with_misplaced_joins_preserve_stored_data(lab, tmp_path, convert):
    from test_records import make_old_form
    from modellab.datasets.export_read import read_export

    info = notes(lab)
    make_old_form(lab, info["id"])
    source = lab.data_dir / "datasets" / info["id"]
    train = source / "train.txt"
    # Aggregate lengths still match. The separator where the old manifest says
    # one document ends has disappeared, so only the original splits are known.
    before = train.read_bytes()
    assert b"\n\nWet." in before
    train.write_bytes(before.replace(b"\n\nWet.", b"xyWet."))
    if convert:
        response = lab.client.post(f"/api/datasets/{info['id']}/convert")
        assert response.is_success
        converted = response.json()
    dest = tmp_path / "out"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(dest)})
    assert response.status_code == 200, response.text
    for short, name in records.FILE_SPLITS.items():
        assert (dest / f"{name}.txt").read_bytes() == (source / f"{short}.txt").read_bytes()
        if convert:
            original = records.iter_rows(records.split_files(source, converted["data_files"], short))
            exported = records.iter_rows(sorted((dest / "data").glob(f"{name}-*.parquet")))
            assert list(exported) == list(original)
    (restored,) = read_export(dest, tmp_path / "restored", 100_000)["files"]
    assert Path(restored["file"]).read_bytes() == train.read_bytes() + (source / "val.txt").read_bytes()
    assert restored["train_chars"] == len(train.read_bytes().decode())


def test_swapping_wrapper_inside_exclusive_rename_cannot_publish_the_replacement(lab, tmp_path, monkeypatch, separate_export_filesystem):
    from modellab.downloads.safefs import Folder

    info = notes(lab)
    parent = tmp_path / "exports"
    parent.mkdir()
    moved = tmp_path / "original-wrapper"
    real = Folder.rename_exclusive
    swapped = []

    def exchange(self, name, destination, target):
        if destination.path == parent and target == "new" and name == "payload":
            (wrapper,) = parent.glob(".modellab-export-*")
            wrapper.rename(moved)
            wrapper.mkdir()
            (wrapper / "keep").write_text("someone else's file")
            swapped.append(wrapper)
        return real(self, name, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", exchange)
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(parent / "new")})
    assert swapped
    assert (swapped[0] / "keep").read_text() == "someone else's file"
    assert response.status_code == 200, response.text
    assert (parent / "new" / "README.md").is_file()
    assert "staging" in response.json()["notice"].lower()


def test_copy_failure_retains_and_identifies_ambiguous_staging(lab, tmp_path, monkeypatch, separate_export_filesystem):
    from modellab.downloads.safefs import Folder

    info = notes(lab)
    parent = tmp_path / "exports"
    parent.mkdir()
    real = Folder.open
    replacement = []

    def fail_after_first_copy(self, name, mode):
        if mode == "xb" and name.startswith("train-") and self.path.is_relative_to(parent):
            readme = self.path.parent / "README.md"
            readme.rename(readme.with_suffix(".old"))
            readme.write_text("keep after copy failure")
            replacement.append(readme)
            raise OSError("Copy interrupted")
        return real(self, name, mode)

    monkeypatch.setattr(Folder, "open", fail_after_first_copy)
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(parent / "new")})
    assert response.is_error and not (parent / "new").exists()
    assert replacement and replacement[0].read_text() == "keep after copy failure"
    (stage,) = parent.glob(".modellab-export-*")
    assert str(stage) in response.json()["error"]["hint"]


@pytest.mark.parametrize("mixed", [False, True])
def test_converted_split_rows_roundtrip_through_dataset_api(lab, tmp_path, mixed):
    from test_dataset_builds import wait_built
    from test_records import make_old_form

    first = notes(lab, private=True)
    make_old_form(lab, first["id"])
    source = lab.data_dir / "datasets" / first["id"]
    path = source / "train.txt"
    path.write_bytes(path.read_bytes().replace(b"\n\nWet.", b"xyWet."))
    converted = lab.client.post(f"/api/datasets/{first['id']}/convert").json()
    target = tmp_path / "legacy"
    exported = lab.client.post(f"/api/datasets/{first['id']}/export", json={"folder": str(target), "confirm_private": True})
    assert exported.status_code == 200, exported.text
    inputs = [{"type": "folder", "path": str(target)}]
    if mixed:
        ordinary = tmp_path / "ordinary"
        ordinary.mkdir()
        (ordinary / "Before.md").write_text("before 123456789")
        inputs = [{"type": "folder", "path": str(ordinary)}, *inputs,
                  {"type": "text", "title": "After", "text": "after 0123456789"}]
    made = lab.client.post("/api/datasets", json={"name": "Joined", "sources": inputs})
    restored = wait_built(lab, made.json()["id"])
    assert restored.status == "ready", restored.error
    assert restored.private
    output = lab.data_dir / "datasets" / restored.id
    for short in records.FILE_SPLITS:
        previous = list(records.iter_rows(records.split_files(source, converted["data_files"], short)))
        actual = list(records.iter_rows(records.split_files(output, restored.data_files, short)))
        if mixed:
            assert actual[0]["doc"] == "Before.md" and actual[-1]["doc"] == "After"
            assert actual[-1]["doc_index"] == previous[-1]["doc_index"] + 2
            actual = actual[1:-1]
            previous = [{**r, "source": r["source"] + 1, "doc_index": r["doc_index"] + 1} for r in previous]
        assert actual == previous
    # Export the rebuilt records a second time. The persisted split description
    # must identify their historical layout even after the old info is gone.
    second = tmp_path / "again"
    response = lab.client.post(f"/api/datasets/{restored.id}/export", json={"folder": str(second), "confirm_private": True})
    assert response.status_code == 200, response.text
    assert json.loads((second / "model-lab-export.json").read_bytes())["stored_split_rows"]
    again = lab.client.post("/api/datasets", json={"name": "Again", "sources": [{"type": "folder", "path": str(second)}]})
    replay = wait_built(lab, again.json()["id"])
    assert replay.status == "ready", replay.error
    assert replay.files == restored.files
    assert replay.stats == restored.stats
    assert [(s["type"], s["files"], s["chars"]) for s in replay.sources] == [
        (s["type"], s["files"], s["chars"]) for s in restored.sources
    ]
    if mixed:
        assert [(d["path"], d["format"]) for d in replay.files] == [
            ("Before.md", "md"), ("Dataset text", "text"), ("After", "text")
        ]
    for short in records.FILE_SPLITS:
        rebuilt = records.iter_rows(records.split_files(output, restored.data_files, short))
        repeat = records.iter_rows(records.split_files(lab.data_dir / "datasets" / replay.id, replay.data_files, short))
        assert list(repeat) == list(rebuilt)
    if mixed:
        # The same historical segment may occur several times among ordinary
        # documents. Each segment keeps its own per-split extent in the marker.
        twice = lab.client.post("/api/datasets", json={"name": "Two segments", "sources": [
            {"type": "folder", "path": str(second)}, {"type": "folder", "path": str(target)},
        ]})
        combined = wait_built(lab, twice.json()["id"])
        final = tmp_path / "two-segments"
        exported = lab.client.post(f"/api/datasets/{combined.id}/export", json={"folder": str(final), "confirm_private": True})
        assert exported.is_success, exported.text
        reread = lab.client.post("/api/datasets", json={"name": "Preserved", "sources": [{"type": "folder", "path": str(final)}]})
        same = wait_built(lab, reread.json()["id"])
        assert same.status == "ready", same.error
        assert same.files == combined.files and same.stats == combined.stats
        assert sum("stored_documents" in doc for doc in same.files) == 2
        for short in records.FILE_SPLITS:
            def split_rows(dataset):
                paths = records.split_files(lab.data_dir / "datasets" / dataset.id, dataset.data_files, short)
                return list(records.iter_rows(paths))
            assert split_rows(same) == split_rows(combined)



@pytest.mark.parametrize("folder", [False, True])
def test_private_mark_changed_during_export_is_checked_before_release(lab, tmp_path, monkeypatch, folder):
    from modellab.datasets import builds

    info = notes(lab)
    original = builds._read_in_child
    path = lab.data_dir / "datasets" / info["id"] / "info.json"

    def mark_private(*args, **kwargs):
        result = original(*args, **kwargs)
        saved = json.loads(path.read_bytes())
        saved["private"] = True
        path.write_text(json.dumps(saved))
        return result

    monkeypatch.setattr(builds, "_read_in_child", mark_private)
    dest = tmp_path / "release"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(dest)} if folder else {})
    assert response.status_code == 409, response.status_code
    assert info["name"] in response.json()["error"]["message"]
    assert not dest.exists()


def test_repeated_row_metadata_is_charged_before_writing_historical_sidecar(tmp_path):
    import gzip
    import pyarrow as pa
    from modellab.datasets.export_read import MARKER, read_export
    from modellab.errors import LabError

    source = tmp_path / "export"
    data = source / "data"
    data.mkdir(parents=True)
    count = 90
    name = "long-label-" * 500
    for split, n in [("train", count), ("validation", 1)]:
        rows = [{"text": "x", "doc": name, "source": 0, "position": i,
                 "doc_index": 0, "chars": 1} for i in range(n)]
        pq.write_table(pa.Table.from_pylist(rows, schema=records.record_schema()), data / f"{split}-00000-of-00001.parquet",
                       compression="zstd")
    (source / MARKER).write_text(json.dumps({
        "version": 1, "private": False, "sources": [{"type": "unknown", "label": "Missing"}],
        "files": [{"path": "Recovered", "chars": count + 1, "source": 0}],
        "shards": {"train": 1, "validation": 1}, "stored_split_rows": True, "train_chars": count,
    }))
    limit = 50_000
    assert sum(p.stat().st_size for p in data.iterdir()) < limit
    stage = tmp_path / "stage"
    with pytest.raises(LabError, match="space allowed"):
        read_export(source, stage, limit)
    (partial,) = stage.glob("*train*gz")
    with gzip.open(partial, "rb") as saved:
        assert 0 < len(saved.read()) <= limit


def test_successful_cross_device_export_reports_empty_wrapper(lab, tmp_path, separate_export_filesystem):
    info = notes(lab)
    parent = tmp_path / "other-disk"
    parent.mkdir()
    dest = parent / "new"
    response = lab.client.post(f"/api/datasets/{info['id']}/export", json={"folder": str(dest)})
    assert response.is_success, response.text
    (wrapper,) = parent.glob(".modellab-export-*")
    assert not list(wrapper.iterdir()) and str(wrapper) in response.json()["notice"]
    assert (dest / "README.md").is_file()
