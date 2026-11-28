from pathlib import Path

import pytest

from modellab.config import REPO_ROOT
from modellab.datasets.store import create_dataset, get_dataset, list_datasets, load_split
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
            "a/notes.rst": "not read",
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
