"""Whole-file writes (lab-hhq.7): `safefs.write_atomic` and `write_json_atomic`, and the
run and tokeniser manifests that use them. A manifest write reaches the disk (fsync of
the file and of its folder) and keeps the bytes it had before."""
import json
import os
import stat
from pathlib import Path

import pytest

from modellab.downloads import safefs
from modellab.training.runs import RunStore

CONFIG = {"dataset_id": "abc", "steps": 120, "learning_rate": 3e-3, "name": "Ünï"}


def _described(fd: int) -> str:
    """What `fd` is open on: "<name>" for a file, "<name>/" for a folder."""
    try:
        path = os.readlink(f"/proc/self/fd/{fd}")  # Linux
    except OSError:
        import fcntl

        path = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0").decode()  # macOS
    return Path(path).name + ("/" if stat.S_ISDIR(os.fstat(fd).st_mode) else "")


@pytest.fixture
def fsyncs(monkeypatch):
    """What each os.fsync call was given, in order, as `_described` names it."""
    seen = []
    real = os.fsync

    def recording(fd):
        seen.append(_described(fd))
        return real(fd)

    monkeypatch.setattr(os, "fsync", recording)
    return seen


def test_write_atomic_replaces_the_file_whole_and_reaches_the_disk(tmp_path, fsyncs):
    path = tmp_path / "record.json"
    path.write_bytes(b"old")
    safefs.write_atomic(path, b"new bytes")
    assert path.read_bytes() == b"new bytes"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["record.json"]
    assert fsyncs == [".record.json.tmp", f"{tmp_path.name}/"]


def test_write_atomic_without_durable_only_renames(tmp_path, fsyncs):
    path = tmp_path / "record.json"
    safefs.write_atomic(path, b"x", durable=False)
    assert path.read_bytes() == b"x"
    assert fsyncs == []


def test_write_atomic_never_writes_through_a_link_at_its_temporary_name(tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / ".record.json.tmp").symlink_to(outside)
    safefs.write_atomic(folder / "record.json", b"new")
    assert outside.read_bytes() == b"keep"
    assert (folder / "record.json").read_bytes() == b"new"


def test_write_atomic_needs_the_folder_to_exist(tmp_path):
    with pytest.raises(FileNotFoundError):
        safefs.write_atomic(tmp_path / "missing" / "record.json", b"x")


def test_write_json_atomic_writes_indented_json(tmp_path):
    path = tmp_path / "info.json"
    value = {"b": "é", "a": [1, None]}
    safefs.write_json_atomic(path, value)
    assert path.read_bytes() == json.dumps(value, indent=2).encode("utf-8")


def test_run_manifests_keep_their_bytes(tmp_path):
    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)
    directory = tmp_path / "data" / "runs" / run.id
    store.set_status(run.id, "running")
    store.append_metric(run.id, {"type": "run.step", "step": 3, "loss": 4.5})
    store.update_status(run.id, {"warning": "Ünï"})
    for name in ("status.json", "config.json"):
        raw = (directory / name).read_bytes()
        assert raw == json.dumps(json.loads(raw), indent=2).encode("utf-8")
    assert json.loads((directory / "status.json").read_bytes())["warning"] == "Ünï"
    assert not [p for p in directory.iterdir() if p.name.endswith(".tmp")]


def test_every_run_manifest_write_reaches_the_disk(tmp_path, fsyncs):
    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)
    assert fsyncs == [".status.json.tmp", f"{run.id}/", ".config.json.tmp", f"{run.id}/"]
    for write in (lambda: store.set_status(run.id, "running"),
                  lambda: store.append_metric(run.id, {"type": "run.step", "step": 1, "loss": 4.5}),
                  lambda: store.update_status(run.id, {"warning": None})):
        fsyncs.clear()
        write()
        assert fsyncs == [".status.json.tmp", f"{run.id}/"]


def test_tokeniser_manifests_reach_the_disk_and_keep_their_bytes(lab, tmp_path, fsyncs):
    from modellab.datasets.store import create_dataset
    from modellab.tokenisers.store import create_tokeniser

    source = tmp_path / "src"
    source.mkdir()
    (source / "one.txt").write_text("ab" * 20 + "Ünï" * 5, encoding="utf-8")
    dataset_id = create_dataset(lab.data_dir, "t", str(source)).id
    fsyncs.clear()
    info = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset_id, "char", None)
    folder = f"{info.id}/"
    # The rules are written, then info.json says "ready".
    assert [name for name in fsyncs if name in (".info.json.tmp", ".tokeniser.json.tmp", folder)] == [
        ".tokeniser.json.tmp", folder, ".info.json.tmp", folder]
    raw = (lab.data_dir / "tokenisers" / info.id / "info.json").read_bytes()
    assert raw == json.dumps(json.loads(raw), indent=2).encode("utf-8")


def test_a_local_shard_manifest_reaches_the_disk_and_keeps_its_bytes(tmp_path, fsyncs):
    from modellab.datasets import encoded

    manifest = {"version": 1, "shards": [{"name": "train-0.bin", "tokens": 3}], "label": "Ünï"}
    encoded._write_manifest(tmp_path, manifest)
    assert (tmp_path / "manifest.json").read_bytes() == json.dumps(manifest, indent=2).encode("utf-8")
    assert fsyncs == [".manifest.json.tmp", f"{tmp_path.name}/"]
