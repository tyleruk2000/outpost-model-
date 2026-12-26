"""Start-up removal of an empty staging folder left by a removal killed before its record.

Owner's decision (6 December 2026): at start-up the lab removes a `.retire-<32 hex>`
folder only when it is completely empty, was made by the lab (exact name, a private
directory owned by the lab's user, sitting directly in a run's folder inside an
enrolled data folder) and no removal record names it. Anything else is left alone.
The removal is `rmdir` on a held directory handle, which cannot remove a non-empty
folder; nothing here deletes recursively.
"""
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from conftest import running_lab
from modellab.training.retention import retire as retention_retire
from test_retention_preview import managed_root, native  # noqa: F401


@pytest.fixture
def run_folder(managed_root):
    with running_lab(managed_root) as lab:
        run_id = native(lab)
    return managed_root / "runs" / run_id


def stage(parent, name=None, mode=0o700):
    path = parent / (name or ".retire-" + uuid4().hex)
    path.mkdir(mode=mode)
    path.chmod(mode)
    return path


def start(root):
    with running_lab(root):
        pass


def test_empty_unreferenced_stage_in_a_run_folder_is_removed_at_start_up(run_folder, managed_root):
    left = stage(run_folder)
    before = sorted(path.name for path in run_folder.iterdir() if path != left)
    start(managed_root)
    assert not left.exists()
    assert sorted(path.name for path in run_folder.iterdir()) == before


def test_a_stage_with_anything_in_it_is_kept(run_folder, managed_root):
    full = stage(run_folder)
    (full / "weights").write_bytes(b"kept")
    nested = stage(run_folder)
    (nested / "inner").mkdir()
    start(managed_root)
    assert (full / "weights").read_bytes() == b"kept" and (nested / "inner").is_dir()


def test_a_stage_named_by_a_removal_record_is_kept(run_folder, managed_root, monkeypatch):
    named = stage(run_folder)
    other = stage(run_folder)
    record = SimpleNamespace(stage_name=named.name)
    monkeypatch.setattr(retention_retire, "_read_intent", lambda control: (record, b"{}"))
    monkeypatch.setattr(retention_retire, "settle_at_startup", lambda host: "kept")
    start(managed_root)
    assert named.is_dir() and not other.exists()


def test_a_damaged_removal_record_keeps_every_stage(run_folder, managed_root, monkeypatch):
    left = stage(run_folder)
    def damaged(control):
        raise retention_retire._refused()
    monkeypatch.setattr(retention_retire, "_read_intent", damaged)
    monkeypatch.setattr(retention_retire, "settle_at_startup", lambda host: "kept")
    start(managed_root)
    assert left.is_dir()


def test_a_link_or_a_file_with_the_stage_name_is_kept(run_folder, managed_root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = run_folder / (".retire-" + uuid4().hex)
    link.symlink_to(outside, target_is_directory=True)
    plain = run_folder / (".retire-" + uuid4().hex)
    plain.write_bytes(b"")
    start(managed_root)
    assert link.is_symlink() and outside.is_dir() and plain.is_file()


@pytest.mark.parametrize("name", [".retire-" + "A" * 32, ".retire-" + "a" * 31, ".retire-" + "a" * 32 + "x", "retire-" + "a" * 32])
def test_other_names_are_kept(run_folder, managed_root, name):
    left = stage(run_folder, name)
    start(managed_root)
    assert left.is_dir()


def test_a_stage_with_other_permissions_is_kept(run_folder, managed_root):
    left = stage(run_folder, mode=0o755)
    start(managed_root)
    assert left.is_dir()


def test_a_stage_outside_a_run_folder_is_kept(run_folder, managed_root):
    at_root = stage(managed_root)
    in_runs = stage(managed_root / "runs")
    deeper = stage(run_folder / "snapshots")
    start(managed_root)
    assert at_root.is_dir() and in_runs.is_dir() and deeper.is_dir()


def test_an_unenrolled_data_folder_is_never_touched(tmp_path):
    root = tmp_path / "data"
    run = root / "runs" / ("a" * 12)
    run.mkdir(parents=True)
    left = stage(run)
    start(root)
    assert left.is_dir()


def test_a_folder_that_becomes_non_empty_before_rmdir_is_kept(run_folder, managed_root, monkeypatch):
    left = stage(run_folder)
    real = retention_retire.Folder.rmdir_opened

    def late_write(self, name, opened):
        (left / "arrived").write_bytes(b"late")
        return real(self, name, opened)
    monkeypatch.setattr(retention_retire.Folder, "rmdir_opened", late_write)
    start(managed_root)
    assert (left / "arrived").read_bytes() == b"late"
