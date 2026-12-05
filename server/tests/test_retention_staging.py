"""Exercise the exact retirement stage on disposable native publications."""
import os
import stat
import subprocess
import sys

import pytest

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.training.loop import step_file_version
from modellab.training.retention_staging import Stage
from test_retention_preview import managed_root, native, running_lab  # noqa: F401


@pytest.fixture
def snapshot(managed_root):
    with running_lab(managed_root) as lab:
        run_id = native(lab)
    folder = managed_root / "runs" / run_id / "snapshots"
    file = folder / "step_2.pt"
    assert file.is_file()
    return folder, file.name


def test_exact_retirement_requires_a_durable_staged_identity(snapshot):
    folder, name = snapshot
    before = (folder / name).stat()
    with Folder.anchored(folder) as payload, payload.open(name, "rb") as original:
        with Stage.create(payload) as staged:
            version = staged.move(name, original, step_file_version(before))
            assert payload.lstat(name) is None
            assert version[:4] == step_file_version(before)[:4]
            assert staged.folder.lstat("weights").st_ino == before.st_ino
            with pytest.raises(LabError):
                staged.remove(version)
            proof = staged.record(version, "a" * 64)
            staged.remove(version, proof)
            assert staged.folder.lstat("weights") is None
    assert not (folder / name).exists()
    assert (folder / "step_1.pt").is_file()


def test_foreign_canonical_replacement_is_restored_without_unlink(snapshot, monkeypatch):
    folder, name = snapshot
    selected = folder / name
    saved = folder / "original.pt"
    original_rename = Folder.rename_exclusive
    with Folder.anchored(folder) as payload, payload.open(name, "rb") as opened, Stage.create(payload) as staged:
        expected = step_file_version(os.fstat(opened.fileno()))

        def replace_source(parent, source, destination, target):
            if parent is payload and source == name and destination is staged.folder:
                selected.rename(saved)
                selected.write_bytes(b"external payload")
            return original_rename(parent, source, destination, target)

        monkeypatch.setattr(Folder, "rename_exclusive", replace_source)
        with pytest.raises(LabError):
            staged.move(name, opened, expected)
        assert selected.read_bytes() == b"external payload"
        assert saved.stat().st_ino == expected[1]
        assert staged.folder.lstat("weights") is None


def test_replaced_staged_file_is_never_unlinked(snapshot):
    folder, name = snapshot
    with Folder.anchored(folder) as payload, payload.open(name, "rb") as opened, Stage.create(payload) as staged:
        version = staged.move(name, opened, step_file_version(os.fstat(opened.fileno())))
        proof = staged.record(version, "a" * 64)
        moved = staged.folder.path / "weights"
        saved = moved.with_name("original.pt")
        moved.rename(saved)
        moved.write_bytes(b"outside bytes")
        with pytest.raises(LabError):
            staged.remove(version, proof)
        assert moved.read_bytes() == b"outside bytes"
        assert saved.stat().st_ino == version[1]
        assert payload.lstat(name) is None


def test_unavailable_exclusive_rename_does_not_move_native_file(snapshot, monkeypatch):
    import errno

    folder, name = snapshot
    expected = step_file_version((folder / name).stat())

    def unavailable(*args):
        raise OSError(errno.ENOTSUP, "exclusive rename unavailable")

    monkeypatch.setattr(Folder, "rename_exclusive", unavailable)
    with Folder.anchored(folder) as payload, pytest.raises(LabError):
        with Stage.create(payload):
            pytest.fail("An unsupported destination was admitted")
    assert step_file_version((folder / name).stat()) == expected
    assert list(folder.glob(".retire-*")) == []


@pytest.mark.skipif(sys.platform != 'darwin', reason='Darwin inherited ACL syntax')
def test_writable_acl_must_refuse_private_stage_even_with_posix_0700(tmp_path):
    owner = tmp_path / 'owner'
    owner.mkdir(mode=0o700)
    payload = owner / 'snapshots'
    payload.mkdir(mode=0o700)
    subprocess.run(['/bin/chmod', '+a', 'everyone allow add_file,delete_child,directory_inherit', str(owner)], check=True)
    assert stat.S_IMODE(owner.stat().st_mode) == 0o700
    with Folder.anchored(owner) as directory, directory.folder('snapshots') as targets:
        with pytest.raises(LabError):
            with Stage.create(targets, parent=directory) as stage:
                permissions = subprocess.check_output(['/bin/ls', '-lde', str(stage.folder.path)], text=True)
                assert 'ABCDEFAB-CDEF-ABCD-EFAB-CDEF0000000C inherited allow add_file,delete_child' in permissions, permissions
                assert stat.S_IMODE(stage.folder.stat().st_mode) == 0o700
                stage.discard_empty()
