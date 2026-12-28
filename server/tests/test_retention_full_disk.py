"""A real full disk during a saved-file removal (plan step 12's optional check).

The lab's data folder is put on a small disposable disk image (20 MB, APFS) made with
hdiutil, so "no space left" comes from a real volume, never from the computer's own
drive. The image is filled at three moments: before the apply, just after the policy
is written, and just after the first file is moved aside. In each case retention
refuses or stops with a stated reason, every saved file is still there byte for
byte, and the next start settles the state. Needs macOS's hdiutil; skipped elsewhere.
"""
import errno
import hashlib
import os
import signal
import subprocess
from contextlib import contextmanager

import pytest

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission
from modellab.downloads.safefs import Folder
from modellab.training.retention import policy as retention_policy, retire as retention_retire, staging as retention_staging
from prerequisites import HDIUTIL, needs_hdiutil
from test_retention_preview import LIMIT, native

pytestmark = needs_hdiutil


@pytest.fixture
def small_disk(tmp_path):
    """A 20 MB APFS volume attached at tmp_path/volume, detached and deleted afterwards.

    A run stopped with SIGTERM (a timeout, say) still detaches it: the signal is turned
    into SystemExit while the image exists, so the `finally` below runs. Only SIGKILL,
    which nothing can catch, would leave it attached (`hdiutil info` lists it).
    """
    image, mount = tmp_path / "small.dmg", tmp_path / "volume"
    mount.mkdir()

    def stop(signum, frame):
        raise SystemExit(f"stopped by signal {signum}")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield from _attached(image, mount)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _attached(image, mount):
    for command in (["create", "-quiet", "-size", "20m", "-fs", "APFS", "-volname", "retention-full", str(image)],
                    ["attach", "-quiet", "-nobrowse", "-noautoopen", "-owners", "on", "-mountpoint", str(mount),
                     str(image)]):
        made = subprocess.run([str(HDIUTIL), *command], capture_output=True, text=True, timeout=120)
        if made.returncode != 0:
            # A machine that has hdiutil but may not make or attach images (a sandbox, say).
            pytest.skip(f"hdiutil {command[0]} could not make the disposable disk image: {made.stderr.strip()}")
    try:
        yield mount.resolve()
    finally:
        subprocess.run([str(HDIUTIL), "detach", "-quiet", "-force", str(mount)], timeout=120)
        image.unlink(missing_ok=True)


@pytest.fixture
def full_root(small_disk):
    root = small_disk / "managed"
    root.mkdir()
    with Folder.anchored(root) as opened:
        try:
            catalogue_admission.require_local(opened)
        except catalogue_admission.AdmissionUnavailable:
            pytest.skip("The disk image is not a known local filesystem here")
    catalogue_admission.enrol(root)
    return root


def fill(volume):
    """Write a filler file until the volume says no space is left; return it."""
    filler = volume / "filler"
    descriptor = os.open(filler, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        size = 1 << 20
        while size:
            try:
                os.write(descriptor, bytes(size))
            except OSError as error:
                assert error.errno in (errno.ENOSPC, errno.EDQUOT), error
                size //= 2
    finally:
        os.close(descriptor)
    probe = volume / "probe"
    with pytest.raises(OSError) as refused:
        probe.mkdir()
    assert refused.value.errno == errno.ENOSPC
    return filler


def saved(run):
    """Every saved file's bytes in the run folder, wherever it is (the stage included)."""
    return {path.relative_to(run).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in run.rglob("*") if path.is_file() and (path.suffix == ".pt" or path.name == "weights")}


def by_content(files):
    return sorted(files.values())


@contextmanager
def prepared(root):
    """A finished tiny run (checkpoints 0 and 3, snapshots 1 and 2) and a proposal to remove the snapshots."""
    with running_lab(root) as lab:
        run_id = native(lab)
        with lab.app.state.worker._host.active():
            proposed = lab.client.post(f"/api/runs/{run_id}/retention/propose", json={"policy": LIMIT})
            assert proposed.status_code == 200, proposed.text
            yield lab, run_id, proposed.json()["token"]


def apply(lab, run_id, token):
    return lab.client.post(f"/api/runs/{run_id}/retention/apply", json={"token": token})


def settles_on_restart(root, run_id, before):
    """After space is freed, the lab starts, nothing is pending and every file is as it was."""
    with running_lab(root) as lab, lab.app.state.worker._host.active():
        assert not retention_retire.pending(root, run_id)
        assert saved(root / "runs" / run_id) == before
        shown = lab.client.post(f"/api/runs/{run_id}/retention/preview", json={})
        assert shown.status_code == 200 and shown.json()["interrupted_removal"] is None


def test_a_full_disk_before_the_apply_refuses_it_and_changes_nothing(full_root, small_disk):
    with prepared(full_root) as (lab, run_id, token):
        run = full_root / "runs" / run_id
        before = saved(run)
        filler = fill(small_disk)
        refused = apply(lab, run_id, token)
        assert refused.status_code == 507, refused.text
        assert refused.json()["error"]["code"] == "retention_policy_write_failed"
        assert saved(run) == before
        assert not (run / "checkpoint-retention.json").exists() and not list(run.glob(".checkpoint-retention.json.*"))
        assert not retention_retire.pending(full_root, run_id)
    filler.unlink()
    settles_on_restart(full_root, run_id, before)


def test_a_disk_filled_after_the_policy_write_stops_before_any_file_moves(full_root, small_disk, monkeypatch):
    real = retention_policy.write
    filled = []

    def write_then_fill(*args, **kwargs):
        written = real(*args, **kwargs)
        filled.append(fill(small_disk))
        return written

    with prepared(full_root) as (lab, run_id, token):
        run = full_root / "runs" / run_id
        before = saved(run)
        monkeypatch.setattr(retention_policy, "write", write_then_fill)
        stopped = apply(lab, run_id, token)
        assert stopped.status_code == 200, stopped.text
        body = stopped.json()
        assert body["removed"] == [] and len(body["not_removed"]) == 2
        assert body["stopped"]["code"] == "retention_storage_full"
        assert saved(run) == before and not list(run.glob(".retire-*"))
        assert not retention_retire.pending(full_root, run_id)
    filled[0].unlink()
    settles_on_restart(full_root, run_id, before)


def test_a_disk_filled_after_a_file_is_moved_aside_puts_it_back_on_the_next_start(full_root, small_disk, monkeypatch):
    real = retention_staging.Stage.move
    filled = []

    def move_then_fill(self, *args, **kwargs):
        moved = real(self, *args, **kwargs)
        filled.append(fill(small_disk))
        return moved

    with prepared(full_root) as (lab, run_id, token):
        run = full_root / "runs" / run_id
        before = saved(run)
        monkeypatch.setattr(retention_staging.Stage, "move", move_then_fill)
        stopped = apply(lab, run_id, token)
        assert stopped.status_code == 200, stopped.text
        body = stopped.json()
        assert body["removed"] == [] and body["stopped"]["code"] == "retention_write_failed"
        # The file is set aside in the run's private stage, its bytes unchanged; the removal is recorded.
        assert by_content(saved(run)) == by_content(before)
        assert retention_retire.pending(full_root, run_id)
    monkeypatch.undo()
    # A start with the disk still full: the lab starts, cannot put the file back (a rename
    # needs space on APFS), and keeps the record and the bytes for the next start.
    with running_lab(full_root) as lab, lab.app.state.worker._host.active():
        assert retention_retire.pending(full_root, run_id)
        assert by_content(saved(run)) == by_content(before)
    filled[0].unlink()
    # With space again, the next start puts the file back under its own name and clears the record.
    settles_on_restart(full_root, run_id, before)
