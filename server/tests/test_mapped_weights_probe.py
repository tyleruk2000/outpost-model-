"""The per-disk probe of how a private mapping behaves when its file changes (lab-xtv phase 2).

Once per server process per disk, a child maps two files as PyTorch does and the parent
changes them: a write and a truncation must not reach the mapping, and a hole punch (which
does reach it on this Mac) must change the file's version, so the in-use check sees it.
Any failure, crash or time-out means the disk is not mapped. macOS only: what Linux does
with private mappings was not measured, and the server never maps there.
"""

import os
import signal
import subprocess
import time

import pytest

from modellab.kinds import mapped_weights
from prerequisites import needs_hdiutil, needs_macos_mapping

pytestmark = needs_macos_mapping


@pytest.fixture(autouse=True)
def _fresh_answers():
    mapped_weights._reset_probe_cache()
    yield
    mapped_weights._reset_probe_cache()


@pytest.fixture
def data_dir(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


def _children(monkeypatch) -> list:
    started = []
    real = subprocess.Popen

    def counted(*args, **kwargs):
        started.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(mapped_weights.subprocess, "Popen", counted)
    return started


def test_probe_passes_on_the_data_disk(data_dir):
    assert mapped_weights.volume_probe(data_dir) is True
    assert list(data_dir.iterdir()) == [], "the probe leaves nothing in the data folder"


def test_probe_checks_an_untouched_page_and_the_punch(data_dir):
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is True, report
    child = report["child"]
    assert child["access"] == "ACCESS_COPY"
    assert child["read_before_change"] == [10] and child["untouched_before_change"] == [200]
    assert child["page_size"] == report["page_size"] == mapped_weights.mmap.PAGESIZE
    # The write over the first file and its truncation did not reach the mapping.
    assert child["before"][0] == [1] and child["kept"] == {"10": [1], "200": [1]}
    # The punch changed the second file's modification time (its size stays).
    before, after = report["punched_before"], report["punched_after"]
    assert before[2] == after[2] and before[3] != after[3]
    # Its pages are reported, not required: the design review measured zeros.
    assert set(child["punched"]) == {"10", "200"}


def test_probe_fails_when_the_punch_is_refused(data_dir, monkeypatch):
    def refused(fd, length):
        raise OSError(45, "Operation not supported")  # ENOTSUP on macOS

    monkeypatch.setattr(mapped_weights, "_punch", refused)
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False and "refused the hole punch" in report["why"]
    assert mapped_weights.volume_probe(data_dir) is False
    assert list(data_dir.iterdir()) == []


def test_probe_fails_when_the_punch_does_not_change_the_version(data_dir, monkeypatch):
    monkeypatch.setattr(mapped_weights, "_punch", lambda fd, length: None)
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False and "did not change" in report["why"]


def test_probe_fails_when_a_write_reaches_the_mapping(data_dir, monkeypatch):
    shared = mapped_weights.CHILD.replace("access=mmap.ACCESS_COPY", "flags=mmap.MAP_SHARED, prot=mmap.PROT_READ")
    assert shared != mapped_weights.CHILD
    monkeypatch.setattr(mapped_weights, "CHILD", shared)
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False, report


def test_probe_runs_once_per_disk(data_dir, tmp_path, monkeypatch):
    started = _children(monkeypatch)
    other = tmp_path / "other"
    other.mkdir()
    assert mapped_weights.volume_probe(data_dir) and mapped_weights.volume_probe(data_dir)
    assert mapped_weights.volume_probe(other), "another folder on the same disk is answered from the first"
    assert len(started) == 1


def test_a_failed_probe_is_remembered(data_dir, monkeypatch):
    started = _children(monkeypatch)
    def refused(fd, length):
        raise OSError(45, "Operation not supported")

    monkeypatch.setattr(mapped_weights, "_punch", refused)
    assert mapped_weights.volume_probe(data_dir) is False
    monkeypatch.undo()
    assert mapped_weights.volume_probe(data_dir) is False
    assert len(started) == 1


def test_probe_child_killed_fails_safely(data_dir, monkeypatch):
    monkeypatch.setattr(mapped_weights, "CHILD", "import os, signal; os.kill(os.getpid(), signal.SIGBUS)")
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False
    assert mapped_weights.volume_probe(data_dir) is False
    assert list(data_dir.iterdir()) == []


def test_probe_child_killed_after_mapping_fails_safely(data_dir, monkeypatch):
    killed = mapped_weights.CHILD.replace('if sys.stdin.readline().strip() != "changed":',
                                          'import os, signal\nos.kill(os.getpid(), signal.SIGBUS)\nif False:')
    monkeypatch.setattr(mapped_weights, "CHILD", killed)
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False and report.get("returncode") == -signal.SIGBUS, report


def test_probe_child_that_never_answers_times_out(data_dir, monkeypatch):
    monkeypatch.setattr(mapped_weights, "CHILD", "import time; time.sleep(60)")
    monkeypatch.setattr(mapped_weights, "PROBE_SECONDS", 1)
    started = time.monotonic()
    report = mapped_weights.run_probe(data_dir)
    assert report["passed"] is False and time.monotonic() - started < 15
    assert list(data_dir.iterdir()) == []


def test_probe_in_a_folder_it_cannot_write_fails(data_dir):
    data_dir.chmod(0o500)
    try:
        assert mapped_weights.run_probe(data_dir)["passed"] is False
    finally:
        data_dir.chmod(0o700)


def test_stale_probe_folder_is_swept(data_dir):
    root = data_dir / "memory-and-disk" / "probe"
    stale, live = root / "probe-stale", root / "probe-live"
    for folder in (stale, live):
        folder.mkdir(parents=True)
        (folder / "kept").write_bytes(b"\x01" * 4096)
    old = time.time() - mapped_weights.STALE_SECONDS - 60
    os.utime(stale, (old, old))
    assert mapped_weights.run_probe(data_dir)["passed"] is True
    assert not stale.exists(), "left by a killed server"
    assert live.exists(), "a probe running now in another process is younger"


def test_the_probe_child_imports_no_pytorch():
    assert "torch" not in mapped_weights.CHILD


@needs_hdiutil
def test_disk_image_reports_its_own_device(tmp_path):
    """A disposable 64 MB APFS image: its own `st_dev` (the design review measured 16777243
    against 16777231 for the PyTorch library), not internal by diskutil, and a step on it
    is refused with the other-disk reason."""
    import torch
    from test_retention_full_disk import _attached

    image, mount = tmp_path / "disk.dmg", tmp_path / "volume"
    mount.mkdir()
    attached = _attached(image, mount)
    volume = next(attached)
    try:
        assert os.stat(volume).st_dev != mapped_weights._library_device()
        assert mapped_weights.internal_disk(os.stat(volume).st_dev) is False
        assert mapped_weights.disk_is_internal(str(volume)) is False
        step = volume / "step_1.pt"
        torch.save({"model": {"w": torch.zeros(4)}, "config": {}}, step)
        data = volume / "data"
        data.mkdir()
        fd = os.open(step, os.O_RDONLY)
        try:
            decision = mapped_weights.eligibility(os.fstat(fd), fd, "cpu", data)
        finally:
            os.close(fd)
        assert decision == mapped_weights.Eligibility(False, mapped_weights.REASONS["other_disk"])
        assert not (data / "memory-and-disk").exists(), "no probe runs on another disk"
    finally:
        attached.close()


def test_a_probe_killed_with_its_lab_is_swept_by_the_next_at_once(data_dir):
    """A lab killed during its probe leaves its files; the next probe (a restarted lab,
    within minutes) removes them, because the process that made them is gone, and leaves
    the folder of a probe whose process is still running (review, 29 December 2026)."""
    import sys
    import textwrap

    script = textwrap.dedent(f"""
        import sys, time
        from modellab.kinds import mapped_weights
        mapped_weights.subprocess.Popen = lambda *a, **k: (print("probing", flush=True), time.sleep(60))
        mapped_weights.run_probe(__import__("pathlib").Path({str(data_dir)!r}))
    """)
    lab = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, cwd=os.getcwd())
    try:
        assert lab.stdout.readline().strip() == b"probing"
        root = data_dir / "memory-and-disk" / "probe"
        left = [entry for entry in root.iterdir()]
        assert len(left) == 1 and (left[0] / "kept").exists()
    finally:
        lab.kill()
        lab.wait()
        lab.stdout.close()
    running = root / f"probe-{os.getppid()}-another"
    running.mkdir()
    assert mapped_weights.run_probe(data_dir)["passed"] is True
    assert not left[0].exists(), "left by a lab that was killed"
    assert running.exists(), "a probe whose process is running"
