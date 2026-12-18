"""`scripts/retention-tryout.sh`: a disposable, enrolled copy of a data folder (owner's decision).

The owner decided that retention is tried first on a disposable copy with retention
enrolled, and that the real data folder stays unenrolled. These tests run the script
with --no-start on a small fixture data folder in a temporary directory, never on `data/`.
"""
import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from modellab import retention_admission

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "retention-tryout.sh"
RUN = "0123456789ab"


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def tree(folder: Path):
    """Every entry under `folder` with its kind and, for a file, its SHA-256 and mode."""
    found = {}
    for path in sorted(folder.rglob("*")):
        key = path.relative_to(folder).as_posix()
        if path.is_symlink():
            found[key] = ("link", os.readlink(path))
        elif path.is_file():
            found[key] = ("file", hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mode)
        else:
            found[key] = ("folder", path.stat().st_mode)
    return found


@pytest.fixture
def source(tmp_path):
    data = tmp_path / "real-data"
    (data / "runs" / RUN / "checkpoints").mkdir(parents=True)
    (data / "runs" / RUN / "config.json").write_text('{"id": "%s"}' % RUN)
    (data / "runs" / RUN / "checkpoints" / "step_0.pt").write_bytes(b"\x00weights" * 64)
    (data / "datasets").mkdir()
    (data / "datasets" / "notes.txt").write_text("Three red boats.")
    (data / "access-token").write_text("secret-token")
    (data / "settings.json").write_text(json.dumps({
        "openai_api": True, "archive_dir": "/Volumes/Archive", "archive_id": "a" * 32,
        "storage_locations": {"loc": {"path": "/Volumes/Fast"}}, "location_benchmarks": {"loc": {}},
    }))
    return data


def tryout(*arguments, port=None, cwd=REPO):
    environment = {**os.environ, "PORT": str(free_port() if port is None else port)}
    return subprocess.run(["bash", str(SCRIPT), "--no-start", *map(str, arguments)], cwd=cwd, env=environment,
                          capture_output=True, text=True, timeout=120)


def test_the_copy_is_enrolled_and_the_source_is_only_read(source, tmp_path):
    before = tree(source)
    copy = tmp_path / "tryout"
    done = tryout(source, copy)
    assert done.returncode == 0, done.stderr
    # The real data folder is byte for byte as it was, and still not enrolled.
    assert tree(source) == before
    assert not (source / ".retention-enrolment").exists() and not (source / ".retention-admission").exists()
    # The copy holds the runs and datasets byte for byte, and is enrolled.
    copied = tree(copy)
    for key in ("runs/%s/config.json" % RUN, "runs/%s/checkpoints/step_0.pt" % RUN, "datasets/notes.txt"):
        assert copied[key][:2] == before[key][:2]
    assert (copy / ".retention-enrolment").is_file() and (copy / ".retention-admission").is_dir()
    with retention_admission.owner(copy):
        pass
    # Never copied: the sign-in secret. Removed from settings: every path outside the data folder.
    assert not (copy / "access-token").exists()
    assert json.loads((copy / "settings.json").read_text()) == {"openai_api": True}
    assert oct((copy.stat().st_mode) & 0o777) == oct(0o700)
    assert str(copy) in done.stdout and "MODELLAB_DATA=" in done.stdout


def test_an_enrolment_in_the_source_is_not_copied(source, tmp_path):
    retention_admission.enrol(source)
    before = tree(source)
    copy = tmp_path / "tryout"
    assert tryout(source, copy).returncode == 0
    assert tree(source) == before
    # The copy has its own enrolment, made for it by `enrol`, which the lab accepts.
    assert (copy / ".retention-enrolment").is_file()
    with retention_admission.owner(copy):
        pass


def test_a_damaged_settings_file_is_left_out_of_the_copy(source, tmp_path):
    (source / "settings.json").write_text("{not json")
    copy = tmp_path / "tryout"
    assert tryout(source, copy).returncode == 0
    assert not (copy / "settings.json").exists()
    assert (source / "settings.json").read_text() == "{not json"


@pytest.mark.parametrize("port", [8321, 8399])
def test_the_owners_ports_are_refused_before_anything_is_made(source, tmp_path, port):
    copy = tmp_path / "tryout"
    done = tryout(source, copy, port=port)
    # Refused by number, before the script would even probe the port.
    assert done.returncode != 0 and f"Port {port} belongs to your own lab" in done.stderr
    assert not copy.exists()


def test_a_busy_port_is_refused(source, tmp_path):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        done = tryout(source, tmp_path / "tryout", port=busy.getsockname()[1])
    assert done.returncode != 0 and "already listening" in done.stderr
    assert not (tmp_path / "tryout").exists()


def test_an_existing_folder_is_never_written_into(source, tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("mine")
    done = tryout(source, existing)
    assert done.returncode != 0 and "already exists" in done.stderr
    assert [path.name for path in existing.iterdir()] == ["keep.txt"]


def test_the_copy_cannot_go_inside_the_source(source):
    before = tree(source)
    done = tryout(source, source / "inside")
    assert done.returncode != 0 and "inside" in done.stderr
    assert tree(source) == before


def test_a_folder_that_is_not_a_lab_is_refused(tmp_path):
    other = tmp_path / "not-a-lab"
    other.mkdir()
    done = tryout(other, tmp_path / "tryout")
    assert done.returncode != 0 and "runs" in done.stderr
    assert not (tmp_path / "tryout").exists()


@pytest.mark.parametrize("port", ["08321", "008399", "0008321"])
def test_the_owners_ports_are_refused_when_written_with_leading_zeros(tmp_path, port):
    # The lab reads PORT as a number, so 08321 would serve on 8321. The source does not
    # exist: if the port were let through, the script would stop at the source instead,
    # before probing anything.
    done = tryout(tmp_path / "no-such-data", tmp_path / "tryout", port=port)
    assert done.returncode != 0 and f"Port {int(port)} belongs to your own lab" in done.stderr
    assert not (tmp_path / "tryout").exists()


def test_links_out_of_the_copy_are_dropped_and_their_targets_untouched(source, tmp_path):
    # A data folder may hold links the lab made to storage elsewhere, for example a
    # downloads folder kept on an external drive. A copied link would let the try-out
    # lab write and delete there.
    elsewhere = tmp_path / "external drive"
    (elsewhere / "files").mkdir(parents=True)
    (elsewhere / "files" / "hub.bin").write_bytes(b"real download")
    (source / "downloads").symlink_to(elsewhere)
    (source / "runs" / RUN / "outside").symlink_to(elsewhere / "files" / "hub.bin")
    (source / "runs" / RUN / "inside").symlink_to("config.json")
    before_source, before_elsewhere = tree(source), tree(elsewhere)
    copy = tmp_path / "tryout"
    done = tryout(source, copy)
    assert done.returncode == 0, done.stderr
    assert tree(source) == before_source and tree(elsewhere) == before_elsewhere
    assert not os.path.lexists(copy / "downloads") and not os.path.lexists(copy / "runs" / RUN / "outside")
    # A link that stays inside the copy is kept as it was.
    assert os.readlink(copy / "runs" / RUN / "inside") == "config.json"
    for path in copy.rglob("*"):
        if path.is_symlink():
            assert path.resolve().is_relative_to(copy.resolve())
    assert "downloads" in done.stdout


def _case_insensitive(folder: Path) -> bool:
    probe = folder / "CaseProbe"
    probe.mkdir()
    try:
        return (folder / "caseprobe").exists()
    finally:
        probe.rmdir()


def test_a_copy_named_inside_the_source_in_other_letter_case_is_refused(tmp_path):
    if not _case_insensitive(tmp_path):
        pytest.skip("This filesystem tells letter case apart, so the same folder cannot be named in other case.")
    data = tmp_path / "Real-Data"
    (data / "runs").mkdir(parents=True)
    before = tree(data)
    done = tryout(data, tmp_path / "real-data" / "inside")
    assert done.returncode != 0 and "inside" in done.stderr
    assert tree(data) == before
