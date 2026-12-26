"""`scripts/retention-tryout.sh`: a disposable, enrolled copy of a data folder (owner's decision).

The owner decided that retention is tried first on a disposable copy with retention
enrolled, and that the real data folder stays unenrolled. These tests run the script
with --no-start on a small fixture data folder in a temporary directory, never on `data/`.
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission
from modellab.downloads import service as downloads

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
    (data / "fleet-key").write_text("f" * 64 + "\n")
    (data / "fleet-machine-id").write_text("e" * 32 + "\n")
    (data / "fleet" / "keys").mkdir(parents=True)
    (data / "fleet" / "keys" / ("d" * 32 + ".key")).write_text("d" * 64 + "\n")
    (data / "settings.json").write_text(json.dumps({
        "openai_api": True, "archive_dir": "/Volumes/Archive", "archive_id": "a" * 32,
        "storage_locations": {"loc": {"path": "/Volumes/Fast"}}, "location_benchmarks": {"loc": {}},
    }))
    return data


def tryout(*arguments, port=None, cwd=REPO, path=None):
    environment = {**os.environ, "PORT": str(free_port() if port is None else port)}
    if path is not None:
        environment["PATH"] = f"{path}{os.pathsep}{environment['PATH']}"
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
    with catalogue_admission.owner(copy):
        pass
    # Never copied: the sign-in secret. Removed from settings: every path outside the data folder.
    assert not (copy / "access-token").exists()
    assert not (copy / "fleet-key").exists() and not (copy / "fleet-machine-id").exists()
    # Nor the machines this lab added, with their keys (the copy must not act as this control lab).
    assert not (copy / "fleet").exists()
    assert json.loads((copy / "settings.json").read_text()) == {"openai_api": True}
    assert oct((copy.stat().st_mode) & 0o777) == oct(0o700)
    assert str(copy) in done.stdout and "MODELLAB_DATA=" in done.stdout


def test_an_enrolment_in_the_source_is_not_copied(source, tmp_path):
    catalogue_admission.enrol(source)
    before = tree(source)
    copy = tmp_path / "tryout"
    assert tryout(source, copy).returncode == 0
    assert tree(source) == before
    # The copy has its own enrolment, made for it by `enrol`, which the lab accepts.
    assert (copy / ".retention-enrolment").is_file()
    with catalogue_admission.owner(copy):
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


# ---------------------------------------------------------------- free space on another volume


@pytest.fixture(scope="module")
def small_volume(tmp_path_factory):
    """An 8 MB APFS volume of its own, from a disk image in a temporary folder."""
    if shutil.which("hdiutil") is None:
        pytest.skip("A small separate volume is made with macOS's hdiutil, which this machine lacks. "
                    "Elsewhere the script checks free space for every copy, because cp makes no clones there.")
    folder = tmp_path_factory.mktemp("volume")
    image, mount = folder / "small.dmg", folder / "mount"
    for command in (["hdiutil", "create", "-size", "8m", "-fs", "APFS", "-volname", "tryout", "-layout", "NONE",
                     "-quiet", str(image)],
                    ["hdiutil", "attach", "-nobrowse", "-mountpoint", str(mount), "-quiet", str(image)]):
        made = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if made.returncode != 0:
            pytest.skip(f"hdiutil could not make a small volume here: {made.stderr.strip()}")
    try:
        assert os.stat(mount).st_dev != os.stat(folder).st_dev
        yield mount
    finally:
        subprocess.run(["hdiutil", "detach", "-force", "-quiet", str(mount)], capture_output=True, timeout=180)


def test_a_copy_onto_another_volume_without_room_is_refused_before_copying(source, small_volume):
    # On a Mac, cp -c clones only within one volume; onto another it copies every byte,
    # so the copy could fill that disk. The script must measure first.
    (source / "runs" / RUN / "checkpoints" / "step_9.pt").write_bytes(os.urandom(12 * 1024**2))
    before = tree(source)
    copy = small_volume / "tryout-big"
    done = tryout(source, copy)
    assert done.returncode != 0 and "needs about" in done.stderr, done.stderr
    assert not copy.exists()
    assert tree(source) == before


def test_a_copy_onto_another_volume_with_room_is_made(source, small_volume):
    copy = small_volume / "tryout-fits"
    try:
        done = tryout(source, copy)
        assert done.returncode == 0, done.stderr
        assert (copy / "runs" / RUN / "checkpoints" / "step_0.pt").read_bytes() == (
            source / "runs" / RUN / "checkpoints" / "step_0.pt").read_bytes()
    finally:
        shutil.rmtree(copy, ignore_errors=True)


# ---------------------------------------------------------------- a measurement that fails (lab-6se)


def shims(folder: Path, **commands: str) -> Path:
    """Commands that stand in for the real ones on PATH, each a short shell script. `uname`
    answering Linux makes the script measure the space on any machine, as it does off a Mac."""
    folder.mkdir()
    for name, body in {"uname": "echo Linux", **commands}.items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)
    return folder


@pytest.mark.parametrize("du", [
    "echo 'du: cannot read' >&2; exit 1",  # nothing measured
    "echo '12\t'\"$2\"; echo 'du: a folder could not be read' >&2; exit 1",  # a part measured, too little
], ids=["nothing", "a-part"])
def test_a_failed_measurement_says_so_and_leaves_no_copy_folder(source, tmp_path, du):
    copy = tmp_path / "tryout-copy"
    done = tryout(source, copy, path=shims(tmp_path / "bin", du=du))
    assert done.returncode != 0
    assert "could not be measured" in done.stderr, done.stderr
    assert not copy.exists()


def test_the_space_check_keeps_a_margin(source, tmp_path):
    """A copy that would leave less than a tenth of its size (at least 1 MB) free is refused."""
    copy = tmp_path / "tryout-copy"
    stats = os.statvfs(tmp_path)
    free_kb = stats.f_bavail * stats.f_frsize // 1024
    # Short of the free space by a twentieth: it would fit, but leave less than a tenth to spare.
    done = tryout(source, copy, path=shims(tmp_path / "bin", du=f"printf '%s\\t%s\\n' {free_kb - free_kb // 20} \"$2\""))
    assert done.returncode != 0 and "needs about" in done.stderr, done.stderr
    assert "to spare" in done.stderr
    assert not copy.exists()


def test_a_copy_measured_with_room_is_made(source, tmp_path):
    copy = tmp_path / "tryout-copy"
    try:
        done = tryout(source, copy, path=shims(tmp_path / "bin"))
        assert done.returncode == 0, done.stderr
        assert (copy / "datasets" / "notes.txt").read_text() == "Three red boats."
    finally:
        shutil.rmtree(copy, ignore_errors=True)


# ---------------------------------------------------------------- downloads never start by themselves

FAR = "https://downloads.example.test/weights.bin"


def left_download(data: Path, state: str) -> str:
    """A download the person started in the real lab, left in `state` as the lab records it."""
    service = downloads.open_service(data, None, reserve_bytes=0, free_bytes=lambda path: 10**12)
    try:
        download_id = service.start(FAR, "Weights", "weights.bin", expected_bytes=1000)["id"]
        if state == "paused":
            service.pause(download_id)
    finally:
        downloads.close_service(data)
    return download_id


def record(data: Path, download_id: str) -> dict:
    return json.loads((data / "downloads" / f"{download_id}.json").read_text())


def test_downloads_left_to_carry_on_are_paused_in_the_copy_and_the_source_is_unchanged(source, tmp_path):
    left = {state: left_download(source, "paused" if state == "paused" else "queued")
            for state in ("queued", "running", "verifying", "paused")}
    left["retrying"] = left_download(source, "queued")
    left["needs_attention"] = left_download(source, "queued")
    stored = {"running": {"state": "running"}, "verifying": {"state": "verifying"},
              # Waiting to try again after a dropped connection: queued with a time to retry.
              "retrying": {"state": "queued", "next_attempt_at": "2099-01-01T00:00:00+00:00",
                           "error": {"code": "retrying", "message": "The connection dropped.", "hint": None}},
              # Waits for the person, so it never starts by itself and is left as it is.
              "needs_attention": {"state": "needs_attention",
                                  "error": {"code": "download_failed", "message": "Failed.", "hint": None}}}
    for name, fields in stored.items():
        # As the lab leaves them when it stops (set last: opening the download manager
        # again would queue them).
        path = source / "downloads" / f"{left[name]}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))
    before = tree(source)
    copy = tmp_path / "tryout"
    done = tryout(source, copy)
    assert done.returncode == 0, done.stderr
    assert tree(source) == before
    for name, download_id in left.items():
        assert record(source, download_id)["state"] == stored.get(name, {}).get("state", name)
        copied = record(copy, download_id)
        if name == "needs_attention":
            assert copied == record(source, download_id)
            continue
        assert copied["state"] == "paused" and copied["next_attempt_at"] is None
        if name != "paused":
            assert copied["events"][-1]["state"] == "paused"
            assert "try-out copy" in copied["events"][-1]["detail"]
    assert "Paused 4 unfinished downloads in the copy" in done.stdout


class Outbound:
    """Every host the lab tries to look up or connect to; none is reached."""

    def __init__(self, monkeypatch):
        self.hosts = []
        lookup, connect = socket.getaddrinfo, socket.create_connection

        def spy_lookup(host, *args, **kwargs):
            if host not in ("127.0.0.1", "localhost", "::1", "testserver"):
                self.hosts.append(host)
                raise socket.gaierror("Outbound lookups are refused in this test.")
            return lookup(host, *args, **kwargs)

        def spy_connect(address, *args, **kwargs):
            if address[0] not in ("127.0.0.1", "localhost", "::1"):
                self.hosts.append(address[0])
                raise OSError("Outbound connections are refused in this test.")
            return connect(address, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", spy_lookup)
        monkeypatch.setattr(socket, "create_connection", spy_connect)


def test_starting_the_tryout_lab_makes_no_outbound_request(source, tmp_path, monkeypatch):
    download_id = left_download(source, "queued")
    outbound = Outbound(monkeypatch)
    # The control: the same folder copied plainly starts the queued download at once.
    control = tmp_path / "plain-copy"
    shutil.copytree(source, control, symlinks=True)
    began = time.monotonic()
    with running_lab(control):
        deadline = began + 30
        while not outbound.hosts and time.monotonic() < deadline:
            time.sleep(0.05)
    took = time.monotonic() - began
    assert outbound.hosts and outbound.hosts[0] == "downloads.example.test"
    outbound.hosts.clear()
    copy = tmp_path / "tryout"
    done = tryout(source, copy)
    assert done.returncode == 0, done.stderr
    with running_lab(copy) as lab:
        time.sleep(max(2.0, 3 * took))
        shown = lab.client.get(f"/api/downloads/{download_id}")
        assert shown.status_code == 200, shown.text
        assert shown.json()["download"]["state"] == "paused"
    assert outbound.hosts == []
