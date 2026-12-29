"""When the server may map a saved GPT's step file, and the words when it may not (lab-xtv phase 2).

`mapped_weights.eligibility` applies the design's table in order, the first reason that
applies winning. These tests patch the platform, the device and the disk where a row is
about them, so they run on Linux as well as on this Mac; the probe has its own tests
(`test_mapped_weights_probe.py`).
"""

import mmap
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from modellab.kinds import mapped_weights
from modellab.kinds.mapped_weights import REASONS, Decider, Eligibility, eligibility
from prerequisites import needs_mapped_weights

pytestmark = needs_mapped_weights
SERVER = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_answers():
    mapped_weights._reset_probe_cache()
    yield
    mapped_weights._reset_probe_cache()


@pytest.fixture
def step(tmp_path):
    """An open step file the lab could have saved (a ZIP file, as `torch.save` writes)."""
    path = tmp_path / "step_1.pt"
    torch.save({"model": {"w": torch.zeros(4)}, "config": {}}, path)
    fd = os.open(path, os.O_RDONLY)
    yield os.fstat(fd), fd
    os.close(fd)


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """Everything up to the row under test passes: macOS, the library's own internal
    disk and a probe that passed."""
    monkeypatch.delenv(mapped_weights.ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "darwin")
    monkeypatch.setattr(mapped_weights, "_library_device", lambda: os.stat(tmp_path).st_dev)
    monkeypatch.setattr(mapped_weights, "internal_disk", lambda st_dev: True)
    monkeypatch.setattr(mapped_weights, "volume_probe", lambda data_dir: True)
    return tmp_path


def test_every_condition_met_maps(step, mac):
    node, fd = step
    assert eligibility(node, fd, "cpu", mac) == Eligibility(True, None)


def test_turned_off_wins_over_every_other_reason(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setenv("MODELLAB_MAPPED_WEIGHTS", "0")
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "linux")
    for device in ("cpu", "mps", "cuda"):
        assert eligibility(node, fd, device, mac) == Eligibility(False, REASONS["off"])
    assert REASONS["off"] == "Reading weights from their file is turned off (MODELLAB_MAPPED_WEIGHTS=0)."


@pytest.mark.parametrize("value", ["1", "", "yes", "00"])
def test_only_zero_turns_it_off(step, mac, monkeypatch, value):
    node, fd = step
    monkeypatch.setenv("MODELLAB_MAPPED_WEIGHTS", value)
    assert eligibility(node, fd, "cpu", mac).mapped


def test_cuda_is_refused_before_the_platform(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "linux")
    assert eligibility(node, fd, "cuda", mac) == Eligibility(False, REASONS["cuda"])
    assert eligibility(node, fd, "cuda:0", mac) == Eligibility(False, REASONS["cuda"])
    assert REASONS["cuda"] == ("Reading weights from their file is not used with CUDA: it has not been tested on "
                               "a CUDA machine.")


def test_mps_is_refused_before_the_platform(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "linux")
    assert eligibility(node, fd, "mps", mac) == Eligibility(False, REASONS["mps"])
    assert REASONS["mps"] == ("On MPS the weights are copied into the GPU's memory, so a mapping would not keep "
                              "them out of memory; it was not measured, so it is not used.")


def test_another_system_is_refused(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "linux")
    assert eligibility(node, fd, "cpu", mac) == Eligibility(False, REASONS["platform"])
    assert REASONS["platform"] == (
        "Reading weights from their file is only used on macOS, where the lab has measured how a mapped file "
        "behaves when it changes. It has not been measured on this system.")


@pytest.mark.skipif(sys.platform == "darwin", reason="checks the refusal on a non-macOS system")
def test_linux_is_refused_for_real(step, tmp_path, monkeypatch):
    node, fd = step
    monkeypatch.delenv(mapped_weights.ENVIRONMENT_VARIABLE, raising=False)
    started = []
    monkeypatch.setattr(mapped_weights.subprocess, "run", lambda *a, **k: started.append(a))
    monkeypatch.setattr(mapped_weights.subprocess, "Popen", lambda *a, **k: started.append(a))
    assert eligibility(node, fd, "cpu", tmp_path) == Eligibility(False, REASONS["platform"])
    assert mapped_weights.internal_disk(node.st_dev) is False
    assert started == [], "neither diskutil nor the probe runs off macOS"


def test_pytorch_maps_privately():
    assert torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE
    assert mapped_weights.private_mappings()


def test_shared_mapping_option_is_refused(step, mac):
    node, fd = step
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        assert eligibility(node, fd, "cpu", mac) == Eligibility(False, REASONS["mmap_option"])
    assert eligibility(node, fd, "cpu", mac).mapped, "read again at the next decision, never kept"
    assert REASONS["mmap_option"] == "PyTorch is set to share mappings with the file, so the weights are copied into memory."


def test_the_server_never_changes_pytorchs_mapping_option():
    for path in (SERVER / "modellab").rglob("*.py"):
        assert not re.search(r"set_default_mmap_options\s*\(", path.read_text(encoding="utf-8")), path


def test_other_disk_is_refused(step, mac):
    node, fd = step
    elsewhere = os.stat_result((node.st_mode, node.st_ino, node.st_dev + 1, *tuple(node)[3:]))
    assert eligibility(elsewhere, fd, "cpu", mac) == Eligibility(False, REASONS["other_disk"])
    assert REASONS["other_disk"] == (
        "This step is not on this Mac's internal disk, the one the lab's own program is read from. A mapped file "
        "whose disk goes away stops the lab, so its weights are copied into memory.")


def test_a_data_folder_on_another_disk_is_refused(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "_library_device", lambda: node.st_dev + 1)
    assert eligibility(node, fd, "cpu", mac) == Eligibility(False, REASONS["other_disk"])


def test_a_disk_diskutil_does_not_call_internal_is_refused(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "internal_disk", lambda st_dev: False)
    assert eligibility(node, fd, "cpu", mac) == Eligibility(False, REASONS["other_disk"])


def test_a_missing_data_folder_is_refused(step, mac):
    node, fd = step
    assert eligibility(node, fd, "cpu", mac / "gone") == Eligibility(False, REASONS["other_disk"])


def test_a_disk_that_failed_the_probe_is_refused(step, mac, monkeypatch):
    node, fd = step
    monkeypatch.setattr(mapped_weights, "volume_probe", lambda data_dir: False)
    assert eligibility(node, fd, "cpu", mac) == Eligibility(False, REASONS["probe"])
    assert REASONS["probe"] == ("This disk did not pass the lab's check of how a mapped file behaves when it "
                                "changes, so the weights are copied into memory.")


def test_non_zip_file_is_refused(mac):
    path = mac / "old.pt"
    torch.save({"model": {"w": torch.zeros(4)}, "config": {}}, path, _use_new_zipfile_serialization=False)
    fd = os.open(path, os.O_RDONLY)
    try:
        assert eligibility(os.fstat(fd), fd, "cpu", mac) == Eligibility(False, REASONS["format"])
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0, "the signature is read without moving the offset"
    finally:
        os.close(fd)
    assert REASONS["format"] == "This saved step uses an older file format that cannot be mapped."


def test_the_probe_is_not_run_for_a_load_refused_earlier(step, mac, monkeypatch):
    node, fd = step
    probed = []
    monkeypatch.setattr(mapped_weights, "volume_probe", lambda data_dir: probed.append(data_dir) or True)
    eligibility(node, fd, "mps", mac)
    monkeypatch.setattr(mapped_weights, "internal_disk", lambda st_dev: False)
    eligibility(node, fd, "cpu", mac)
    assert probed == []


# --- diskutil ------------------------------------------------------------------------


def _plist(**facts) -> bytes:
    base = {"Internal": True, "RemovableMedia": False, "Removable": False, "Ejectable": False,
            "BusProtocol": "Apple Fabric", "RemovableMediaOrExternalDevice": False, "MountPoint": "/"}
    return plistlib.dumps({**base, **facts})


@pytest.fixture
def diskutil(monkeypatch):
    """diskutil's answer, patched: set `answer.value` to bytes or an exception."""
    class Answer:
        value: object = _plist()
        asked: list = []

    def run(mount):
        Answer.asked.append(mount)
        if isinstance(Answer.value, BaseException):
            raise Answer.value
        return Answer.value

    Answer.asked = []
    monkeypatch.setattr(mapped_weights, "_platform", lambda: "darwin")
    monkeypatch.setattr(mapped_weights, "_diskutil", run)
    return Answer


def test_internal_disk_needs_diskutil_to_say_internal_and_fixed(diskutil):
    library = mapped_weights._library_device()
    cases = {
        "internal and fixed": (_plist(), True),
        "removable": (_plist(RemovableMedia=True), False),
        "removable device": (_plist(Removable=True), False),
        "ejectable": (_plist(Ejectable=True), False),
        "external": (_plist(Internal=False), False),
        "external device": (_plist(RemovableMediaOrExternalDevice=True), False),
        "a disk image": (_plist(BusProtocol="Disk Image"), False),
        "no protocol": (plistlib.dumps({"Internal": True, "RemovableMedia": False, "Ejectable": False}), False),
        "not said": (plistlib.dumps({"BusProtocol": "Apple Fabric"}), False),
        "a string for true": (_plist(Internal="Yes"), False),
        "no answer": (b"", False),
        "not a plist": (b"<html>", False),
        "a list": (plistlib.dumps([1, 2]), False),
        "a time-out": (subprocess.TimeoutExpired(["diskutil"], 10), False),
        "a failure": (subprocess.CalledProcessError(1, ["diskutil"]), False),
        "absent": (FileNotFoundError("diskutil"), False),
    }
    for name, (answer, expected) in cases.items():
        mapped_weights._reset_probe_cache()
        diskutil.value = answer
        assert mapped_weights.internal_disk(library) is expected, name


def test_diskutil_is_asked_once_per_disk_and_only_of_the_librarys_disk(diskutil):
    library = mapped_weights._library_device()
    assert mapped_weights.internal_disk(library + 1) is False
    assert diskutil.asked == [], "another disk is refused without asking"
    assert mapped_weights.internal_disk(library) and mapped_weights.internal_disk(library)
    assert diskutil.asked == [mapped_weights._mount_point(torch._C.__file__)]
    mount = Path(diskutil.asked[0])
    assert Path(os.path.realpath(torch._C.__file__)).is_relative_to(mount)
    assert mount == Path(mount.anchor) or os.stat(mount.parent).st_dev != os.stat(mount).st_dev


def test_diskutil_runs_the_systems_copy_with_a_time_limit(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return subprocess.CompletedProcess(command, 0, _plist(), b"")

    monkeypatch.setattr(mapped_weights.subprocess, "run", run)
    assert plistlib.loads(mapped_weights._diskutil("/"))["Internal"] is True
    (command, options), = calls
    assert command == ["/usr/sbin/diskutil", "info", "-plist", "/"]
    assert options["timeout"] == 10 and options["check"] is True and options["stdin"] == subprocess.DEVNULL


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS's diskutil")
def test_this_macs_library_disk_is_internal():
    """The disk the server's PyTorch is read from on this Mac: diskutil, for real."""
    assert mapped_weights.disk_is_internal(mapped_weights._mount_point(torch._C.__file__))


# --- the decider ---------------------------------------------------------------------


def test_decider_keeps_a_copy_of_the_descriptor_when_it_maps(step, mac):
    node, fd = step
    decider = Decider("cpu", mac)
    assert decider(node, fd) is True
    assert decider.decision == Eligibility(True, None) and decider.node is node
    kept = decider.kept_fd
    assert kept is not None and kept != fd and os.path.samestat(os.fstat(kept), node)
    decider.close()
    decider.close()
    assert decider.kept_fd is None
    with pytest.raises(OSError):
        os.fstat(kept)


def test_decider_keeps_nothing_when_it_refuses(step, mac):
    node, fd = step
    decider = Decider("mps", mac)
    assert decider(node, fd) is False
    assert decider.decision == Eligibility(False, REASONS["mps"]) and decider.kept_fd is None


def test_a_failed_mapped_read_closes_the_copy_and_says_why(step, mac):
    node, fd = step
    decider = Decider("cpu", mac)
    decider(node, fd)
    kept = decider.kept_fd
    decider.on_map_failed(RuntimeError("x"))
    assert decider.kept_fd is None
    assert decider.decision == Eligibility(False, "The mapped read failed (RuntimeError); the weights were copied "
                                                  "into memory.")
    with pytest.raises(OSError):
        os.fstat(kept)


def test_an_unexpected_failure_in_the_decision_is_no_mapping(step, mac, monkeypatch):
    node, fd = step

    def broken(*args):
        raise ZeroDivisionError

    monkeypatch.setattr(mapped_weights, "eligibility", broken)
    decider = Decider("cpu", mac)
    assert decider(node, fd) is False and decider.kept_fd is None
    assert decider.decision == Eligibility(False, REASONS["probe"])


def test_the_decider_drives_the_reader(tmp_path, mac):
    from modellab.training.loop import read_checkpoint_with_version

    path = tmp_path / "step_1.pt"
    torch.save({"model": {"w": torch.arange(4.0)}, "config": {}}, path)
    decider = Decider("cpu", mac)
    saved, _ = read_checkpoint_with_version(path, map_if=decider, on_map_failed=decider.on_map_failed)
    try:
        assert decider.decision.mapped and torch.equal(saved["model"]["w"], torch.arange(4.0))
        assert os.path.samestat(os.fstat(decider.kept_fd), path.stat())
    finally:
        decider.close()
