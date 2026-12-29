"""Whether a saved GPT's weights may be read straight from their step file (lab-xtv).

`torch.load(mmap=True)` can map a step file privately, so the server makes no copy of the
weights of its own: the model's tensors are the file's pages. That is safe only where the
lab has measured how such a mapping behaves when the file changes, and only for a file on
the disk the server's own program is read from. `eligibility` decides it for the open
descriptor the verified reader holds; `Decider` is the reader's `map_if`; `Backing` keeps a
copy of the verified descriptor and checks, around every use of a mapped model, that the
file's version did not change (a hole punched in the file reaches a private mapping on
this Mac: measured by the design review, 29 December 2026).

The design is `docs/superpowers/specs/2026-12-29-weights-from-disk-design.md`.
"""

import contextvars
import errno
import fcntl
import json
import mmap
import os
import plistlib
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

ENVIRONMENT_VARIABLE = "MODELLAB_MAPPED_WEIGHTS"

# The words the adapter's description carries for each reason a load is not mapped, in
# the order `eligibility` applies them (the design's eligibility table), and two for a
# mapping that was attempted and given up.
REASONS: dict[str, str] = {
    "lab_load": "A model opened with Lab.load is copied into memory: code that uses it may read its weights "
                "directly, where the lab cannot check the saved file around each use.",
    "off": "Reading weights from their file is turned off (MODELLAB_MAPPED_WEIGHTS=0).",
    "cuda": "Reading weights from their file is not used with CUDA: it has not been tested on a CUDA machine.",
    "mps": "On MPS the weights are copied into the GPU's memory, so a mapping would not keep them out of memory; "
           "it was not measured, so it is not used.",
    "platform": "Reading weights from their file is only used on macOS, where the lab has measured how a mapped "
                "file behaves when it changes. It has not been measured on this system.",
    "mmap_option": "PyTorch is set to share mappings with the file, so the weights are copied into memory.",
    "other_disk": "This step is not on this Mac's internal disk, the one the lab's own program is read from. "
                  "A mapped file whose disk goes away stops the lab, so its weights are copied into memory.",
    "probe": "This disk did not pass the lab's check of how a mapped file behaves when it changes, so the weights "
             "are copied into memory.",
    "format": "This saved step uses an older file format that cannot be mapped.",
    "failed": "The mapped read failed ({error}); the weights were copied into memory.",
    "adopt": "The saved weights could not be used in place; they were copied into memory.",
}

ZIP_SIGNATURE = b"PK\x03\x04"
DISKUTIL = "/usr/sbin/diskutil"
DISKUTIL_SECONDS = 10


@dataclass(frozen=True)
class Eligibility:
    """Whether a load maps its step file, and if not, why (one of `REASONS`)."""

    mapped: bool
    reason: str | None


def _refused(key: str) -> Eligibility:
    return Eligibility(False, REASONS[key])


def _platform() -> str:
    return sys.platform


def _library_device() -> int:
    """The disk (`st_dev`) the PyTorch library this server has loaded is read from."""
    return os.stat(os.path.realpath(torch._C.__file__)).st_dev


def private_mappings() -> bool:
    """Whether PyTorch maps files privately now: a process-wide setting any code could
    change (`torch.serialization.set_default_mmap_options`), so it is read every time,
    never kept. The lab itself never changes it."""
    return torch.serialization.get_default_mmap_options() == mmap.MAP_PRIVATE


# Set while `Lab.load` opens a step (`copied_into_memory`): the model is handed to code
# the lab does not control, which may read its tensors without a module call, so it is
# never mapped (review of lab-xtv phase 2, 29 December 2026).
_copied = contextvars.ContextVar("modellab_weights_copied", default=False)


@contextmanager
def copied_into_memory():
    """Within this block (in this thread or task), a load is never mapped."""
    token = _copied.set(True)
    try:
        yield
    finally:
        _copied.reset(token)


def copying() -> bool:
    """Whether loads here must copy the weights into memory (`copied_into_memory`)."""
    return _copied.get()


def eligibility(node: os.stat_result, fd: int, device: str, data_dir: Path) -> Eligibility:
    """Whether the open step `fd` (with `fstat` `node`) may be mapped for a model on
    `device` in the lab whose data folder is `data_dir`: the first reason that applies,
    in the design's order, or mapped."""
    if copying():
        return _refused("lab_load")
    if os.environ.get(ENVIRONMENT_VARIABLE) == "0":
        return _refused("off")
    kind = torch.device(device).type
    if kind != "cpu":
        # The lab's devices are the CPU, MPS and CUDA (`config.pick_device`).
        return _refused("mps" if kind == "mps" else "cuda")
    if _platform() != "darwin":
        return _refused("platform")
    if not private_mappings():
        return _refused("mmap_option")
    try:
        library, data = _library_device(), os.stat(data_dir).st_dev
    except OSError:
        return _refused("other_disk")
    if node.st_dev != library or data != library or not internal_disk(node.st_dev):
        return _refused("other_disk")
    if not volume_probe(data_dir):
        return _refused("probe")
    try:
        signature = os.pread(fd, len(ZIP_SIGNATURE), 0)  # leaves the descriptor's offset alone
    except OSError:
        signature = b""
    if signature != ZIP_SIGNATURE:
        return _refused("format")
    return Eligibility(True, None)


# ---------------------------------------------------------------------------------------
# The disk: the PyTorch library's own, and internal and fixed by diskutil.

_disks: dict[int, bool] = {}
_disks_lock = threading.Lock()


def _mount_point(path: str) -> str:
    """The folder at the top of `path`'s disk: the last parent with the same `st_dev`."""
    current = os.path.realpath(path)
    device = os.stat(current).st_dev
    while True:
        parent = os.path.dirname(current)
        if parent == current or os.stat(parent).st_dev != device:
            return current
        current = parent


def _diskutil(mount: str) -> bytes:
    """`diskutil info -plist` for a mount point, from the system's own copy, with a time
    limit; it reads the local disk's description and connects to nothing."""
    done = subprocess.run([DISKUTIL, "info", "-plist", mount], stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=DISKUTIL_SECONDS, check=True, env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"})
    return done.stdout


def disk_is_internal(mount: str) -> bool:
    """Whether diskutil says the disk at `mount` is internal, fixed and not a disk image.
    Any doubt (no answer, a time-out, a missing or unexpected field) is no."""
    try:
        facts = plistlib.loads(_diskutil(mount))
    except (OSError, subprocess.SubprocessError, ValueError, plistlib.InvalidFileException):
        return False
    if not isinstance(facts, dict):
        return False
    protocol = facts.get("BusProtocol")
    return (facts.get("Internal") is True and facts.get("RemovableMedia") is False
            and facts.get("Ejectable") is False and facts.get("Removable", False) is False
            and facts.get("RemovableMediaOrExternalDevice", False) is False
            and isinstance(protocol, str) and protocol.strip() != "" and protocol != "Disk Image")


def internal_disk(st_dev: int) -> bool:
    """Whether `st_dev` is the disk the server's PyTorch library is read from, and that
    disk is internal and fixed. Asked of diskutil once per disk per server process, only
    ever for the library's own mount point (never a path a person supplied)."""
    if _platform() != "darwin":
        return False
    try:
        library = _library_device()
    except OSError:
        return False
    if st_dev != library:
        return False
    with _disks_lock:
        if st_dev not in _disks:
            try:
                _disks[st_dev] = disk_is_internal(_mount_point(torch._C.__file__))
            except OSError:
                _disks[st_dev] = False
        return _disks[st_dev]


# ---------------------------------------------------------------------------------------
# The volume probe: how a private mapping on this disk behaves when its file changes.

PROBE_FOLDER = ("memory-and-disk", "probe")
PROBE_PAGES = 256  # page 10 is read before the change; pages 100 to 255 are not
TOUCHED_PAGE, UNTOUCHED_PAGE = 10, 200
# A probe folder older than this was left by a server that was killed during its probe
# (a live probe lasts at most PROBE_SECONDS).
STALE_SECONDS = 600
# The whole probe, child included. Measured on the owner's Mac on 29 December 2026 (ten
# probes in a row, load average 8.4 before and after): 0.05 to 0.41 s, the slowest the
# first. Ten seconds is more than ten times the slowest.
PROBE_SECONDS = 10
F_PUNCHHOLE = 99  # <sys/fcntl.h> on macOS: deallocate a range of the file

# The probe's child: maps both files as PyTorch does (`MAP_PRIVATE`, read and write:
# Python's ACCESS_COPY), reads page 10 of each, says so, waits for the parent to change
# the files, then reads page 10 and page 200 of each and reports. No PyTorch import.
CHILD = r"""
import json, mmap, sys
kept, punched, page = (int(value) for value in sys.argv[1:4])
size = 256 * page
maps = [mmap.mmap(fd, size, access=mmap.ACCESS_COPY) for fd in (kept, punched)]
def read(index, number):
    return sorted(set(maps[index][number * page:(number + 1) * page]))
before = [read(0, 10), read(1, 10)]
print("mapped", flush=True)
if sys.stdin.readline().strip() != "changed":
    sys.exit(3)
print(json.dumps({"access": "ACCESS_COPY", "page_size": page, "read_before_change": [10],
                  "untouched_before_change": [200], "before": before,
                  "kept": {"10": read(0, 10), "200": read(0, 200)},
                  "punched": {"10": read(1, 10), "200": read(1, 200)}}), flush=True)
"""

_probes: dict[int, bool] = {}
_probes_lock = threading.Lock()


def _reset_probe_cache() -> None:
    """Forget every probe and disk answer (for tests)."""
    with _probes_lock:
        _probes.clear()
    with _disks_lock:
        _disks.clear()


def _probe_root(data_dir: Path) -> Path:
    return Path(data_dir).joinpath(*PROBE_FOLDER)


def _gone(name: str) -> bool:
    """Whether the process that made the probe folder `name` (`probe-<pid>-...`) has ended."""
    parts = name.split("-")
    if len(parts) < 3 or parts[0] != "probe" or not parts[1].isdigit():
        return False
    pid = int(parts[1])
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False  # it exists (another user's) or cannot be asked: left to the age rule
    return False


def _sweep(root: Path) -> None:
    """Remove probe folders a killed server left behind: at once when the process that
    made one has ended, otherwise once it is older than any live probe can be."""
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    now = time.time()
    for entry in entries:
        try:
            if _gone(entry.name) or now - entry.stat(follow_symlinks=False).st_mtime > STALE_SECONDS:
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
                else:
                    os.unlink(entry.path)
        except OSError:
            continue


def _version(fd: int) -> tuple[int, int, int, int, int]:
    from modellab.training.loop import step_file_version

    return step_file_version(os.fstat(fd))


def _punch(fd: int, length: int) -> None:
    """Free the file's blocks over [0, length): the range then reads as zeros."""
    fcntl.fcntl(fd, F_PUNCHHOLE, struct.pack("IIqq", 0, 0, 0, length))


def _filled(path: Path, size: int) -> None:
    with open(path, "xb") as stream:
        stream.write(b"\x01" * size)
        stream.flush()
        os.fsync(stream.fileno())


def _line(stream, deadline: float) -> str:
    """One line from the child's output, or "" if it does not come before `deadline`."""
    fd = stream.fileno()
    buffered = b""
    while not buffered.endswith(b"\n"):
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            return ""
        chunk = os.read(fd, 65536)
        if not chunk:
            return ""
        buffered += chunk
    return buffered.decode("utf-8", "replace").strip()


def run_probe(data_dir: Path) -> dict:
    """Probe the disk of `data_dir` once, now, in a child process: `{"passed": bool,
    "why": str, ...}` with the child's report and the punched file's two versions.
    Never raises; every file it made is removed before it returns."""
    page = mmap.PAGESIZE
    size = PROBE_PAGES * page
    root = _probe_root(data_dir)
    result: dict = {"passed": False, "why": "not run", "page_size": page}
    work = child = None
    fds: list[int] = []
    try:
        root.mkdir(parents=True, exist_ok=True)
        _sweep(root)
        work = Path(tempfile.mkdtemp(prefix=f"probe-{os.getpid()}-", dir=root))
        kept, punched = work / "kept", work / "punched"
        _filled(kept, size)
        _filled(punched, size)
        fds = [os.open(kept, os.O_RDONLY), os.open(punched, os.O_RDONLY)]
        deadline = time.monotonic() + PROBE_SECONDS
        child = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", CHILD, str(fds[0]), str(fds[1]), str(page)], pass_fds=fds,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=work,
            env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
        if _line(child.stdout, deadline) != "mapped":
            result["why"] = "the child did not map the files"
            return result
        # A write over the whole of the first file, then a truncation: neither may reach the mapping.
        with open(kept, "r+b") as stream:
            stream.write(b"\x02" * size)
            stream.flush()
            os.fsync(stream.fileno())
            stream.truncate(4096)
            os.fsync(stream.fileno())
        # A hole punched in the second: it may reach the mapping, so it must change the version.
        with open(punched, "r+b") as stream:
            result["punched_before"] = _version(stream.fileno())
            try:
                _punch(stream.fileno(), size)
            except OSError as error:
                result["why"] = f"the file system refused the hole punch ({errno.errorcode.get(error.errno, error)})"
                return result
            result["punched_after"] = _version(stream.fileno())
        child.stdin.write(b"changed\n")
        child.stdin.flush()
        report = _line(child.stdout, deadline)
        child.wait(timeout=max(0.0, deadline - time.monotonic()))
        result["returncode"] = child.returncode
        if child.returncode != 0 or not report:
            result["why"] = f"the child ended with {child.returncode}"
            return result
        result["child"] = json.loads(report)
        before, after = result["punched_before"], result["punched_after"]
        one = [1]
        kept_pages = result["child"]["kept"]
        if result["child"]["before"][0] != one or kept_pages["10"] != one or kept_pages["200"] != one:
            result["why"] = "a write or truncation reached the private mapping"
        elif before[2] == after[2] and before[3] == after[3]:
            result["why"] = "a hole punch did not change the file's size or modification time"
        else:
            result["passed"], result["why"] = True, "passed"
        return result
    except Exception as error:  # any failure means the disk is not mapped
        result["why"] = f"the probe failed ({type(error).__name__})"
        return result
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=PROBE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
            result.setdefault("returncode", child.returncode)
            for stream in (child.stdin, child.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        for fd in fds:
            os.close(fd)
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        for folder in (root, root.parent):
            try:
                folder.rmdir()  # only when empty: nothing is left for Storage to count
            except OSError:
                break


def volume_probe(data_dir: Path) -> bool:
    """Whether the disk of `data_dir` passed the probe: run once per disk per server
    process, on the first eligible load, and remembered (a failure too)."""
    try:
        device = os.stat(data_dir).st_dev
    except OSError:
        return False
    with _probes_lock:
        if device not in _probes:
            _probes[device] = run_probe(Path(data_dir))["passed"]
        return _probes[device]


# ---------------------------------------------------------------------------------------
# The reader's `map_if`.


class Decider:
    """The verified reader's `map_if` and `on_map_failed` for one load.

    Called with the `fstat` and number of the descriptor the reader checked, it decides
    with `eligibility` and keeps the decision; when it maps, it also keeps a duplicate of
    that descriptor (`kept_fd`, taken before the load, so it is the verified file) for the
    checks while the weights are in use. Whoever made it closes it (`close`) unless the
    kept descriptor was handed on.
    """

    def __init__(self, device: str, data_dir: Path):
        self.device, self.data_dir = device, Path(data_dir)
        self.decision: Eligibility | None = None
        self.node: os.stat_result | None = None
        self.kept_fd: int | None = None

    def __call__(self, node: os.stat_result, fd: int) -> bool:
        self.node = node
        try:
            self.decision = eligibility(node, fd, self.device, self.data_dir)
        except Exception:  # an unexpected failure never stops a load: it is not mapped
            self.decision = _refused("probe")
        if self.decision.mapped:
            self.kept_fd = os.dup(fd)
        return self.decision.mapped

    def on_map_failed(self, error: Exception) -> None:
        self.close()
        self.decision = Eligibility(False, REASONS["failed"].format(error=type(error).__name__))

    def refuse(self, key: str) -> None:
        """Give up a mapping after the read (the weights were copied into memory)."""
        self.close()
        self.decision = _refused(key)

    def take(self) -> int | None:
        """The kept descriptor, now the caller's to close."""
        fd, self.kept_fd = self.kept_fd, None
        return fd

    def close(self) -> None:
        if self.kept_fd is not None:
            fd, self.kept_fd = self.kept_fd, None
            os.close(fd)


# ---------------------------------------------------------------------------------------
# Checking the file while the weights are in use.


class _CheckHooks(OrderedDict):
    """A module's hook table holding the file checks, which a copy of the module leaves out:
    a deep copy or a pickle is rebuilt from `__reduce_ex__`, here without them, so a copy
    a person experiments on (`copy.deepcopy(loaded.model)`) is an ordinary model."""

    def __init__(self, *args):
        super().__init__(*args)
        self.own: set[int] = set()

    def __reduce_ex__(self, protocol):
        return OrderedDict, (), None, None, iter([(key, value) for key, value in self.items() if key not in self.own])


class _CopyCheck:
    """Set by `Backing.watch` as the last attribute of each module of a mapped model, so a
    deep copy of the module reaches it after every weight of that module (and of the
    modules inside it) was copied: it checks the file then, and the copy holds None in its
    place. The copy holds numbers of its own and no checks, so a change of the file while
    it was made is refused here (review, 29 December 2026). A pickle, or `torch.save` of
    the model, would write the weights after any check made here, so it is refused."""

    __slots__ = ("_check",)

    def __init__(self, check):
        self._check = check

    def __deepcopy__(self, memo):
        self._check()
        return None

    def __reduce_ex__(self, protocol):
        raise TypeError("A GPT read from its step file cannot be pickled or saved whole: its weights are the "
                        "file's pages. Make a copy with copy.deepcopy first.")


COPY_CHECK = "_weights_file_check"


def changed_error():
    from modellab.errors import LabError

    return LabError("checkpoint_changed", "The saved step changed while the lab was using it.",
                    "Try again: the lab reads the saved step afresh.",
                    status=409)


class Backing:
    """The kept descriptor of a mapped step file, and the version it had when verified.

    `check()` raises `checkpoint_changed` (after calling `on_change`, which forgets the
    adapter) when the file's size, modification time or change time differs from the
    verified ones: the standard of the verified reader, which compares the same times.
    Deleting or renaming the file changes its change time too, so it is refused as well
    (the review of 29 December 2026 measured a hole punched, the modification time set back
    and the file then deleted: the numbers changed, and only the change time said so; no
    program can set the change time back). `watch(model)` puts a check before and after
    every module call of the model, and one after each copy of it is made. A change seen
    once is seen for good: the kept descriptor is closed then and every later check
    refuses. Closed otherwise (the model it guarded is gone), a check does nothing: no
    number is read from the file any more.
    """

    def __init__(self, fd: int, node: os.stat_result, on_change):
        self._fd = fd
        self._size, self._mtime = node.st_size, node.st_mtime_ns
        self._ctime = node.st_ctime_ns
        self._on_change = on_change
        self._lock = threading.Lock()
        self._closed = False
        self._refused = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _changed(self, current: os.stat_result) -> bool:
        return (current.st_size, current.st_mtime_ns, current.st_ctime_ns) != (self._size, self._mtime, self._ctime)

    def check(self) -> None:
        with self._lock:
            if self._refused:
                raise changed_error()
            if self._closed:
                return
            try:
                current = os.fstat(self._fd)
            except OSError:
                current = None
            changed = current is None or self._changed(current)
            if changed:
                self._close_locked(refused=True)
        if changed:
            self._on_change()
            raise changed_error()

    def watch(self, model: torch.nn.Module) -> None:
        """Check before and after every module call, and once each deep copy of a module is
        made. A copy holds weights of its own and is made without these checks."""
        check = self.check

        def before(module, args):
            check()

        def after(module, args, output):
            check()

        for module in model.modules():
            for name, register, hook in (("_forward_pre_hooks", module.register_forward_pre_hook, before),
                                         ("_forward_hooks", module.register_forward_hook, after)):
                hooks = getattr(module, name)
                if not isinstance(hooks, _CheckHooks):
                    hooks = _CheckHooks(hooks)
                    setattr(module, name, hooks)
                hooks.own.add(register(hook).id)
            # Last, after every other attribute: see `_CopyCheck`.
            object.__setattr__(module, COPY_CHECK, _CopyCheck(check))

    def close(self, *, refused: bool = False) -> None:
        """Close the kept descriptor; with `refused`, every later check refuses."""
        with self._lock:
            self._close_locked(refused=refused)

    def _close_locked(self, *, refused: bool) -> None:
        self._refused = self._refused or refused
        if not self._closed:
            self._closed = True
            os.close(self._fd)
