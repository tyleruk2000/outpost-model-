"""The Hub lesson's job folders and the shared native flock.

Layout: `<data>/hub-lesson/jobs/<run id, 32 hex digits>/` (mode 0700), holding

- `input/picture` (0600): the picture as it was sent, the only copy the lab keeps;
- `request.json` (0600): the phrases and which picture (own or the example);
- `state.json`: the run's summary and, once finished, the child's checked reply;
- `launched`: written just before the child is started (a folder without it never had one);
- `profile.sb`: the sandbox profile the child started under (a record);
- `output/maps.f32`: the scores the child wrote; `cache/`: its `HF_HOME` and `TMPDIR`;
- `supervisor.json`: the supervisor's receipt (`child_exit_confirmed`, `return_code`, ...).

Bounds. Only the latest run's folder is kept: a new run removes every other folder once
it holds the model slot and the flock (so no earlier child can still be using one), and
Clear this run removes it. At start the lab removes folders older than 24 hours and all but
the newest, except a folder whose child was started and whose exit is not confirmed while
someone else holds the native flock: that child may still be running, so its folder is
kept and the page says "an earlier Hub run may still be ending"; a run requested later
sweeps again, so the folder goes once that child has ended. So there is one folder,
two at most while an unconfirmed teardown keeps the slot, plus any such kept folder;
each is at most 10 MiB of picture, 1,982,464 bytes of scores, a 64 KiB reply and what the
child may write (`process.Limits.job_write_bytes`). Delete lab data removes `hub-lesson/`
(`reset_data.COLLECTIONS`), and Storage's "Where the space goes" lists it by that name.

The locked prior-job guard (`tuning/chat_ownership.assert_jobs_settled`) looks here too,
through `inspect_jobs` (added with the owner's approval of 21 December 2026): a folder whose
child was started and whose exit is not confirmed refuses native work until it settles.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path

from modellab.tuning.chat_process import ModelSlotBusy

log = logging.getLogger(__name__)

COLLECTION = "hub-lesson"
JOBS = "jobs"
JOB_NAME = re.compile(r"[0-9a-f]{32}\Z")
LAUNCHED = "launched"
RECEIPT = "supervisor.json"
STATE = "state.json"
MAX_RECEIPT_BYTES = 64 * 1024
MAX_STATE_BYTES = 256 * 1024
SWEEP_AGE_SECONDS = 24 * 3600

# The shared native model slot's flock, the same file `NativeWorker._acquire_model_slot` opens.
NATIVE_LOCK = Path(tempfile.gettempdir()) / f"modellab-chat-native-{os.getuid()}.lock"


def jobs_dir(data_dir: Path) -> Path:
    return data_dir / COLLECTION / JOBS


def job_dir(data_dir: Path, run_id: str) -> Path:
    if not JOB_NAME.fullmatch(run_id):
        raise ValueError("not a run id")
    return jobs_dir(data_dir) / run_id


def make_job(data_dir: Path, run_id: str) -> Path:
    """A new, empty job folder (0700) with its `input/` folder (0700)."""
    root = jobs_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    for folder in (root.parent, root):
        folder.chmod(0o700)
    job = job_dir(data_dir, run_id)
    job.mkdir(mode=0o700)
    (job / "input").mkdir(mode=0o700)
    return job


def write_private(path: Path, data: bytes) -> None:
    """Create a file only its owner can read (0600); never follows or replaces one."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def write_json(path: Path, value: dict) -> None:
    """Replace a small JSON record whole (0600)."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    write_private(temporary, json.dumps(value, allow_nan=False).encode("utf-8"))
    os.replace(temporary, path)


def read_json(path: Path, limit: int) -> dict | None:
    """A small JSON record, or None if it is missing, too large, not a plain file or not an object."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        node = os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_size > limit:
            return None
        with os.fdopen(os.dup(fd), "rb") as handle:
            data = handle.read(limit + 1)
    finally:
        os.close(fd)
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def confirmed(job: Path) -> bool:
    """Whether the supervisor recorded the child's confirmed exit (as `chat_ownership` reads it)."""
    receipt = read_json(job / RECEIPT, MAX_RECEIPT_BYTES)
    return receipt is not None and receipt.get("child_exit_confirmed") is True \
        and type(receipt.get("return_code")) is int


def launched(job: Path) -> bool:
    return os.path.lexists(job / LAUNCHED)


def settled(job: Path) -> bool:
    """No child of this folder can be running: none was started, or its exit was confirmed."""
    return not launched(job) or confirmed(job)


def remove(job: Path) -> None:
    shutil.rmtree(job, ignore_errors=True)


def take_flock(lock_path: Path = NATIVE_LOCK) -> int:
    """The shared native flock, opened and checked as `NativeWorker._acquire_model_slot`
    does, taken without waiting. Raises `ModelSlotBusy` (409 `model_slot_busy`) if held."""
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        node = os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_uid != os.getuid():
            raise ValueError("native ownership lock is not a private regular file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ModelSlotBusy() from None
        return fd
    except BaseException:
        os.close(fd)
        raise


def flock_held_elsewhere(lock_path: Path = NATIVE_LOCK) -> bool:
    """Whether another process (or an earlier child) holds the flock now. A lock file that
    cannot be checked counts as held: a folder is then kept, never removed by mistake."""
    try:
        fd = take_flock(lock_path)
    except ModelSlotBusy:
        return True
    except (OSError, ValueError):
        return True
    os.close(fd)
    return False


def _entries(data_dir: Path) -> list[Path]:
    root = jobs_dir(data_dir)
    try:
        return [root / name for name in sorted(os.listdir(root))
                if JOB_NAME.fullmatch(name) and stat.S_ISDIR(os.lstat(root / name).st_mode)]
    except FileNotFoundError:
        return []


def _age(job: Path, now: float) -> float:
    try:
        return now - os.lstat(job).st_mtime
    except FileNotFoundError:
        return 0.0


def clear_others(data_dir: Path, keep: str) -> None:
    """Remove every job folder but `keep`. Only with the model slot and the flock held: no
    earlier child can then be running, so an unconfirmed folder is debris."""
    for job in _entries(data_dir):
        if job.name != keep:
            remove(job)


def any_unsettled(data_dir: Path) -> bool:
    """Whether a job folder had a child started whose exit is not confirmed."""
    return any(not settled(job) for job in _entries(data_dir))


def sweep(data_dir: Path, lock_path: Path = NATIVE_LOCK, now: float | None = None) -> tuple[Path | None, list[Path]]:
    """At start, and again when a run is requested while a kept unconfirmed folder is
    there (`HubRuns.start`): keep the newest settled folder if it is under 24 hours old, and every
    unsettled folder while the flock is held elsewhere; remove the rest. Returns the
    folder kept as the latest run and the unsettled folders kept."""
    now = time.time() if now is None else now
    held = None
    kept_unsettled: list[Path] = []
    settled_jobs: list[Path] = []
    for job in _entries(data_dir):
        if settled(job):
            settled_jobs.append(job)
            continue
        if held is None:
            held = flock_held_elsewhere(lock_path)
        if held:
            log.warning("hub_lesson.sweep kept an unconfirmed job folder: the native flock is held")
            kept_unsettled.append(job)
        else:
            remove(job)
    settled_jobs.sort(key=lambda job: _age(job, now))
    latest = None
    for job in settled_jobs:
        if latest is None and _age(job, now) < SWEEP_AGE_SECONDS:
            latest = job
        else:
            remove(job)
    return latest, kept_unsettled


def inspect_jobs(data: int, budget) -> None:
    """For the locked prior-job guard, `chat_ownership.assert_jobs_settled`: raise
    ValueError if any Hub lesson job folder had a child started and has no confirmed
    receipt. `data` is the guard's open data folder and `budget` its `_Budget`.

    Called by the guard after `_export_jobs(data, budget)`, inside its `try`, so what this
    raises (`ValueError`, `OSError`) becomes the guard's 409 `chat_ownership_unresolved`
    (owner's approval of 21 December 2026; the line is in the `gpt2_product` lock). With no
    `hub-lesson/` folder it costs one `stat`.

    One difference from the chat guard's own layouts, which refuse every unexpected name:
    a plain file whose name starts with a dot is passed over. Finder writes `.DS_Store`
    (and `._<name>` on some drives) into any folder a person opens, and this folder sits in
    the data folder a person may browse; refusing it would block every model job until
    they found and deleted it. Such a file cannot hide a child: a job is only ever a folder
    named by 32 hex digits, and its child's exit is judged by that folder's receipt. A
    hidden folder, a link, or any other name is still refused.
    """
    from modellab.tuning.chat_ownership import _entries as entries, _opened, _present, _receipt

    if not _present(data, COLLECTION):
        return
    with _opened(data, COLLECTION, directory=True) as lesson:
        if not _present(lesson, JOBS):
            return
        with _opened(lesson, JOBS, directory=True) as root:
            for name in entries(root, budget):
                if name.startswith(".") and stat.S_ISREG(os.stat(name, dir_fd=root, follow_symlinks=False).st_mode):
                    continue
                if not JOB_NAME.fullmatch(name):
                    raise ValueError("Unexpected managed entry")
                with _opened(root, name, directory=True) as job:
                    if _present(job, LAUNCHED):
                        _receipt(job, budget)
