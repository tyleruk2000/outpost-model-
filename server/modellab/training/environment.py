"""The environment a GPT run was queued in: `runs/<id>/environment.json`.

The worker that trains a run is source-locked, so the run's own files record no lab or
PyTorch version. This record is written beside them by the code that admits an
ordinary GPT run (kind `gpt`), right after the run is made, and is labelled "when the
run was queued" (`when: "admitted"`): the run may already be training by then, a run
that waits in the queue through a restart into a newer version trains on the newer
one, and a run carried on later may train on yet another.

It holds only the lab version, the fleet protocol version, library versions, the
devices PyTorch can use, the processor and operating system and the CPU thread count:
never a host name, user name, path or network address. `devices` is what PyTorch could
use when the run was queued, not the device the run trained on (that is its `device`
setting), and `threads` is what the lab gave PyTorch then. No other file of the run is
touched, so `config.json` (with `trained_on`) and `status.json`, and everything
recorded about them, stay as they were. A failure to write it is logged and leaves the
run as it is. Runs made before the record existed, and runs of every other kind, have
no such file; `read_environment` returns None for them, which screens show as
"not recorded".
"""

import json
import logging
import platform
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from pathlib import Path

from modellab.downloads.safefs import Folder
# Standard library only: importing it costs admission nothing.
from modellab.fleet.protocol import FLEET_PROTOCOL

log = logging.getLogger(__name__)

FILENAME = "environment.json"
# Larger than any record this module writes; a bigger file is not one of ours.
READ_LIMIT = 16 * 1024
RECORD_VERSION = 1
FIELDS = ("version", "lab_version", "fleet_protocol", "torch_version", "python_version", "operating_system",
          "machine", "devices", "threads", "recorded_at", "when")


def _threads(threads: int | None) -> int:
    import torch

    return threads if threads is not None else torch.get_num_threads()


def describe(*, threads: int | None = None) -> dict:
    """This lab's environment as the record holds it. `threads`: the CPU threads the lab
    gave PyTorch (`app.state.threads`); None reads them from PyTorch itself."""
    import torch

    from modellab.config import available_devices
    from modellab.version import software_version

    return {
        "version": RECORD_VERSION,
        "lab_version": software_version(),
        "fleet_protocol": FLEET_PROTOCOL,
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "operating_system": platform.system(),
        # The processor architecture ("arm64", "x86_64"), never the computer's name.
        "machine": platform.machine(),
        "devices": available_devices(),
        "threads": _threads(threads),
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "when": "admitted",
    }


def _write(data_dir: Path, run_id: str, record: dict) -> None:
    data = (json.dumps(record, indent=2) + "\n").encode()
    # Opened entry by entry without following a link; written to `.environment.json.tmp`,
    # flushed to disk and renamed into place (a left-over `*.tmp` is cleared at start).
    with Folder.at(data_dir) as data_folder, data_folder.folder("runs") as runs, runs.folder(run_id) as run:
        if run.lstat("config.json") is None:
            raise FileNotFoundError(f"run {run_id} has no settings")
        try:
            run.write(FILENAME, data, durable=True)
        except BaseException:
            run.unlink(f".{FILENAME}.tmp")  # the name `Folder.write` writes to first
            raise


def record_environment(data_dir: Path, run_id: str, *, threads: int | None = None,
                       lock: AbstractContextManager = nullcontext()) -> dict | None:
    """Write `runs/<run_id>/environment.json` for a GPT run just admitted, and return the
    record; None, with a warning in the log, if it could not be written. Never raises:
    the run is already made and stays as it is.

    `lock`: the training worker's lock (`worker._changed`), held only while the file is
    written, so that a run stopped and deleted at once (deletion holds the same lock)
    is never written into while its folder is being set aside or removed."""
    try:
        record = describe(threads=threads)
        with lock:
            _write(Path(data_dir), run_id, record)
        return record
    except Exception as error:  # noqa: BLE001 - a missing record must never lose the run
        log.warning("Could not record the environment of run %s: %s", run_id, error)
        return None


def read_environment(data_dir: Path, run_id: str) -> dict | None:
    """The run's environment record, or None when there is none (a run made before the
    record existed, or of another kind) or it cannot be read as one: never a guess."""
    try:
        with Folder.at(data_dir) as data_folder, data_folder.folder("runs") as runs, runs.folder(run_id) as run:
            if run.lstat(FILENAME) is None:
                return None
            with run.open(FILENAME, "rb") as stream:
                raw = stream.read(READ_LIMIT + 1)
        if len(raw) > READ_LIMIT:
            return None
        record = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("version") != RECORD_VERSION:
        return None
    return {name: record.get(name) for name in FIELDS}
