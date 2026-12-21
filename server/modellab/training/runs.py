"""Keep training runs under `<data>/runs/<id>/`.

Each run directory holds:
- `config.json`: the run's id, kind, settings, creation time and, for a run started
  from a guided experiment, which experiment and its role in it; written once;
- `status.json`: its status, the last step reported, the latest evaluation's losses and
  any error, rewritten as it changes;
- `metrics.jsonl`: every row the training loop reported, one JSON object per line;
- `hardware.jsonl`: what the machine was doing while it trained, a `run.hardware` row
  every two seconds (see `modellab/hardware.py`), kept apart from the metrics so the
  charts and losses never read through them;
- `environment.json`: for an ordinary GPT run made since 21 December 2026 only, the lab
  and library versions, devices and platform when the run was queued (see
  `training/environment.py`); written once, beside the files above, never inside them;
- `checkpoints/step_<N>.pt`: the saved model and optimiser after step N (a full
  checkpoint: enough to explore the model or carry training on);
- `snapshots/step_<N>.pt`: the model's weights alone after step N (about a third of
  the size: enough to explore, not to carry on from);
- `neurons/step_<N>.pt`: the neuron index of the checkpoint or snapshot at step N,
  built on request (see `inspect/neurons.py`), and removed when that step goes.

The queue of runs waiting to train is not stored separately: it is every run whose
status is "queued", first in first out by the `queued_at` time in its status.json (see
`RunStore.queue`), so it survives a restart.
"""

import json
import os
import re
import shutil
import stat
import threading
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, get_args

from modellab import locations, retention_host, retention_runtime, storage
from modellab.downloads.safefs import BY_DESCRIPTOR, Folder
from modellab.training import placed_weights, retention_browser, retention_sources
from modellab.training.checkpoint_retention import SaveIdentity
from modellab.training.continue_confirmation import continue_confirmation
from modellab.errors import LabError
from modellab.staged_delete import finish_delete, recover_deletes, stage_delete

RunStatus = Literal["queued", "running", "paused", "stopped", "finished", "failed", "interrupted"]

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_STEP_FILE_PATTERN = re.compile(r"step_(\d+)\.pt")
_RUN_METADATA_LIMITS = {"config.json": 4 * 1024**2, "status.json": 256 * 1024}

# `set_status` and `append_metric` both rewrite status.json, possibly from different
# threads; one lock for the whole process keeps either from losing the other's change.
_status_lock = threading.Lock()


def _save_new_local_step(folder: Folder, name: str, writer) -> None:
    temporary = f".save-{uuid.uuid4().hex}.tmp"
    with folder.open(temporary, "xb", permissions=0o600) as stream:
        created = os.fstat(stream.fileno())
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            written = _plain_metadata_version(os.fstat(stream.fileno()))
            if _plain_metadata_version(folder.lstat(temporary)) != written:
                raise OSError("The staged checkpoint changed before publication.")
            folder.rename_exclusive(temporary, folder, name)
            folder.fsync(strict=True)
            published = _plain_metadata_version(os.fstat(stream.fileno()))
            if published[:4] != written[:4] or _plain_metadata_version(folder.lstat(name)) != published:
                raise OSError("The published checkpoint changed before verification.")
        finally:
            remaining = folder.lstat(temporary)
            if remaining is not None and remaining.st_nlink == 1 and os.path.samestat(created, remaining):
                folder.unlink(temporary)


@dataclass
class RunInfo:
    """A run as stored: its settings, where it has got to and which checkpoints it has."""

    id: str
    kind: str
    config: dict
    status: RunStatus
    step: int  # the last step reported
    total_steps: int
    error: dict | None  # {"code", "message", "hint"} when the run failed
    created_at: str
    checkpoints: list[int]  # the steps with a full checkpoint, in order
    # The latest evaluation's losses, None before the first: what a list of runs shows,
    # without reading every metric.
    last_train_loss: float | None = None
    last_val_loss: float | None = None
    snapshots: list[int] = field(default_factory=list)  # the steps with a snapshot, in order
    # Every step that can be explored: the checkpoints and snapshots together, in order.
    steps_available: list[int] = field(default_factory=list)
    # Local bytes plus the recorded size of its archived files; None when it was read
    # without measuring (`RunStore.get(..., measure=False)`).
    disk_bytes: int | None = None
    # {"id", "name", "role": "baseline" | "variant"} for a run started from a guided
    # experiment; None otherwise.
    experiment: dict | None = None
    queue_position: int | None = None  # 1 for the next run to train, None unless queued
    # {"peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s", "duration_s", "device"},
    # written when the run ends (see `hardware.summarise`); None before, and for runs
    # trained before the lab recorded hardware.
    hardware_summary: dict | None = None
    # {"code", "message", "hint"} while something needs the person's attention without
    # stopping the run (the disk running low); cleared when the run next starts.
    warning: dict | None = None
    archived: bool = False
    checkpoint_operation_pending: bool = False
    checkpoint_location_connected: bool | None = None
    token_location_connected: bool | None = None
    archive_bytes: int = 0  # recorded at archive time, available even with the disk offline
    archive_connected: bool | None = None  # None for a local run
    # {"code", "message"} when Continue needs confirm_private (continue_confirmation.py).
    continue_confirmation: dict | None = None


def _require_no_interrupted_removal(data_dir: Path, run_id: str) -> None:
    """Refuse to delete a run (or its snapshots) while a recorded saved-file removal names it.

    Deleting it would leave that record pointing at nothing, and the record blocks
    every later removal in the lab until it is settled. An unenrolled lab has none.
    """
    from modellab.training import retention_retire

    if retention_retire.pending(data_dir, run_id):
        raise retention_retire.pending_refusal()


def require_full_checkpoint(run: RunInfo, step: int) -> None:
    """Raise unless `run` has a full checkpoint at `step`.

    Carrying training on (and anything else that needs the optimiser's state) needs a
    full checkpoint; a snapshot holds the weights only. Raises `needs_full_checkpoint`
    for a snapshot step and `checkpoint_not_found` for a step with neither.
    """
    if step in run.checkpoints:
        return
    if step in run.snapshots:
        raise LabError(
            "needs_full_checkpoint",
            f"Step {step} of run {run.id} is a snapshot: it holds the weights only, without "
            "the optimiser's state that training carries on from.",
            "Choose one of the run's full checkpoints.",
            status=409,
        )
    raise LabError(
        "checkpoint_not_found",
        f"The run {run.id} has no checkpoint at step {step}.",
        "Choose one of the run's saved checkpoints.",
        status=404,
    )


def _write_json(path: Path, value: dict) -> None:
    """Write through a temporary file and rename it into place, so a reader never sees half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict:
    """The JSON object stored at `path`."""
    return json.loads(path.read_text(encoding="utf-8"))


def _inspection_unreadable() -> LabError:
    return LabError("run_unreadable", "This run's saved record is unreadable.",
                    "Choose another run or restore its original record.", status=409)


def _check_metadata_size(name: str, size: int, limit: int) -> None:
    if size > limit:
        label = "configuration" if name == "config.json" else "status record"
        raise LabError("run_metadata_too_large", f"The saved run {label} exceeds the inspection limit of {limit // 1024:,} KiB.",
                       "Choose a run with smaller saved metadata.", status=413)


def _plain_metadata_version(node: os.stat_result | None) -> tuple[int, ...]:
    if node is None or not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_size < 0:
        raise ValueError("Expected a single-link run metadata file.")
    return node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns


def _inspect_metadata(directory: Folder, reopen: Callable[[], Folder]) -> tuple[dict, dict]:
    with ExitStack() as files:
        captured = []
        for name, limit in _RUN_METADATA_LIMITS.items():
            stream = files.enter_context(directory.open(name, "rb"))
            version = _plain_metadata_version(os.fstat(stream.fileno()))
            length = version[2]
            _check_metadata_size(name, length, limit)
            raw = stream.read(length + 1)
            _check_metadata_size(name, len(raw), limit)
            captured.append((name, limit, stream, version, raw))

        def check_versions():
            for name, limit, stream, version, raw in captured:
                current = _plain_metadata_version(os.fstat(stream.fileno()))
                _check_metadata_size(name, current[2], limit)
                if len(raw) != version[2] or current != version or _plain_metadata_version(directory.lstat(name)) != version:
                    raise ValueError("A run metadata file changed during inspection.")
            with reopen() as current:
                if not os.path.samestat(directory.stat(), current.stat()):
                    raise ValueError("The run folder changed during inspection.")

        check_versions()
        stored, status = (json.loads(raw.decode("utf-8")) for *_, raw in captured)
        check_versions()
        return stored, status


def _parse_metrics(run_id: str, text: str, name: str = "metrics.jsonl") -> list[tuple[str, dict]]:
    """Each line of a metrics.jsonl (or another file of rows, `name`) with the row it
    holds, in order.

    A final line that does not parse is left out: it is a row cut short when the server
    stopped mid-write (a kill, the machine sleeping, the shutdown time limit), and every
    row before it is whole. A bad line anywhere else means the file was damaged some other
    way, which is not guessed around.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append((line, json.loads(line)))
        except ValueError:
            if number == len(lines):
                break
            raise LabError(
                "metrics_unreadable",
                f"Line {number} of run {run_id}'s {name} is not a whole row, so its charts cannot be read.",
                f"Delete the folder runs/{run_id} from the data folder, or remove that line by hand.",
                status=500,
            ) from None
    return rows


def _scan(directory: Path) -> tuple[list[int], list[int], int]:
    """The checkpoint steps, the snapshot steps and the bytes of every file in a run's
    folder, from one walk of it.

    Measured each time a run is read rather than stored, so it is never out of date.
    Links are counted as themselves, never followed: a link inside the folder cannot
    make it look bigger with someone else's files. A run that is training renames and
    deletes files as it saves; one that goes between being listed and being measured
    is simply not counted.
    """
    steps: dict[str, list[int]] = {"checkpoints": [], "snapshots": []}
    total = 0
    pending = [directory]
    while pending:
        try:
            entries = list(os.scandir(pending.pop()))
        except FileNotFoundError:
            continue  # a folder removed meanwhile (snapshots being deleted, say)
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                    continue
                node = entry.stat(follow_symlinks=False)
                total += node.st_size
            except FileNotFoundError:
                continue
            parent = Path(entry.path).parent
            match = _STEP_FILE_PATTERN.fullmatch(entry.name)
            if match and parent.parent == directory and parent.name in steps:
                mode = storage.local_step_mode(Path(entry.path)) if stat.S_ISLNK(node.st_mode) else node.st_mode
                if mode is not None and stat.S_ISREG(mode):
                    steps[parent.name].append(int(match.group(1)))
    return sorted(steps["checkpoints"]), sorted(steps["snapshots"]), total


def _list_steps(directory: Path) -> tuple[list[int], list[int]]:
    """The checkpoint steps and the snapshot steps of a run's folder, from its two step
    folders alone, checking the type of each candidate without walking the rest."""
    found: dict[str, list[int]] = {}
    for name in ("checkpoints", "snapshots"):
        folder = directory / name
        found[name] = []
        try:
            # A link in place of the folder is not followed, as in `_scan`.
            if stat.S_ISDIR(folder.lstat().st_mode):
                for path in folder.iterdir():
                    match = _STEP_FILE_PATTERN.fullmatch(path.name)
                    if match and stat.S_ISREG(storage.local_step_mode(path) or 0):
                        found[name].append(int(match.group(1)))
        except FileNotFoundError:
            pass  # removed while being listed (its snapshots being deleted, say)
        found[name].sort()
    return found["checkpoints"], found["snapshots"]


def _descriptor_steps(directory: Folder) -> tuple[list[int], list[int]]:
    found = []
    for name in ("checkpoints", "snapshots"):
        steps = []
        try:
            with directory.folder(name) as folder, folder.scan() as entries:
                for entry in entries:
                    if (match := _STEP_FILE_PATTERN.fullmatch(entry.name)) and entry.is_file(follow_symlinks=False):
                        steps.append(int(match.group(1)))
        except FileNotFoundError:
            pass
        found.append(sorted(steps))
    return tuple(found)


# The last time given out, so two runs created (or queued) within the same microsecond
# still get times in the order it happened (the queue is ordered by them).
_last_created: datetime | None = None
_created_lock = threading.Lock()


def _creation_time() -> str:
    """Now, as ISO text to the microsecond, and always later than the last time given."""
    global _last_created
    with _created_lock:
        now = datetime.now(UTC)
        if _last_created is not None and now <= _last_created:
            now = _last_created + timedelta(microseconds=1)
        _last_created = now
        return now.isoformat(timespec="microseconds")


def _losses_of(row: dict) -> dict:
    """The status fields an evaluation row sets: its two losses. Empty for any other row."""
    if row.get("type") != "run.eval":
        return {}
    return {"last_train_loss": row.get("train_loss"), "last_val_loss": row.get("val_loss")}


def _remove(path: Path, what: str) -> None:
    """Delete the folder at `path` with everything in it, unlinking (not following) a
    link, whether `path` itself or anything inside it. Nothing there is not an error.

    A file that cannot be removed (permissions, a disk error) is `delete_failed`,
    naming `what` was being deleted and the file.
    """
    try:
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            # rmtree removes links inside the folder as links, without going into them.
            shutil.rmtree(path)
    except OSError as error:
        raise LabError(
            "delete_failed",
            f"Could not remove {error.filename or path} while deleting {what}: {error.strerror or error}.",
            f"Check that the lab may change files in {path.parent}, then delete it again.",
            status=500,
        ) from error


class RunStore:
    """Creates runs and reads and updates their files under `<data_dir>/runs/`."""

    def __init__(self, data_dir: Path):
        """A store over `data_dir`; nothing is written until a run is created."""
        self.root = Path(data_dir) / "runs"

    def _run_dir(self, run_id: str) -> Path:
        """The directory of an existing run; ids that are not ours never reach the filesystem."""
        if not _ID_PATTERN.fullmatch(run_id) or not (self.root / run_id / "config.json").is_file():
            raise LabError(
                "run_not_found",
                f"There is no run with the id {run_id!r}.",
                "Choose a run from the list, or start a new one.",
                status=404,
            )
        return self.root / run_id

    @staticmethod
    def new_id() -> str:
        """A fresh run id, for a caller that must name a run before it is created."""
        return uuid.uuid4().hex[:12]

    def create(self, kind: str, config: dict, experiment: dict | None = None, run_id: str | None = None) -> RunInfo:
        """Store a new run of `kind` with `config`, queued and at step 0; `experiment` is
        its tag if it belongs to a guided experiment (see `RunInfo.experiment`), and
        `run_id` its id if one was chosen with `new_id`."""
        run_id = run_id or self.new_id()
        with locations.reserve_locations(self.root.parent, config.get("checkpoint_location_id"), config.get("token_location_id")):
            return self._create(kind, config, experiment, run_id)

    def _create(self, kind, config, experiment, run_id):
        directory = self.root / run_id
        (directory / "checkpoints").mkdir(parents=True)
        if (location_id := config.get("checkpoint_location_id", "local")) != "local":
            try:
                placed_weights.initialise(directory, location_id)
            except BaseException:
                shutil.rmtree(directory)
                raise
        # The status file is written before config.json, because config.json is what
        # makes the run exist: a run that is found always has a status.
        now = _creation_time()
        _write_json(directory / "status.json", {"status": "queued", "step": 0, "error": None, "queued_at": now})
        _write_json(
            directory / "config.json",
            {
                "id": run_id,
                "kind": kind,
                "config": config,
                "total_steps": int(config.get("steps", 0)),
                "created_at": now,
                "experiment": experiment,
            },
        )
        return self.get(run_id)

    def get(self, run_id: str, measure: bool = True, *, recover_placed: bool = True) -> RunInfo:
        """The run with this id; raises `run_not_found` if there is none.

        With `measure` False its folder is not walked to measure it (`disk_bytes` is
        None): for callers that only need its status and steps, such as the worker and
        Explore's loader. Read-only comparisons set `recover_placed` to False
        so inspecting an interrupted weight operation cannot finish it.
        A queued run's place in the queue is found either way.
        """
        if retention_runtime.reading(self.root.parent):
            return self._managed_run(run_id)
        directory = self._run_dir(run_id)
        try:
            stored = _read_json(directory / "config.json")
            status = _read_json(directory / "status.json")
            info = self._info(directory, stored, status, measure,
                              placement="recover" if recover_placed else "require_settled")
        except FileNotFoundError as error:
            if not directory.exists():
                # Deleted while being read (a delete moves the folder aside first).
                raise LabError(
                    "run_not_found",
                    f"There is no run with the id {run_id!r}; it has just been deleted.",
                    "Choose a run from the list, or start a new one.",
                    status=404,
                ) from error
            raise self._unreadable(run_id, error) from error
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise self._unreadable(run_id, error) from error
        if info.status == "queued":
            queue = self.queue()
            # It may have left the queue since its status was read (it started); then
            # it has no place to report.
            info.queue_position = queue.index(run_id) + 1 if run_id in queue else None
        return info

    def _managed_metadata(self, folder):
        def reopen():
            return retention_runtime.reader_folder(self.root.parent, "runs", folder.path.name)

        with _status_lock:
            return _inspect_metadata(folder, reopen)

    def _managed_run(self, run_id):
        if not _ID_PATTERN.fullmatch(run_id):
            raise LabError("run_not_found", "There is no run with this id.", status=404)
        try:
            with retention_runtime.reader_folder(self.root.parent, "runs", run_id) as folder:
                stored, status = self._managed_metadata(folder)
                run = self._info(folder.path, stored, status, False, placement="require_settled", opened=folder)
        except FileNotFoundError as error:
            raise LabError("run_not_found", "There is no run with this id.", status=404) from error
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise self._unreadable(run_id, error) from error
        if run.status == "queued":
            return next((other for other in self._managed_runs() if other.id == run.id), run)
        return run

    def _managed_runs(self):
        found = []
        queued = []
        try:
            with retention_runtime.reader_folder(self.root.parent, "runs") as runs:
                for run_id in runs.names():
                    if not _ID_PATTERN.fullmatch(run_id):
                        continue
                    try:
                        with runs.folder(run_id) as folder:
                            stored, status = self._managed_metadata(folder)
                            run = self._info(folder.path, stored, status, False, placement="catalogue", opened=folder)
                    except LabError as error:
                        if error.code == "retention_unavailable":
                            raise
                        continue
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    found.append(run)
                    if run.status == "queued":
                        queued.append((status.get("queued_at") or run.created_at, run.id, run))
        except FileNotFoundError:
            return []
        for place, (_, _, run) in enumerate(sorted(queued), start=1):
            run.queue_position = place
        return sorted(found, key=lambda run: (run.created_at, run.id), reverse=True)

    def _unreadable(self, run_id: str, error: BaseException) -> LabError:
        """The error for a run damaged by hand or by a disk problem: which run, and what can be done."""
        return LabError(
            "run_unreadable",
            f"Run {run_id}'s files cannot be read ({type(error).__name__}), so it cannot be shown.",
            f"Delete the folder runs/{run_id} from the data folder ({self.root.parent}); other runs are not affected.",
            status=500,
        )

    def get_for_inspection(self, run_id: str) -> RunInfo:
        """Read only the selected run, with bounded metadata and settled placement."""
        def not_found():
            return LabError("run_not_found", "There is no run with this id.", "Choose a run from the list.", status=404)

        managed = retention_runtime.reading(self.root.parent) or retention_host.current(self.root.parent) is not None

        def reopen():
            if managed:
                return retention_runtime.source_folder(self.root.parent, "runs", run_id)
            # The configured data folder may be an operator-selected alias.
            # Its managed children must be plain directories.
            return Folder.anchored(self.root.parent.resolve() / "runs" / run_id)

        if not _ID_PATTERN.fullmatch(run_id):
            raise not_found()
        with storage.transfer_lock, ExitStack() as opened:
            try:
                directory = opened.enter_context(reopen())
            except FileNotFoundError as error:
                raise not_found() from error
            except (OSError, RuntimeError, ValueError) as error:
                raise _inspection_unreadable() from error
            try:
                with _status_lock:
                    # Normal status publication takes the same lock. Verify descriptor and
                    # pathname versions as well, since other processes can still edit them.
                    stored, status = _inspect_metadata(directory, reopen)
                if (not isinstance(stored, dict) or not isinstance(status, dict)
                        or not isinstance(stored["kind"], str) or not isinstance(stored["config"], dict)
                        or not isinstance(stored["created_at"], str) or type(stored["total_steps"]) is not int
                        or status["status"] not in get_args(RunStatus) or type(status["step"]) is not int
                        or status["error"] is not None and not isinstance(status["error"], dict)):
                    raise ValueError("Malformed saved run metadata.")
                for key in ("checkpoint_location_id", "token_location_id"):
                    location_id = stored["config"].get(key, "local")
                    if not isinstance(location_id, str) or not re.fullmatch(r"local|[0-9a-f]{32}", location_id):
                        raise ValueError("Malformed saved run location ID.")
                return self._info(self.root / run_id, stored, status, False, placement="inspection",
                                  opened=directory if managed or stored["kind"] == "minilm" else None)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                raise _inspection_unreadable() from error

    def _stored(self, run_id: str) -> tuple[dict, dict]:
        """A run's config.json and status.json, read and nothing else."""
        directory = self._run_dir(run_id)
        return _read_json(directory / "config.json"), _read_json(directory / "status.json")

    def runs_using_tokeniser(self, tokeniser_id: str) -> list[str]:
        """The stored run ids using this tokeniser, from their local settings alone."""
        return self.runs_using("tokeniser_id", tokeniser_id)

    def runs_using(self, field: Literal["dataset_id", "tokeniser_id"], identifier: str) -> list[str]:
        """Check published references even if other run files are missing or unreadable."""
        from modellab.kinds import registry

        users = []
        required_by_kind: dict[str, set[str]] = {}
        checking = "the runs folder"
        try:
            try:
                directories = list(self.root.iterdir())
            except FileNotFoundError:
                return []
            for directory in directories:
                if not _ID_PATTERN.fullmatch(directory.name):
                    continue
                checking = f"the settings of run {directory.name}"
                path = directory / "config.json"
                try:
                    if not stat.S_ISREG(path.stat().st_mode):
                        raise ValueError("The saved config is not a regular file.")
                    with open(path, encoding="utf-8", opener=storage.open_nonblocking) as stream:
                        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                            raise ValueError("The saved config is not a regular file.")
                        record = json.load(stream)
                except FileNotFoundError:
                    if path.is_symlink():
                        raise  # a published link whose target is unavailable
                    continue  # not yet published, or the run has been removed
                if not isinstance(record, dict) or record.get("id") != directory.name or not isinstance(config := record.get("config"), dict):
                    raise ValueError("The saved config does not describe this run.")
                kind = record["kind"]
                if kind not in required_by_kind:
                    fields = registry.get(kind).settings()["fields"]
                    required_by_kind[kind] = {entry["name"] for entry in fields}
                recorded = config.get("trained_on")
                if "trained_on" in config and not isinstance(recorded, dict):
                    raise ValueError("The saved training record is unreadable.")
                for name in ("dataset_id", "tokeniser_id"):
                    if name not in config and name not in required_by_kind[kind] and recorded is None:
                        continue
                    value = config.get(name)
                    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
                        raise ValueError(f"The saved {name} is missing or is not a lab ID.")
                    if recorded is not None and recorded.get(name) != value:
                        raise ValueError(f"The training record disagrees about {name}.")
                if config.get(field) == identifier:
                    users.append(directory.name)
        except (LabError, OSError, ValueError, KeyError, TypeError) as error:
            raise LabError("run_references_unknown", f"The lab could not check {checking} before deleting this item.",
                           "Check the run settings and their read permissions, then try again.", status=409) from error
        return users

    def queue(self) -> list[str]:
        """The ids of the queued runs, in the order they will train: first in, first out,
        by when each joined the queue (`queued_at`; its creation for a run stored before
        that was kept), then id. A run whose files cannot be read is left out, as `list`
        leaves it out."""
        queued = []
        for run_id in self._ids():
            try:
                stored, status = self._stored(run_id)
                if status["status"] == "queued":
                    queued.append((status.get("queued_at") or stored["created_at"], run_id))
            except (LabError, OSError, ValueError, KeyError, TypeError):
                continue
        return [run_id for _, run_id in sorted(queued)]

    def queued_since(self, run_id: str) -> str | None:
        """When `run_id` joined the queue, as `queue` orders it, or None if it is not
        queued. Raises `run_not_found`."""
        stored, status = self._stored(run_id)
        if status["status"] != "queued":
            return None
        return status.get("queued_at") or stored["created_at"]

    def _ids(self) -> list[str]:
        """The id of every run folder, in no particular order."""
        if not self.root.is_dir():
            return []
        return [path.name for path in self.root.iterdir() if _ID_PATTERN.fullmatch(path.name)]

    def _info(self, directory: Path, stored: dict, status: dict, measure: bool, *,
              placement: Literal["recover", "require_settled", "catalogue", "inspection"],
              opened: Folder | None = None) -> RunInfo:
        """A RunInfo from a run's two JSON files (without its queue position)."""
        if stored["id"] != directory.name:
            raise ValueError("The run id does not match its folder.")
        # The local record names every saved step even while the archive is offline.
        # Read it and the local folders on the same side of a transfer's final switch.
        with storage.transfer_lock:
            archive = storage.archive_record(directory if opened is None else opened)
            disk_bytes = None
            if measure:
                checkpoints, snapshots, disk_bytes = _scan(directory)
            elif archive is None:
                checkpoints, snapshots = _list_steps(directory) if opened is None else _descriptor_steps(opened)
            if archive is not None:
                checkpoints, snapshots = archive.checkpoints, archive.snapshots
                if measure:
                    disk_bytes += archive.bytes
            token_connected = None
            if (token_lid := stored["config"].get("token_location_id", "local")) != "local":
                try:
                    with locations.location_root(self.root.parent, token_lid):
                        token_connected = True
                except LabError:
                    token_connected = False
            placement_connected = None
            operation_pending = False
            if (location_id := stored["config"].get("checkpoint_location_id", "local")) != "local":
                checked_location = location_id if opened is not None or placement == "inspection" else None
                placed = self._placed(directory, location_id=checked_location, opened=opened)
                try:
                    placement_connected = placed_weights.available(directory, placed, recover=placement == "recover")
                except LabError as error:
                    if placement != "catalogue" or error.code != "placed_weights_pending":
                        raise
                    # The catalogue may describe the run using its local record.
                    # Opening weights for comparison still requires a settled record.
                    operation_pending = True
                checkpoints, snapshots = (placed_weights.steps(placed, k) for k in ("checkpoints", "snapshots"))
                if measure:
                    disk_bytes += sum(version[2] for files in placed["files"].values() for version in files.values())
            if stored["kind"] == "gpt2_lora":
                from types import SimpleNamespace
                from modellab.fine_tuning.gpt2_publication import recorded_steps, pending_publication
                product_run = SimpleNamespace(id=stored["id"], kind=stored["kind"], config=stored["config"])
                snapshots = []
                try:
                    operation_pending = pending_publication(self,product_run)
                    checkpoints = [item.step for item in recorded_steps(self,product_run)]
                except (OSError,ValueError,KeyError,TypeError):
                    checkpoints,operation_pending = [],True
            if stored["kind"] == "minilm":
                from modellab.training.minilm_saved import committed_steps

                checkpoints = committed_steps(directory, checkpoints, opened=opened)
                snapshots = []
        return RunInfo(
            checkpoint_operation_pending=operation_pending,
            checkpoint_location_connected=placement_connected,
            token_location_connected=token_connected,
            id=stored["id"],
            kind=stored["kind"],
            config=stored["config"],
            status=status["status"],
            step=status["step"],
            total_steps=stored["total_steps"],
            error=status["error"],
            created_at=stored["created_at"],
            checkpoints=checkpoints,
            # Runs stored before these were kept have none.
            last_train_loss=status.get("last_train_loss"),
            last_val_loss=status.get("last_val_loss"),
            snapshots=snapshots,
            steps_available=sorted({*checkpoints, *snapshots}),
            disk_bytes=disk_bytes,
            # Runs stored before experiments existed have none.
            experiment=stored.get("experiment"),
            hardware_summary=status.get("hardware_summary"),
            warning=status.get("warning"),
            archived=archive is not None,
            archive_bytes=archive.bytes if archive else 0,
            archive_connected=storage.archive_connected(self.root.parent, archive.archive_id) if archive else None,
            continue_confirmation=continue_confirmation(stored["kind"], stored["config"]),
        )

    def set_status(self, run_id: str, status: RunStatus, error: dict | None = None) -> None:
        """Record a new status; `error` says why a run failed and is cleared otherwise.
        A run that becomes "queued" is stamped with when it joined the queue."""
        if status not in get_args(RunStatus):
            raise ValueError(f"Unknown run status {status!r}.")
        path = self._run_dir(run_id) / "status.json"
        joined = {"queued_at": _creation_time()} if status == "queued" else {}
        with _status_lock:
            current = _read_json(path)
            _write_json(path, {**current, "status": status, "error": error, **joined})

    def append_metric(self, run_id: str, row: dict) -> None:
        """Add one reported row to metrics.jsonl, and note its step as the run's latest
        (and, for an evaluation, its losses)."""
        directory = self._run_dir(run_id)
        with open(directory / "metrics.jsonl", "a", encoding="utf-8") as file:
            # NaN and infinity are not JSON; refusing them keeps the file readable everywhere.
            file.write(json.dumps(row, allow_nan=False) + "\n")
        if "step" in row:
            with _status_lock:
                current = _read_json(directory / "status.json")
                _write_json(directory / "status.json", {**current, "step": row["step"], **_losses_of(row)})

    def hardware_session(self, run_id: str) -> tuple[str | None, str | None]:
        """The sampler session and resolved device recorded together at launch, when available."""
        with _status_lock:
            status = _read_json(self._run_dir(run_id) / "status.json")
            return status.get("hardware_session"), status.get("hardware_device")

    def update_status(self, run_id: str, fields: dict) -> None:
        """Set `fields` in the run's status.json (its hardware summary or warning),
        leaving the rest as it is."""
        path = self._run_dir(run_id) / "status.json"
        with _status_lock:
            _write_json(path, {**_read_json(path), **fields})

    def append_hardware(self, run_id: str, row: dict) -> None:
        """Append one machine sample or phase interval to their shared log."""
        with _status_lock, open(self._run_dir(run_id) / "hardware.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")

    def read_hardware(self, run_id: str, row_type: str = "run.hardware") -> list[dict]:
        """Machine samples or phase intervals in file order. Old runs may have neither."""
        path = self._run_dir(run_id) / "hardware.jsonl"
        if not path.is_file():
            return []
        return [row for _, row in _parse_metrics(run_id, path.read_text(encoding="utf-8"), "hardware.jsonl")
                if row.get("type") == row_type]

    def folder_bytes(self, run_id: str) -> int:
        """What the run's folder holds now, from one walk of it."""
        return _scan(self._run_dir(run_id))[2]

    def latest_checkpoint_bytes(self, run_id: str) -> int | None:
        """The size of the run's latest full checkpoint, or None if it has none."""
        if placed := self._placement(run_id):
            steps = placed_weights.steps(placed, "checkpoints")
            return placed["files"]["checkpoints"][f"step_{steps[-1]}.pt"][2] if steps else None
        checkpoints, _ = _list_steps(self._run_dir(run_id))
        if not checkpoints:
            return None
        try:
            return self.checkpoint_path(run_id, checkpoints[-1]).stat().st_size
        except FileNotFoundError:
            return None

    def remove_partial_saves(self, run_id: str) -> None:
        """Delete the temporary files of checkpoints and snapshots this run's save cut
        short (the disk filled, say); what they were saving was never in place."""
        directory = self._run_dir(run_id)
        for path in [*directory.glob("checkpoints/*.tmp"), *directory.glob("snapshots/*.tmp")]:
            if path.is_file() and not path.is_symlink():
                path.unlink(missing_ok=True)

    def read_metrics(self, run_id: str) -> list[dict]:
        """Every row reported so far, in the order it was reported."""
        if retention_runtime.reading(self.root.parent):
            with retention_runtime.reader_folder(self.root.parent, "runs", run_id) as folder:
                raw = folder.read("metrics.jsonl")
            source = raw.decode("utf-8") if raw is not None else ""
        else:
            path = self._run_dir(run_id) / "metrics.jsonl"
            source = path.read_text(encoding="utf-8") if path.is_file() else ""
        return [row for _, row in _parse_metrics(run_id, source)]

    def latest_recorded_embedding_checkpoint(self, run_id: str) -> int | None:
        """Read the published checkpoint receipt independently of files still on disk."""
        if retention_runtime.reading(self.root.parent):
            with retention_runtime.reader_folder(self.root.parent, "runs", run_id) as folder:
                status = retention_runtime.read_record(folder, "status.json", 256 * 1024)
        else:
            status = _read_json(self._run_dir(run_id) / "status.json")
        if "embedding_latest_checkpoint" in status:
            step = status["embedding_latest_checkpoint"]
            if type(step) is int and step >= 0:
                return step
            raise LabError("embedding_unreadable", "The encoder's last saved step record is damaged.",
                           "Restore a verified copy of the run's saved state.", status=409)
        # Earlier records may already have reported a checkpoint, with no receipt.
        steps = [row["step"] for row in self.read_metrics(run_id)
                 if row.get("type") == "run.checkpoint" and type(row.get("step")) is int]
        return max(steps, default=None)

    def rewind(self, run_id: str, step: int) -> None:
        """Forget every reported row and snapshot after `step` (and the neuron index of
        any step that goes), and make `step` the run's latest.

        A run carried on from its checkpoint at `step` reports the steps after it
        again; rows from before the interruption would otherwise appear twice.
        Rows without a step are kept, and a final row cut short when the server stopped
        is dropped from the file. The hardware rows after `step` go the same way. Snapshots after `step` belong to the future being
        redone, and the run saves them again as it gets there.
        """
        with storage.transfer_lock:
            retention_sources.require_clear(self.root.parent, run_id, format="snapshot", after=step)
            with retention_sources.exclusive(self.root.parent):
                self._rewind(run_id, step)
                retention_browser.invalidate(self.root.parent, run_id, format="snapshot", after=step)

    def _rewind(self, run_id: str, step: int) -> None:
        directory = self._run_dir(run_id)
        path = directory / "metrics.jsonl"
        hardware = directory / "hardware.jsonl"
        with _status_lock:
            # The losses go back to those of the last evaluation kept, or none.
            losses = {"last_train_loss": None, "last_val_loss": None}
            if path.is_file():
                rows = _parse_metrics(run_id, path.read_text(encoding="utf-8"))
                kept = [(line, row) for line, row in rows if row.get("step", 0) <= step]
                temporary = path.with_name(f".{path.name}.tmp")
                temporary.write_text("".join(f"{line}\n" for line, _ in kept), encoding="utf-8")
                os.replace(temporary, path)
                for _, row in kept:
                    losses.update(_losses_of(row))
            counted_session = None
            if hardware.is_file():
                # The machine's readings for the steps being redone go with them.
                rows = _parse_metrics(run_id, hardware.read_text(encoding="utf-8"), "hardware.jsonl")
                temporary = hardware.with_name(f".{hardware.name}.tmp")
                kept = [(line, row) for line, row in rows if row.get("step", 0) <= step]
                counted_session = next((row.get("session") for _, row in reversed(kept)
                                        if row.get("type") == "run.hardware"), None)
                temporary.write_text("".join(f"{line}\n" for line, _ in kept), encoding="utf-8")
                os.replace(temporary, hardware)
            current = _read_json(directory / "status.json")
            # All elapsed time in the saved summary still counts. Mark the last
            # retained sample so a live reader does not add its session a second time.
            if isinstance(current.get("hardware_summary"), dict):
                current["hardware_summary"]["session"] = counted_session
            _write_json(directory / "status.json", {**current, "step": step, **losses})
        for later in self.get(run_id, measure=False).snapshots:
            if later > step:
                self._discard_snapshot(run_id, later)
        self.drop_stale_neuron_indexes(run_id)

    def clear_temporary_files(self) -> list[Path]:
        """Delete the `*.tmp` files left in run folders, and run folders a delete was cut
        short in, for use when the lab starts.

        Every file here is written under a temporary name and renamed into place; a
        save cut short (a kill mid-checkpoint) leaves the temporary file behind, which
        nothing would ever read or remove. A run being deleted is renamed first (see
        `delete`), so what a failed delete left is already out of the list. Returns
        what was deleted.
        """
        removed: list[Path] = []
        if self.root.is_symlink() or not self.root.is_dir():
            return removed
        removed.extend(recover_deletes(self.root))
        for directory in self.root.iterdir():
            if not _ID_PATTERN.fullmatch(directory.name) or directory.is_symlink() or not directory.is_dir():
                continue
            temporary = list(directory.glob("*.tmp"))
            for name in ("checkpoints", "snapshots", "neurons"):
                folder = directory / name
                if not folder.is_symlink():
                    temporary.extend(folder.glob("*.tmp"))
            for path in temporary:
                if path.is_file():
                    path.unlink(missing_ok=True)
                    removed.append(path)
        return removed

    def _placed(self, directory, *, location_id=None, opened=None):
        record = placed_weights.load(directory, opened=opened)
        if location_id is None and record is not None:
            location_id = _read_json(directory / "config.json")["config"].get("checkpoint_location_id")
        if record is None or record["location_id"] != location_id:
            raise LabError("placed_weights_changed", "The local record for the saved weights is missing.",
                           "Check the run folder and reconnect its original storage location.", 409)
        return record

    def _placement(self, run_id):
        directory = self._run_dir(run_id)
        config = _read_json(directory / "config.json")["config"]
        return self._placed(directory) if config.get("checkpoint_location_id", "local") != "local" else None

    def save_step(self, run_id: str, kind: str, step: int, writer, *, exclusive: bool = False):
        """Publish complete bytes to the chosen disk, durably and without replacing when exclusive."""
        if kind not in ("checkpoints", "snapshots"):
            raise ValueError("Unknown saved-step type")
        directory = self._run_dir(run_id)
        if placed := self._placement(run_id):
            placed_weights.save(directory, placed, kind, step, writer)
            return
        path = self.checkpoint_path(run_id, step) if kind == "checkpoints" else self.snapshot_path(run_id, step)
        if exclusive:
            with Folder.anchored(self.root.parent.resolve() / "runs" / directory.name) as run_folder:
                with run_folder.folder(kind) as folder:
                    _save_new_local_step(folder, path.name, writer)
            return
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        writer(temporary)
        temporary.replace(path)

    def publish_gpt_step(self, run: RunInfo, format: str, step: int, writer, *, retrain_finished=False):
        """Issue local ownership only for a new ordinary native GPT publication."""
        from modellab.training import retention_publication as publication
        from modellab.training.lesson import is_training_lesson

        directory = self._run_dir(run.id)

        def reopen():
            return Folder.anchored(self.root.parent.resolve() / "runs" / run.id)

        with storage.transfer_lock:
            storage.require_local(directory)
            if BY_DESCRIPTOR:
                with reopen() as local, _status_lock:
                    stored, status = _inspect_metadata(local, reopen)
            else:
                stored, status = self._stored(run.id)
            config = stored["config"]
            if (stored["id"] != run.id or stored["kind"] != run.kind
                    or config.get("checkpoint_location_id", "local") != run.config.get("checkpoint_location_id", "local")):
                raise LabError("placed_weights_changed", "The saved step's configured destination changed.", status=409)
            if "tiny_laboratory" in config:
                from modellab.tiny import journal

                raise journal.problem("A Tiny model laboratory save needs its recorded operation.")
            ordinary_local = (run.kind == "gpt" and not is_training_lesson(config)
                              and config.get("checkpoint_location_id", "local") == "local")
            if ordinary_local:
                capable = publication.supported(directory)
                if not capable and publication.managed(directory):
                    raise LabError("retention_unavailable", "This managed destination cannot safely publish a checkpoint.",
                                   "Reconnect the original supported storage.", status=409)
                expected = None
                if capable and retrain_finished and run.status == status.get("status") == "finished":
                    expected = publication.registered_local(directory, format, step)
        if ordinary_local and BY_DESCRIPTOR:
            return publication.publish_local(directory, format, step, writer, expected=expected, register=capable)
        return self.save_step(run.id, format + "s", step, writer)

    def raw_minilm_checkpoint_present(self, run_id: str, step: int) -> bool:
        """Check for a bare completed file during an explicit MiniLM publication recovery."""
        directory = self._run_dir(run_id)
        with storage.transfer_lock:
            if placed := self._placement(run_id):
                return step in placed_weights.steps(placed, "checkpoints")
            with Folder.anchored(directory.parent.parent.resolve() / "runs" / directory.name) as run_folder:
                with run_folder.folder("checkpoints") as folder:
                    return folder.lstat(f"step_{step}.pt") is not None

    def discard_uncommitted_minilm_checkpoint(self, run: RunInfo, step: int, version: tuple[int, ...]) -> None:
        """Remove exactly the verified uncommitted file, leaving ordinary full steps alone."""
        directory = self._run_dir(run.id)
        with storage.transfer_lock:
            if run.kind != "minilm" or step in self.get(run.id, measure=False).checkpoints:
                raise LabError("minilm_checkpoint", "Cannot discard a committed MiniLM checkpoint.", status=409)
            if placed := self._placement(run.id):
                with self.open_step(run, step, full_checkpoint=True, require_settled=True) as saved:
                    node = saved.stat()
                    if (node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns) != version:
                        raise LabError("minilm_checkpoint_changed", "The unfinished MiniLM save changed.", status=409)
                placed_weights.discard(directory, placed, "checkpoints", step)
            else:
                with Folder.anchored(directory.parent.parent.resolve() / "runs" / directory.name) as run_folder:
                    with run_folder.folder("checkpoints") as folder:
                        name = f"step_{step}.pt"
                        if _plain_metadata_version(folder.lstat(name)) != version:
                            raise LabError("minilm_checkpoint_changed", "The unfinished MiniLM save changed.", status=409)
                        folder.unlink(name)
                        folder.fsync(strict=True)

    def discard_snapshot(self, run_id: str, step: int, *, defer_when_protected: bool = False):
        """Remove this snapshot, or keep it when an automatic retirement would interrupt a reader."""
        try:
            with storage.transfer_lock:
                retention_sources.require_clear(self.root.parent, run_id, format="snapshot", step=step,
                                                include_browser=defer_when_protected)
                with retention_sources.exclusive(self.root.parent):
                    self._discard_snapshot(run_id, step)
        except LabError as error:
            if not defer_when_protected or error.code not in {"checkpoint_in_use", "retention_busy"}:
                raise

    def _discard_snapshot(self, run_id: str, step: int):
        if placed := self._placement(run_id):
            placed_weights.discard(self._run_dir(run_id), placed, "snapshots", step)
        else:
            self.snapshot_path(run_id, step).unlink(missing_ok=True)

    def checkpoint_disk(self, run_id):
        """The destination whose free space limits the next checkpoint."""
        directory = self._run_dir(run_id)
        if placed := self._placement(run_id):
            with placed_weights.root(directory, placed) as folder:
                return folder.path
        return directory

    def require_local(self, run_id: str) -> None:
        """Refuse work that needs the run here while it is archived or being transferred."""
        with storage.transfer_lock:
            if retention_runtime.reading(self.root.parent):
                with retention_runtime.reader_folder(self.root.parent, "runs", run_id) as folder:
                    storage.require_local(folder)
                    stored, _ = self._managed_metadata(folder)
                    if (location_id := stored["config"].get("checkpoint_location_id", "local")) != "local":
                        record = self._placed(folder.path, location_id=location_id, opened=folder)
                        with placed_weights.root(folder.path, record):
                            pass
            else:
                storage.require_local(self._run_dir(run_id))
                self.checkpoint_disk(run_id)

    def open_step(self, run: RunInfo, step: int, *, full_checkpoint: bool = False, require_settled: bool = False,
                  format: Literal["checkpoint", "snapshot"] | None = None):
        """Pin the selected file. A comparison also needs a settled placement journal."""
        folder = "checkpoints" if full_checkpoint or format == "checkpoint" or (
            format is None and step in run.checkpoints) else "snapshots"
        location_id = run.config.get("checkpoint_location_id", "local")
        if retention_runtime.reading(self.root.parent):
            return self._open_for_reader(run.id, folder, step, location_id)
        if run.kind == "gpt" and retention_host.current(self.root.parent) is not None:
            return self._open_for_reader(run.id, folder, step, location_id, require_idle=True)
        directory = self._run_dir(run.id)
        if location_id != "local":
            if require_settled:
                return self._open_settled_placement(directory, folder, step)
            return placed_weights.open_step(directory, self._placed(directory), folder, step)
        return storage.open_step(directory, folder, step)

    @contextmanager
    def _open_for_reader(self, run_id, folder, step, location_id, *, require_idle=False):
        """A managed load reads only the catalogue held by its current admission."""
        with ExitStack() as held:
            with storage.transfer_lock:
                local = held.enter_context(retention_runtime.source_folder(self.root.parent, "runs", run_id))
                if require_idle:
                    storage.require_idle(local)
                if location_id == "local":
                    entry = storage.open_step(local.path, folder, step, local_folder=local)
                else:
                    entry = self._open_settled_placement(local.path, folder, step, location_id=location_id, opened=local)
                saved = held.enter_context(entry)
                if require_idle:
                    source = SaveIdentity(run_id=run_id, step=step, format=folder.removesuffix("s"),
                                          version=_plain_metadata_version(saved.stat()))
                    retention_sources.keep_for_work(self.root.parent, (source,))
            yield saved

    def open_inspection_step(self, run: RunInfo, step: int, *, format: Literal["checkpoint", "snapshot"] | None = None):
        """Open the selected format, using the ordinary full-first default when omitted."""
        directory = self.root / run.id
        folder = "checkpoints" if format == "checkpoint" or (format is None and step in run.checkpoints) else "snapshots"
        location_id = run.config.get("checkpoint_location_id", "local")
        if retention_runtime.reading(self.root.parent) or retention_host.current(self.root.parent) is not None:
            return self._open_for_reader(run.id, folder, step, location_id)
        if location_id != "local":
            return self._open_settled_placement(directory, folder, step, location_id=location_id)
        return storage.open_step(directory, folder, step)

    @contextmanager
    def _open_settled_placement(self, directory, folder, step, *, location_id=None, opened=None):
        with ExitStack() as stack:
            # Inspect the current journal and pin the exact version under the
            # same lock used to begin a publication or deletion. Release the
            # lock before the caller decodes a potentially large checkpoint.
            with storage.transfer_lock:
                record = self._placed(directory, location_id=location_id, opened=opened)
                placed_weights.require_settled(record)
                saved = stack.enter_context(placed_weights.open_step(directory, record, folder, step))
            yield saved

    def checkpoint_path(self, run_id: str, step: int) -> Path:
        """Where the checkpoint after `step` is (or would be) saved."""
        return self._run_dir(run_id) / "checkpoints" / f"step_{int(step)}.pt"

    def snapshot_path(self, run_id: str, step: int) -> Path:
        """Where the snapshot after `step` is (or would be) saved. Its folder is made by
        the first save, so a run from before snapshots existed has none."""
        return self._run_dir(run_id) / "snapshots" / f"step_{int(step)}.pt"

    def neurons_path(self, run_id: str, step: int) -> Path:
        """Where the neuron index of the checkpoint or snapshot at `step` is (or would
        be) saved. Its folder is made by the first build."""
        return self._run_dir(run_id) / "neurons" / f"step_{int(step)}.pt"

    def drop_stale_neuron_indexes(self, run_id: str) -> None:
        """Delete the neuron index of every step the run no longer has (its snapshot
        deleted, or dropped by a rewind): an index describes one step's weights, and a
        step saved again later has new ones."""
        folder = self._run_dir(run_id) / "neurons"
        if folder.is_symlink() or not folder.is_dir():
            return
        kept = set(self.get(run_id, measure=False).steps_available)
        for path in folder.iterdir():
            match = _STEP_FILE_PATTERN.fullmatch(path.name)
            if match and int(match.group(1)) not in kept and not path.is_dir():
                path.unlink(missing_ok=True)

    def _deletable_folder(self, run_id: str) -> Path:
        """An existing run under this data folder. Never delete through a linked runs root."""
        if self.root.is_symlink():
            raise LabError(
                "delete_failed", "The runs folder is a link to another folder.",
                "Use a runs folder under the lab's data folder.", status=409,
            )
        return self._run_dir(run_id)

    def delete(self, run_id: str) -> None:
        """Remove the run's local folder and, if archived, its verified archive copy; raises
        `run_not_found`, or `delete_failed` saying what could not be removed.

        The folder is first renamed to a hidden name, so from then on the run is not
        listed; only then is it removed. A removal that fails part-way leaves files
        nobody sees as a run (they are cleared at the next start), never a run that is
        listed with half its files. If the folder is a link to somewhere else, the
        link alone is removed. An archived run is deleted by the archive service so a
        restart can finish deleting both copies.
        """
        with storage.transfer_lock, retention_sources.exclusive(self.root.parent):
            retention_sources.require_clear(self.root.parent, run_id)
            _require_no_interrupted_removal(self.root.parent, run_id)
            directory = self._deletable_folder(run_id)
            if directory.is_symlink():
                _remove(directory, f"the run {run_id}")
                return
            if placed := self._placement(run_id):
                placed_weights.delete_files(directory, placed, ("snapshots", "checkpoints"))
            if storage.delete_archive(directory):
                retention_browser.invalidate(self.root.parent, run_id)
                return  # the archived delete took care of both folders
            staged = stage_delete(directory)
            retention_browser.invalidate(self.root.parent, run_id)
        finish_delete(staged)

    def delete_snapshots(self, run_id: str) -> None:
        """Remove the run's `snapshots/` folder (its checkpoints stay) and the neuron
        indexes of the snapshots' steps; raises `run_not_found`, or `delete_failed`
        saying what could not be removed."""
        with storage.transfer_lock, retention_sources.exclusive(self.root.parent):
            retention_sources.require_clear(self.root.parent, run_id, format="snapshot")
            _require_no_interrupted_removal(self.root.parent, run_id)
            directory = self._deletable_folder(run_id)
            if directory.is_symlink():
                raise LabError(
                    "delete_failed", "This run's folder is a link.",
                    "Delete the link or use a local run.", status=409,
                )
            storage.require_local(directory)
            if placed := self._placement(run_id):
                placed_weights.delete_files(directory, placed, ("snapshots",))
            else:
                _remove(directory / "snapshots", f"the snapshots of run {run_id}")
            self.drop_stale_neuron_indexes(run_id)
            retention_browser.invalidate(self.root.parent, run_id, format="snapshot")

    # Last, because inside the class body this name hides the built-in `list` from
    # the annotations of any method defined after it.
    def list(self, *, read_only: bool = False) -> list[RunInfo]:
        """List runs newest first, optionally reading metadata without placement recovery."""
        if retention_runtime.reading(self.root.parent):
            return self._managed_runs()
        found = []
        for run_id in self._ids():
            # One damaged run must not hide every other run.
            try:
                directory = self._run_dir(run_id)
                stored, status = self._stored(run_id)
                found.append(self._info(directory, stored, status, measure=not read_only,
                                        placement="catalogue" if read_only else "recover"))
            except (LabError, OSError, ValueError, KeyError, TypeError):
                continue
        # Numbered from one reading of the queue, rather than once per queued run.
        positions = {run_id: position for position, run_id in enumerate(self.queue(), start=1)}
        for run in found:
            if run.status == "queued":
                run.queue_position = positions.get(run.id)
        return sorted(found, key=lambda run: (run.created_at, run.id), reverse=True)
