"""Keep training runs under `<data>/runs/<id>/`.

Each run directory holds:
- `config.json`: the run's id, kind, settings and creation time, written once;
- `status.json`: its status, the last step reported, the latest evaluation's losses and
  any error, rewritten as it changes;
- `metrics.jsonl`: every row the training loop reported, one JSON object per line;
- `checkpoints/step_<N>.pt`: the saved model and optimiser after step N (a full
  checkpoint: enough to explore the model or carry training on);
- `snapshots/step_<N>.pt`: the model's weights alone after step N (about a third of
  the size: enough to explore, not to carry on from).
"""

import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

from modellab.errors import LabError

RunStatus = Literal["queued", "running", "paused", "stopped", "finished", "failed", "interrupted"]

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_STEP_FILE_PATTERN = re.compile(r"step_(\d+)\.pt")

# `set_status` and `append_metric` both rewrite status.json, possibly from different
# threads; one lock for the whole process keeps either from losing the other's change.
_status_lock = threading.Lock()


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
    disk_bytes: int = 0  # what the run's folder holds, measured when the run is read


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


def _parse_metrics(run_id: str, text: str) -> list[tuple[str, dict]]:
    """Each line of a metrics.jsonl with the row it holds, in order.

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
                f"Line {number} of run {run_id}'s metrics.jsonl is not a whole row, so its charts cannot be read.",
                f"Delete the folder runs/{run_id} from the data folder, or remove that line by hand.",
                status=500,
            ) from None
    return rows


def _scan(directory: Path) -> tuple[list[int], list[int], int]:
    """The checkpoint steps, the snapshot steps and the bytes of every file in a run's
    folder, from one walk of it.

    Measured each time a run is read rather than stored, so it is never out of date.
    Links are counted as themselves, never followed: a link inside the folder cannot
    make it look bigger with someone else's files.
    """
    steps: dict[str, list[int]] = {"checkpoints": [], "snapshots": []}
    total = 0
    pending = [directory]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                    continue
                total += entry.stat(follow_symlinks=False).st_size
                parent = Path(entry.path).parent
                match = _STEP_FILE_PATTERN.fullmatch(entry.name)
                if match and parent.parent == directory and parent.name in steps:
                    steps[parent.name].append(int(match.group(1)))
    return sorted(steps["checkpoints"]), sorted(steps["snapshots"]), total


def _losses_of(row: dict) -> dict:
    """The status fields an evaluation row sets: its two losses. Empty for any other row."""
    if row.get("type") != "run.eval":
        return {}
    return {"last_train_loss": row.get("train_loss"), "last_val_loss": row.get("val_loss")}


def _remove(path: Path) -> None:
    """Delete the folder at `path` with everything in it, unlinking (not following) a
    link, whether `path` itself or anything inside it. Nothing there is not an error."""
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        # rmtree removes links inside the folder as links, without going into them.
        shutil.rmtree(path)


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

    def create(self, kind: str, config: dict) -> RunInfo:
        """Store a new run of `kind` with `config`, queued and at step 0."""
        run_id = uuid.uuid4().hex[:12]
        directory = self.root / run_id
        (directory / "checkpoints").mkdir(parents=True)
        # The status file is written before config.json, because config.json is what
        # makes the run exist: a run that is found always has a status.
        _write_json(directory / "status.json", {"status": "queued", "step": 0, "error": None})
        _write_json(
            directory / "config.json",
            {
                "id": run_id,
                "kind": kind,
                "config": config,
                "total_steps": int(config.get("steps", 0)),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
        return self.get(run_id)

    def get(self, run_id: str) -> RunInfo:
        """The run with this id; raises `run_not_found` if there is none."""
        directory = self._run_dir(run_id)
        try:
            stored = _read_json(directory / "config.json")
            status = _read_json(directory / "status.json")
            return self._info(directory, stored, status)
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Damaged by hand or by a disk problem: say which run, and what can be done.
            raise LabError(
                "run_unreadable",
                f"Run {run_id}'s files cannot be read ({type(error).__name__}), so it cannot be shown.",
                f"Delete the folder runs/{run_id} from the data folder ({self.root.parent}); other runs are not affected.",
                status=500,
            ) from error

    @staticmethod
    def _info(directory: Path, stored: dict, status: dict) -> RunInfo:
        """A RunInfo from a run's two JSON files."""
        checkpoints, snapshots, disk_bytes = _scan(directory)
        return RunInfo(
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
        )

    def set_status(self, run_id: str, status: RunStatus, error: dict | None = None) -> None:
        """Record a new status; `error` says why a run failed and is cleared otherwise."""
        if status not in get_args(RunStatus):
            raise ValueError(f"Unknown run status {status!r}.")
        path = self._run_dir(run_id) / "status.json"
        with _status_lock:
            current = _read_json(path)
            _write_json(path, {**current, "status": status, "error": error})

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

    def read_metrics(self, run_id: str) -> list[dict]:
        """Every row reported so far, in the order it was reported."""
        path = self._run_dir(run_id) / "metrics.jsonl"
        if not path.is_file():
            return []
        return [row for _, row in _parse_metrics(run_id, path.read_text(encoding="utf-8"))]

    def rewind(self, run_id: str, step: int) -> None:
        """Forget every reported row and snapshot after `step`, and make `step` the run's latest.

        A run carried on from its checkpoint at `step` reports the steps after it
        again; rows from before the interruption would otherwise appear twice.
        Rows without a step are kept, and a final row cut short when the server stopped
        is dropped from the file. Snapshots after `step` belong to the future being
        redone, and the run saves them again as it gets there.
        """
        directory = self._run_dir(run_id)
        path = directory / "metrics.jsonl"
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
            current = _read_json(directory / "status.json")
            _write_json(directory / "status.json", {**current, "step": step, **losses})
        for later in self.get(run_id).snapshots:
            if later > step:
                self.snapshot_path(run_id, later).unlink(missing_ok=True)

    def clear_temporary_files(self) -> list[Path]:
        """Delete the `*.tmp` files left in run folders, for use when the lab starts.

        Every file here is written under a temporary name and renamed into place; a
        save cut short (a kill mid-checkpoint) leaves the temporary file behind, which
        nothing would ever read or remove. Returns what was deleted.
        """
        removed: list[Path] = []
        if not self.root.is_dir():
            return removed
        for directory in self.root.iterdir():
            if not _ID_PATTERN.fullmatch(directory.name) or not directory.is_dir():
                continue
            temporary = [
                *directory.glob("*.tmp"),
                *directory.glob("checkpoints/*.tmp"),
                *directory.glob("snapshots/*.tmp"),
            ]
            for path in temporary:
                if path.is_file():
                    path.unlink(missing_ok=True)
                    removed.append(path)
        return removed

    def checkpoint_path(self, run_id: str, step: int) -> Path:
        """Where the checkpoint after `step` is (or would be) saved."""
        return self._run_dir(run_id) / "checkpoints" / f"step_{int(step)}.pt"

    def snapshot_path(self, run_id: str, step: int) -> Path:
        """Where the snapshot after `step` is (or would be) saved. Its folder is made by
        the first save, so a run from before snapshots existed has none."""
        return self._run_dir(run_id) / "snapshots" / f"step_{int(step)}.pt"

    def delete(self, run_id: str) -> None:
        """Remove the run's folder, `runs/<run_id>/`, and nothing else; raises `run_not_found`.

        If the folder is a link to somewhere else, the link is removed and what it
        points to is left alone: deleting a run must never reach outside the data folder.
        """
        _remove(self._run_dir(run_id))

    def delete_snapshots(self, run_id: str) -> None:
        """Remove the run's `snapshots/` folder (its checkpoints stay); raises `run_not_found`."""
        _remove(self._run_dir(run_id) / "snapshots")

    # Last, because inside the class body this name hides the built-in `list` from
    # the annotations of any method defined after it.
    def list(self) -> list[RunInfo]:
        """Every run, newest first."""
        if not self.root.is_dir():
            return []
        found = []
        for path in self.root.iterdir():
            if not _ID_PATTERN.fullmatch(path.name):
                continue
            # One damaged run must not hide every other run.
            try:
                found.append(self.get(path.name))
            except (LabError, OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(found, key=lambda run: (run.created_at, run.id), reverse=True)
