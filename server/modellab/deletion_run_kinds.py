"""Deleting a training run, or only its snapshots, through the shared preview and confirmation.

Registered with `modellab.deletion` like every other kind (imported at the end of
`deletion_kinds.py`):

- `run`: a run's folder, `runs/<12 hex>/` (training/runs.py), with every checkpoint,
  snapshot, metric and sample in it. An archived run's saved steps in the archive folder
  and a run's weights on a named location go too; they are outside the data folder, so
  the preview names them in words (`elsewhere`) and the token binds those words. The words
  give the size the run's own record holds (the archive record, `placed_weights`), not a
  size measured now: the removal checks every file against that record before it deletes
  anything, so a copy that differs is refused, not deleted.
- `run-snapshots`: a run's `snapshots/` folder and the neuron indexes of the steps that
  are gone once it is removed; its checkpoints stay. Snapshots kept on a named location
  are named in words, with their recorded size.

The removal is the worker's own (`TrainingWorker.delete`, `delete_snapshots`), which checks
everything again under the worker's lock and keeps every refusal it had when these were
deleted by `DELETE /api/runs/<id>` and `DELETE /api/runs/<id>/snapshots`: a run that trains,
prepares or waits in the queue, an archived run that is moving or whose archive is not
connected, a run whose saved steps another task is reading or protecting, an unfinished
earlier removal, a GPT-2 publication waiting for recovery, and the chat lesson's own
reader for its snapshots. Those two routes, which skipped the preview, were removed on
18 December 2026.

No saved record depends on a run's folder: a model tree, an export and a continued
fine-tune keep their own copies, so nothing is listed as using a run. The Inside a reply
lesson's records (`inference/store.py`) hold a run's prompt token ids and replies, so
deleting a run lists and deletes its records too, and deleting its snapshots lists and
deletes the records of the steps that go; while a section is being measured, neither is
deleted if it lists one. A run folder replaced
by a link is refused by the preview (`deletion.measure`), as every kind's link is; the lab
does not follow it or remove it.
"""

from __future__ import annotations

import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from types import SimpleNamespace

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError

_RUN_ID = re.compile(r"[0-9a-f]{12}")
_NEURON_FILE = re.compile(r"step_(\d+)\.pt")


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _run(state, run_id: str, noun: str, *, strict: bool = False):
    """The run's record read without walking or recovering anything, or None when it cannot
    be read (a damaged run can still be deleted, as its error says); with `strict`, the
    reason it cannot be read is raised instead. Unknown: not found."""
    if not _RUN_ID.fullmatch(run_id):
        raise _unknown(noun, run_id)
    folder = state.data_dir / "runs" / run_id
    if not folder.exists() and not folder.is_symlink():
        raise _unknown(noun, run_id)
    try:
        return state.worker.store.get(run_id, measure=False, recover_placed=False)
    except LabError as error:
        if error.code == "run_not_found":
            raise _unknown(noun, run_id) from None
        if strict:
            raise
        return None


def _location(run) -> str | None:
    """The named location a run keeps its weights on, in words, or None for the data folder."""
    config = run.config if isinstance(run.config, dict) else {}
    if config.get("checkpoint_location_id", "local") == "local":
        return None
    return f"the named location “{config.get('checkpoint_location_name') or config.get('checkpoint_location_id')}”"


def _rounded(value: float, places: int) -> str:
    """`value` to `places` decimals, halves away from zero, grouped by thousands (as the
    page's Intl.NumberFormat writes the exact value of the same number)."""
    exact = Decimal(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{exact:,.{places}f}"


def _size(value: int) -> str:
    """Bytes as the page writes them (web/src/components/format.ts `formatBytes`)."""
    def scaled(divisor: float) -> float:
        share = value / divisor
        return math.floor(share + 0.5) if share >= 10 else math.floor(share * 10 + 0.5) / 10
    if value >= 1e9:
        return f"{_rounded(value / 1e9, 1)} GB"
    if scaled(1e6) >= 10:
        return f"{_rounded(value / 1e6, 0)} MB"
    if value >= 1e6 or scaled(1e3) >= 1000:
        return f"{_rounded(value / 1e6, 1)} MB"
    if value >= 1e4 or scaled(1e3) >= 10:
        return f"{_rounded(value / 1e3, 0)} kB"
    if value >= 1e3:
        return f"{_rounded(value / 1e3, 1)} kB"
    return f"{value:,} {'byte' if value == 1 else 'bytes'}"


def _counted(count: int, noun: str) -> str:
    return f"{count:,} {noun if count == 1 else noun + 's'}"


def _steps_words(checkpoints: int, snapshots: int) -> str:
    """"1 checkpoint and 2 snapshots", leaving out a kind it has none of."""
    parts = [_counted(count, noun) for count, noun in ((checkpoints, "checkpoint"), (snapshots, "snapshot")) if count]
    return " and ".join(parts) or "saved steps"


def _archived_words(folder) -> str | None:
    """The archive copy, with the size its record holds (the deletion checks the copy
    against that record before removing it, `storage.delete_archive`), or None."""
    from modellab import storage

    record = storage.archive_record(folder)
    if record is None:
        return None
    steps = _steps_words(len(record.checkpoints), len(record.snapshots))
    return f"Its {steps} in the archive folder, {_size(record.bytes)} as recorded when it was archived"


def _placed_sizes(folder) -> dict[str, list[int]] | None:
    """The recorded size of each saved step on a named location, by kind, read from the
    run's own record (`placed_weights`; each file's removal checks it first), or None."""
    from modellab.training import placed_weights

    try:
        record = placed_weights.load(folder)
        return {kind: [int(version[2]) for version in record["files"][kind].values()]
                for kind in ("checkpoints", "snapshots")} if record else None
    except (LabError, OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _placed_words(folder, where: str) -> str:
    sizes = _placed_sizes(folder)
    if sizes is None:
        return f"Its checkpoints and snapshots on {where}"
    steps = _steps_words(len(sizes["checkpoints"]), len(sizes["snapshots"]))
    total = sum(sizes["checkpoints"]) + sum(sizes["snapshots"])
    return f"Its {steps} on {where}, {_size(total)} as recorded when they were saved"


def _kind_words(run) -> str:
    return "GPT run" if run.kind == "gpt" else f"{run.kind} run"


def _working(state, run_id: str) -> str | None:
    """The worker's own refusal (`check_can_delete`), as a clause, read under its lock."""
    with state.worker._changed:
        try:
            state.worker.check_can_delete(run_id)
        except LabError as error:
            if error.code == "run_in_progress":
                return "This run is still preparing or training, so its files are in use"
            if error.code == "run_queued":
                return "This run is waiting in the queue to train"
            if error.code == "run_not_found":
                return None
            return error.message.rstrip(".")
    return None


def _lock(state, run_id: str):
    # The worker's lock: no run starts, continues or is queued while it is listed and removed.
    return state.worker._changed


# ---------------------------------------------------------------- a whole run


def _records(state, run_id: str, steps=None) -> list[Item]:
    """The Inside a reply records of `run_id` (of `steps` only, if given), as items to delete with it."""
    from modellab.deletion_kinds import inference_record_item
    from modellab.inference import store

    return [inference_record_item(state, entry["id"]) for entry in store.list_records(state.data_dir, run_id=run_id)
            if steps is None or entry["step"] in steps]


def _with_records_working(state, run_id: str, items: list[Item], working: str | None) -> str | None:
    from modellab.deletion_kinds import inference_working

    if working is not None:
        return working
    # A section of this run would keep a record of it after the run had gone.
    inference = getattr(state, "inference", None)
    if inference is not None and inference.measuring_run() == run_id:
        return "An Inside a reply section of this run is being measured"
    if any(item.kind == _RECORD for item in items):
        return inference_working(state)
    return None


_RECORD = "Inside a reply measurement"


def _run_listing(state, run_id: str) -> list[Item]:
    run = _run(state, run_id, "run")
    name = f"Run {run_id} (its record could not be read)" if run is None else f"{_kind_words(run)} {run_id}"
    return [Item("run", run_id, name, ("runs", run_id)), *_records(state, run_id)]


def _run_working(state, run_id: str) -> str | None:
    return _with_records_working(state, run_id, _records(state, run_id), _working(state, run_id))


def _unread_elsewhere(state, run_id: str) -> list[str]:
    """What a run whose record cannot be read still has outside the data folder. Its removal
    (`RunStore.delete`) reads the archive record and the run's config on its own to remove
    an archive copy and placed weights, so the preview reads the same two files."""
    from modellab import storage

    folder = state.data_dir / "runs" / run_id
    words = []
    try:
        if (archived := _archived_words(folder)) is not None:
            words.append(archived)
    except (LabError, OSError, ValueError, KeyError, TypeError):
        words.append("Any checkpoints and snapshots it kept in the archive folder (its archive record could not be read)")
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))["config"]
        if not isinstance(config, dict):
            raise TypeError
    except (OSError, ValueError, KeyError, TypeError):
        words.append("Any checkpoints and snapshots it kept on a named location (its record could not be read)")
    else:
        if (where := _location(SimpleNamespace(config=config))) is not None:
            words.append(_placed_words(folder, where))
    return words


def _run_elsewhere(state, run_id: str) -> list[str]:
    run = _run(state, run_id, "run")
    if run is None:
        return _unread_elsewhere(state, run_id)
    folder = state.data_dir / "runs" / run_id
    words = []
    if run.archived:
        words.append(_archived_words(folder) or "Its checkpoints and snapshots in the archive folder")
    if (where := _location(run)) is not None:
        words.append(_placed_words(folder, where))
    return words


def _remove_records(state, items: list[Item]) -> None:
    from modellab.deletion import remove

    remove(state.data_dir, [item for item in items if item.kind == _RECORD])


def _run_delete(state, run_id: str, items: list[Item]) -> None:
    state.worker.delete(run_id)
    _remove_records(state, items)


register(Kind("run", "run", _run_listing, working=_run_working, lock=_lock, delete=_run_delete,
              elsewhere=_run_elsewhere))


# ---------------------------------------------------------------- a run's snapshots


def _snapshots_run(state, run_id: str):
    # Its own reason when the record cannot be read (a damaged file, a pending weight
    # operation on a named location), as the removed route's `delete_snapshots` gave it.
    run = _run(state, run_id, "set of run snapshots", strict=True)
    if run.kind == "chat_tuning":
        from modellab.kinds.chat_tuning_kind import dedicated_reader_required
        raise dedicated_reader_required()
    return run


def _steps(steps: list[int]) -> str:
    if len(steps) == 1:
        return f"step {steps[0]:,}"
    if len(steps) > 12:
        return f"steps {steps[0]:,} to {steps[-1]:,}"
    return "steps " + ", ".join(f"{step:,}" for step in steps[:-1]) + f" and {steps[-1]:,}"


def _snapshots_listing(state, run_id: str) -> list[Item]:
    run = _snapshots_run(state, run_id)
    snapshots = sorted(run.snapshots or [])
    what = f"Snapshots of run {run_id} ({_steps(snapshots)})" if snapshots else f"Snapshots folder of run {run_id}"
    items = [Item("snapshots", run_id, what, ("runs", run_id, "snapshots"))]
    # The indexes `drop_stale_neuron_indexes` removes afterwards: every step that is not a checkpoint.
    kept = set(run.checkpoints or [])
    folder = state.data_dir / "runs" / run_id / "neurons"
    if folder.is_dir() and not folder.is_symlink():
        for path in sorted(folder.iterdir(), key=lambda path: path.name):
            match = _NEURON_FILE.fullmatch(path.name)
            if match and int(match[1]) not in kept and not path.is_dir():
                items.append(Item("neuron index", f"{run_id}-{match[1]}", f"Neuron index of step {int(match[1]):,}",
                                  ("runs", run_id, "neurons", path.name)))
    return items + _records(state, run_id, set(run.snapshots or []) - kept)


def _snapshots_elsewhere(state, run_id: str) -> list[str]:
    run = _snapshots_run(state, run_id)
    where = "the archive folder" if run.archived else _location(run)
    count = len(run.snapshots or [])
    if where is None or count == 0:
        return []
    # An archived run's are named so the preview can say why they cannot go (`_snapshots_working`).
    words = f"{count:,} snapshot {'file' if count == 1 else 'files'} {'in' if run.archived else 'on'} {where}"
    sizes = None if run.archived else _placed_sizes(state.data_dir / "runs" / run_id)
    return [words if sizes is None else f"{words}, {_size(sum(sizes['snapshots']))} as recorded when {'it was' if count == 1 else 'they were'} saved"]


def _snapshots_working(state, run_id: str) -> str | None:
    working = _working(state, run_id)
    run = _run(state, run_id, "set of run snapshots")
    if working is None and getattr(run, "archived", False):
        return "This run's saved steps are in the archive (restore the run on the Storage page first)"
    if run is None:
        return working
    gone = set(run.snapshots or []) - set(run.checkpoints or [])
    return _with_records_working(state, run_id, _records(state, run_id, gone), working)


def _snapshots_delete(state, run_id: str, items: list[Item]) -> None:
    state.worker.delete_snapshots(run_id)
    _remove_records(state, items)


register(Kind("run-snapshots", "set of run snapshots", _snapshots_listing, working=_snapshots_working, lock=_lock,
              delete=_snapshots_delete, elsewhere=_snapshots_elsewhere))
