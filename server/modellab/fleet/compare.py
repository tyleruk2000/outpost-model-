"""Comparing runs made here with runs made on machines, honestly (the design's "Honest
comparison across unlike hardware").

`GET /api/fleet/compare?ids=<id>,<id>[&target=<loss>]` reads local runs and the copies of
remote runs this lab keeps (`remote_runs.py`), and never a machine: every value of a
remote run is that machine's claim as last fetched, read again through `schemas.py`'s row
reader and checked here before any arithmetic. An id is a local run's 12 hex, or
`m:<machine identity>:<run id>` for a copy.

What it works out, for each run, from its own step and evaluation rows:

- **Mean tokens per second**: the harmonic mean of every step's `tokens_per_s`, which is
  all the tokens over all the step time, as the run's own summary works it out
  (`hardware.summarise`). Evaluations and saves are not in a step's time.
- **After warm-up**: the median `tokens_per_s` of the steps numbered above `WARMUP_STEPS`
  (10). The first steps also allocate memory and, on an accelerator, prepare kernels;
  10 is the design's choice, not a measured boundary. None with no step above 10.
- **Training-step time to a loss**: the sum of `step_duration_s` of steps 1 to the first
  evaluation whose validation loss is at or below the target, in that machine's own
  seconds. Evaluation and save time are left out, and step rows carry no wall-clock
  time, so it is never a difference of two machines' clocks. None when the target was
  never reached, or when any step up to it has no row or no time (a sum with a hole in it
  would be smaller than the truth). The default target is the higher of the runs' final
  validation losses, so every run reached it.

What it says about the comparison as a whole (`like_for_like`, `losses`, `versions`,
`devices`, `reasons`): whether the settings the runs trained with are the same (every
GPT setting a run is sent with, `send.SEND_SETTINGS`, but the requested device), whether
the data is the same (the hashes of the training text, the validation text and the
tokeniser each run recorded; for a remote run, from the report the machine gave), whether
the losses at the steps both recorded are identical, and why a comparison of speed or
loss is not meaningful yet: a run still training, a copy damaged, capped, rewritten or
incomplete, rows set aside, no environment or hardware record, different settings or data.

Bounds: at most `MAX_RUNS` ids; a copy is read once, at most `remote_runs.MAX_METRIC_ROWS`
rows; a value that is not a finite number in its range is set aside, never used; the
evaluations returned for the chart are thinned to `MAX_EVALS`.
"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from modellab.errors import LabError
from modellab.fleet import machines, protocol, remote_runs
from modellab.fleet.errors import FleetError
from modellab.fleet.send import SEND_SETTINGS

router = APIRouter(prefix="/api/fleet")

WARMUP_STEPS = 10
MAX_RUNS = 8
MAX_EVALS = 1000
MAX_STEP = 10**9
MAX_LOSS = 1e6
MAX_STEP_SECONDS = 1e6
SPEED_RANGE = (1e-9, 1e12)
SETTLED = frozenset({"finished", "stopped", "failed"})
TRAINING = frozenset({"queued", "running", "paused"})
COMPARED_SETTINGS = tuple(sorted(SEND_SETTINGS - {"device"}))
"""The settings compared: every GPT setting a run is sent with, but the device asked for
(the device each run used is shown from its own records instead)."""

_LOCAL = re.compile(r"[0-9a-f]{12}")
_REMOTE = re.compile(r"m:([0-9a-f]{32}):([0-9a-f]{12})")
_VERSION = re.compile(r"([0-9A-Za-z.\-]{1,40})(?:\+([0-9a-f]{7,40}))?")
_MAX_IDS_TEXT = MAX_RUNS * 50


# ---------------------------------------------------------------- the ids


@dataclass(frozen=True)
class Wanted:
    key: str
    machine: str | None
    run_id: str


def _ids_refused(why: str) -> FleetError:
    return FleetError("compare_ids", f"The address does not name runs this page can compare: {why}.",
                      "Choose the runs to compare in the list of runs, then press Compare selected.", status=422)


def parse_ids(text) -> list[Wanted]:
    """The ids of `?ids=`, each in full-match form, each once, in order: 2 to `MAX_RUNS`."""
    if type(text) is not str or len(text) > _MAX_IDS_TEXT:
        raise _ids_refused(f"it is longer than {MAX_RUNS} run ids")
    wanted: list[Wanted] = []
    for part in text.split(","):
        local = _LOCAL.fullmatch(part)
        remote = _REMOTE.fullmatch(part)
        if local:
            entry = Wanted(part, None, part)
        elif remote:
            entry = Wanted(part, remote.group(1), remote.group(2))
        else:
            raise _ids_refused("each must be a run id of 12 characters 0 to 9 and a to f, or "
                               "m:<machine>:<run> for a run sent to a machine")
        if entry.key not in {one.key for one in wanted}:
            wanted.append(entry)
    if len(wanted) < 2:
        raise _ids_refused("it names fewer than two different runs")
    if len(wanted) > MAX_RUNS:
        raise _ids_refused(f"it names more than {MAX_RUNS} runs, the most compared at once")
    return wanted


# ---------------------------------------------------------------- rows


@dataclass
class Rows:
    """A run's step and evaluation rows, checked, sorted by step, one per step."""

    steps: list[dict] = field(default_factory=list)
    evals: list[dict] = field(default_factory=list)
    set_aside: int = 0


def _number(value, low: float, high: float) -> float | None:
    # The range alone, compared exactly: it refuses NaN and infinities, and an integer
    # too large for a float (a metrics file edited on disk) without converting it.
    if type(value) not in (int, float) or not low <= value <= high:
        return None
    return float(value)


def _step(value) -> int | None:
    return value if type(value) is int and 0 <= value <= MAX_STEP else None


def clean_rows(rows) -> Rows:
    """`run.step` and `run.eval` rows of `rows` with every value checked. A row without a
    usable step or loss, or repeating a step already kept, is set aside (counted); a step
    whose time or speed is unusable is kept for its loss, without them."""
    steps: dict[int, dict] = {}
    evals: dict[int, dict] = {}
    set_aside = 0
    for row in rows:
        if type(row) is not dict:
            continue
        kind = row.get("type")
        if kind == "run.step":
            step, loss = _step(row.get("step")), _number(row.get("loss"), 0.0, MAX_LOSS)
            if step is None or loss is None or step in steps:
                set_aside += 1
                continue
            steps[step] = {"step": step, "loss": loss,
                           "step_duration_s": _number(row.get("step_duration_s"), 1e-12, MAX_STEP_SECONDS),
                           "tokens_per_s": _number(row.get("tokens_per_s"), *SPEED_RANGE)}
        elif kind == "run.eval":
            step = _step(row.get("step"))
            train = _number(row.get("train_loss"), 0.0, MAX_LOSS)
            val = _number(row.get("val_loss"), 0.0, MAX_LOSS)
            if step is None or train is None or val is None or step in evals:
                set_aside += 1
                continue
            sample = row.get("sample")
            evals[step] = {"step": step, "train_loss": train, "val_loss": val,
                           "sample": sample if type(sample) is str else ""}
    return Rows([steps[key] for key in sorted(steps)], [evals[key] for key in sorted(evals)], set_aside)


# ---------------------------------------------------------------- the measures


def _every_speed(steps: list[dict]) -> bool:
    """Whether every step kept has a usable speed: a mean or median over only some steps
    would be a number for part of the run shown as the whole run's."""
    return all(row["tokens_per_s"] is not None for row in steps)


def mean_tokens_per_s(steps: list[dict]) -> float | None:
    """The harmonic mean of every step's speed: all tokens over all step time. None if
    any step has no usable speed."""
    if not steps or not _every_speed(steps):
        return None
    return len(steps) / sum(1 / row["tokens_per_s"] for row in steps)


def median_after_warmup(steps: list[dict], skip: int = WARMUP_STEPS) -> float | None:
    """The median speed of the steps numbered above `skip`; None if there is none, or if
    any step has no usable speed."""
    if not _every_speed(steps):
        return None
    speeds = sorted(row["tokens_per_s"] for row in steps if row["step"] > skip)
    if not speeds:
        return None
    middle = len(speeds) // 2
    return speeds[middle] if len(speeds) % 2 else (speeds[middle - 1] + speeds[middle]) / 2


def _reached(evals: list[dict], target: float) -> int | None:
    return next((row["step"] for row in evals if row["val_loss"] <= target), None)


def step_time_to_loss(steps: list[dict], evals: list[dict], target: float) -> float | None:
    """Seconds of training steps 1 to the first evaluation at or below `target`; None if
    never reached, or if a step up to it has no row or no time."""
    reached = _reached(evals, target)
    if reached is None:
        return None
    timed = [row for row in steps if 1 <= row["step"] <= reached]
    if len(timed) != reached or any(row["step_duration_s"] is None for row in timed):
        return None
    return math.fsum(row["step_duration_s"] for row in timed)


def _counted(steps: list[dict]) -> int:
    return sum(1 for row in steps if row["step"] > WARMUP_STEPS and row["tokens_per_s"] is not None)


# ---------------------------------------------------------------- versions, settings, data


def _commit(version) -> str | None:
    match = _VERSION.fullmatch(version) if type(version) is str else None
    return match.group(2) if match else None


def versions_state(versions: list) -> str:
    """"same" when every run names a commit and they agree (one may be a longer form of
    another), "differ" when every run names a commit and two disagree, else "unknown":
    a lab version without a commit ("0.1.0") cannot say which code ran."""
    commits = [_commit(version) for version in versions]
    if not commits or any(commit is None for commit in commits):
        return "unknown"
    first = commits[0]
    return "same" if all(commit.startswith(first) or first.startswith(commit) for commit in commits) else "differ"


def _same(values: list) -> bool:
    shown = [json.dumps(value, sort_keys=True) if value is not _ABSENT else "\0absent" for value in values]
    return len(set(shown)) == 1


_ABSENT = object()


def settings_compared(settings: list[dict]) -> tuple[list[str], list[str]]:
    """(the settings compared: those any run has; those whose values differ). A setting
    one run has and another lacks differs. The device asked for is not compared."""
    checked = [name for name in COMPARED_SETTINGS if any(name in one for one in settings)]
    differ = [name for name in checked if not _same([one.get(name, _ABSENT) for one in settings])]
    return checked, differ


def _device_kind(device) -> str | None:
    return device.split(":")[0] if type(device) is str and device else None


# ---------------------------------------------------------------- reading runs


@dataclass
class Entry:
    key: str
    where: str
    run_id: str
    kind: str
    status: str | None
    step: int | None
    total_steps: int | None
    settings: dict
    data: dict | None
    environment: dict | None
    summary: dict | None
    rows: Rows
    tokens_per_step: int | None
    private: bool = False
    machine: dict | None = None
    copy: dict | None = None


def _hash(value) -> str | None:
    return value if type(value) is str and protocol.HEX64.fullmatch(value) else None


def _data(trained_on) -> dict | None:
    """The data identities a run recorded: both text hashes and the tokeniser's."""
    if type(trained_on) is not dict or type(trained_on.get("text_sha256")) is not dict:
        return None
    texts = trained_on["text_sha256"]
    found = {"train": _hash(texts.get("train")), "validation": _hash(texts.get("validation")),
             "tokeniser": _hash(trained_on.get("tokeniser_sha256"))}
    return found if all(found.values()) else None


def _flat(settings) -> dict:
    kept = {}
    if type(settings) is not dict:
        return kept
    for name in SEND_SETTINGS:
        value = settings.get(name, _ABSENT)
        if value is _ABSENT:
            continue
        if value is None or type(value) in (bool, int, str) or (type(value) is float and math.isfinite(value)):
            kept[name] = value
    return kept


def _tokens_per_step(settings: dict) -> int | None:
    batch, block = settings.get("batch_size"), settings.get("block_size")
    if type(batch) is int and type(block) is int and 0 < batch <= 10**6 and 0 < block <= 10**7:
        return batch * block
    return None


def _summary(value) -> dict | None:
    if type(value) is not dict:
        return None
    return {
        "peak_rss_bytes": value.get("peak_rss_bytes") if _step_like(value.get("peak_rss_bytes")) else None,
        "peak_gpu_bytes": value.get("peak_gpu_bytes") if _step_like(value.get("peak_gpu_bytes")) else None,
        "mean_tokens_per_s": _number(value.get("mean_tokens_per_s"), *SPEED_RANGE),
        "duration_s": _number(value.get("duration_s"), 0.0, 1e9),
        "device": value.get("device") if type(value.get("device")) is str and len(value["device"]) <= 16 else None,
    }


def _step_like(value) -> bool:
    return type(value) is int and 0 <= value <= 2**62


def _environment(value) -> dict | None:
    if type(value) is not dict:
        return None
    text = {key: value.get(key) if type(value.get(key)) is str else None
            for key in ("lab_version", "torch_version", "python_version", "operating_system", "machine",
                        "recorded_at")}
    devices = value.get("devices")
    return {**{key: (shown[:200] if shown else None) for key, shown in text.items()},
            "devices": [device for device in devices[:16] if type(device) is str and len(device) <= 16]
            if type(devices) is list else [],
            "threads": value.get("threads") if type(value.get("threads")) is int and 0 < value["threads"] < 100_000
            else None}


def read_local(state, run_id: str) -> Entry:
    """A run made here, from its own files."""
    from modellab.training.environment import read_environment

    run = state.worker.store.get(run_id, measure=False, recover_placed=False)
    config = run.config if isinstance(run.config, dict) else {}
    settings = _flat(config)
    return Entry(
        key=run_id, where="here", run_id=run_id, kind=str(run.kind), status=str(run.status),
        step=run.step if type(run.step) is int else None,
        total_steps=run.total_steps if type(run.total_steps) is int else None,
        settings=settings, data=_data(config.get("trained_on")),
        environment=_environment(read_environment(state.data_dir, run_id)) if run.kind == "gpt" else None,
        summary=_summary(run.hardware_summary), rows=clean_rows(state.worker.store.read_metrics(run_id)),
        tokens_per_step=_tokens_per_step(settings),
        private=isinstance(config.get("trained_on"), dict) and config["trained_on"].get("dataset_private") is True,
    )


def read_remote(data_dir: Path, machine: str, run_id: str) -> Entry:
    """A run sent to a machine, from the copy kept here; never connects."""
    limit = remote_runs.MAX_METRIC_ROWS
    with remote_runs._opened_run(data_dir, machine, run_id) as folder:
        record = remote_runs._record(folder, machine, run_id)
        status = remote_runs._status(folder)
        kept, more, damaged = remote_runs._read_rows(folder, remote_runs.METRICS, status["metrics"], run_id,
                                                     "metrics", 0, limit)
        shown = remote_runs.view(data_dir, record, status)
    reported = {item["machine"]: item for item in machines.list_machines(data_dir) if not item.get("damaged")}
    now = (reported.get(machine) or {}).get("reported") or {}
    # The settings as this lab sent them, from its own record (the view cleans text for
    # showing, which would take the newline out of a sample prompt of "\n"); the machine
    # admits a sent run with exactly these or refuses it.
    settings = _flat(record.get("settings"))
    copy = shown["copy"]
    return Entry(
        key=f"m:{machine}:{run_id}", where="machine", run_id=run_id, kind="gpt", status=shown["status"],
        step=shown["step"], total_steps=shown["total_steps"], settings=settings, data=_data(shown["trained_on"]),
        environment=_environment(shown["environment"]), summary=_summary(shown["summary"]),
        rows=clean_rows(entry["row"] for entry in kept), tokens_per_step=_tokens_per_step(settings),
        private=shown["private"],
        machine={"id": machine, "name": shown["machine_name"], "removed": shown["machine_removed"],
                 "heard_at": shown["heard_at"], "checked_at": shown["checked_at"],
                 "lab_version_now": now.get("lab_version") if type(now.get("lab_version")) is str else None},
        copy={"damaged": damaged, "capped": (len(kept) >= limit and more) or copy["full"],
              "diverged": copy["diverged_at"] is not None, "rows": copy["metrics_rows"]},
    )


def _read(state, wanted: Wanted) -> Entry:
    try:
        if wanted.machine is None:
            return read_local(state, wanted.run_id)
        return read_remote(state.data_dir, wanted.machine, wanted.run_id)
    except FleetError:
        raise
    except LabError as error:
        raise FleetError(error.code, error.message, error.hint, status=error.status,
                         detail={"entry": wanted.key}) from None


# ---------------------------------------------------------------- the comparison


def _thinned(evals: list[dict]) -> list[dict]:
    if len(evals) <= MAX_EVALS:
        return evals
    last = len(evals) - 1
    chosen = sorted({round(index * last / (MAX_EVALS - 1)) for index in range(MAX_EVALS)})
    return [evals[index] for index in chosen]


def _complete(entry: Entry) -> bool:
    steps = entry.rows.steps
    counted = [row for row in steps if row["step"] >= 1]
    contiguous = bool(counted) and counted[-1]["step"] == len(counted)
    copy = entry.copy or {}
    return (entry.status in SETTLED and contiguous and entry.rows.set_aside == 0
            and (entry.step is None or steps[-1]["step"] == entry.step)
            and not copy.get("damaged") and not copy.get("capped") and not copy.get("diverged"))


def _reasons(entry: Entry) -> list[str]:
    found = []
    if entry.kind != "gpt":
        found.append("not_gpt")
    if entry.status is None:
        found.append("not_heard")
    elif entry.status in TRAINING:
        found.append("still_training")
    elif entry.status not in ("finished", "stopped"):
        found.append("run_failed")
    copy = entry.copy or {}
    for flag, code in (("damaged", "copy_damaged"), ("capped", "copy_capped"), ("diverged", "copy_diverged")):
        if copy.get(flag):
            found.append(code)
    if entry.rows.set_aside:
        found.append("rows_set_aside")
    if entry.status in SETTLED and not found and not _complete(entry):
        found.append("steps_missing")
    if entry.data is None:
        found.append("data_unrecorded")
    if entry.environment is None:
        found.append("environment_missing")
    if entry.summary is None:
        found.append("hardware_missing")
    return found


def _run_view(entry: Entry, target: float | None) -> dict:
    steps, evals = entry.rows.steps, entry.rows.evals
    reached = _reached(evals, target) if target is not None else None
    shown = _thinned(evals) if entry.where == "machine" else None
    return {
        "key": entry.key, "where": entry.where, "run_id": entry.run_id, "kind": entry.kind,
        "status": entry.status, "step": entry.step, "total_steps": entry.total_steps,
        "machine": entry.machine, "private": entry.private,
        "settings": entry.settings, "data": entry.data, "environment": entry.environment,
        "summary": entry.summary, "device": (entry.summary or {}).get("device"),
        "final_val_loss": evals[-1]["val_loss"] if evals else None,
        "rows": {"steps": len(steps), "evals": len(evals), "set_aside": entry.rows.set_aside,
                 "complete": _complete(entry), "damaged": bool((entry.copy or {}).get("damaged")),
                 "capped": bool((entry.copy or {}).get("capped")),
                 "diverged": bool((entry.copy or {}).get("diverged"))},
        "measures": {
            "mean_tokens_per_s": mean_tokens_per_s(steps),
            "median_tokens_per_s_after_warmup": median_after_warmup(steps),
            "steps_after_warmup": _counted(steps),
            "step_time_to_target": step_time_to_loss(steps, evals, target) if target is not None else None,
            "target_reached_at_step": reached,
        },
        # The copy's evaluations, for the loss chart and samples (a local run's come from
        # its own `/losses`); `steps` is empty, the step losses are compared here.
        "evals": shown, "evals_thinned": shown is not None and len(shown) < len(evals),
        "tokens_per_step": entry.tokens_per_step,
    }


def _losses_against(reference: Entry, entry: Entry) -> dict:
    """The losses of `entry` at the steps both runs recorded, against `reference`'s."""
    first = None
    largest = 0.0
    compared_steps = compared_evals = 0
    ours = {row["step"]: row for row in entry.rows.steps}
    theirs = {row["step"]: row for row in entry.rows.evals}
    differences = []
    for row in reference.rows.steps:
        other = ours.get(row["step"])
        if other is not None:
            compared_steps += 1
            if other["loss"] != row["loss"]:
                differences.append((row["step"], 0, "training batch", row["loss"], other["loss"]))
    for row in reference.rows.evals:
        other = theirs.get(row["step"])
        if other is not None:
            compared_evals += 1
            if other["val_loss"] != row["val_loss"]:
                differences.append((row["step"], 1, "validation", row["val_loss"], other["val_loss"]))
    for step, _, what, mine, other in sorted(differences):
        gap = abs(mine - other)
        largest = max(largest, gap)
        if first is None:
            first = {"step": step, "what": what, "values": [mine, other], "difference": gap}
    return {"run": entry.key, "against": reference.key, "steps_compared": compared_steps,
            "evals_compared": compared_evals, "identical": bool(compared_steps) and not differences,
            "first_difference": first, "largest_difference": largest if differences else None,
            "differing": len(differences)}


def compare_entries(entries: list[Entry], target: float | None) -> dict:
    """The comparison of `entries`, read already; `target` the chosen loss, or None for the default."""
    finals = [entry.rows.evals[-1]["val_loss"] for entry in entries if entry.rows.evals]
    default = max(finals) if finals and len(finals) == len(entries) else None
    value = target if target is not None else default
    reasons = [{"code": code, "run": entry.key} for entry in entries for code in _reasons(entry)]
    checked, differ = settings_compared([entry.settings for entry in entries])
    data = [entry.data for entry in entries]
    same_data = None if any(one is None for one in data) else _same(data)
    if len(entries) > 1:
        if differ:
            reasons.append({"code": "different_settings", "run": None})
        if same_data is False:
            reasons.append({"code": "different_data", "run": None})
    kinds = [_device_kind((entry.summary or {}).get("device")) for entry in entries]
    return {
        "runs": [_run_view(entry, value) for entry in entries],
        "warmup_steps": WARMUP_STEPS,
        "target": {"value": value, "default": default, "chosen": target is not None},
        "like_for_like": {
            "settings_checked": checked, "settings_differ": differ, "same_settings": not differ,
            "data_checked": ["train", "validation", "tokeniser"], "same_data": same_data,
        },
        "losses": [_losses_against(entries[0], entry) for entry in entries[1:]],
        "versions": {"state": versions_state([(entry.environment or {}).get("lab_version") for entry in entries]),
                     "values": [(entry.environment or {}).get("lab_version") for entry in entries]},
        "devices": {"values": [(entry.summary or {}).get("device") for entry in entries],
                    "same_kind": None if any(kind is None for kind in kinds) else len(set(kinds)) == 1},
        "reasons": reasons,
    }


def _target(text) -> float | None:
    if text is None:
        return None
    try:
        value = float(text) if type(text) is str and len(text) <= 40 else math.nan
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or not 0 < value <= MAX_LOSS:
        raise FleetError("compare_target", "The target loss must be a number above 0.",
                         "Type a validation loss such as 2.5, or clear the box for the default.", status=422)
    return value


_ONE_AT_A_TIME = threading.Lock()
"""Reading eight full copies takes about a gigabyte and most of a minute (measured on 21
December 2026); comparisons asked for together (a page asking again as a target is
typed) wait their turn instead of each taking that much at once."""


def compare(state, ids, target_text=None) -> dict:
    wanted = parse_ids(ids)
    target = _target(target_text)
    with _ONE_AT_A_TIME:
        return compare_entries([_read(state, one) for one in wanted], target)


@router.get("/compare")
async def compare_route(request: Request, ids: str = "", target: str | None = None):
    """Runs here and copies of runs on machines, side by side; no machine is contacted."""
    try:
        return await run_in_threadpool(compare, request.app.state, ids, target)
    except FleetError as error:
        return JSONResponse(error.as_body(), status_code=error.status, headers={"Cache-Control": "no-store"})
