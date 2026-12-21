"""The control lab's records of runs it sent to machines, and the copy of each as fetched.

Under the data folder, beside the registry of machines (`machines.py`):

    fleet/runs/<machine identity>/<run id>/
    ├── record.json      what was sent: the machine and its name then, the local run the
    │                    settings came from, the settings, the data identities, when
    ├── status.json      what the machine last reported and when, what the last attempt to
    │                    reach it found, and the copy's row counts and size
    ├── metrics.jsonl    the run's metric rows as fetched, one `{"fetched_at", "row"}` a line
    └── hardware.jsonl   the same for its hardware and phase rows

A remote run is never in `runs/`, so nothing that works on local runs (Explore, Chat,
Continue, archive, retention, the saved-file limits, the deletion of runs, the model
slot, the lab's activity) can take it for one. Forgetting it is the deletion kind
`fleet-remote-run` (`deletion_fleet_kinds.py`), which removes the copy only: the run
stays on the machine and goes on training there.

**Following.** `follow` makes at most three exchanges (the run's report, one page of
metric rows, one page of hardware rows) and only because the person's open page asked
(the route needs the lab's page header); nothing here has a timer or runs at start-up.
Every value it keeps was read through `schemas.py`. A page is appended only where it
joins the copy: each page is asked from one row before the copy's end, and that row
must be the copy's last row as kept. A machine whose person carried the run on (Continue
drops the rows after the checkpoint and writes them again) gives another row there, or
none, or a report whose step went backwards: the copy is then emptied and fetched again
from the start at the next request, and says so. The copy holds at most
`MAX_METRIC_ROWS` and `MAX_HARDWARE_ROWS` rows and `MAX_COPY_BYTES` in all; past that,
fetching rows stops ("The copy is full"). Before each append the free disk is checked
against the reserve every download keeps.

**States.** A failed exchange never deletes or changes the copy: the record keeps what
was last heard and when, and the failure as the lab's own error (its code, words and
checked detail), so a page shows "as reported by <machine> at <time>" and why nothing
newer came. A run its machine's person deleted (`fleet_run_deleted`) or that the machine
no longer counts as this lab's (`fleet_not_yours`) is marked with the time it was seen.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from modellab.downloads.records import DISK_RESERVE_BYTES
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet import machines, protocol, schemas
from modellab.fleet.errors import FleetError
from modellab.fleet.identity import check_private_folder, open_data_folder
from modellab.fleet.text import clean_text

FLEET = machines.FLEET
RUNS = "runs"
RECORD = "record.json"
STATUS = "status.json"
METRICS = "metrics.jsonl"
HARDWARE = "hardware.jsonl"
STREAMS = {"metrics": METRICS, "hardware": HARDWARE}
VERSION = 1

MAX_METRIC_ROWS = 200_000
MAX_HARDWARE_ROWS = 200_000
MAX_COPY_BYTES = 64 * 1024 * 1024
"""The copy of one remote run: rows of both kinds and its status, together."""
RECORD_LIMIT = 256 * 1024
READ_PAGE_ROWS = 2000
"""Rows given to a page reading the copy at once."""
SETTLED = frozenset({"finished", "stopped", "failed"})

_ID = re.compile(r"([0-9a-f]{32})-([0-9a-f]{12})")
_STATE = re.compile(r"[a-z_]{1,64}")

_locks: dict[tuple[str, str, str], threading.Lock] = {}
_locks_guard = threading.Lock()


def run_lock(data_dir: Path, machine: str, run_id: str) -> threading.Lock:
    """The lock held while one remote run's copy is changed (followed, stopped, forgotten)."""
    key = (str(Path(data_dir).absolute()), machine, run_id)
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


# ---------------------------------------------------------------- errors


def unknown() -> LabError:
    return LabError("fleet_remote_run_unknown", "This lab has no record of a run with that id sent to that machine.",
                    "Refresh the list of runs sent to other machines.", status=404)


def _busy() -> LabError:
    return LabError("fleet_remote_run_busy", "This run's copy is being updated by another request.",
                    "Try again in a moment.", status=409)


def check_ids(machine, run_id) -> tuple[str, str]:
    """`machine` (32 hex) and `run_id` (12 hex), fully matched, or 404."""
    if (type(machine) is not str or protocol.IDENTITY.fullmatch(machine) is None
            or type(run_id) is not str or protocol.RUN_ID.fullmatch(run_id) is None):
        raise unknown()
    return machine, run_id


def deletion_id(machine: str, run_id: str) -> str:
    return f"{machine}-{run_id}"


def split_deletion_id(item_id: str) -> tuple[str, str]:
    match = _ID.fullmatch(item_id) if type(item_id) is str else None
    if match is None:
        raise unknown()
    return match.group(1), match.group(2)


# ---------------------------------------------------------------- folders


@contextmanager
def fleet_folder(data_dir: Path, *parts: str, create: bool) -> Iterator[Folder | None]:
    """The folder `fleet/<parts...>` in the data folder, each part opened without following
    a link and checked to be this user's alone to write (made 0700 if `create`); None when
    it does not exist and `create` is false. Anything not as made is `unsafe_fleet_store`."""
    opened: list[Folder] = []
    try:
        absent = False
        try:
            data = open_data_folder(data_dir)
            opened.append(data)
            check_private_folder(data)
            for name in (FLEET, *parts):
                holder = opened[-1]
                if holder.lstat(name) is None:
                    if not create:
                        absent = True
                        break
                    try:
                        holder.mkdir(name)  # 0700
                    except FileExistsError:
                        pass
                child = holder.folder(name)
                opened.append(child)
                check_private_folder(child)
        except (OSError, ValueError, RuntimeError) as error:
            raise machines.unsafe_store() from error
        yield None if absent else opened[-1]
    finally:
        for folder in reversed(opened):
            folder.close()


def _dump(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def write_json(folder: Folder, name: str, value: dict) -> None:
    """Replace `name` whole (temporary name, flushed, renamed), permissions 0600."""
    data = _dump(value)
    stage = f".{name}.tmp"
    try:
        folder.unlink(stage)
        with folder.open(stage, "wb", permissions=0o600) as target:
            os.fchmod(target.fileno(), 0o600)
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        folder.rename(stage, name)
        folder.fsync()
    except OSError as error:
        folder.unlink(stage)
        raise machines.unsafe_store() from error


def read_json(folder: Folder, name: str, limit: int = RECORD_LIMIT) -> dict | None:
    """`name` read as a JSON object of at most `limit` bytes; None if absent or damaged."""
    try:
        with folder.open(name, "rb") as source:
            raw = source.read(limit + 1)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if len(raw) > limit:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    return value if type(value) is dict else None


# ---------------------------------------------------------------- records


def create(data_dir: Path, *, machine: str, machine_name: str, run_id: str, from_run: str, request_id: str,
           settings: dict, data: dict, private: bool, sent_at: int) -> dict:
    """The record of a run just queued on `machine` (idempotent: an existing record is kept)."""
    check_ids(machine, run_id)
    with fleet_folder(data_dir, RUNS, machine, run_id, create=True) as folder:
        existing = read_json(folder, RECORD)
        if existing is not None and existing.get("run_id") == run_id:
            return existing
        record = {
            "version": VERSION, "machine": machine, "machine_name": clean_text(machine_name, machines.NAME_LIMIT),
            "run_id": run_id, "from_run": from_run, "request_id": request_id, "settings": settings,
            "data": {key: data[key] for key in ("train", "validation", "tokeniser")}, "private": bool(private),
            "sent_at": sent_at,
        }
        write_json(folder, RECORD, record)
        if read_json(folder, STATUS) is None:
            write_json(folder, STATUS, _empty_status())
    return record


def _empty_status() -> dict:
    return {"version": VERSION, "report": None, "heard_at": None, "checked_at": None, "last_state": None,
            "last_error": None, "deleted_on_machine_at": None, "not_yours_at": None, "stop_asked_at": None,
            "stop_error": None, "copy_full": False, "diverged_at": None, "refetches": 0, "refetch_next": False,
            "metrics": {"rows": 0, "bytes": 0, "last": None}, "hardware": {"rows": 0, "bytes": 0, "last": None}}


def _status(folder: Folder) -> dict:
    found = read_json(folder, STATUS)
    status = _empty_status()
    if found is None:
        return status
    for key in status:
        if key in found:
            status[key] = found[key]
    for stream in STREAMS:
        counts = status[stream]
        if (type(counts) is not dict or type(counts.get("rows")) is not int or type(counts.get("bytes")) is not int
                or counts["rows"] < 0 or counts["bytes"] < 0):
            status[stream] = {"rows": 0, "bytes": 0, "last": None}
    return status


def _record(folder: Folder, machine: str, run_id: str) -> dict:
    record = read_json(folder, RECORD)
    if record is None or record.get("machine") != machine or record.get("run_id") != run_id:
        raise unknown()
    return record


_ERROR_KEYS = 16
_SETTING_TEXT = 4000


def _report_view(report, run_id: str) -> dict:
    """The report kept in `status.json`, read again through `schemas.run_report` (the
    file may be damaged, altered or older than this code): a report that no longer reads
    gives only its status, when that is one of the known words (a stop records only the
    status the machine answered)."""
    if type(report) is not dict:
        return {}
    try:
        checked = schemas.run_report({**report, "run_id": run_id}, run_id=run_id)
    except (FleetError, RecursionError, TypeError, ValueError, KeyError):
        status = report.get("status")
        return {"status": status} if status in schemas.RUN_STATUSES else {}
    return _report_dict(checked)


def _kept_error(body):
    """An error body kept in `status.json`, as this lab wrote it: a matched code, its
    words cleaned and cut, and only flat checked values beside them; else None."""
    if type(body) is not dict or type(body.get("code")) is not str or _STATE.fullmatch(body["code"]) is None:
        return None
    kept = {}
    for key, value in list(body.items())[:_ERROR_KEYS]:
        if type(key) is not str or _STATE.fullmatch(key) is None:
            continue
        if type(value) is str:
            kept[key] = clean_text(value, schemas.MESSAGE_LIMIT)
        elif value is None or type(value) is bool or (type(value) is int and abs(value) <= schemas.MAX_INT):
            kept[key] = value
    if type(kept.get("message")) is not str:
        return None
    return kept


def _kept_settings(settings) -> dict:
    """The settings kept in `record.json` (this lab's own, as sent): flat values only."""
    if type(settings) is not dict:
        return {}
    kept = {}
    for key, value in list(settings.items())[:64]:
        if type(key) is not str or _STATE.fullmatch(key) is None:
            continue
        if type(value) is str:
            kept[key] = clean_text(value, _SETTING_TEXT)
        elif value is None or type(value) is bool or (type(value) is int and abs(value) <= schemas.MAX_INT):
            kept[key] = value
        elif type(value) is float and math.isfinite(value):
            kept[key] = value
    return kept


def _kept_data(data):
    if type(data) is not dict or any(type(data.get(key)) is not str or protocol.HEX64.fullmatch(data[key]) is None
                                     for key in ("train", "validation", "tokeniser")):
        return None
    return {key: data[key] for key in ("train", "validation", "tokeniser")}


def view(data_dir: Path, record: dict, status: dict, *, names: dict[str, str] | None = None) -> dict:
    """What a page is given about a remote run. Every value was read through `schemas.py`
    when it was fetched; the record's own text is cleaned again here."""
    machine = record["machine"]
    if names is None:
        names = {shown["machine"]: shown["name"] for shown in machines.list_machines(data_dir)
                 if not shown.get("damaged")}
    report = _report_view(status.get("report"), record["run_id"])
    summary = report.get("hardware_summary") if type(report.get("hardware_summary")) is dict else None
    environment = report.get("environment") if type(report.get("environment")) is dict else None
    settings = _kept_settings(record.get("settings"))
    device = (summary or {}).get("device") or (settings.get("device") if type(settings.get("device")) is str else None)
    last_state = status.get("last_state") if type(status.get("last_state")) is str \
        and _STATE.fullmatch(status["last_state"]) else None
    copy_bytes = status["metrics"]["bytes"] + status["hardware"]["bytes"]
    run_status = report.get("status") if report.get("status") in schemas.RUN_STATUSES else None
    return {
        "machine": machine,
        "machine_name": names.get(machine) or clean_text(str(record.get("machine_name") or ""), machines.NAME_LIMIT)
        or f"machine {machine[:12]}",
        "machine_removed": machine not in names,
        "run_id": record["run_id"],
        "from_run": record.get("from_run") if type(record.get("from_run")) is str
        and protocol.RUN_ID.fullmatch(record["from_run"]) else None,
        "sent_at": _int(record.get("sent_at")),
        "private": record.get("private") is True,
        "settings": settings,
        "data": _kept_data(record.get("data")),
        "status": run_status,
        "step": _int(report.get("step")),
        "total_steps": _int(report.get("total_steps")),
        "error": report.get("error") if type(report.get("error")) is dict else None,
        "losses": report.get("losses") if type(report.get("losses")) is dict else None,
        "summary": summary,
        "environment": environment,
        "trained_on": report.get("trained_on") if type(report.get("trained_on")) is dict else None,
        "lab_version": environment.get("lab_version") if environment else None,
        "device": device,
        "heard_at": _int(status.get("heard_at")),
        "checked_at": _int(status.get("checked_at")),
        "last_state": last_state,
        "last_error": _kept_error(status.get("last_error")),
        "deleted_on_machine_at": _int(status.get("deleted_on_machine_at")),
        "not_yours_at": _int(status.get("not_yours_at")),
        "stop_asked_at": _int(status.get("stop_asked_at")),
        "stop_error": _kept_error(status.get("stop_error")),
        "settled": run_status in SETTLED,
        "copy": {
            "metrics_rows": status["metrics"]["rows"], "hardware_rows": status["hardware"]["rows"],
            "bytes": copy_bytes, "full": status.get("copy_full") is True,
            "diverged_at": _int(status.get("diverged_at")), "refetches": _int(status.get("refetches")) or 0,
        },
    }


def _int(value) -> int | None:
    return value if type(value) is int and 0 <= value <= schemas.MAX_INT else None


def list_runs(data_dir: Path) -> list[dict]:
    """Every remote run's view, newest first. Reads files only: never connects."""
    found = []
    names = None
    with fleet_folder(data_dir, RUNS, create=False) as runs:
        if runs is None:
            return []
        for machine in runs.names():
            if protocol.IDENTITY.fullmatch(machine) is None:
                continue
            try:
                machine_folder = runs.folder(machine)
            except OSError:
                continue
            with machine_folder:
                for run_id in machine_folder.names():
                    if protocol.RUN_ID.fullmatch(run_id) is None:
                        continue
                    try:
                        run_folder = machine_folder.folder(run_id)
                    except OSError:
                        continue
                    with run_folder:
                        try:
                            record = _record(run_folder, machine, run_id)
                        except LabError:
                            continue
                        found.append((record, _status(run_folder)))
    if found:
        names = {shown["machine"]: shown["name"] for shown in machines.list_machines(data_dir)
                 if not shown.get("damaged")}
    views = [view(data_dir, record, status, names=names) for record, status in found]
    return sorted(views, key=lambda v: (-(v["sent_at"] or 0), v["machine"], v["run_id"]))


@contextmanager
def _opened_run(data_dir: Path, machine: str, run_id: str) -> Iterator[Folder]:
    check_ids(machine, run_id)
    with fleet_folder(data_dir, RUNS, machine, create=False) as machine_folder:
        if machine_folder is None or machine_folder.lstat(run_id) is None:
            raise unknown()
        try:
            folder = machine_folder.folder(run_id)
        except OSError as error:
            raise machines.unsafe_store() from error
        with folder:
            try:
                check_private_folder(folder)
            except (OSError, ValueError) as error:
                raise machines.unsafe_store() from error
            yield folder


def get(data_dir: Path, machine: str, run_id: str) -> dict:
    """One remote run's view; never connects."""
    with _opened_run(data_dir, machine, run_id) as folder:
        record = _record(folder, machine, run_id)
        status = _status(folder)
    return view(data_dir, record, status)


def record_of(data_dir: Path, machine: str, run_id: str) -> dict:
    with _opened_run(data_dir, machine, run_id) as folder:
        return _record(folder, machine, run_id)


# ---------------------------------------------------------------- the copy


def _line(row: dict, fetched_at: int) -> bytes:
    return _dump({"fetched_at": fetched_at, "row": row}) + b"\n"


def _canonical(row) -> str:
    return json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _truncate(folder: Folder, name: str, size: int) -> None:
    """Make `name` exactly `size` bytes long (made empty if missing): the copy as the
    status counts it, dropping what an append cut short left past it."""
    try:
        with folder.open(name, "ab", permissions=0o600) as file:
            os.fchmod(file.fileno(), 0o600)
            if os.fstat(file.fileno()).st_size != size:
                file.truncate(size)
                file.flush()
                os.fsync(file.fileno())
    except OSError as error:
        raise machines.unsafe_store() from error


def _consistent(folder: Folder, status: dict) -> None:
    for stream, name in STREAMS.items():
        found = folder.lstat(name)
        if found is None or found.st_size != status[stream]["bytes"]:
            if found is not None and found.st_size < status[stream]["bytes"]:
                # Shorter than counted (an outside change): start the copy again.
                _reset(folder, status)
                return
            _truncate(folder, name, status[stream]["bytes"])


def _reset(folder: Folder, status: dict) -> None:
    for stream, name in STREAMS.items():
        _truncate(folder, name, 0)
        status[stream] = {"rows": 0, "bytes": 0, "last": None}
    status["copy_full"] = False


def _append(folder: Folder, status: dict, stream: str, rows: list[dict], now: int) -> bool:
    """Append `rows` to the copy within its caps; whether every row fitted."""
    limit = MAX_METRIC_ROWS if stream == "metrics" else MAX_HARDWARE_ROWS
    counts = status[stream]
    used = status["metrics"]["bytes"] + status["hardware"]["bytes"]
    data = bytearray()
    kept = 0
    for row in rows:
        if counts["rows"] + kept >= limit:
            break
        line = _line(row, now)
        if used + len(data) + len(line) > MAX_COPY_BYTES:
            break
        data.extend(line)
        kept += 1
    if data:
        if folder.free_bytes() < DISK_RESERVE_BYTES + len(data):
            raise LabError("disk_low", "This computer's disk is nearly full, so no more rows were kept.",
                           f"Free some space; the lab keeps {DISK_RESERVE_BYTES:,} bytes free.", status=507)
        try:
            with folder.open(STREAMS[stream], "ab", permissions=0o600) as file:
                file.write(bytes(data))
                file.flush()
                os.fsync(file.fileno())
        except OSError as error:
            raise machines.unsafe_store() from error
        counts["rows"] += kept
        counts["bytes"] += len(data)
        counts["last"] = _canonical(rows[kept - 1])
    return kept == len(rows)


def _remember_error(status: dict, error: LabError, now: int) -> None:
    body = error.as_body()["error"] if isinstance(error, FleetError) else {
        "code": error.code, "message": error.message, "hint": error.hint}
    code = error.code
    machine_code = body.get("machine_code") if isinstance(error, FleetError) else None
    if machine_code == "fleet_run_deleted":
        code = "fleet_run_deleted"
        status["deleted_on_machine_at"] = status.get("deleted_on_machine_at") or now
    elif machine_code == "fleet_not_yours":
        code = "fleet_not_yours"
        status["not_yours_at"] = status.get("not_yours_at") or now
    status["last_state"] = code if _STATE.fullmatch(code) else "fleet_refused"
    status["last_error"] = body
    status["checked_at"] = now


def _joins(page: schemas.Page, counts: dict) -> tuple[bool, list[dict]]:
    """Whether a page asked from one row before the copy's end joins it, and its new rows."""
    rows = list(page.rows)
    if counts["rows"] == 0:
        return True, rows
    if not rows or _canonical(rows[0]) != counts["last"]:
        return False, []
    return True, rows[1:]


def follow(data_dir: Path, machine: str, run_id: str, connect: Callable[[], object], *, now: Callable[[], int]) -> dict:
    """Ask the machine once for the run's report and one page of each kind of row, and
    keep what it said. Returns `{"run": view, "rows", "hardware", "error", "diverged"}`
    where `rows` and `hardware` are the rows added to the copy by this request."""
    check_ids(machine, run_id)
    lock = run_lock(data_dir, machine, run_id)
    if not lock.acquire(blocking=False):
        raise _busy()
    try:
        with _opened_run(data_dir, machine, run_id) as folder:
            record = _record(folder, machine, run_id)
            status = _status(folder)
            _consistent(folder, status)
            added: dict[str, list[dict]] = {"metrics": [], "hardware": []}
            more = {"metrics": False, "hardware": False}
            diverged = False
            error: LabError | None = None
            if status.get("refetch_next"):
                _reset(folder, status)
                status["refetch_next"] = False
            try:
                client = connect()
                report = client.run(run_id)
                previous = status.get("report")
                if type(previous) is dict and type(previous.get("step")) is int and report.step < previous["step"]:
                    diverged = True
                status["report"] = _report_dict(report)
                status["heard_at"] = status["checked_at"] = now()
                status["last_state"], status["last_error"] = "reachable", None
                if not diverged and not status.get("copy_full"):
                    for stream in STREAMS:
                        counts = status[stream]
                        after = max(counts["rows"] - 1, 0)
                        page = (client.metrics if stream == "metrics" else client.hardware)(run_id, after)
                        status["heard_at"] = now()
                        joins, new = _joins(page, counts)
                        if not joins:
                            diverged = True
                            break
                        before = counts["rows"]
                        fitted = _append(folder, status, stream, new, now())
                        added[stream] = new[: status[stream]["rows"] - before]
                        more[stream] = page.more
                        if not fitted:
                            status["copy_full"] = True
                            break
            except LabError as failure:
                error = failure
                _remember_error(status, failure, now())
            if diverged:
                # The machine's rows are not the ones copied (the run was carried on there):
                # the copy is fetched again from the start at the next request.
                status["diverged_at"] = now()
                status["refetches"] = int(status.get("refetches") or 0) + 1
                status["refetch_next"] = True
                added = {"metrics": [], "hardware": []}
            write_json(folder, STATUS, status)
            shown = view(data_dir, record, status)
    finally:
        lock.release()
    return {
        "run": shown,
        "rows": added["metrics"],
        "hardware": added["hardware"],
        "more": more,
        "error": None if error is None else _error_body(error),
        "diverged": diverged,
    }


def _error_body(error: LabError) -> dict:
    return error.as_body()["error"] if isinstance(error, FleetError) else {
        "code": error.code, "message": error.message, "hint": error.hint}


def _report_dict(report: schemas.RunReport) -> dict:
    return {
        "status": report.status, "step": report.step, "total_steps": report.total_steps,
        "error": None if report.error is None else {"code": report.error.code, "message": report.error.message,
                                                    "hint": report.error.hint},
        "losses": report.losses, "hardware_summary": report.hardware_summary, "environment": report.environment,
        "trained_on": report.trained_on,
    }


def stop(data_dir: Path, machine: str, run_id: str, connect: Callable[[], object], *, now: Callable[[], int]) -> dict:
    """Ask the machine to stop the run (its ordinary stop). `{"run": view, "error"}`."""
    check_ids(machine, run_id)
    lock = run_lock(data_dir, machine, run_id)
    if not lock.acquire(timeout=30):
        raise _busy()
    try:
        with _opened_run(data_dir, machine, run_id) as folder:
            record = _record(folder, machine, run_id)
            status = _status(folder)
            status["stop_asked_at"] = now()
            error = None
            try:
                answer = connect().stop(run_id)
                report = status.get("report") if type(status.get("report")) is dict else {}
                status["report"] = {**report, "status": answer.status}
                status["heard_at"] = status["checked_at"] = now()
                status["last_state"], status["last_error"], status["stop_error"] = "reachable", None, None
            except LabError as failure:
                error = failure
                _remember_error(status, failure, now())
                status["stop_error"] = _error_body(failure)
            write_json(folder, STATUS, status)
            shown = view(data_dir, record, status)
    finally:
        lock.release()
    outcome = None
    if error is not None:
        name = shown["machine_name"]
        never_left = isinstance(error, FleetError) and (
            error.code in {"fleet_address", "fleet_address_refused", "fleet_busy_here", "fleet_identity_changed"}
            or (error.code == "fleet_unreachable" and error.detail.get("reason") in {"refused", "no_route",
                                                                                    "name_not_found"}))
        if never_left or not isinstance(error, FleetError):
            outcome = f"Could not reach {name}; the run continues there."
        else:
            outcome = f"{name} did not confirm the stop; the run may still be running there."
    return {"run": shown, "error": None if error is None else _error_body(error), "outcome": outcome}


def read_copy(data_dir: Path, machine: str, run_id: str, *, after: int = 0, hardware_after: int = 0,
              limit: int = READ_PAGE_ROWS) -> dict:
    """Rows of the copy as kept, from `after` (metrics) and `hardware_after`, at most
    `limit` of each; never connects. Each row is read again through `schemas.py`'s row
    reader, so a damaged or altered copy gives nothing a machine could not have sent."""
    if type(after) is not int or type(hardware_after) is not int or after < 0 or hardware_after < 0:
        raise LabError("invalid_request", "after and hardware_after must be whole numbers of at least 0.", None,
                       status=422)
    limit = max(1, min(limit, READ_PAGE_ROWS))
    with _opened_run(data_dir, machine, run_id) as folder:
        record = _record(folder, machine, run_id)
        status = _status(folder)
        pages = {}
        for stream, start in (("metrics", after), ("hardware", hardware_after)):
            pages[stream] = _read_rows(folder, STREAMS[stream], status[stream], run_id, stream, start, limit)
        shown = view(data_dir, record, status)
    return {
        "run": shown,
        "rows": pages["metrics"][0], "hardware": pages["hardware"][0],
        "next": {"metrics": after + len(pages["metrics"][0]), "hardware": hardware_after + len(pages["hardware"][0])},
        "more": {"metrics": pages["metrics"][1], "hardware": pages["hardware"][1]},
        "damaged": pages["metrics"][2] or pages["hardware"][2],
    }


def _read_rows(folder: Folder, name: str, counts: dict, run_id: str, stream: str, start: int,
               limit: int) -> tuple[list[dict], bool, bool]:
    """(rows from `start`, whether there are more, whether a damaged line was met)."""
    rows: list[dict] = []
    if start >= counts["rows"]:
        return rows, False, False
    types = schemas.HARDWARE_ROW_TYPES if stream == "hardware" else schemas.METRIC_ROW_TYPES
    try:
        with folder.open(name, "rb") as file:
            index = 0
            read = 0
            budget = min(counts["bytes"], MAX_COPY_BYTES)
            while read < budget:
                # Never more than the bytes counted: a line without its end (a damaged
                # or altered file) is not read past the copy's size.
                line = file.readline(budget - read + 1)
                if not line:
                    break
                read += len(line)
                if read > counts["bytes"] or index >= counts["rows"]:
                    break
                if index >= start:
                    if len(rows) >= limit:
                        return rows, True, False
                    try:
                        kept = json.loads(line)
                        row = schemas._reading(schemas._row)(kept["row"], run_id=run_id, types=types)
                        fetched_at = kept["fetched_at"]
                        if type(fetched_at) is not int:
                            raise ValueError
                    except (ValueError, KeyError, TypeError, RecursionError, FleetError):
                        return rows, False, True
                    rows.append({"fetched_at": fetched_at, "row": row})
                index += 1
    except FileNotFoundError:
        return rows, False, False
    except OSError:
        return rows, False, True
    return rows, False, False
