"""Runs other control labs sent to this machine: who sent each, and its admission.

A control lab sends a GPT run with `POST /api/fleet/peer/v1/runs` (`peer_run_routes.py`).
The machine admits it with the checks a run started in its own browser gets
(`TrainingWorker.check_queue_room`, `check_can_train`, `TrainingWorker.create_runs`),
but with a run id it chooses first and records under the request's id, so the same
request twice (a retry after a lost answer, a replay after a restart emptied the nonce
memory, two at once) makes one run:

1. Under a lock for that controller and request id: a refused request answers its
   recorded refusal; an admitted one answers its run (`fleet_run_deleted` once the
   machine's person has deleted it). Otherwise the request record is written with a
   new run id and `state: "admitting"` (temporary name, fsync, rename).
2. The run is held to the limits a run from a control lab has (`run_limits.py`: its
   size, then how many sent runs this machine still holds, counted under one lock with
   the making and recording of the run); the data identities are mapped to this
   machine's own dataset and tokeniser, the parameters and memory estimate are checked,
   and the run is checked and made exactly as `POST /api/runs` makes one.
3. The run record is written, and the request record marked `admitted`. A refusal at
   step 2 is recorded as `refused` (the control lab sends a new request id to try
   again). A record left `admitting` by a crash is finished by the next request with
   that id: admitted if the run exists, else admitted again with the same run id.

Everything is kept under `<data>/fleet/received/`: `<controller>/runs/<run id>.json`
(who sent the run), one folder per control lab identity that has had a run admitted;
`requests/<controller>-<request id>.json` (admitting or admitted) and
`refused/<controller>-<request id>.json`. Whether a control lab sent a run is therefore
the presence of one file in its own folder, so asking about another control lab's run,
the machine's own run or no run at all follows the same path and answers the same
`fleet_not_yours`. Refused records are kept for an hour (a signed request cannot be
replayed more than 300 seconds after it was signed) and at most `MAX_REFUSED` in all:
anyone holding the key can claim any control lab id, so a limit per id would not bound
the disk, and a refusal makes no folder of its own.

Names a control lab sends are cut and cleaned with `clean_text` before they are kept.
The machine's person sees "Sent by <control lab name>" on the run (`senders`, `sender`).
"""

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet import protocol
from modellab.fleet.text import clean_text

log = logging.getLogger(__name__)

NAME_LIMIT = 80
RECORD_LIMIT = 16 * 1024
"""Larger than any record this module writes; a bigger file is not one of ours."""
RECORD_VERSION = 1
REFUSED_KEEP_S = 3600
"""How long a refused request is remembered: well past the 300 seconds within which a
signed request can be replayed."""
MAX_REFUSED = 1000
"""Refused requests remembered, for every control lab together; the oldest are forgotten first."""
REQUESTS = "requests"
REFUSED = "refused"

KIND = "gpt"

# ---------------------------------------------------------------- refusals


def not_yours() -> LabError:
    return LabError("fleet_not_yours", "This machine holds no run with that id sent by this control lab.",
                    "Check the run id; a control lab can see only the runs it sent.", status=404)


def run_deleted() -> LabError:
    return LabError("fleet_run_deleted", "The person at this machine has deleted that run.",
                    "Its results stay only in the copy the control lab fetched.", status=410)


def _request_reused() -> LabError:
    return LabError("fleet_request_reused", "That request id was already used for a run with other settings or data.",
                    "Send each new run with a new request id.", status=409)


def _data_missing() -> LabError:
    return LabError("fleet_data_missing",
                    "This machine holds no ready dataset and tokeniser with those identities.",
                    "Send the data first and wait until the machine has built it, then send the run.", status=409)


# Refusals whose words are made from fixed text, numbers, device names and the
# setting names and values the control lab sent: relayed as they are. Any other
# code's words may name a path, a storage location or the machine's own dataset or
# tokeniser, so only its code is relayed, with words that name nothing.
_RELAYED = frozenset({
    "queue_full", "device_unavailable", "bad_config", "dataset_too_small", "invalid_request", "weight_update_budget",
    "bad_sampling", "fleet_not_yours", "fleet_run_deleted", "fleet_request_reused", "fleet_data_missing",
    "fleet_run_too_large", "fleet_sent_runs_full",
})
_FIXED_WORDS = {
    "disk_low": ("This machine does not have enough free disk space for the run.",
                 "The person at this machine can free some space."),
    "out_of_memory": ("The device on this machine ran out of memory.",
                      "Lower the batch size or the model size, or choose the CPU."),
}
_CODE = re.compile(r"[a-z_]{1,64}")


def plain_error(code: object, message: object, hint: object, *, admitting: bool) -> dict:
    """`{"code", "message", "hint"}` safe to send to a control lab: the lab's own words
    for the codes in `_RELAYED`, fixed words for every other code (and an unreadable
    code becomes `training_failed` or `admission_failed`)."""
    if type(code) is not str or _CODE.fullmatch(code) is None:
        code = "admission_failed" if admitting else "training_failed"
    if code in _RELAYED and type(message) is str:
        return {"code": code, "message": clean_text(message, 300),
                "hint": clean_text(hint, 300) if type(hint) is str else None}
    if code in _FIXED_WORDS:
        message, hint = _FIXED_WORDS[code]
        return {"code": code, "message": message, "hint": hint}
    doing = "admit" if admitting else "train"
    return {"code": code, "message": f"This machine could not {doing} the run ({code}).",
            "hint": "The person at this machine can see the details in its lab."}


# ---------------------------------------------------------------- files


def _now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _encode(record: dict) -> bytes:
    return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode()


@contextmanager
def _folder(data_dir: Path, *parts: str, create: bool) -> Iterator[Folder | None]:
    """The folder `<data>/fleet/received/<parts...>`, opened entry by entry without
    following a link; None when it is not there and `create` is false."""
    with ExitStack() as stack:
        try:
            folder = stack.enter_context(Folder.at(data_dir))
            for name in ("fleet", "received", *parts):
                folder = stack.enter_context(folder.folder(name, create=create))
        except FileNotFoundError:
            if create:
                raise
            yield None
            return
        yield folder


def _read(folder: Folder | None, name: str) -> dict | None:
    """A record of ours, or None when there is none or it is not one."""
    if folder is None:
        return None
    try:
        with folder.open(name, "rb") as stream:
            raw = stream.read(RECORD_LIMIT + 1)
    except FileNotFoundError:
        return None
    if len(raw) > RECORD_LIMIT:
        return None
    try:
        record = json.loads(raw.decode("utf-8"))
    except ValueError:
        return None
    return record if isinstance(record, dict) and record.get("version") == RECORD_VERSION else None


def _write(data_dir: Path, parts: tuple[str, ...], name: str, record: dict) -> None:
    with _folder(data_dir, *parts, create=True) as folder:
        try:
            folder.write(name, _encode(record), durable=True)
        except BaseException:
            folder.unlink(f".{name}.tmp")
            raise


def _valid_controller(controller: str) -> str:
    if type(controller) is not str or protocol.IDENTITY.fullmatch(controller) is None:
        raise ValueError("controller must be 32 lowercase hex")
    return controller


# ---------------------------------------------------------------- who sent a run


def sent_by(data_dir: Path, run_id: str, controller: str) -> bool:
    """Whether the control lab `controller` sent the run `run_id` (deleted since or not)."""
    if type(run_id) is not str or protocol.RUN_ID.fullmatch(run_id) is None:
        return False
    with _folder(data_dir, _valid_controller(controller), "runs", create=False) as runs:
        return _read(runs, f"{run_id}.json") is not None


def _controllers(data_dir: Path) -> list[str]:
    with _folder(data_dir, create=False) as received:
        if received is None:
            return []
        return [name for name in received.names() if protocol.IDENTITY.fullmatch(name)]


def sender(data_dir: Path, run_id: str) -> str | None:
    """The name of the control lab that sent this run (cleaned), or None for a run of
    this machine's own. Never raises: a record that cannot be read is no record."""
    if type(run_id) is not str or protocol.RUN_ID.fullmatch(run_id) is None:
        return None
    try:
        for controller in _controllers(data_dir):
            with _folder(data_dir, controller, "runs", create=False) as runs:
                record = _read(runs, f"{run_id}.json")
            if record is not None:
                return _name(record)
    except (OSError, ValueError) as error:
        log.warning("Could not read who sent run %s: %s", run_id, type(error).__name__)
    return None


def senders(data_dir: Path) -> dict[str, str]:
    """Every run a control lab sent here: run id -> the control lab's name (cleaned)."""
    found: dict[str, str] = {}
    try:
        for controller in _controllers(data_dir):
            with _folder(data_dir, controller, "runs", create=False) as runs:
                if runs is None:
                    continue
                for name in runs.names():
                    run_id, _, suffix = name.partition(".")
                    if suffix != "json" or protocol.RUN_ID.fullmatch(run_id) is None:
                        continue
                    record = _read(runs, name)
                    if record is not None:
                        found[run_id] = _name(record)
    except (OSError, ValueError) as error:
        log.warning("Could not read which runs were sent here: %s", type(error).__name__)
    return found


def latest_name(data_dir: Path, controller: str) -> str:
    """The name `controller` gave itself on the latest run it sent here (cleaned), or ""."""
    latest = ("", "")
    try:
        with _folder(data_dir, _valid_controller(controller), "runs", create=False) as runs:
            for name in runs.names() if runs is not None else ():
                run_id, _, suffix = name.partition(".")
                if suffix == "json" and protocol.RUN_ID.fullmatch(run_id) is not None:
                    record = _read(runs, name)
                    if record is not None and type(record.get("received_at")) is str:
                        latest = max(latest, (record["received_at"], _name(record)))
    except (OSError, ValueError) as error:
        log.warning("Could not read which runs were sent here: %s", type(error).__name__)
    return latest[1]


def _name(record: dict) -> str:
    name = record.get("controller_name")
    return clean_text(name, NAME_LIMIT) if type(name) is str else ""


def owned(data_dir: Path, controller: str, run_id: str) -> None:
    """Raise `fleet_not_yours` unless `controller` sent `run_id`."""
    if not sent_by(data_dir, run_id, controller):
        raise not_yours()


# ---------------------------------------------------------------- admission

_guard = threading.Lock()
_refused_guard = threading.Lock()
_held: dict[tuple[str, str, str], list] = {}


@contextmanager
def _request_lock(data_dir: Path, controller: str, request_id: str):
    """One admission at a time for each control lab's request id."""
    key = (str(Path(data_dir).resolve()), controller, request_id)
    with _guard:
        entry = _held.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _guard:
            entry[1] -= 1
            if not entry[1]:
                del _held[key]


def body_digest(settings: dict, data: dict) -> str:
    """What makes two requests with one id the same run: the settings and the data."""
    text = json.dumps({"settings": settings, "data": data}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _refusal(record: dict) -> LabError:
    error = record.get("error") if isinstance(record.get("error"), dict) else {}
    plain = plain_error(error.get("code"), error.get("message"), error.get("hint"), admitting=True)
    status = record.get("status")
    return LabError(plain["code"], plain["message"], plain["hint"],
                    status=status if type(status) is int and 400 <= status <= 599 else 409)


def local_inputs(data_dir: Path, data: dict) -> tuple[str, str] | None:
    """This machine's ready dataset with both split hashes and a ready tokeniser of that
    hash fitted on it, as `(dataset_id, tokeniser_id)`; the first by id when several
    are held, so the same data always maps the same way. None when there is none."""
    from modellab.datasets.store import list_datasets, split_text_sha256
    from modellab.tokenisers.store import list_tokenisers, tokeniser_sha256

    datasets = []
    for info in list_datasets(data_dir):
        if info.status != "ready":
            continue
        try:
            splits = (split_text_sha256(data_dir, info, "train"), split_text_sha256(data_dir, info, "val"))
        except (LabError, OSError, ValueError, KeyError, TypeError):
            continue
        if splits == (data["train"], data["validation"]):
            datasets.append(info.id)
    for dataset_id in sorted(datasets):
        for tokeniser in sorted(list_tokenisers(data_dir), key=lambda item: item.id):
            if tokeniser.status != "ready" or tokeniser.dataset_id != dataset_id:
                continue
            try:
                if tokeniser_sha256(data_dir, tokeniser.id) == data["tokeniser"]:
                    return dataset_id, tokeniser.id
            except (LabError, OSError, ValueError):
                continue
    return None


def admit(data_dir: Path, worker, *, controller: str, controller_name: str, request_id: str, name: str,
          settings: dict, data: dict, threads: int | None) -> str:
    """Queue the run a control lab sent, once per request id, and return its run id.

    `settings` are the run's GPT settings without `dataset_id` and `tokeniser_id`, and
    `data` the `{"train", "validation", "tokeniser"}` identities: both already checked
    for shape by the route. Raises the run's refusal (recorded, and answered again to
    a retry), or `fleet_run_deleted` for a request whose run has since been deleted.
    """
    data_dir = Path(data_dir)
    _valid_controller(controller)
    if protocol.IDENTITY.fullmatch(request_id) is None:
        raise ValueError("request_id must be 32 lowercase hex")
    digest = body_digest(settings, data)
    file = f"{controller}-{request_id}.json"
    with _request_lock(data_dir, controller, request_id):
        with _folder(data_dir, REFUSED, create=False) as refused:
            refusal = _read(refused, file)
        if refusal is not None:
            if refusal.get("body_sha256") != digest:
                raise _request_reused()
            raise _refusal(refusal)
        with _folder(data_dir, REQUESTS, create=False) as requests:
            record = _read(requests, file)
        if record is not None and record.get("body_sha256") != digest:
            raise _request_reused()
        if record is not None and record.get("state") == "admitted":
            run_id = record["run_id"]
            if not _run_exists(worker, run_id):
                raise run_deleted()
            return run_id
        if record is None or type(record.get("run_id")) is not str or protocol.RUN_ID.fullmatch(record["run_id"]) is None:
            record = {"version": RECORD_VERSION, "request_id": request_id, "run_id": worker.store.new_id(),
                      "state": "admitting", "body_sha256": digest, "at": _now_text()}
            _write(data_dir, (REQUESTS,), file, record)
        run_id = record["run_id"]
        from modellab.fleet.run_limits import counting

        with counting(data_dir):  # counted, made and recorded before another admission counts
            if not _run_exists(worker, run_id):
                try:
                    _make_run(data_dir, worker, run_id, settings, data, threads, controller)
                except LabError as error:
                    if not _run_exists(worker, run_id):
                        _refuse(data_dir, file, request_id, record, error)
                        raise _refusal({"error": {"code": error.code, "message": error.message, "hint": error.hint},
                                        "status": error.status}) from None
            _write(data_dir, (controller, "runs"), f"{run_id}.json", {
                "version": RECORD_VERSION,
                "run_id": run_id,
                "controller": controller,
                "controller_name": clean_text(controller_name, NAME_LIMIT),
                "name": clean_text(name, NAME_LIMIT),
                "request_id": request_id,
                "received_at": _now_text(),
                "data_identities": {key: data[key] for key in ("train", "validation", "tokeniser")},
            })
        _write(data_dir, (REQUESTS,), file, {**record, "state": "admitted"})
        return run_id


def _run_exists(worker, run_id: str) -> bool:
    try:
        worker.store.get(run_id, measure=False)
    except LabError as error:
        if error.code == "run_not_found":
            return False
        raise
    return True


def held_counts(data_dir: Path, worker) -> dict[str, int]:
    """{control lab identity: runs it sent that this machine still holds}, whatever their
    status (`run_limits`: only deleting a run frees its place)."""
    held: dict[str, int] = {}
    for controller in _controllers(data_dir):
        with _folder(data_dir, controller, "runs", create=False) as runs:
            names = runs.names() if runs is not None else []
        for name in names:
            run_id, _, suffix = name.partition(".")
            if suffix != "json" or protocol.RUN_ID.fullmatch(run_id) is None:
                continue
            try:
                exists = _run_exists(worker, run_id)
            except LabError:  # there, but unreadable: it still takes its place
                exists = True
            if exists:
                held[controller] = held.get(controller, 0) + 1
    return held


def _make_run(data_dir: Path, worker, run_id: str, settings: dict, data: dict, threads: int | None,
              controller: str) -> None:
    """Steps 2 and 3 of `POST /api/runs`, with the run id chosen beforehand, and the
    limits a run from a control lab is held to (`run_limits`) before its data is read.
    Called with `run_limits.counting` held, so the count cannot change until the caller
    has recorded the run."""
    from modellab.fleet import run_limits
    from modellab.tokenisers.store import get_tokeniser
    from modellab.training.environment import record_environment
    from modellab.training.worker import NewRun, check_can_train

    worker.check_queue_room()
    run_limits.check_size(settings, None, run_limits.reported_memory_bytes())
    run_limits.check_room(held_counts(data_dir, worker), controller)
    found = local_inputs(data_dir, data)
    if found is None:
        raise _data_missing()
    config = {**settings, "dataset_id": found[0], "tokeniser_id": found[1]}
    run_limits.check_size(config, get_tokeniser(data_dir, found[1]).vocab_size, run_limits.reported_memory_bytes())
    inputs = check_can_train(data_dir, KIND, config)
    worker.create_runs([NewRun(KIND, config, inputs, run_id=run_id)])
    record_environment(data_dir, run_id, threads=threads, lock=worker._changed)


def _refuse(data_dir: Path, file: str, request_id: str, record: dict, error: LabError) -> None:
    plain = plain_error(error.code, error.message, error.hint, admitting=True)
    with _refused_guard:  # so refusals at once cannot pass the limit together
        _prune_refused(data_dir)
        _write(data_dir, (REFUSED,), file, {
            "version": RECORD_VERSION, "request_id": request_id, "state": "refused", "error": plain,
            "status": error.status, "body_sha256": record["body_sha256"], "at": _now_text(),
        })
    with _folder(data_dir, REQUESTS, create=False) as requests:
        if requests is not None:
            requests.unlink(file)


def _prune_refused(data_dir: Path) -> None:
    """Forget refused requests older than `REFUSED_KEEP_S`, then the oldest beyond
    `MAX_REFUSED - 1`, so a new one fits."""
    with _folder(data_dir, REFUSED, create=False) as refused:
        if refused is None:
            return
        now = time.time()
        kept = []
        for name in refused.names():
            found = refused.lstat(name)
            if found is None:
                continue
            if now - found.st_mtime > REFUSED_KEEP_S:
                refused.unlink(name)
            else:
                kept.append((found.st_mtime, name))
        for _, name in sorted(kept)[:max(len(kept) - (MAX_REFUSED - 1), 0)]:
            refused.unlink(name)


# ---------------------------------------------------------------- pages of rows


class RowTooLarge(Exception):
    """One row is larger than a whole page may be."""


class RowsUnreadable(Exception):
    """A whole line of the file is not a row."""


def read_page(data_dir: Path, run_id: str, name: str, after: int, *, max_rows: int,
              max_bytes: int) -> tuple[list[dict], bool]:
    """Rows `after + 1` onwards of `runs/<run_id>/<name>`, at most `max_rows` of them and
    at most `max_bytes` of their text, and whether more follow now.

    Rows are the file's non-blank lines that end with a newline: a line still being
    written is not yet a row. The rows before the page are counted, not parsed. The text
    of a row as written (ASCII, with spaces) is never shorter than its JSON in an answer,
    so `max_bytes` bounds the answer's rows too. Raises `RowTooLarge` when the first row of
    the page alone is over `max_bytes`, and `RowsUnreadable` for a line that is not JSON.
    """
    rows: list[dict] = []
    size = 0
    try:
        with ExitStack() as stack:
            folder = stack.enter_context(Folder.at(data_dir))
            for part in ("runs", run_id):
                folder = stack.enter_context(folder.folder(part))
            stream = stack.enter_context(folder.open(name, "rb"))
            index = 0
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # still being written
                if not line.strip():
                    continue
                index += 1
                if index <= after:
                    continue
                if len(rows) >= max_rows or size + len(line) > max_bytes:
                    if not rows:
                        raise RowTooLarge
                    return rows, True
                try:
                    row = json.loads(line.decode("utf-8"))
                except ValueError:
                    raise RowsUnreadable from None
                if not isinstance(row, dict):
                    raise RowsUnreadable
                rows.append(row)
                size += len(line)
    except FileNotFoundError:
        pass
    return rows, False

