"""Strict readers for every answer the control lab takes from a machine.

An answer reaches these readers only after its signature has been verified, but a
machine that holds the key can still send anything, so nothing is trusted for its
shape: each reader accepts the fields it names and no others, whole numbers only in
their stated range (never a `bool` for a number), finite numbers only, lists only up
to their stated length, identities and ids only when they fully match their pattern,
and text only through `clean_text` (cut to its limit, with control, format and
bidirectional-override characters removed). JSON itself is read with duplicate keys,
`NaN`, `Infinity` and over-long numbers refused. Anything else raises FleetError
`fleet_answer_invalid` naming the field (one of this module's own names, never a value
from the answer).

Free text (a machine's name, versions, its operating system, a sample) is cut to its
limit rather than refused: cutting is as safe and keeps the rest of a useful answer.
"""

import json
import math
import re
import sys
from dataclasses import dataclass
from typing import Any

from modellab.fleet import protocol
from modellab.fleet.errors import FleetError
from modellab.fleet.text import clean_text

NAME_LIMIT = 80
VERSION_LIMIT = 80
SYSTEM_LIMIT = 200
MESSAGE_LIMIT = 300
ROW_TEXT_LIMIT = 4000
MAX_DEVICES = 16
MAX_KINDS = 16
MAX_PAIRS = 16
PAGE_ROWS = 2000
MAX_ROW_DEPTH = 8
MAX_ROW_LIST = 4096
MAX_INT = 2**63 - 1
MAX_TIME = 10**12 - 1
MAX_QUEUE = 1000
MAX_JSON_DEPTH = 32
"""Nesting of an answer's JSON; the deepest real answer (a page of rows) needs about 8."""
MAX_JSON_NUMBER = 40
"""Characters in one JSON number; a longer one is refused before Python converts it."""

DEVICE = re.compile(r"[a-z]{2,8}(?::[0-9]{1,3})?")
KIND = re.compile(r"[a-z0-9_]{1,32}")
CODE = re.compile(r"[a-z_]{1,64}")
LOCAL_ID = protocol.RUN_ID
"""Run, dataset and tokeniser ids on a machine: 12 lowercase hex."""
ROW_TYPE = re.compile(r"run\.[a-z_]{1,32}")
ROW_KEY = re.compile(r"(?=.{1,128}\Z)[A-Za-z0-9_.:\-]+(?: [A-Za-z0-9_.:\-]+)*")
"""A key in a row: the lab's own keys hold single spaces between words (`layer_grad_norms`
names "block 1" and "final layer norm"); never a space at either end or two together, so
one key cannot pass for another ("loss " for "loss"), and never another white space or a
control character."""
_PROTOTYPE_KEYS = frozenset({"__proto__", "constructor", "prototype"})
RUN_STATUSES = frozenset({"queued", "running", "paused", "stopped", "finished", "failed", "interrupted"})
DATASET_STATUSES = frozenset({"building", "ready", "failed", "refused"})
METRIC_ROW_TYPES = None  # any `run.<word>` row; the typed fields below are checked where present
HARDWARE_ROW_TYPES = frozenset({"run.hardware", "run.phases"})


class _Invalid(Exception):
    def __init__(self, field: str):
        super().__init__(field)
        self.field = field


def invalid(field: str) -> FleetError:
    """The error for an answer whose `field` is not as the protocol says."""
    return FleetError(
        "fleet_answer_invalid",
        "The machine's answer was not in the form this lab expects.",
        "Check that both labs run the same version. If they do, the machine may be faulty.",
        status=502,
        detail={"field": field},
    )


# --- JSON ------------------------------------------------------------------------------


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise _Invalid("duplicate_key")
        result[key] = value
    return result


def _refuse_constant(name: str):
    raise _Invalid("not_finite")


def _parse_int(text: str) -> int:
    if len(text) > MAX_JSON_NUMBER:
        raise _Invalid("number_too_long")
    return int(text)


def _parse_float(text: str) -> float:
    if len(text) > MAX_JSON_NUMBER:
        raise _Invalid("number_too_long")
    value = float(text)
    if not math.isfinite(value):
        raise _Invalid("not_finite")
    return value


def load_json(raw: bytes) -> Any:
    """`raw` read as strict UTF-8 JSON, or FleetError `fleet_answer_invalid`."""
    try:
        text = raw.decode("utf-8")
        value = json.loads(
            text,
            object_pairs_hook=_no_duplicates,
            parse_constant=_refuse_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
    except _Invalid as problem:
        raise invalid(problem.field) from None
    except (UnicodeDecodeError, ValueError, RecursionError, MemoryError):
        raise invalid("json") from None
    if not _shallow(value):
        raise invalid("depth")
    return value


def _shallow(value: Any) -> bool:
    """Whether `value` nests no deeper than MAX_JSON_DEPTH, checked without recursion."""
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            return False
        if type(item) is dict:
            stack.extend((child, depth + 1) for child in item.values() if type(child) in (dict, list))
        elif type(item) is list:
            stack.extend((child, depth + 1) for child in item if type(child) in (dict, list))
    return True


# --- Field readers ---------------------------------------------------------------------


def _object(value: Any, field: str, required: set[str], optional: set[str] = frozenset()) -> dict:
    if type(value) is not dict:
        raise _Invalid(field)
    keys = set(value)
    if not required <= keys or not keys <= required | optional:
        raise _Invalid(field)
    return value


def _int(value: Any, field: str, low: int = 0, high: int = MAX_INT) -> int:
    if type(value) is not int or not low <= value <= high:
        raise _Invalid(field)
    return value


def _optional_int(value: Any, field: str, low: int = 0, high: int = MAX_INT) -> int | None:
    return None if value is None else _int(value, field, low, high)


def _number(value: Any, field: str, low: float | None = None) -> float:
    # An integer too large for a float (which a copy edited on disk can hold: it is read
    # with plain `json.loads`) is not a finite number either, and must not raise.
    if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max \
            or (low is not None and value < low):
        raise _Invalid(field)
    return value


def _optional_number(value: Any, field: str, low: float | None = None) -> float | None:
    return None if value is None else _number(value, field, low)


def _bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise _Invalid(field)
    return value


def _text(value: Any, field: str, limit: int) -> str:
    if type(value) is not str:
        raise _Invalid(field)
    return clean_text(value, limit)


def _optional_text(value: Any, field: str, limit: int) -> str | None:
    return None if value is None else _text(value, field, limit)


def _match(value: Any, field: str, pattern: re.Pattern[str]) -> str:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise _Invalid(field)
    return value


def _optional_match(value: Any, field: str, pattern: re.Pattern[str]) -> str | None:
    return None if value is None else _match(value, field, pattern)


def _list(value: Any, field: str, limit: int) -> list:
    if type(value) is not list or len(value) > limit:
        raise _Invalid(field)
    return value


def _reading(parse):
    """Run `parse` and turn a field problem into FleetError `fleet_answer_invalid`."""

    def read(*args, **kwargs):
        try:
            return parse(*args, **kwargs)
        except _Invalid as problem:
            raise invalid(problem.field) from None

    read.__name__ = parse.__name__
    read.__doc__ = parse.__doc__
    return read


# --- Error bodies ----------------------------------------------------------------------


@dataclass(frozen=True)
class MachineError:
    """An error a machine reported: its code (fully matched) and its own words, cleaned.

    `machine_time` is the machine's clock in a `fleet_clock` refusal, else None. Any
    other field beside `code` is dropped unread.
    """

    code: str
    message: str
    hint: str | None
    machine_time: int | None = None


def _error(value: Any, field: str) -> MachineError:
    if type(value) is not dict or not {"code", "message"} <= set(value):
        raise _Invalid(field)
    machine_time = value.get("machine_time")
    return MachineError(
        code=_match(value["code"], f"{field}.code", CODE),
        message=_text(value["message"], f"{field}.message", MESSAGE_LIMIT),
        hint=_optional_text(value.get("hint"), f"{field}.hint", MESSAGE_LIMIT),
        machine_time=_optional_int(machine_time, f"{field}.machine_time", 0, MAX_TIME),
    )


@_reading
def error_body(value: Any) -> MachineError:
    """A signed refusal: `{"error": {"code", "message", "hint", ...}}`."""
    _object(value, "error", {"error"})
    return _error(value["error"], "error")


# --- hello and status ----------------------------------------------------------------------


@dataclass(frozen=True)
class Hello:
    machine: str
    name: str
    protocol: int
    lab_version: str
    torch_version: str
    operating_system: str
    container: bool
    devices: tuple[str, ...]
    memory_bytes: int
    free_disk_bytes: int
    max_dataset_bytes: int
    queue_room: int
    kinds: tuple[str, ...]
    time: int


_HELLO_FIELDS = {
    "machine", "name", "protocol", "lab_version", "torch_version", "operating_system", "container", "devices",
    "memory_bytes", "free_disk_bytes", "max_dataset_bytes", "queue_room", "kinds", "time",
}


@_reading
def hello(value: Any) -> Hello:
    """The answer to `POST hello`."""
    _object(value, "hello", _HELLO_FIELDS)
    return Hello(
        machine=_match(value["machine"], "machine", protocol.IDENTITY),
        name=_text(value["name"], "name", NAME_LIMIT),
        protocol=_int(value["protocol"], "protocol", 0, 1_000_000),
        lab_version=_text(value["lab_version"], "lab_version", VERSION_LIMIT),
        torch_version=_text(value["torch_version"], "torch_version", VERSION_LIMIT),
        operating_system=_text(value["operating_system"], "operating_system", SYSTEM_LIMIT),
        container=_bool(value["container"], "container"),
        devices=tuple(_match(d, "devices", DEVICE) for d in _list(value["devices"], "devices", MAX_DEVICES)),
        memory_bytes=_int(value["memory_bytes"], "memory_bytes"),
        free_disk_bytes=_int(value["free_disk_bytes"], "free_disk_bytes"),
        max_dataset_bytes=_int(value["max_dataset_bytes"], "max_dataset_bytes"),
        queue_room=_int(value["queue_room"], "queue_room", 0, MAX_QUEUE),
        kinds=tuple(_match(k, "kinds", KIND) for k in _list(value["kinds"], "kinds", MAX_KINDS)),
        time=_int(value["time"], "time", 0, MAX_TIME),
    )


@dataclass(frozen=True)
class ActiveRun:
    kind: str
    status: str
    step: int
    total_steps: int | None
    device: str | None
    sent_by_you: bool
    run_id: str | None


@dataclass(frozen=True)
class Status:
    time: int
    free_disk_bytes: int
    memory_bytes: int
    devices: tuple[str, ...]
    queued: int
    active: ActiveRun | None


def _active(value: Any) -> ActiveRun | None:
    if value is None:
        return None
    _object(value, "active", {"kind", "status", "step", "total_steps", "device", "sent_by_you", "run_id"})
    sent_by_you = _bool(value["sent_by_you"], "active.sent_by_you")
    run_id = _optional_match(value["run_id"], "active.run_id", LOCAL_ID)
    if run_id is not None and not sent_by_you:
        raise _Invalid("active.run_id")
    return ActiveRun(
        kind=_match(value["kind"], "active.kind", KIND),
        status=_status(value["status"], "active.status"),
        step=_int(value["step"], "active.step"),
        total_steps=_optional_int(value["total_steps"], "active.total_steps"),
        device=_optional_match(value["device"], "active.device", DEVICE),
        sent_by_you=sent_by_you,
        run_id=run_id,
    )


def _status(value: Any, field: str) -> str:
    if type(value) is not str or value not in RUN_STATUSES:
        raise _Invalid(field)
    return value


@_reading
def status(value: Any) -> Status:
    """The answer to `GET status`."""
    _object(value, "status", {"time", "free_disk_bytes", "memory_bytes", "devices", "queued", "active"})
    return Status(
        time=_int(value["time"], "time", 0, MAX_TIME),
        free_disk_bytes=_int(value["free_disk_bytes"], "free_disk_bytes"),
        memory_bytes=_int(value["memory_bytes"], "memory_bytes"),
        devices=tuple(_match(d, "devices", DEVICE) for d in _list(value["devices"], "devices", MAX_DEVICES)),
        queued=_int(value["queued"], "queued", 0, MAX_QUEUE),
        active=_active(value["active"]),
    )


# --- Data -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Held:
    dataset: bool
    tokeniser: bool


@_reading
def have(value: Any, *, asked: int) -> tuple[Held, ...]:
    """The answer to `POST have`: one entry per pair asked, in order."""
    _object(value, "have", {"pairs"})
    pairs = _list(value["pairs"], "pairs", MAX_PAIRS)
    if len(pairs) != asked:
        raise _Invalid("pairs")
    held = []
    for pair in pairs:
        _object(pair, "pairs", {"dataset", "tokeniser"})
        held.append(Held(_bool(pair["dataset"], "pairs.dataset"), _bool(pair["tokeniser"], "pairs.tokeniser")))
    return tuple(held)


@dataclass(frozen=True)
class Announced:
    """The answer to `POST datasets`: a held dataset (`dataset_id`, nothing to upload)
    or an upload to make (`upload`)."""

    dataset_id: str | None
    upload: str | None


@_reading
def announced(value: Any) -> Announced:
    if type(value) is dict and "upload" in value:
        _object(value, "announced", {"upload"})
        return Announced(None, _match(value["upload"], "upload", protocol.IDENTITY))
    _object(value, "announced", {"dataset_id", "status"})
    if value["status"] != "ready":
        raise _Invalid("status")
    return Announced(_match(value["dataset_id"], "dataset_id", LOCAL_ID), None)


@_reading
def upload_accepted(value: Any) -> str:
    """The answer to `PUT datasets/{upload}`: the id of the dataset being built."""
    _object(value, "upload_accepted", {"dataset_id", "status"})
    if value["status"] != "building":
        raise _Invalid("status")
    return _match(value["dataset_id"], "dataset_id", LOCAL_ID)


@dataclass(frozen=True)
class DatasetStatus:
    status: str
    error: MachineError | None
    train: str | None
    validation: str | None


@_reading
def dataset_status(value: Any) -> DatasetStatus:
    """The answer to `GET datasets/{dataset_id}`."""
    _object(value, "dataset_status", {"status", "error", "train", "validation"})
    if type(value["status"]) is not str or value["status"] not in DATASET_STATUSES:
        raise _Invalid("status")
    return DatasetStatus(
        status=value["status"],
        error=None if value["error"] is None else _error(value["error"], "error"),
        train=_optional_match(value["train"], "train", protocol.HEX64),
        validation=_optional_match(value["validation"], "validation", protocol.HEX64),
    )


@_reading
def tokeniser_received(value: Any) -> str:
    """The answer to `PUT tokenisers`: the tokeniser's id on the machine."""
    _object(value, "tokeniser_received", {"tokeniser_id"})
    return _match(value["tokeniser_id"], "tokeniser_id", LOCAL_ID)


# --- Runs -------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunState:
    """The answer to `POST runs` and `POST runs/{id}/stop`."""

    run_id: str
    status: str


@_reading
def run_state(value: Any, *, run_id: str | None = None) -> RunState:
    _object(value, "run_state", {"run_id", "status"})
    found = _match(value["run_id"], "run_id", LOCAL_ID)
    if run_id is not None and found != run_id:
        raise _Invalid("run_id")
    return RunState(found, _status(value["status"], "status"))


@dataclass(frozen=True)
class RunReport:
    run_id: str
    status: str
    step: int
    total_steps: int | None
    error: MachineError | None
    losses: dict | None
    hardware_summary: dict | None
    environment: dict | None
    trained_on: dict


def _losses(value: Any) -> dict | None:
    if value is None:
        return None
    _object(value, "losses", set(), {"train_loss", "val_loss"})
    return {key: _optional_number(value.get(key), f"losses.{key}") for key in ("train_loss", "val_loss")}


def _hardware_summary(value: Any) -> dict | None:
    if value is None:
        return None
    _object(value, "hardware_summary", {"peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s", "duration_s", "device"})
    return {
        "peak_rss_bytes": _optional_int(value["peak_rss_bytes"], "hardware_summary.peak_rss_bytes"),
        "peak_gpu_bytes": _optional_int(value["peak_gpu_bytes"], "hardware_summary.peak_gpu_bytes"),
        "mean_tokens_per_s": _optional_number(value["mean_tokens_per_s"], "hardware_summary.mean_tokens_per_s", 0),
        "duration_s": _optional_number(value["duration_s"], "hardware_summary.duration_s", 0),
        "device": _optional_match(value["device"], "hardware_summary.device", DEVICE),
    }


_ENVIRONMENT_FIELDS = {
    "version", "lab_version", "fleet_protocol", "torch_version", "python_version", "operating_system", "machine",
    "devices", "threads", "recorded_at", "when",
}


def _environment(value: Any) -> dict | None:
    if value is None:
        return None
    _object(value, "environment", _ENVIRONMENT_FIELDS)
    if value["when"] != "admitted":
        raise _Invalid("environment.when")
    return {
        "version": _int(value["version"], "environment.version", 1, 1000),
        "lab_version": _text(value["lab_version"], "environment.lab_version", VERSION_LIMIT),
        "fleet_protocol": _int(value["fleet_protocol"], "environment.fleet_protocol", 0, 1_000_000),
        "torch_version": _optional_text(value["torch_version"], "environment.torch_version", VERSION_LIMIT),
        "python_version": _text(value["python_version"], "environment.python_version", VERSION_LIMIT),
        "operating_system": _text(value["operating_system"], "environment.operating_system", SYSTEM_LIMIT),
        "machine": _text(value["machine"], "environment.machine", NAME_LIMIT),
        "devices": [
            _match(d, "environment.devices", DEVICE) for d in _list(value["devices"], "environment.devices", MAX_DEVICES)
        ],
        "threads": _optional_int(value["threads"], "environment.threads", 0, 100_000),
        "recorded_at": _text(value["recorded_at"], "environment.recorded_at", 40),
        "when": "admitted",
    }


def _trained_on(value: Any) -> dict:
    _object(value, "trained_on", {"text_sha256", "tokeniser_sha256", "dataset_private"})
    texts = _object(value["text_sha256"], "trained_on.text_sha256", {"train", "validation"})
    return {
        "text_sha256": {split: _match(texts[split], "trained_on.text_sha256", protocol.HEX64) for split in ("train", "validation")},
        "tokeniser_sha256": _match(value["tokeniser_sha256"], "trained_on.tokeniser_sha256", protocol.HEX64),
        "dataset_private": _bool(value["dataset_private"], "trained_on.dataset_private"),
    }


@_reading
def run_report(value: Any, *, run_id: str) -> RunReport:
    """The answer to `GET runs/{run_id}`; the run id must be the one asked for."""
    _object(value, "run", {"run_id", "status", "step", "total_steps", "error", "losses", "hardware_summary",
                           "environment", "trained_on"})
    if _match(value["run_id"], "run_id", LOCAL_ID) != run_id:
        raise _Invalid("run_id")
    return RunReport(
        run_id=run_id,
        status=_status(value["status"], "status"),
        step=_int(value["step"], "step"),
        total_steps=_optional_int(value["total_steps"], "total_steps"),
        error=None if value["error"] is None else _error(value["error"], "error"),
        losses=_losses(value["losses"]),
        hardware_summary=_hardware_summary(value["hardware_summary"]),
        environment=_environment(value["environment"]),
        trained_on=_trained_on(value["trained_on"]),
    )


# --- Pages of rows ------------------------------------------------------------------------

_TYPED_NUMBERS = frozenset({
    "loss", "lr", "grad_norm", "grad_clip", "step_duration_s", "tokens_per_s", "train_loss", "val_loss", "elapsed_s",
    "t", "cpu_percent", "epochs_done", "logical_mb_per_s", "weight_update_norm", "weight_update_measure_s",
    "weight_update_copy_s", "weight_update_compare_s",
})
_TYPED_COUNTS = frozenset({
    "input_tokens", "rss_bytes", "system_free_bytes", "system_total_bytes", "disk_free_bytes", "run_bytes",
    "threads", "torch_threads", "logical_cores", "physical_cores", "epoch", "start_step", "steps", "logical_bytes",
})
# `session` on hardware and phases rows is a hex id (a string), so it is not typed here.


def _row_key(key: Any, field: str) -> str:
    # Rows reach the page as JSON objects; these names would reach an object's
    # prototype in JavaScript code that copies a row's keys one by one.
    if _match(key, field, ROW_KEY) in _PROTOTYPE_KEYS:
        raise _Invalid(field)
    return key


def _row_value(value: Any, field: str, depth: int) -> Any:
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        return _int(value, field, -MAX_INT, MAX_INT)
    if type(value) is float:
        return _number(value, field)
    if type(value) is str:
        # A sample is model output: its line breaks are kept, each line cleaned.
        return "\n".join(clean_text(line, ROW_TEXT_LIMIT) for line in value[: ROW_TEXT_LIMIT * 2].split("\n"))[
            :ROW_TEXT_LIMIT
        ]
    if depth >= MAX_ROW_DEPTH:
        raise _Invalid(field)
    if type(value) is list:
        return [_row_value(item, field, depth + 1) for item in _list(value, field, MAX_ROW_LIST)]
    if type(value) is dict:
        if len(value) > MAX_ROW_LIST:
            raise _Invalid(field)
        return {_row_key(key, field): _row_value(item, field, depth + 1) for key, item in value.items()}
    raise _Invalid(field)


def _row(value: Any, *, run_id: str, types: frozenset[str] | None) -> dict:
    if type(value) is not dict or "type" not in value or "step" not in value:
        raise _Invalid("rows")
    row_type = _match(value["type"], "rows.type", ROW_TYPE)
    if types is not None and row_type not in types:
        raise _Invalid("rows.type")
    if "run_id" in value and value["run_id"] != run_id:
        raise _Invalid("rows.run_id")
    _int(value["step"], "rows.step")
    for key in _TYPED_NUMBERS & value.keys():
        _optional_number(value[key], f"rows.{key}")
    for key in _TYPED_COUNTS & value.keys():
        _optional_int(value[key], f"rows.{key}")
    for key in ("step_duration_s", "tokens_per_s"):
        if value.get(key) is not None and value[key] < 0:
            raise _Invalid(f"rows.{key}")
    return _row_value(value, "rows", 0)


@dataclass(frozen=True)
class Page:
    """One page of a run's rows: `rows` after the `after`-th, `next` = after + len(rows)."""

    rows: tuple[dict, ...]
    next: int
    more: bool


def _page(value: Any, *, after: int, run_id: str, types: frozenset[str] | None) -> Page:
    _object(value, "page", {"rows", "next", "more"})
    rows = _list(value["rows"], "rows", PAGE_ROWS)
    following = _int(value["next"], "next")
    if following != after + len(rows):
        raise _Invalid("next")
    more = _bool(value["more"], "more")
    return Page(tuple(_row(row, run_id=run_id, types=types) for row in rows), following, more)


@_reading
def metrics_page(value: Any, *, after: int, run_id: str) -> Page:
    """The answer to `GET runs/{run_id}/metrics?after=N`."""
    return _page(value, after=after, run_id=run_id, types=METRIC_ROW_TYPES)


@_reading
def hardware_page(value: Any, *, after: int, run_id: str) -> Page:
    """The answer to `GET runs/{run_id}/hardware?after=N`."""
    return _page(value, after=after, run_id=run_id, types=HARDWARE_ROW_TYPES)
