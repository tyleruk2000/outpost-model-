"""The control lab's registry of machines: who they are, where, and their keys.

Under the data folder:

    fleet/                        this user's alone to write (made 0700)
    ├── machines/<identity>.json  name, address, pinned identity, short key id, protocol
    │                             and lab version, what the last check found and when
    └── keys/<identity>.key       the machine's fleet key: 64 lowercase hex and a newline

A key is written and read exactly as this lab's own `fleet-key` is (`identity.py`):
created under a temporary name with permissions 0600 before a byte is written, flushed
to disk, published by an exclusive rename; read without following a link, and only if
it is a plain single-link file owned by this user with permissions exactly 0600 and
exactly 64 lowercase hex. A folder or file that is not as made here is refused with
`unsafe_fleet_store`, never repaired. The key is accepted once (`add`) and given out
only to `FleetClient` (`client`): never in a record, a view, an error, a log line or
an event. Records are written whole (temporary name, flush, rename) with permissions
0600 too, since they name the other computers this lab uses.

A changed identity is kept in the record. When the record cannot be written (a
read-only or full disk), it is kept in memory instead (`_marks`), for the life of the
process, and read into the record wherever the record is read, so nothing more is sent
to the machine until the person removes it; the next write that succeeds stores it, and
removing the machine (its record gone) or adding it again drops it.

One lock per data folder (`lock`) covers every change: two adds, an add and a removal
(the deletion kind `fleet-machine` holds the same lock), or a check finishing as the
machine is removed, leave the store consistent. No network exchange happens while it
is held.

Nothing here connects anywhere; `controller_routes.py` does, only while answering the
person's own page. Delete lab data removes the whole `fleet` folder (`reset_data`).
"""

import ipaddress
import json
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet import protocol, schemas
from modellab.fleet.addresses import Address
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError
from modellab.fleet.identity import check_private_folder, open_data_folder, publish_private, read_private
from modellab.fleet.text import clean_text

FLEET = "fleet"
MACHINES = "machines"
KEYS = "keys"
MAX_MACHINES = 16
"""How many machines one control lab may hold."""
NAME_LIMIT = 80
RECORD_LIMIT = 64 * 1024
VERSION = 1

_RECORD = re.compile(r"([0-9a-f]{32})\.json")
_STATE = re.compile(r"[a-z_]{1,64}")

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()

_marks: dict[tuple[str, str], dict] = {}
"""(data folder, machine) to the `identity_changed` a record could not be written with.
Read and changed only while that data folder's `lock` is held, and through `_mark`
(its own guard, as one dictionary serves every data folder)."""
_marks_guard = threading.Lock()


def lock(data_dir: Path) -> threading.RLock:
    """The lock every change to this data folder's registry holds."""
    name = str(Path(data_dir).absolute())
    with _locks_guard:
        return _locks.setdefault(name, threading.RLock())


def _mark(data_dir: Path, machine: str, value: "dict | None | bool" = False) -> dict | None:
    """The mark kept for `machine`; with `value`, set it to `value` (None drops it)."""
    name = str(Path(data_dir).absolute()), machine
    with _marks_guard:
        if value is None:
            _marks.pop(name, None)
        elif value is not False:
            _marks[name] = dict(value)
        mark = _marks.get(name)
        return None if mark is None else dict(mark)


def _marked(data_dir: Path, machine: str, record: dict | None) -> dict | None:
    """`record` as stored, with a changed identity the store could not keep read into it.
    A record that is gone drops the mark (the machine was removed), and so does one that
    holds a changed identity of its own (the store has it now). Called with `lock` held."""
    if record is None or (not record.get("damaged") and view(record)["identity_changed"] is not None):
        _mark(data_dir, machine, None)
        return record
    mark = _mark(data_dir, machine)
    if mark is None or record.get("damaged"):
        return record
    return {**record, "identity_changed": mark}


# ---------------------------------------------------------------- errors


def unsafe_store() -> LabError:
    return LabError(
        "unsafe_fleet_store",
        "The lab could not safely open its record of machines (the fleet folder in its data folder).",
        "The data folder, its fleet folder and the folders and files in it must be yours, and other users must not "
        "be able to write to them. On the lab's computer, run chmod go-w <data folder> && chmod -R go-w "
        "<data folder>/fleet, then try again. Each key in fleet/keys must be a private file (permissions 0600) "
        "holding 64 lowercase hex characters; the lab does not repair one: if a key file was changed, remove that "
        "machine and add it again.",
        status=409,
    )


def unknown() -> LabError:
    return LabError("fleet_machine_unknown", "This lab has no machine with that identity.",
                    "Refresh the list of machines.", status=404)


def _too_many() -> LabError:
    return LabError("fleet_too_many_machines", f"This lab already has {MAX_MACHINES} machines, the most it holds.",
                    "Remove a machine you no longer use, then add this one.", status=409)


def _address_taken(name: str) -> LabError:
    return LabError("fleet_address_taken", f"The machine “{name}” is already added at this address.",
                    "If a different machine answers there now, remove “" + name + "” first, then add it.", status=409)


def _known(name: str, address: str) -> LabError:
    return LabError("fleet_machine_known",
                    f"This machine is already added, as “{name}” at {address}.",
                    "Each machine is added once. If its address changed, remove it and add it again.", status=409)


# ---------------------------------------------------------------- the folders


@contextmanager
def _opened(data_dir: Path, *, create: bool) -> Iterator[tuple[Folder, Folder] | None]:
    """The open `machines` and `keys` folders (made 0700 if `create`), each opened without
    following a link and checked to be this user's alone to write; None when the
    registry does not exist and `create` is false."""
    folders: list[Folder] = []
    try:
        absent = False
        try:
            data = open_data_folder(data_dir)
            folders.append(data)
            check_private_folder(data)
            for name, parent in ((FLEET, 0), (MACHINES, 1), (KEYS, 1)):  # machines/ and keys/ are in fleet/
                holder = folders[parent]
                if holder.lstat(name) is None:
                    if not create:
                        absent = True
                        break
                    try:
                        holder.mkdir(name)  # 0700
                    except FileExistsError:
                        pass
                child = holder.folder(name)
                folders.append(child)
                check_private_folder(child)
        except (OSError, ValueError, RuntimeError) as error:
            raise unsafe_store() from error
        yield None if absent else (folders[2], folders[3])
    finally:
        for folder in reversed(folders):
            folder.close()


def _key_name(machine: str) -> str:
    return f"{machine}.key"


def _record_name(machine: str) -> str:
    return f"{machine}.json"


def _check_id(machine) -> str:
    if type(machine) is not str or protocol.IDENTITY.fullmatch(machine) is None:
        raise unknown()
    return machine


# ---------------------------------------------------------------- records


def _write_record(folder: Folder, record: dict) -> None:
    data = json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    stage = f".{record['machine']}.json-" + secrets.token_hex(8)
    try:
        with folder.open(stage, "xb", permissions=0o600) as target:
            os.fchmod(target.fileno(), 0o600)
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        folder.rename(stage, _record_name(record["machine"]))
        folder.fsync()
    finally:
        folder.unlink(stage)


def _int_or_none(value) -> int | None:
    return value if type(value) is int and 0 <= value <= schemas.MAX_INT else None


def _text_or_none(value, limit: int) -> str | None:
    return clean_text(value, limit) if type(value) is str else None


def _read_record(folder: Folder, machine: str) -> dict | None:
    """The record as stored, its fields re-checked; None if it is absent. A record that
    is not as written here raises `unsafe_fleet_store` (for a link or a file of another
    owner) or reads as damaged (unreadable text)."""
    try:
        with folder.open(_record_name(machine), "rb") as source:
            node = os.fstat(source.fileno())
            if node.st_uid != os.geteuid() or stat.S_IMODE(node.st_mode) & 0o022:
                raise unsafe_store()
            raw = source.read(RECORD_LIMIT + 1)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise unsafe_store() from error
    try:
        value = json.loads(raw) if len(raw) <= RECORD_LIMIT else None
    except (ValueError, UnicodeDecodeError, RecursionError):
        value = None
    if (type(value) is not dict or value.get("version") != VERSION or value.get("machine") != machine
            or type(value.get("name")) is not str or type(value.get("address")) is not str):
        return {"machine": machine, "damaged": True}
    return value


def view(record: dict) -> dict:
    """What a page is given about a machine: never its key."""
    if record.get("damaged"):
        return {"machine": record["machine"], "name": "Unreadable machine record", "address": None,
                "short_key_id": None, "protocol": None, "lab_version": None, "added_at": None, "last_heard_at": None,
                "last_checked_at": None, "last_state": None, "last_status": None, "reported": None,
                "identity_changed": None, "damaged": True}
    changed = record.get("identity_changed")
    return {
        "machine": record["machine"],
        "name": clean_text(record["name"], NAME_LIMIT),
        "address": clean_text(record["address"], 300),
        "short_key_id": record.get("short_key_id") if type(record.get("short_key_id")) is str
        and protocol.SHORT_ID.fullmatch(record["short_key_id"]) else None,
        "protocol": _int_or_none(record.get("protocol")),
        "lab_version": _text_or_none(record.get("lab_version"), NAME_LIMIT),
        "added_at": _int_or_none(record.get("added_at")),
        "last_heard_at": _int_or_none(record.get("last_heard_at")),
        "last_checked_at": _int_or_none(record.get("last_checked_at")),
        "last_state": record.get("last_state") if type(record.get("last_state")) is str
        and _STATE.fullmatch(record["last_state"]) else None,
        "last_status": record.get("last_status") if type(record.get("last_status")) is dict else None,
        "reported": record.get("reported") if type(record.get("reported")) is dict else None,
        "identity_changed": {"answered": changed["answered"], "at": _int_or_none(changed.get("at"))}
        if type(changed) is dict and type(changed.get("answered")) is str
        and protocol.IDENTITY.fullmatch(changed["answered"]) else None,
        "damaged": False,
    }


def _records(machines_folder: Folder) -> list[dict]:
    found = []
    for name in machines_folder.names():
        match = _RECORD.fullmatch(name)
        if match is not None:
            record = _read_record(machines_folder, match.group(1))
            if record is not None:
                found.append(record)
    return found


def list_machines(data_dir: Path) -> list[dict]:
    """Every stored machine's view, oldest first. Reads files only: never connects."""
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        if opened is None:
            return []
        records = [_marked(data_dir, record["machine"], record) for record in _records(opened[0])]
    return [view(record) for record in sorted(records, key=lambda r: (r.get("added_at") or 0, r["machine"]))]


def get(data_dir: Path, machine: str) -> dict:
    """The stored record of `machine` (32 hex, fully matched), or 404 `fleet_machine_unknown`."""
    _check_id(machine)
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        record = _marked(data_dir, machine, None if opened is None else _read_record(opened[0], machine))
    if record is None:
        raise unknown()
    return record


def key(data_dir: Path, machine: str) -> str:
    """The stored key of `machine`: owner, permissions 0600, link and size checked."""
    _check_id(machine)
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        if opened is None:
            raise unknown()
        try:
            return read_private(opened[1], _key_name(machine), 64)
        except FileNotFoundError:
            raise unsafe_store() from None
        except (OSError, ValueError) as error:
            raise unsafe_store() from error


def names(data_dir: Path, machine: str) -> tuple[bool, bool, str]:
    """For the deletion preview: whether the record and the key exist, and the name to show."""
    _check_id(machine)
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        if opened is None:
            return False, False, ""
        record = _read_record(opened[0], machine)
        has_key = opened[1].lstat(_key_name(machine)) is not None
    name = view(record)["name"] if record is not None else f"machine {machine[:12]}"
    return record is not None, has_key, name


# ---------------------------------------------------------------- changes


def check_room(data_dir: Path, address: Address) -> None:
    """Refuse an add before connecting: the registry is full, or a machine is already
    added at this address (a different one answering there now must not be added
    beside it: the person removes the old one first)."""
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        records = [] if opened is None else _records(opened[0])
    _refuse_add(records, address)


def _refuse_add(records: list[dict], address: Address, machine: str | None = None) -> None:
    if machine is not None:
        for record in records:
            if record["machine"] == machine:
                shown = view(record)
                raise _known(shown["name"], shown["address"] or "an unreadable address")
    if len(records) >= MAX_MACHINES:
        raise _too_many()
    for record in records:
        if not record.get("damaged") and _endpoint(record["address"]) == _endpoint(address):
            raise _address_taken(view(record)["name"])


def _endpoint(address: "Address | str") -> tuple[str, int] | None:
    """An address in one spelling: an IPv6 literal in its shortest form, and one that
    holds an IPv4 address (`::ffff:127.0.0.1`) as that IPv4 address. A name is compared
    as typed (lower case): telling a name from the address it resolves to would mean
    connecting, and the pinned identity refuses the same machine added twice anyway."""
    from modellab.fleet.addresses import parse_address

    try:
        parsed = parse_address(address) if type(address) is str else address
    except FleetError:
        return None
    try:
        literal = ipaddress.ip_address(parsed.name)
    except ValueError:
        return parsed.name, parsed.port
    if literal.version == 6 and literal.ipv4_mapped is not None:
        literal = literal.ipv4_mapped
    return str(literal), parsed.port


def _reported(hello: schemas.Hello) -> dict:
    return {"name": hello.name, "operating_system": hello.operating_system, "torch_version": hello.torch_version,
            "container": hello.container, "devices": list(hello.devices), "memory_bytes": hello.memory_bytes,
            "free_disk_bytes": hello.free_disk_bytes, "max_dataset_bytes": hello.max_dataset_bytes,
            "queue_room": hello.queue_room, "kinds": list(hello.kinds)}


def status_dict(status: schemas.Status) -> dict:
    value = asdict(status)
    value["devices"] = list(status.devices)
    return value


def add(data_dir: Path, *, name: str, address: Address, key: str, hello: schemas.Hello, now: int) -> dict:
    """Store a machine whose `hello` verified with `key`: its key, then its record.

    Refused (nothing written) if the registry is full, the identity is already added
    (under any address), or a machine is already added at this address.
    """
    if protocol.HEX64.fullmatch(key) is None:
        raise ValueError("the key must be 64 lowercase hex")
    machine = _check_id(hello.machine)
    record = {
        "version": VERSION, "machine": machine, "name": clean_text(name, NAME_LIMIT), "address": address.text,
        "short_key_id": protocol.short_key_id(key), "protocol": hello.protocol, "lab_version": hello.lab_version,
        "added_at": now, "last_heard_at": now, "last_checked_at": now, "last_state": "reachable",
        "last_status": None, "reported": _reported(hello), "identity_changed": None,
    }
    with lock(data_dir), _opened(data_dir, create=True) as (machines_folder, keys_folder):
        _refuse_add(_records(machines_folder), address, machine)
        try:
            # A key without a record is what an add cut short leaves (the key is written
            # first): nothing reads it, so it is replaced.
            keys_folder.unlink(_key_name(machine))
            if not publish_private(keys_folder, _key_name(machine), key):
                raise unsafe_store()
            try:
                _write_record(machines_folder, record)
            except BaseException:
                keys_folder.unlink(_key_name(machine))
                raise
        except OSError as error:
            raise unsafe_store() from error
        _mark(data_dir, machine, None)  # a new record: what was found before is not about it
    return view(record)


def remember(data_dir: Path, machine: str, *, now: int, state: str, hello: schemas.Hello | None = None,
             status: schemas.Status | None = None, answered: str | None = None) -> dict | None:
    """Record what a check found; the new view, or None if the machine was removed meanwhile.

    `state` is "reachable" or a FleetError code. `answered` is the identity that answered
    in place of the pinned one (`fleet_identity_changed`): kept until the person removes
    the machine, so nothing is sent to it; the pinned identity is never changed. If the
    record cannot be written, a changed identity is kept in memory (`_marks`) before
    `unsafe_fleet_store` is raised, and the next write that succeeds stores it.
    """
    _check_id(machine)
    with lock(data_dir), _opened(data_dir, create=False) as opened:
        if opened is None:
            _mark(data_dir, machine, None)
            return None
        record = _marked(data_dir, machine, _read_record(opened[0], machine))
        if record is None or record.get("damaged"):
            return None
        record["last_checked_at"] = now
        record["last_state"] = state if _STATE.fullmatch(state) else "fleet_refused"
        if state == "reachable":
            record["last_heard_at"] = now
            if hello is not None:
                record["protocol"], record["lab_version"] = hello.protocol, hello.lab_version
                record["reported"] = _reported(hello)
            if status is not None:
                record["last_status"] = {**status_dict(status), "heard_at": now}
        if answered is not None and protocol.IDENTITY.fullmatch(answered) and not record.get("identity_changed"):
            record["identity_changed"] = {"answered": answered, "at": now}
        try:
            _write_record(opened[0], record)
        except OSError as error:
            if type(record.get("identity_changed")) is dict:
                _mark(data_dir, machine, record["identity_changed"])
            raise unsafe_store() from error
        _mark(data_dir, machine, None)
    return view(record)


def identity_changed_error(record: dict) -> FleetError:
    shown = view(record)
    changed = shown["identity_changed"]
    return FleetError(
        "fleet_identity_changed",
        f"A different machine now answers at this address (identity changed from {record['machine']} to "
        f"{changed['answered']}). Nothing will be sent.",
        "Remove the machine and add it again if this is intended.",
        status=409,
        detail={"pinned": record["machine"], "answered": changed["answered"]},
    )


def client(data_dir: Path, machine: str, *, controller: str, own_port: int, transport=None) -> FleetClient:
    """A client pinned to `machine`'s identity, with its stored key. Refused without
    connecting once a different identity has answered at its address."""
    record = get(data_dir, machine)
    if record.get("damaged"):
        raise unsafe_store()
    if view(record)["identity_changed"] is not None:
        raise identity_changed_error(record)
    from modellab.fleet.addresses import parse_address

    return keep_pinned(FleetClient(parse_address(record["address"]), key(data_dir, machine), controller,
                                   machine=machine, own_port=own_port, transport=transport),
                       data_dir, machine, now=lambda: int(time.time()))


def keep_pinned(fleet: FleetClient, data_dir: Path, machine: str, *, now: Callable[[], int]) -> FleetClient:
    """Bind `fleet` to `machine`'s record, so that nothing is sent to an address once a
    different identity is known to answer there, whichever request found it.

    Before each exchange connects, the record is read again: once it holds another
    identity the exchange is refused and nothing is sent (a client made just before
    another request found the change, or between two exchanges of one request). A
    different identity this client meets is kept in the record, as a Check keeps it,
    before the error is raised."""

    def still_pinned() -> None:
        # As `client` and the routes' `pinned` refuse before a client is made: a machine
        # removed meanwhile (`fleet_machine_unknown`), a store that is not safe to read
        # (`unsafe_fleet_store`) or a record that reads as damaged is sent nothing.
        record = get(data_dir, machine)
        if record.get("damaged"):
            raise unsafe_store()
        if view(record)["identity_changed"] is not None:
            raise identity_changed_error(record)

    def changed(answered: str) -> None:
        try:
            remember(data_dir, machine, now=now(), state="fleet_identity_changed", answered=answered)
        except LabError:
            pass  # the store could not be written: the identity error is still raised

    fleet.still_pinned = still_pinned
    fleet.identity_changed = changed
    return fleet
