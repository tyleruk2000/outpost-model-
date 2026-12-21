"""The control lab's browser API for its machines, under `/api/fleet/`.

- `POST /api/fleet/machines` adds a machine: the person's name for it, its address and
  its fleet key, sent once from the lab's own page and never given back. The address is
  parsed and checked, the registry's room checked, then one signed `hello` is sent
  (`FleetClient`, within its total deadline), and only an answer that verified with the
  key is stored, its identity pinned. This lab's own identity (`fleet-machine-id`) is
  made here, at its first add, never at start-up.
- `GET /api/fleet/machines` lists what is stored. It never connects anywhere.
- `GET /api/fleet/machines/{machine}/check` (only from the lab's own page,
  `require_page`) asks the machine once (`hello`, then `status`) and records what it
  found, with the time. The lab never checks a machine of its own accord.
- Removing a machine is the shared deletion preview, kind `fleet-machine`
  (`deletion_fleet_kinds.py`).

Every route is under `/api/`, so the Host, origin and cross-site checks and, in network
mode, the access token apply as to any other route. A refusal from a machine or from
the address rules is answered with the lab's error shape and the error's checked
`detail` fields beside its code; nothing a machine said is answered but those.
"""

import json
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from modellab import config
from modellab.errors import LabError
from modellab.fleet import addresses, machines, protocol
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError
from modellab.fleet.identity import machine_identity
from modellab.fleet.text import clean_text
from modellab.hosts import require_page

router = APIRouter(prefix="/api/fleet")

BODY_LIMIT = 4 * 1024
_FIELDS = {"name", "address", "key"}


def _now() -> int:
    return int(time.time())


def _client(address, key: str, controller: str, *, machine: str | None, own_port: int) -> FleetClient:
    """The one place a route makes a client (tests replace it to join two apps in process)."""
    return FleetClient(address, key, controller, machine=machine, own_port=own_port)


def _own_port(request: Request) -> int:
    """The port this lab is listening on, refused as a machine's on its own addresses."""
    server = request.scope.get("server")
    if server and type(server[1]) is int and 0 < server[1] < 65536:
        return server[1]
    return config.port()


def _controller_name(state) -> str:
    return clean_text(state.network.machine, machines.NAME_LIMIT) or "Model lab"


def _answer(error: FleetError) -> JSONResponse:
    return JSONResponse(error.as_body(), status_code=error.status, headers={"Cache-Control": "no-store"})


def _invalid(what: str) -> LabError:
    return LabError("invalid_request", f"The request was not valid ({what}).",
                    "Give a name, the address as http://name:port and the machine's fleet key.", status=422)


async def _add_body(request: Request) -> tuple[str, str, str]:
    """The add form's three texts. Read by hand, so no refusal ever repeats what was
    sent (FastAPI's own would quote a field that failed, and one of them is a key).

    Only as JSON, as the lab's page sends it: a form on another site can send
    `text/plain` without the browser asking first, and its body can be made to read as
    this JSON. Origin and `Sec-Fetch-Site` refuse such a form already; this holds for a
    browser that sends neither."""
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise LabError("json_required", "Send this request as JSON.",
                       "Add the machine from the lab's Machines page.", status=415)
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > BODY_LIMIT:
            raise _invalid("the body is too long")
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _invalid("the body is not JSON") from None
    if type(body) is not dict or body.keys() != _FIELDS or not all(type(body[name]) is str for name in _FIELDS):
        raise _invalid('the body must be {"name", "address", "key"}, each text')
    return body["name"], body["address"], body["key"]


def _key(text: str) -> str:
    key = text.strip()
    if protocol.HEX64.fullmatch(key) is None:
        raise LabError("fleet_key_format", "That is not a fleet key.",
                       "Copy the whole key from the machine's fleet-key file: 64 characters, 0 to 9 and a to f.",
                       status=422)
    return key


def add_machine(state, name_text: str, address_text: str, key_text: str, *, own_port: int) -> dict:
    """Check, contact once, and store. Runs in a worker thread (it waits on the network)."""
    name = clean_text(name_text, machines.NAME_LIMIT).strip()
    if not name:
        raise LabError("fleet_name_needed", "Give the machine a name.",
                       "Any name that helps you tell your machines apart.", status=422)
    key = _key(key_text)
    address = addresses.parse_address(address_text)
    machines.check_room(state.data_dir, address)
    controller = machine_identity(state.data_dir)  # made now if this is the lab's first add
    hello = _client(address, key, controller, machine=None, own_port=own_port).hello(_controller_name(state))
    if hello.machine == controller:
        raise LabError("fleet_own_lab", "That address leads back to this lab.",
                       "Add the address of another lab, started with fleet access on.", status=400)
    return machines.add(state.data_dir, name=name, address=address, key=key, hello=hello, now=_now())


@router.post("/machines")
async def add(request: Request):
    """Add a machine by name, address and key: one signed hello, then stored."""
    name, address, key = await _add_body(request)
    try:
        return await run_in_threadpool(add_machine, request.app.state, name, address, key,
                                       own_port=_own_port(request))
    except FleetError as error:
        return _answer(error)


@router.get("/machines")
def machines_list(request: Request) -> list[dict]:
    """The stored machines; no machine is contacted."""
    return machines.list_machines(request.app.state.data_dir)


def check_machine(state, machine: str, *, own_port: int) -> dict:
    """Ask the machine once (hello, then status) and record what was found."""
    record = machines.get(state.data_dir, machine)
    if record.get("damaged"):
        raise machines.unsafe_store()
    now = _now()
    if machines.view(record)["identity_changed"] is not None:
        # Nothing is sent to it again: the person removes it and adds it again.
        error = machines.identity_changed_error(record)
        return {"machine": machines.view(record), "state": error.code, "detail": error.as_body()["error"],
                "status": None, "checked_at": now}
    controller = machine_identity(state.data_dir)
    fleet = _client(addresses.parse_address(record["address"]), machines.key(state.data_dir, machine), controller,
                    machine=machine, own_port=own_port)
    try:
        hello = fleet.hello(_controller_name(state))
        status = fleet.status()
    except FleetError as error:
        if error.code == "fleet_busy_here":
            # This lab had no free place for the request, so the machine was not asked:
            # what the last real check found stays as it was.
            return {"machine": machines.view(record), "state": error.code, "detail": error.as_body()["error"],
                    "status": None, "checked_at": now}
        answered = error.detail.get("answered") if error.code == "fleet_identity_changed" else None
        shown = machines.remember(state.data_dir, machine, now=now, state=error.code, answered=answered)
        if shown is None:
            raise machines.unknown() from None
        return {"machine": shown, "state": error.code, "detail": error.as_body()["error"], "status": None,
                "checked_at": now}
    shown = machines.remember(state.data_dir, machine, now=now, state="reachable", hello=hello, status=status)
    if shown is None:
        raise machines.unknown()
    return {"machine": shown, "state": "reachable", "detail": None, "status": machines.status_dict(status),
            "checked_at": now}


@router.get("/machines/{machine}/check", dependencies=[Depends(require_page)])
async def check(machine: str, request: Request) -> dict:
    """Check one machine now, because the person's page asked."""
    if protocol.IDENTITY.fullmatch(machine) is None:
        raise machines.unknown()
    return await run_in_threadpool(check_machine, request.app.state, machine, own_port=_own_port(request))
