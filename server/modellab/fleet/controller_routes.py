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
  (`deletion_fleet_kinds.py`). The copies of runs sent to it stay (`fleet/runs/`), marked
  as from a removed machine, until the person forgets each.

Sending a run and following it (task 9; `send.py`, `remote_runs.py`):

- `POST /api/fleet/machines/{machine}/send-preview` `{"run"}`: what sending that local run
  would send (`hello` and `have` only; the export, when needed, is made here).
- `POST /api/fleet/sends` `{"request_id", "confirmation", "device", "send_data",
  "confirm_private"}`: the person's confirmation of that preview. No exchange.
- `POST /api/fleet/sends/{request_id}/advance`: at most one exchange of the send.
- `POST /api/fleet/sends/{request_id}/abandon`; `GET /api/fleet/sends`,
  `GET /api/fleet/sends/{request_id}`: never connect.
- `GET /api/fleet/runs`, `GET /api/fleet/runs/{machine}/{run}`,
  `GET /api/fleet/runs/{machine}/{run}/copy`: the copies as kept; never connect.
- `GET /api/fleet/runs/{machine}/{run}/progress`: the report and one page of each kind of
  row from the machine, kept in the copy.
- `POST /api/fleet/runs/{machine}/{run}/stop`: the machine's ordinary stop.
- Forgetting a copy is the shared deletion preview, kind `fleet-remote-run`.

Every route that connects to a machine, GET or POST (adding a machine too), needs the lab's page header
(`require_page`): no image, link, form or script of another site can send it, so a
machine is asked only because the lab's own page asked. Nothing connects at start-up or
on a timer.

Every route is under `/api/`, so the Host, origin and cross-site checks and, in network
mode, the access token apply as to any other route. A refusal from a machine or from
the address rules is answered with the lab's error shape and the error's checked
`detail` fields beside its code; nothing a machine said is answered but those.
"""

import json
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr
from starlette.concurrency import run_in_threadpool

from modellab import config
from modellab.errors import LabError
from modellab.fleet import addresses, machines, protocol, remote_runs, send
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
    """This lab's name as machines see it (`config.lab_name`): never the host name."""
    return config.lab_name()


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


@router.post("/machines", dependencies=[Depends(require_page)])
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
    fleet = machines.keep_pinned(
        _client(addresses.parse_address(record["address"]), machines.key(state.data_dir, machine), controller,
                machine=machine, own_port=own_port), state.data_dir, machine, now=_now)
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


# ---------------------------------------------------------------- sending a run


def pinned(state, machine: str, *, own_port: int) -> FleetClient:
    """A client pinned to `machine`, with its stored key, made through `_client`. Refused
    without connecting once a different identity has answered at its address, found by any
    request (`machines.keep_pinned`), including one this client meets."""
    record = machines.get(state.data_dir, machine)
    if record.get("damaged"):
        raise machines.unsafe_store()
    if machines.view(record)["identity_changed"] is not None:
        raise machines.identity_changed_error(record)
    controller = machine_identity(state.data_dir)
    return machines.keep_pinned(
        _client(addresses.parse_address(record["address"]), machines.key(state.data_dir, machine), controller,
                machine=machine, own_port=own_port), state.data_dir, machine, now=_now)


class _Preview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run: StrictStr = Field(min_length=12, max_length=12, pattern=r"^[0-9a-f]{12}$")


class _Confirm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: StrictStr = Field(min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")
    confirmation: StrictStr = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    device: StrictStr = Field(min_length=1, max_length=16, pattern=r"^(auto|[a-z]{2,8}(:[0-9]{1,3})?)$")
    send_data: StrictBool
    confirm_private: StrictBool


def _machine_id(machine: str) -> str:
    if protocol.IDENTITY.fullmatch(machine) is None:
        raise machines.unknown()
    return machine


async def _fleet(call, *args, **kwargs):
    try:
        return await run_in_threadpool(call, *args, **kwargs)
    except FleetError as error:
        return _answer(error)


@router.post("/machines/{machine}/send-preview", dependencies=[Depends(require_page)])
async def send_preview(machine: str, body: _Preview, request: Request):
    """What sending a local run to this machine would send; only hello and have leave."""
    state = request.app.state
    _machine_id(machine)
    own_port = _own_port(request)
    return await _fleet(send.preview, state, machine, body.run, lambda: pinned(state, machine, own_port=own_port),
                        controller_name=_controller_name(state), now=_now)


@router.post("/sends", dependencies=[Depends(require_page)])
async def send_confirm(body: _Confirm, request: Request):
    """The person's confirmation of a preview; nothing leaves until the page advances it."""
    return await _fleet(send.confirm, request.app.state, body.request_id, confirmation=body.confirmation,
                        device=body.device, send_data=body.send_data, confirm_private=body.confirm_private, now=_now)


@router.get("/sends")
def sends_list(request: Request) -> list[dict]:
    """Every send, newest first; no machine is contacted."""
    return send.list_sends(request.app.state.data_dir)


@router.get("/sends/{request_id}")
def send_get(request_id: str, request: Request) -> dict:
    return send.get(request.app.state.data_dir, request_id)


@router.post("/sends/{request_id}/advance", dependencies=[Depends(require_page)])
async def send_advance(request_id: str, request: Request):
    """Take the send at most one exchange further."""
    state = request.app.state
    own_port = _own_port(request)

    def connect():
        return pinned(state, send._read(state.data_dir, request_id)["machine"], own_port=own_port)

    return await _fleet(send.advance, state, request_id, connect, own_port=own_port, now=_now)


@router.post("/sends/{request_id}/abandon", dependencies=[Depends(require_page)])
async def send_abandon(request_id: str, request: Request):
    return await _fleet(send.abandon, request.app.state, request_id, now=_now)


@router.get("/runs")
def remote_list(request: Request) -> list[dict]:
    """Runs sent to machines, as last fetched; no machine is contacted."""
    return remote_runs.list_runs(request.app.state.data_dir)


@router.get("/runs/{machine}/{run_id}")
def remote_get(machine: str, run_id: str, request: Request) -> dict:
    remote_runs.check_ids(machine, run_id)
    return remote_runs.get(request.app.state.data_dir, machine, run_id)


@router.get("/runs/{machine}/{run_id}/copy")
def remote_copy(machine: str, run_id: str, request: Request, after: int = 0, hardware_after: int = 0) -> dict:
    """Rows of the copy as fetched; no machine is contacted."""
    remote_runs.check_ids(machine, run_id)
    return remote_runs.read_copy(request.app.state.data_dir, machine, run_id, after=after,
                                 hardware_after=hardware_after)


@router.get("/runs/{machine}/{run_id}/progress", dependencies=[Depends(require_page)])
async def remote_progress(machine: str, run_id: str, request: Request):
    """Ask the machine once for the run's report and one page of each kind of row."""
    state = request.app.state
    remote_runs.check_ids(machine, run_id)
    own_port = _own_port(request)
    return await _fleet(remote_runs.follow, state.data_dir, machine, run_id,
                        lambda: pinned(state, machine, own_port=own_port), now=_now)


@router.post("/runs/{machine}/{run_id}/stop", dependencies=[Depends(require_page)])
async def remote_stop(machine: str, run_id: str, request: Request):
    """Ask the machine to stop the run, as its own Stop does."""
    state = request.app.state
    remote_runs.check_ids(machine, run_id)
    own_port = _own_port(request)
    return await _fleet(remote_runs.stop, state.data_dir, machine, run_id,
                        lambda: pinned(state, machine, own_port=own_port), now=_now)
