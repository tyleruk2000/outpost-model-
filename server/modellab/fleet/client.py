"""The control lab's client for talking to one machine over the signed fleet protocol.

Each method makes exactly one exchange, and only when it is called: this module has
no timer, no retry and nothing it does at import or construction. The control lab
calls it only while answering a request from its own page (the design's "Following
live, and the rule on connecting out").

One exchange, in order:

1. Take one of `MAX_CONCURRENT` (8) places; if none is free within `BUSY_WAIT_S`, refuse
   with `fleet_busy_here`, so slow machines cannot hold every server thread.
2. Resolve the machine's name **once** and check every address it gives
   (`addresses.resolve`), within the exchange's total deadline.
3. Sign the request (`protocol.request_text`, `protocol.sign`) with `Host` set to the
   address's `name:port` exactly as signed and the pinned identity as its target (none
   only on an add's first `hello`), and connect to a checked address itself:
   the connection is made by `_CheckedBackend`, which refuses any other address, so a
   name cannot resolve differently at connect time. No proxy is taken from the
   environment and no redirect is followed. `Accept-Encoding: identity` is sent.
4. Every read and write waits at most `READ_S` (connect `CONNECT_S`) **and** never past
   the exchange's total deadline (`TOTAL_S`, `UPLOAD_TOTAL_S` for an upload), so a
   machine dripping one byte at a time, in its headers or its body, is cut off.
5. Read the answer's raw bytes as received: an answer with any `Content-Encoding` is
   refused before its body is read, and the cap and the hash count raw bytes, so no
   decoder can expand a small answer past the cap.
6. Verify the answer **before any of its content is used**, as the design's
   verification order says: an answer carrying none of the signed answer headers is
   unsigned and is mapped only to the plain states the design lists (fleet access off,
   key refused, protocol mismatch as the machine's unverified claim, a name the
   machine's lab does not answer to, otherwise not a lab), reading nothing of it but
   its status and a fully matched error code. Any other
   answer must carry all four answer headers once each and well formed, hash to its
   body header, and verify over the request's nonce and signature and this control
   lab's id; a good signature from another identity than the pinned one is
   `fleet_identity_changed`.
7. Read the verified body with the strict readers of `schemas.py`.

Errors are FleetError (`errors.py`) with the lab's own words; what a machine said is
only ever in `detail`, cleaned. Nothing here logs, and no error, `repr` or detail holds
the key.
"""

import errno
import json
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import httpcore
import httpx

from modellab.fleet import addresses, protocol, schemas
from modellab.fleet.addresses import Address
from modellab.fleet.errors import FleetError
from modellab.fleet.text import clean_text

CONNECT_S = 3.0
READ_S = 10.0
TOTAL_S = 15.0
UPLOAD_TOTAL_S = 120.0
MAX_CONCURRENT = 8
BUSY_WAIT_S = 1.0

KIB = 1024
MIB = 1024 * KIB
PAGE_SLACK = 4 * KIB
"""Room for a page's own fields around its rows' cap."""

ANSWER_CAPS = {
    "hello": 16 * KIB,
    "status": 64 * KIB,
    "small": 4 * KIB,
    "run": 64 * KIB,
    "metrics": 4 * MIB + PAGE_SLACK,
    "hardware": 1 * MIB + PAGE_SLACK,
}
REQUEST_CAPS = {"hello": 4 * KIB, "have": 8 * KIB, "datasets": 4 * KIB, "runs": 64 * KIB}
UNSIGNED_BODY_LIMIT = 4 * KIB
"""The longest unsigned answer whose error code is read; a longer one is not a lab's."""
MAX_UPLOAD_BYTES = 50_000_000
MAX_TOKENISER_BYTES = 8 * MIB
NAME_LIMIT = 80

_slots = threading.BoundedSemaphore(MAX_CONCURRENT)
PAGE_PARSES = 1
"""Pages of rows parsed at once (`_page`)."""
_page_parses = threading.BoundedSemaphore(PAGE_PARSES)
_SIGNED_ANSWER_HEADERS = (protocol.H_MACHINE, protocol.H_BODY, protocol.H_SIGNATURE)
_KIND_WORDS = {"loopback": "this computer (a loopback address)", "private": "a private-network address",
               "other": "an address on neither this computer nor a private network"}
_DECIMAL = re.compile(r"[0-9]{1,20}")
_NO_ROUTE = {errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN, getattr(errno, "EHOSTDOWN", errno.EHOSTUNREACH)}


def _wall_clock() -> int:
    return int(time.time())


def _new_nonce() -> str:
    return protocol.new_nonce()


# --- Errors ------------------------------------------------------------------------------

_UNREACHABLE = {
    "refused": ("The machine refused the connection.", "Check the address and port, and that the other lab is running with fleet access on."),
    "timeout": ("The machine did not answer in time.", "Check that the machine is on and reachable, then check again."),
    "no_route": ("There is no route to the machine from this computer.", "Check that both computers are on the same network, and any firewall."),
    "name_not_found": ("The machine's name was not found.", "Check the name, or use the machine's address instead."),
    "dropped": ("The connection closed before the machine's answer was complete.", "Check again; if it keeps happening, check the network."),
}


def _unreachable(reason: str) -> FleetError:
    message, hint = _UNREACHABLE[reason]
    return FleetError("fleet_unreachable", message, hint, status=502, detail={"reason": reason})


def _not_a_lab(status: int) -> FleetError:
    return FleetError(
        "fleet_not_a_lab",
        "Something answered at that address, but not a Model lab.",
        "Check the address and port of the other machine's lab.",
        status=502,
        detail={"status": status},
    )


def _answer_unsigned(why: str) -> FleetError:
    return FleetError(
        "fleet_answer_unsigned",
        "The machine's answer was not signed with the machine's key, so it was not used.",
        "Check again. If it keeps happening, something between the two labs may be changing the traffic.",
        status=502,
        detail={"check": why},
    )


def _too_large(limit: int) -> FleetError:
    return FleetError(
        "fleet_answer_too_large",
        "The machine's answer was larger than this lab accepts, so it was not read.",
        "Check that both labs run the same version.",
        status=502,
        detail={"limit": limit},
    )


def _protocol_mismatch(machine_protocol: int | None, *, verified: bool) -> FleetError:
    there = "an unknown fleet protocol" if machine_protocol is None else f"fleet protocol {machine_protocol}"
    claim = "" if verified else " (the machine's own claim, not signed)"
    if machine_protocol is not None and machine_protocol < protocol.FLEET_PROTOCOL:
        older = "the lab on that machine"
    elif machine_protocol is not None and machine_protocol > protocol.FLEET_PROTOCOL:
        older = "this lab"
    else:
        older = "the older lab"
    return FleetError(
        "fleet_protocol_mismatch",
        f"This machine speaks {there}{claim}; this lab speaks {protocol.FLEET_PROTOCOL}.",
        f"Update {older} (git pull, then restart it) and check again.",
        status=409,
        detail={"machine_protocol": machine_protocol, "lab_protocol": protocol.FLEET_PROTOCOL, "verified": verified},
    )


def _too_large_to_send(size: int, limit: int) -> FleetError:
    return FleetError(
        "fleet_request_too_large",
        f"What would be sent is {size} bytes; a machine accepts at most {limit}.",
        "Send something smaller.",
        status=413,
        detail={"bytes": size, "limit": limit},
    )


def _transport_error(error: BaseException) -> FleetError:
    """The plain state for an exception from the connection (never its own text)."""
    if isinstance(error, (httpcore.TimeoutException, httpx.TimeoutException)):
        return _unreachable("timeout")
    if isinstance(error, (httpcore.ConnectError, httpx.ConnectError)):
        cause = error
        while cause is not None and not isinstance(cause, OSError):
            cause = cause.__cause__ or cause.__context__
        if isinstance(cause, OSError) and cause.errno in _NO_ROUTE:
            return _unreachable("no_route")
        return _unreachable("refused")
    if isinstance(error, (httpcore.RemoteProtocolError, httpx.RemoteProtocolError)):
        # The far side closed early, or did not speak HTTP at all.
        closed = str(error).startswith(("peer closed connection", "Server disconnected"))
        return _unreachable("dropped") if closed else _not_a_lab(0)
    return _unreachable("dropped")


# --- The connection ------------------------------------------------------------------------


class _DeadlineStream(httpcore.NetworkStream):
    """A socket whose every read and write also stops at the exchange's deadline."""

    def __init__(self, sock: socket.socket, deadline: float):
        self._sock = sock
        self._deadline = deadline

    def _wait(self, timeout: float | None, late: type[Exception]) -> float:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise late("the exchange's total time ran out")
        return left if timeout is None else min(timeout, left)

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        self._sock.settimeout(self._wait(timeout, httpcore.ReadTimeout))
        try:
            return self._sock.recv(max_bytes)
        except TimeoutError as error:
            raise httpcore.ReadTimeout("read timed out") from error
        except OSError as error:
            raise httpcore.ReadError("read failed") from error

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        view = memoryview(buffer)
        while view:
            self._sock.settimeout(self._wait(timeout, httpcore.WriteTimeout))
            try:
                sent = self._sock.send(view)
            except TimeoutError as error:
                raise httpcore.WriteTimeout("write timed out") from error
            except OSError as error:
                raise httpcore.WriteError("write failed") from error
            view = view[sent:]

    def close(self) -> None:
        self._sock.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        raise httpcore.ConnectError("the fleet protocol does not use TLS")

    def get_extra_info(self, info: str):
        if info == "is_readable":
            return False
        return None


class _CheckedBackend(httpcore.NetworkBackend):
    """Connects only to the addresses `addresses.resolve` checked for this exchange."""

    def __init__(self, ips: tuple[str, ...], port: int, deadline: float):
        self._ips = ips
        self._port = port
        self._deadline = deadline

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if host not in self._ips or port != self._port:
            raise httpcore.ConnectError("not the checked address")
        last: OSError | None = None
        timed_out = False
        for ip in self._ips:
            left = self._deadline - time.monotonic()
            if left <= 0:
                break
            try:
                sock = socket.create_connection((ip, port), timeout=left if timeout is None else min(timeout, left))
            except TimeoutError as error:
                timed_out, last = True, error
                continue
            except OSError as error:
                last = error
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return _DeadlineStream(sock, self._deadline)
        if timed_out or last is None:
            raise httpcore.ConnectTimeout("connect timed out") from last
        raise httpcore.ConnectError("connect failed") from last

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("the fleet protocol does not use local sockets")

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class _RawStream(httpx.SyncByteStream):
    def __init__(self, response: httpcore.Response):
        self._response = response

    def __iter__(self) -> Iterator[bytes]:
        yield from self._response.stream

    def close(self) -> None:
        self._response.close()


class _CheckedTransport(httpx.BaseTransport):
    """One fresh HTTP/1.1 connection per exchange, through `_CheckedBackend`."""

    def __init__(self, ips: tuple[str, ...], port: int, deadline: float):
        self._pool = httpcore.ConnectionPool(
            max_connections=1,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=_CheckedBackend(ips, port, deadline),
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        response = self._pool.handle_request(core)
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=_RawStream(response),
            extensions=response.extensions,
        )

    def close(self) -> None:
        self._pool.close()


def _url_host(ip: str) -> str:
    return f"[{ip}]" if ":" in ip else ip


# --- The client ------------------------------------------------------------------------------


class FleetClient:
    """Signed exchanges with the machine at `address`, as the control lab `controller`.

    `machine` is the identity pinned when the machine was added. It is None only for
    the first `hello` of an add: that answer's signed identity (which must equal the
    identity in its body) is then pinned on this client, and every later answer must
    carry it. `own_port` is the port this lab listens on, refused on its own addresses.
    `transport` replaces the checked connection in tests that join two apps in one
    process; the address is still resolved and checked.
    """

    def __init__(self, address: Address, key: str, controller: str, *, machine: str | None, own_port: int,
                 transport: httpx.BaseTransport | None = None):
        if not isinstance(address, Address):
            raise ValueError("address must be a parsed Address")
        self._key_id = protocol.short_key_id(key)  # ValueError, without the key, if malformed
        self._key = key
        if type(controller) is not str or protocol.IDENTITY.fullmatch(controller) is None:
            raise ValueError("controller must be 32 lowercase hex")
        if machine is not None and (type(machine) is not str or protocol.IDENTITY.fullmatch(machine) is None):
            raise ValueError("machine must be 32 lowercase hex or None")
        if type(own_port) is not int or not 0 < own_port < 65536:
            raise ValueError("own_port must be a port number")
        self.address = address
        self.controller = controller
        self._machine = machine
        self.own_port = own_port
        self._transport = transport
        self.last_address: addresses.ResolvedAddress | None = None
        self.require_kind: addresses.AddressKind | None = None
        """When set, an exchange whose address resolves to another kind (loopback,
        private, other) for its connection is refused before anything is sent
        (`fleet_address_changed`): a send goes only to the kind the person confirmed."""
        self.still_pinned: Callable[[], None] | None = None
        """When set, called before each exchange connects (after its address is
        resolved): it raises to refuse the exchange, as when a different identity has
        since been found answering at the address. Nothing is sent then."""
        self.identity_changed: Callable[[str], None] | None = None
        """When set, called with the identity that answered in place of the pinned one,
        before `fleet_identity_changed` is raised, so the lab keeps it and sends nothing more."""

    @property
    def machine(self) -> str | None:
        """The pinned identity, or None before the first `hello` of an add."""
        return self._machine

    @property
    def short_key_id(self) -> str:
        return self._key_id

    def __repr__(self) -> str:
        return f"FleetClient(address={self.address.text!r}, machine={self._machine!r}, controller={self.controller!r})"

    def __getstate__(self):
        raise TypeError("a FleetClient holds a key and is not copied or pickled")

    # --- Operations ----------------------------------------------------------------------

    def hello(self, controller_name: str) -> schemas.Hello:
        """`POST hello`. On an add (no pinned identity) the answer's identity is pinned."""
        body = _json({"controller_name": clean_text(controller_name, NAME_LIMIT)}, REQUEST_CAPS["hello"])
        machine, raw = self._exchange("POST", "hello", body=body, cap=ANSWER_CAPS["hello"])
        hello = schemas.hello(schemas.load_json(raw))
        if hello.machine != machine:
            raise schemas.invalid("machine")
        if hello.protocol != protocol.FLEET_PROTOCOL:
            raise _protocol_mismatch(hello.protocol, verified=True)
        if self._machine is None:
            self._machine = machine
        return hello

    def status(self) -> schemas.Status:
        """`GET status`."""
        _, raw = self._exchange("GET", "status", cap=ANSWER_CAPS["status"])
        return schemas.status(schemas.load_json(raw))

    def have(self, pairs: list[dict]) -> tuple[schemas.Held, ...]:
        """`POST have` for 1 to 16 `{"train", "validation", "tokeniser"}` hash triples."""
        if not 1 <= len(pairs) <= schemas.MAX_PAIRS:
            raise ValueError("have takes 1 to 16 pairs")
        checked = [{name: _hex64(pair[name]) for name in ("train", "validation", "tokeniser")} for pair in pairs]
        body = _json({"pairs": checked}, REQUEST_CAPS["have"])
        _, raw = self._exchange("POST", "have", body=body, cap=ANSWER_CAPS["small"])
        return schemas.have(schemas.load_json(raw), asked=len(checked))

    def announce_dataset(self, *, train: str, validation: str, name: str, private: bool, size: int,
                         controller_name: str) -> schemas.Announced:
        """`POST datasets`: say which export would be sent and its size in bytes."""
        if type(private) is not bool or type(size) is not int or size < 0:
            raise ValueError("private must be a bool and size a whole number of bytes")
        body = _json(
            {
                "train": _hex64(train),
                "validation": _hex64(validation),
                "name": clean_text(name, NAME_LIMIT),
                "private": private,
                "bytes": size,
                "controller_name": clean_text(controller_name, NAME_LIMIT),
            },
            REQUEST_CAPS["datasets"],
        )
        _, raw = self._exchange("POST", "datasets", body=body, cap=ANSWER_CAPS["small"])
        return schemas.announced(schemas.load_json(raw))

    def upload_dataset(self, upload: str, path: Path, *, sha256: str | None = None) -> str:
        """`PUT datasets/{upload}` with the export ZIP at `path`; the dataset id there.

        The file is opened once: it is hashed, then the same open file is streamed with
        its length declared (never chunked). With `sha256`, a file whose hash is not that
        one is refused before anything is sent (`fleet_export_changed`).
        """
        _match(upload, protocol.IDENTITY, "upload")
        with open(path, "rb") as file:
            size = os.fstat(file.fileno()).st_size
            if size > MAX_UPLOAD_BYTES:
                raise _too_large_to_send(size, MAX_UPLOAD_BYTES)
            digest = _hash_file(file, size)
            if sha256 is not None and digest != sha256:
                raise FleetError("fleet_export_changed", "The export to send is not the one you confirmed.",
                                 "Nothing was sent. Abandon this send and look at what would be sent again.",
                                 status=409)
            file.seek(0)
            _, raw = self._exchange(
                "PUT", f"datasets/{upload}", body=_FileBody(file, size, digest), cap=ANSWER_CAPS["small"],
                total=UPLOAD_TOTAL_S, expect=(202,), content_type="application/zip",
            )
        return schemas.upload_accepted(schemas.load_json(raw))

    def dataset_status(self, dataset_id: str) -> schemas.DatasetStatus:
        """`GET datasets/{dataset_id}`."""
        _match(dataset_id, schemas.LOCAL_ID, "dataset_id")
        _, raw = self._exchange("GET", f"datasets/{dataset_id}", cap=ANSWER_CAPS["small"])
        return schemas.dataset_status(schemas.load_json(raw))

    def put_tokeniser(self, tokeniser: str, train: str, validation: str, raw_tokeniser: bytes) -> str:
        """`PUT tokenisers?tokeniser=&train=&validation=` with one `tokeniser.json`."""
        if type(raw_tokeniser) is not bytes:
            raise ValueError("the tokeniser must be bytes")
        if len(raw_tokeniser) > MAX_TOKENISER_BYTES:
            raise _too_large_to_send(len(raw_tokeniser), MAX_TOKENISER_BYTES)
        query = f"tokeniser={_hex64(tokeniser)}&train={_hex64(train)}&validation={_hex64(validation)}"
        _, raw = self._exchange(
            "PUT", "tokenisers", query=query, body=raw_tokeniser, cap=ANSWER_CAPS["small"], total=UPLOAD_TOTAL_S,
        )
        return schemas.tokeniser_received(schemas.load_json(raw))

    def create_run(self, *, request_id: str, name: str, controller_name: str, settings: dict,
                   data: dict) -> schemas.RunState:
        """`POST runs`: queue one GPT run; the same `request_id` always answers the same run."""
        _match(request_id, protocol.IDENTITY, "request_id")
        if type(settings) is not dict:
            raise ValueError("settings must be a dict")
        body = _json(
            {
                "request_id": request_id,
                "name": clean_text(name, NAME_LIMIT),
                "controller_name": clean_text(controller_name, NAME_LIMIT),
                "settings": settings,
                "data": {split: _hex64(data[split]) for split in ("train", "validation", "tokeniser")},
            },
            REQUEST_CAPS["runs"],
        )
        _, raw = self._exchange("POST", "runs", body=body, cap=ANSWER_CAPS["small"])
        return schemas.run_state(schemas.load_json(raw))

    def run(self, run_id: str) -> schemas.RunReport:
        """`GET runs/{run_id}`."""
        _match(run_id, protocol.RUN_ID, "run_id")
        _, raw = self._exchange("GET", f"runs/{run_id}", cap=ANSWER_CAPS["run"])
        return schemas.run_report(schemas.load_json(raw), run_id=run_id)

    def metrics(self, run_id: str, after: int) -> schemas.Page:
        """`GET runs/{run_id}/metrics?after=N`: rows N+1 onwards, one page."""
        return self._page("metrics", run_id, after, schemas.metrics_page)

    def hardware(self, run_id: str, after: int) -> schemas.Page:
        """`GET runs/{run_id}/hardware?after=N`: rows N+1 onwards, one page."""
        return self._page("hardware", run_id, after, schemas.hardware_page)

    def stop(self, run_id: str) -> schemas.RunState:
        """`POST runs/{run_id}/stop`: the machine's ordinary stop."""
        _match(run_id, protocol.RUN_ID, "run_id")
        _, raw = self._exchange("POST", f"runs/{run_id}/stop", body=b"", cap=ANSWER_CAPS["small"])
        return schemas.run_state(schemas.load_json(raw), run_id=run_id)

    def _page(self, which: str, run_id: str, after: int, read) -> schemas.Page:
        _match(run_id, protocol.RUN_ID, "run_id")
        if type(after) is not int or not 0 <= after <= schemas.MAX_INT:
            raise ValueError("after must be a whole number of at least 0")
        _, raw = self._exchange("GET", f"runs/{run_id}/{which}", query=f"after={after}", cap=ANSWER_CAPS[which])
        # A signed page of 4 MiB can take about 200 MB to parse (measured in the task 7
        # review), and the exchange's place is given back before parsing: pages are
        # parsed one at a time, so several followed runs cannot add that up.
        with _page_parses:
            return read(schemas.load_json(raw), after=after, run_id=run_id)

    # --- One exchange ----------------------------------------------------------------------

    def _exchange(self, method: str, route: str, *, query: str = "", body=None, cap: int,
                  total: float | None = None, expect: tuple[int, ...] = (200,),
                  content_type: str = "application/json") -> tuple[str, bytes]:
        """Send one signed request and return the verified (identity, raw body)."""
        path = protocol.PEER_PREFIX + route
        if self._machine is None and route != "hello":
            raise ValueError("only hello may be sent before the machine's identity is pinned")
        if not _slots.acquire(timeout=BUSY_WAIT_S):
            raise FleetError(
                "fleet_busy_here",
                f"This lab is already waiting on {MAX_CONCURRENT} answers from machines.",
                "Try again in a moment.",
                status=503,
            )
        try:
            deadline = time.monotonic() + (TOTAL_S if total is None else total)
            resolved = addresses.resolve(self.address, own_port=self.own_port, deadline=deadline)
            self.last_address = resolved
            if self.require_kind is not None and resolved.kind != self.require_kind:
                raise FleetError(
                    "fleet_address_changed",
                    f"The machine's address now leads to {_KIND_WORDS[resolved.kind]}, not to "
                    f"{_KIND_WORDS[self.require_kind]} as when you confirmed.",
                    "Nothing more was sent. Abandon this send and look at what would be sent again.",
                    status=409,
                    detail={"kind": resolved.kind, "confirmed": self.require_kind},
                )
            if self.still_pinned is not None:
                # As late as it can be before connecting: a change found by another
                # request while this one waited for a place or resolved its address counts.
                self.still_pinned()
            nonce = _new_nonce()
            sent_at = str(_wall_clock())
            if isinstance(body, _FileBody):
                digest, content, length = body.digest, body, body.size
            elif body is None:
                digest, content, length = protocol.body_hash(b""), None, None
            else:
                digest, content, length = protocol.body_hash(body), body, len(body)
            # The identity this request is for: a machine with any other refuses it. Only
            # an add's first hello goes before it is known (checked above), with none.
            target = self._machine or ""
            text = protocol.request_text(
                method=method, host=self.address.host, path=path, query=query, time=sent_at, nonce=nonce,
                controller=self.controller, target=target, body_sha256=digest,
            )
            signature = protocol.sign(self._key, text)
            headers = {
                "Host": self.address.host,
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                "User-Agent": "modellab-fleet",
                "Connection": "close",
                protocol.H_PROTOCOL: str(protocol.FLEET_PROTOCOL),
                protocol.H_KEY: self._key_id,
                protocol.H_CONTROLLER: self.controller,
                protocol.H_TIME: sent_at,
                protocol.H_NONCE: nonce,
                protocol.H_BODY: digest,
                protocol.H_SIGNATURE: signature,
            }
            if target:
                headers[protocol.H_TARGET] = target
            if length is not None:
                headers["Content-Type"] = content_type
                headers["Content-Length"] = str(length)
            url = f"http://{_url_host(resolved.ip)}:{self.address.port}{path}" + (f"?{query}" if query else "")
            transport = self._transport or _CheckedTransport(resolved.ips, self.address.port, deadline)
            client = httpx.Client(
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(READ_S, connect=CONNECT_S),
            )
            try:
                with client.stream(method, url, headers=headers, content=content) as response:
                    status = response.status_code
                    answer_headers = response.headers
                    try:
                        raw = _read(response, cap, deadline)
                    except FleetError as error:
                        # Too large or encoded, and carrying no signed answer header:
                        # something other than a lab answered, which is all it shows.
                        if error.code in {"fleet_answer_too_large", "fleet_answer_invalid"} and not any(
                            answer_headers.get_list(name) for name in _SIGNED_ANSWER_HEADERS
                        ):
                            raise _not_a_lab(status) from None
                        raise
            except FleetError:
                raise
            except (httpcore.TimeoutException, httpcore.NetworkError, httpcore.ProtocolError,
                    httpcore.UnsupportedProtocol, httpcore.PoolTimeout, httpx.TransportError,
                    httpx.DecodingError) as error:
                raise _transport_error(error) from None
            finally:
                if self._transport is None:
                    client.close()
            return self._verified(status, answer_headers, raw, nonce, signature, expect)
        finally:
            _slots.release()

    def _verified(self, status: int, headers: httpx.Headers, raw: bytes, nonce: str, signature: str,
                  expect: tuple[int, ...]) -> tuple[str, bytes]:
        if not any(headers.get_list(name) for name in _SIGNED_ANSWER_HEADERS):
            raise _unsigned(status, raw, self.address.host)
        protocols = headers.get_list(protocol.H_PROTOCOL)
        if len(protocols) != 1:
            raise _answer_unsigned("headers")
        if protocols[0] != str(protocol.FLEET_PROTOCOL):
            claimed = protocols[0]
            # ASCII digits only: str.isdigit also accepts "²", which int() refuses, and
            # int() accepts other scripts' digits, which no lab writes.
            readable = _DECIMAL.fullmatch(claimed) is not None and len(claimed) <= 6
            raise _protocol_mismatch(int(claimed) if readable else None, verified=False)
        machine = _one(headers, protocol.H_MACHINE, protocol.IDENTITY)
        body_header = _one(headers, protocol.H_BODY, protocol.HEX64)
        answer_signature = _one(headers, protocol.H_SIGNATURE, protocol.HEX64)
        if protocol.body_hash(raw) != body_header:
            raise _answer_unsigned("body")
        try:
            text = protocol.answer_text(
                machine=machine, controller=self.controller, nonce=nonce, request_signature=signature, status=status,
                body_sha256=body_header,
            )
        except ValueError:
            raise _answer_unsigned("status") from None
        if not protocol.verify(self._key, text, answer_signature):
            raise _answer_unsigned("signature")
        if self._machine is not None and machine != self._machine:
            if self.identity_changed is not None:
                self.identity_changed(machine)
            raise FleetError(
                "fleet_identity_changed",
                f"A different machine now answers at this address (identity changed from {self._machine} to {machine}). "
                "Nothing will be sent.",
                "Remove the machine and add it again if this is intended.",
                status=409,
                detail={"pinned": self._machine, "answered": machine},
            )
        # Verified from here on: the content may be read.
        if status in expect:
            return machine, raw
        if 200 <= status < 300:
            raise schemas.invalid("status")
        refusal = schemas.error_body(schemas.load_json(raw))
        if refusal.code == "fleet_clock" and refusal.machine_time is not None:
            difference = refusal.machine_time - _wall_clock()
            ahead = "ahead of" if difference > 0 else "behind"
            raise FleetError(
                "fleet_clock",
                f"This machine's clock is {abs(difference)} s {ahead} this one.",
                "Set its clock (on a Raspberry Pi without a clock battery, connect it to the network so it sets "
                "itself), then check again.",
                status=409,
                detail={"difference_s": difference, "machine_time": refusal.machine_time},
            )
        raise FleetError(
            "fleet_refused",
            "The machine refused the request.",
            "Read what the machine said.",
            status=409,
            detail={
                "machine_code": refusal.code,
                "machine_status": status,
                "machine_message": refusal.message,
                "machine_hint": refusal.hint,
            },
        )


# --- Helpers ---------------------------------------------------------------------------------


class _FileBody:
    """An open file streamed as a request body of a known length and hash."""

    def __init__(self, file, size: int, digest: str):
        self._file = file
        self.size = size
        self.digest = digest

    def __iter__(self) -> Iterator[bytes]:
        left = self.size
        while left > 0:
            chunk = self._file.read(min(MIB, left))
            if not chunk:
                return
            left -= len(chunk)
            yield chunk


def _hash_file(file, size: int) -> str:
    import hashlib

    digest = hashlib.sha256()
    left = size
    while left > 0:
        chunk = file.read(min(MIB, left))
        if not chunk:
            break
        left -= len(chunk)
        digest.update(chunk)
    return digest.hexdigest()


def _read(response: httpx.Response, cap: int, deadline: float) -> bytes:
    """The answer's raw bytes as received, at most `cap`, refused if encoded."""
    if response.headers.get_list("content-encoding"):
        raise schemas.invalid("content_encoding")
    for declared in response.headers.get_list("content-length"):
        if _DECIMAL.fullmatch(declared) is not None and int(declared) > cap:
            raise _too_large(cap)
    if response.is_stream_consumed:
        # An in-process transport (httpx.MockTransport) hands over a body already read;
        # there was no network to drip or flood, and it was not encoded (checked above).
        raw = response.content
        if len(raw) > cap:
            raise _too_large(cap)
        return raw
    parts: list[bytes] = []
    received = 0
    for chunk in response.iter_raw():
        received += len(chunk)
        if received > cap:
            raise _too_large(cap)
        parts.append(chunk)
        if time.monotonic() > deadline:
            raise _unreachable("timeout")
    return b"".join(parts)


def _one(headers: httpx.Headers, name: str, pattern) -> str:
    values = headers.get_list(name)
    if len(values) != 1 or pattern.fullmatch(values[0]) is None:
        raise _answer_unsigned("headers")
    return values[0]


def _host_refused(host: str) -> FleetError:
    return FleetError(
        "fleet_host_refused",
        f"The address answered that it does not accept the name it was asked by ({host}). The answer was not "
        "signed, so this is what it said, not something checked.",
        "If a Model lab runs there, start it in network mode with that name or address in MODELLAB_HOSTS. A lab "
        "not in network mode (or in the container) answers only to 127.0.0.1 and localhost: reach it through an "
        "SSH tunnel and add the tunnel's 127.0.0.1 address instead.",
        status=502,
        detail={"host": host},
    )


def _unsigned(status: int, raw: bytes, host: str) -> FleetError:
    """The plain state for an unsigned answer, read from its status and error code only."""
    code = None
    machine_protocol = None
    if len(raw) > UNSIGNED_BODY_LIMIT:
        # A lab's unsigned refusal is a few hundred bytes; a long body is not one, and
        # parsing it would let anyone at the address spend this lab's memory.
        return _not_a_lab(status)
    try:
        value = schemas.load_json(raw)
    except FleetError:
        value = None
    if type(value) is dict and type(value.get("error")) is dict:
        error = value["error"]
        if type(error.get("code")) is str and schemas.CODE.fullmatch(error["code"]):
            code = error["code"]
        claimed = error.get("machine_protocol")
        if type(claimed) is int and 0 <= claimed <= 1_000_000:
            machine_protocol = claimed
    if (status, code) in {(404, "not_found"), (401, "access_required")}:
        # A lab with fleet access on refuses every unsigned machine-API request itself,
        # before its browser access check: so that check's 401 (network mode with the
        # access token on) means fleet access is off there, as the plain 404 does.
        return FleetError(
            "fleet_access_off",
            "A Model lab answers there but fleet access is off.",
            "Restart that lab with fleet access on (the Machines screen shows the command), then check again.",
            status=502,
        )
    if status == 400 and code == "bad_host":
        return _host_refused(host)
    if status == 401 and code in {"fleet_key_rejected", "fleet_signature"}:
        return FleetError(
            "fleet_key_rejected",
            "That machine refused the key.",
            "If its key was replaced, remove this machine and add it again with the new key.",
            status=502,
        )
    if status == 409 and code == "fleet_protocol_mismatch":
        return _protocol_mismatch(machine_protocol, verified=False)
    return _not_a_lab(status)


def _json(value: dict, cap: int) -> bytes:
    body = json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(body) > cap:
        raise _too_large_to_send(len(body), cap)
    return body


def _hex64(value) -> str:
    return _match(value, protocol.HEX64, "hash")


def _match(value, pattern, name: str) -> str:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError(f"{name} is malformed")
    return value
