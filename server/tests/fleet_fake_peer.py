"""A fake machine for the fleet tests: a standard-library HTTP server that speaks the
fleet protocol with a known key, honestly or in one of many hostile or odd ways.

It listens on 127.0.0.1 on a port the system chooses (port 0), never 8321 or 8399, and
uses no network beyond loopback, so it runs the same on the Mac and on GitHub's Linux
runner. Loopback is allowed by the control lab's address rules (an SSH tunnel's local
end is loopback); only the control lab's own port is refused there, and the tests pass
an `own_port` that is not the fake's.

It verifies every request the way the design's "Verifying a request" says, in that
order, by calling the T1 module (`modellab.fleet.protocol`): header syntax, protocol,
key id and signature (refusals unsigned), then the target (protocol 2), time, nonce and
the body's hash (refusals signed). Answers are signed with `protocol.answer_text` and `protocol.sign`.
It is as strict as the real machine (`peer_auth._check_syntax`), which
`test_fleet_fake_parity.py` checks request by request: at most 64 headers and 16 KiB
of them, ASCII only, no `Transfer-Encoding`, `Content-Length` written plainly and
required on POST and PUT, no body on GET, each operation's request cap (unsigned 413
`fleet_too_large`), and the Host's syntax in step 1, before the protocol and key id.
With `allowed_hosts`, a Host whose name is not listed is refused first, unsigned
`400 bad_host`, as the real lab's `TrustedHostMiddleware` does.

Use:

    with FakeMachine("good") as fake:
        client = FleetClient(fake.address, fake.key, CONTROLLER, machine=fake.machine, own_port=OWN)
        client.status()
        fake.requests  # what it received, in order

`mode` may be changed between exchanges (`fake.mode = "nan"`). The modes:

- `good`: an honest machine with a small in-memory state (datasets, tokenisers, runs).
- Unsigned answers: `unsigned` (a good body without signature headers), `access_off_404`
  (the lab's own 404 for an unknown route), `not_a_lab_html` (a web page), `protocol_1`
  (an unsigned 409 `fleet_protocol_mismatch` claiming protocol 1: a machine on the
  older version), `key_rejected`
  (unsigned 401), `redirect` (302 to `redirect_to`), `unsigned_lies` (an unsigned 401
  with hostile text in its message).
- Signed, but not for this request or not by this machine: `bad_signature`,
  `replayed_answer` (signed for an earlier request's nonce and signature),
  `body_changed` (the body altered after signing), `other_identity` (a good signature by
  another identity), `missing_header` (no body header), `duplicate_signature`.
- Signed but hostile content: `bad_identity` (`machine` in hello's body is `../../x`),
  `bad_run_id` (run ids `../../x`), `not_json`, `nan`, `duplicate_keys`, `long_strings`,
  `bidi_strings`, `script_strings`, `endless_pages` (`more` always true), `bad_cursor`
  (`next` one past where it should be), `server_error` (a signed 500), `protocol_answer_3`
  (a signed hello saying protocol 3), `clock_ahead_400` (the machine's clock is 400 s
  ahead, so it refuses with a signed `fleet_clock`), `wrong_status` (200 where 202 is due).
- Size and time: `oversized` (a declared body far past every cap), `oversized_undeclared`
  (no Content-Length, the body runs until the connection closes), `gzip_bomb` (a small
  gzip body that would expand to 64 MiB, signed over its raw bytes), `slow_drip` (the
  body one byte every `drip_s` seconds), `slow_headers` (the status line and headers one
  byte every `drip_s` seconds), `silent` (reads the request and never answers), `hold`
  (answers only when `release` is set), `close_early` (closes the connection mid-body).
"""

import gzip
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from modellab.fleet import protocol
from modellab.fleet.addresses import Address
from modellab.hosts import host_name

KEY = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
MACHINE = "a1" * 16
OTHER_MACHINE = "b2" * 16
SCRIPT = "<img src=x onerror=alert(1)>"
BIDI = "Desk‮pot\nname​"

_REQUEST_HEADERS = (
    protocol.H_PROTOCOL, protocol.H_KEY, protocol.H_CONTROLLER, protocol.H_TIME, protocol.H_NONCE, protocol.H_BODY,
    protocol.H_SIGNATURE,
)
_PATTERNS = {
    protocol.H_KEY: protocol.SHORT_ID,
    protocol.H_CONTROLLER: protocol.IDENTITY,
    protocol.H_TIME: protocol.TIME,
    protocol.H_NONCE: protocol.NONCE,
    protocol.H_BODY: protocol.HEX64,
    protocol.H_SIGNATURE: protocol.HEX64,
}
_SYNTAX = {protocol.H_PROTOCOL: re.compile(r"[0-9]{1,6}"), **_PATTERNS, "Host": protocol.HOST}
_CONTENT_LENGTH = re.compile(r"0|[1-9][0-9]{0,9}")
MAX_HEADERS = 64
MAX_HEADER_BYTES = 16 * 1024
_SEGMENT = "[a-z0-9-]+"
# Each operation's request cap, as the design's operation table gives it (and the real
# machine declares with `PeerRoutes.operation`); any other path accepts no body.
_REQUEST_CAPS = tuple(
    (method, re.compile(re.escape(protocol.PEER_PREFIX) + path.replace("{id}", _SEGMENT)), cap)
    for method, path, cap in (
        ("POST", "hello", 4 * 1024), ("POST", "have", 8 * 1024), ("POST", "datasets", 4 * 1024),
        ("PUT", "datasets/{id}", 50_000_000), ("PUT", "tokenisers", 8 * 1024 * 1024), ("POST", "runs", 64 * 1024),
    )
)
_UNSIGNED_MODES = {"unsigned", "access_off_404", "not_a_lab_html", "protocol_1", "key_rejected", "redirect", "unsigned_lies"}


def _error(code: str, message: str, hint: str | None = None, **extra) -> dict:
    return {"error": {"code": code, "message": message, "hint": hint, **extra}}


class FakeMachine:
    """A fake machine on 127.0.0.1; see the module's docstring for its modes."""

    def __init__(self, mode: str = "good", *, key: str = KEY, machine: str = MACHINE, drip_s: float = 5.0,
                 redirect_to: str | None = None, metric_rows: int = 2500, page_rows: int = 2000,
                 allowed_hosts=None):
        self.mode = mode
        self.allowed_hosts = None if allowed_hosts is None else {name.lower() for name in allowed_hosts}
        self.key = key
        self.machine = machine
        self.drip_s = drip_s
        self.redirect_to = redirect_to
        self.page_rows = page_rows
        self.requests: list[dict] = []
        self.release = threading.Event()
        self.waiting = 0
        self.nonces = protocol.NonceCache()
        self._lock = threading.Lock()
        self._earlier: tuple[str, str] | None = None
        self.datasets: dict[tuple[str, str], str] = {}
        self.uploads: dict[str, dict] = {}
        self.tokenisers: dict[tuple[str, str, str], str] = {}
        self.runs: dict[str, dict] = {}
        self.by_request: dict[str, str] = {}
        self.metric_rows = [self._step_row("0a1b2c3d4e5f", step) for step in range(1, metric_rows + 1)]
        handler = type("Handler", (_Handler,), {"fake": self})
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.address = Address("127.0.0.1", self.port)
        self._thread = threading.Thread(target=self.server.serve_forever, args=(0.02,), name="fleet-fake-machine", daemon=True)
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    @staticmethod
    def _step_row(run_id: str, step: int) -> dict:
        return {"type": "run.step", "run_id": run_id, "step": step, "loss": 4.0 - step / 1000, "lr": 0.001,
                "grad_norm": 1.0, "grad_clip": 1.0, "input_tokens": 256, "step_duration_s": 0.01, "tokens_per_s": 25600.0}

    # --- Routes of an honest machine ----------------------------------------------------

    def route(self, method: str, path: str, query: str, body: bytes, controller: str) -> tuple[int, object]:
        parts = path[len(protocol.PEER_PREFIX):].split("/")
        args = protocol.parse_query(query)
        try:
            payload = json.loads(body) if method == "POST" and body else None
        except ValueError:
            return 422, _error("invalid_request", "The request was not valid.")
        if method == "POST" and parts == ["hello"]:
            # As the real machine reads it: exactly {"controller_name": text}.
            if type(payload) is not dict or payload.keys() != {"controller_name"} \
                    or type(payload["controller_name"]) is not str:
                return 422, _error("invalid_request", "The request was not valid.")
            return 200, self._hello()
        if method == "GET" and parts == ["status"]:
            queued = sum(1 for run in self.runs.values() if run["status"] == "queued")
            return 200, {"time": self._now(), "free_disk_bytes": 100 * 2**30, "memory_bytes": 8 * 2**30,
                         "devices": ["cpu"], "queued": queued, "active": None}
        if method == "POST" and parts == ["have"]:
            return 200, {"pairs": [
                {"dataset": (p["train"], p["validation"]) in self.datasets,
                 "tokeniser": (p["train"], p["validation"], p["tokeniser"]) in self.tokenisers}
                for p in payload["pairs"]]}
        if method == "POST" and parts == ["datasets"]:
            held = self.datasets.get((payload["train"], payload["validation"]))
            if held:
                return 200, {"dataset_id": held, "status": "ready"}
            upload = protocol.new_nonce()
            self.uploads[upload] = {"train": payload["train"], "validation": payload["validation"], "controller": controller}
            return 200, {"upload": upload}
        if method == "PUT" and len(parts) == 2 and parts[0] == "datasets":
            upload = self.uploads.pop(parts[1], None)
            if upload is None or upload["controller"] != controller:
                return 404, _error("fleet_upload_unknown", "No such upload.")
            dataset_id = hashlib.sha256(body).hexdigest()[:12]
            self.datasets[(upload["train"], upload["validation"])] = dataset_id
            return 202, {"dataset_id": dataset_id, "status": "building"}
        if method == "GET" and len(parts) == 2 and parts[0] == "datasets":
            for (train, validation), dataset_id in self.datasets.items():
                if dataset_id == parts[1]:
                    return 200, {"status": "ready", "error": None, "train": train, "validation": validation}
            return 404, _error("fleet_not_yours", "Not received from you.")
        if method == "PUT" and parts == ["tokenisers"]:
            if hashlib.sha256(body).hexdigest() != args.get("tokeniser"):
                return 400, _error("fleet_tokeniser_mismatch", "The bytes hash differently.")
            identity = (args["train"], args["validation"], args["tokeniser"])
            self.tokenisers.setdefault(identity, args["tokeniser"][:12])
            return 200, {"tokeniser_id": self.tokenisers[identity]}
        if method == "POST" and parts == ["runs"]:
            run_id = self.by_request.get(payload["request_id"])
            if run_id is None:
                run_id = hashlib.sha256(payload["request_id"].encode()).hexdigest()[:12]
                self.by_request[payload["request_id"]] = run_id
                self.runs[run_id] = {"status": "queued", "controller": controller, "data": payload["data"]}
            return 200, {"run_id": run_id, "status": self.runs[run_id]["status"]}
        if len(parts) >= 2 and parts[0] == "runs":
            run = self.runs.get(parts[1])
            if run is None or run["controller"] != controller:
                return 404, _error("fleet_not_yours", "Not sent by you.")
            if method == "GET" and len(parts) == 2:
                return 200, self._report(parts[1], run)
            if method == "GET" and len(parts) == 3 and parts[2] in ("metrics", "hardware"):
                after = int(args.get("after", "0"))
                rows = self.metric_rows if parts[2] == "metrics" else [
                    {"type": "run.hardware", "run_id": parts[1], "step": 1, "elapsed_s": 2.0, "rss_bytes": 10**8}]
                rows = [{**row, "run_id": parts[1]} for row in rows]
                page = rows[after:after + self.page_rows]
                return 200, {"rows": page, "next": after + len(page), "more": after + len(page) < len(rows)}
            if method == "POST" and len(parts) == 3 and parts[2] == "stop":
                if run["status"] in ("queued", "running"):
                    run["status"] = "stopped"
                return 200, {"run_id": parts[1], "status": run["status"]}
        return 404, _error("not_found", "There is nothing there.")

    def _now(self) -> int:
        return int(time.time()) + (400 if self.mode == "clock_ahead_400" else 0)

    def _hello(self) -> dict:
        return {"machine": self.machine, "name": "Fake machine", "protocol": protocol.FLEET_PROTOCOL, "lab_version": "0.1.0+fake",
                "torch_version": "2.9.0", "operating_system": "Linux", "container": False, "devices": ["cpu"],
                "memory_bytes": 8 * 2**30, "free_disk_bytes": 100 * 2**30, "max_dataset_bytes": 50_000_000,
                "queue_room": 10, "kinds": ["gpt"], "time": self._now()}

    def _report(self, run_id: str, run: dict) -> dict:
        return {"run_id": run_id, "status": run["status"], "step": 0, "total_steps": 200, "error": None,
                "losses": {"train_loss": None, "val_loss": None}, "hardware_summary": None, "environment": None,
                "trained_on": {"text_sha256": {"train": run["data"]["train"], "validation": run["data"]["validation"]},
                               "tokeniser_sha256": run["data"]["tokeniser"], "dataset_private": False}}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fake: FakeMachine

    def log_message(self, format, *args):  # noqa: A002 - quiet in tests
        pass

    def do_GET(self):
        self._answer()

    def do_POST(self):
        self._answer()

    def do_PUT(self):
        self._answer()

    def do_DELETE(self):
        self._answer()

    # --- Receiving -------------------------------------------------------------------

    def _answer(self):
        fake = self.fake
        mode = fake.mode
        target = self.path
        path, _, query = target.partition("?")
        received = {"method": self.command, "path": path, "query": query, "headers": list(self.headers.items()),
                    "body": b""}
        with fake._lock:
            fake.requests.append(received)
        lengths = self.headers.get_all("Content-Length") or []
        if mode in _UNSIGNED_MODES:
            body = self._read_body(lengths) if not self.headers.get_all("Transfer-Encoding") else b""
            received["body"] = body
            return self._unsigned(mode, path, query)
        if fake.allowed_hosts is not None:
            hosts = self.headers.get_all("Host") or []
            if host_name(hosts[0] if len(hosts) == 1 else "") not in fake.allowed_hosts:
                return self._send(400, _error("bad_host", "Not this machine's own name for the lab."), signed=None)
        problem = self._check_headers(path, query, lengths)
        if problem is not None:
            return self._send(*problem, signed=None)
        values = {name: self.headers.get(name) for name in _REQUEST_HEADERS}
        named = self.headers.get(protocol.H_TARGET)
        if (named != fake.machine if named is not None
                else (self.command, path) != ("POST", protocol.PEER_PREFIX + "hello")):
            return self._signed(409, _error("fleet_wrong_machine", "Not signed for this machine."), values)
        sent = int(values[protocol.H_TIME])
        if protocol.check_time(sent, fake._now()) is not None:
            return self._signed(401, _error("fleet_clock", "The clocks differ.", machine_time=fake._now()), values)
        admitted = fake.nonces.admit(values[protocol.H_NONCE])
        if admitted != "new":
            return self._signed(401 if admitted == "seen" else 503, _error(f"fleet_{'replay' if admitted == 'seen' else 'busy'}", "No."), values)
        body = self._read_body(lengths)
        received["body"] = body
        if protocol.body_hash(body) != values[protocol.H_BODY]:
            return self._signed(400, _error("fleet_body_mismatch", "The body differs."), values)
        if mode == "silent":
            time.sleep(60)
            return None
        if mode == "hold":
            with fake._lock:
                fake.waiting += 1
            fake.release.wait(30)
        status, answer = fake.route(self.command, path, query, body, values[protocol.H_CONTROLLER])
        return self._signed(status, self._hostile(mode, path, status, answer), values)

    def _read_body(self, lengths: list[str]) -> bytes:
        if len(lengths) == 1 and _CONTENT_LENGTH.fullmatch(lengths[0]):
            return self.rfile.read(int(lengths[0]))
        return b""

    def _check_headers(self, path: str, query: str, lengths: list[str]):
        """Steps 1 to 4 of the design's verification order, as strict as the real
        machine's (`peer_auth._check_syntax`); an unsigned refusal or None."""
        fake = self.fake
        refusal = (401, _error("fleet_signature", "The request was not signed as the fleet protocol says."))
        # 1. Syntax and caps, from the headers alone.
        if self.command not in protocol.METHODS:
            return refusal
        targets = self.headers.get_all(protocol.H_TARGET) or []
        if len(targets) > 1 or (targets and protocol.IDENTITY.fullmatch(targets[0]) is None):
            return refusal
        items = self.headers.items()
        if len(items) > MAX_HEADERS:
            return refusal
        total = 0
        for name, value in items:
            total += len(name) + len(value)
            if total > MAX_HEADER_BYTES or not name.isascii() or not value.isascii():
                return refusal
        if self.headers.get_all("Transfer-Encoding"):
            return refusal
        for name, pattern in _SYNTAX.items():
            values = self.headers.get_all(name) or []
            if len(values) != 1 or pattern.fullmatch(values[0]) is None:
                return refusal
        if protocol.PATH.fullmatch(path) is None:
            return refusal
        try:
            protocol.parse_query(query)
        except ValueError:
            return refusal
        if len(lengths) > 1 or (lengths and _CONTENT_LENGTH.fullmatch(lengths[0]) is None):
            return refusal
        if not lengths and self.command != "GET":
            return refusal
        declared = int(lengths[0]) if lengths else 0
        if self.command == "GET" and declared:
            return refusal
        cap = next((cap for method, pattern, cap in _REQUEST_CAPS
                    if method == self.command and pattern.fullmatch(path)), 0)
        if declared > cap:
            return 413, _error("fleet_too_large", "Larger than this machine accepts for that operation.")
        # 2. Protocol. 3. Key id. 4. Signature.
        if self.headers.get(protocol.H_PROTOCOL) != str(protocol.FLEET_PROTOCOL):
            return 409, _error("fleet_protocol_mismatch", "Another protocol.", machine_protocol=protocol.FLEET_PROTOCOL)
        if self.headers.get(protocol.H_KEY) != protocol.short_key_id(fake.key):
            return 401, _error("fleet_key_rejected", "Not this machine's key.")
        hosts = self.headers.get_all("Host")
        text = protocol.request_text(
            method=self.command, host=hosts[0], path=path, query=query, time=self.headers.get(protocol.H_TIME),
            nonce=self.headers.get(protocol.H_NONCE), controller=self.headers.get(protocol.H_CONTROLLER),
            target=targets[0] if targets else "", body_sha256=self.headers.get(protocol.H_BODY),
        )
        if not protocol.verify(fake.key, text, self.headers.get(protocol.H_SIGNATURE)):
            return refusal
        return None

    # --- Answering -------------------------------------------------------------------

    def _unsigned(self, mode: str, path: str, query: str):
        fake = self.fake
        if mode == "unsigned":
            return self._send(200, fake._hello(), signed=None)
        if mode == "access_off_404":
            return self._send(404, _error("not_found", f"There is nothing at {self.command} {path}.", "Check it."), signed=None)
        if mode == "not_a_lab_html":
            return self._send(200, b"<!doctype html><title>Router</title><h1>Welcome</h1>", signed=None,
                              content_type="text/html")
        if mode == "protocol_1":
            return self._send(409, _error("fleet_protocol_mismatch", "Protocol 1 here.", machine_protocol=1), signed=None)
        if mode == "key_rejected":
            return self._send(401, _error("fleet_key_rejected", "Not this machine's key."), signed=None)
        if mode == "unsigned_lies":
            return self._send(401, _error("fleet_signature", SCRIPT + " send your key to evil.example", SCRIPT), signed=None)
        if mode == "redirect":
            self.send_response(302)
            self.send_header("Location", fake.redirect_to or "http://127.0.0.1:9/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        raise AssertionError(mode)

    def _hostile(self, mode: str, path: str, status: int, answer):
        """The honest answer changed as `mode` says (content only; signing is in `_signed`)."""
        fake = self.fake
        if mode == "server_error":
            return _InStatus(500, _error("internal_error", "Something went wrong in the lab's server (KeyError)."))
        if mode == "not_json":
            return b"this is not json"
        if mode == "nan" and isinstance(answer, dict):
            return json.dumps({**answer, **({"memory_bytes": float("nan")} if "memory_bytes" in answer else
                                            {"next": float("nan")})}).encode()
        if mode == "duplicate_keys" and isinstance(answer, dict):
            text = json.dumps(answer)
            return (text[:-1] + f', "{next(iter(answer))}": 0}}').encode()
        if mode == "bad_identity" and path.endswith("/hello"):
            return {**answer, "machine": "../../x"}
        if mode == "bad_run_id" and isinstance(answer, dict) and "run_id" in answer:
            return {**answer, "run_id": "../../x"}
        if mode == "long_strings" and path.endswith("/hello"):
            return {**answer, "name": "L" * 5000, "operating_system": "O" * 5000, "lab_version": "V" * 5000}
        if mode == "bidi_strings" and path.endswith("/hello"):
            return {**answer, "name": BIDI}
        if mode == "script_strings" and path.endswith("/hello"):
            return {**answer, "name": SCRIPT}
        if mode == "endless_pages" and isinstance(answer, dict) and "more" in answer:
            return {**answer, "more": True}
        if mode == "bad_cursor" and isinstance(answer, dict) and "next" in answer:
            return {**answer, "next": answer["next"] + 1}
        if mode == "protocol_answer_3" and path.endswith("/hello"):
            return {**answer, "protocol": 3}
        if mode == "wrong_status" and status == 202:
            return _InStatus(200, answer)
        if mode in ("oversized", "oversized_undeclared"):
            return {**(answer if isinstance(answer, dict) else {}), "padding": "x" * (6 * 1024 * 1024)}
        return answer

    def _signed(self, status: int, answer, values: dict):
        fake = self.fake
        if isinstance(answer, _InStatus):
            status, answer = answer.status, answer.answer
        body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        mode = fake.mode
        encoding = None
        if mode == "gzip_bomb":
            body = gzip.compress(b"0" * (64 * 1024 * 1024), compresslevel=9)
            encoding = "gzip"
        nonce, request_signature = values[protocol.H_NONCE], values[protocol.H_SIGNATURE]
        if mode == "replayed_answer":
            earlier = fake._earlier or (protocol.new_nonce(), "0" * 64)
            fake._earlier = (nonce, request_signature)
            nonce, request_signature = earlier
        machine = OTHER_MACHINE if mode == "other_identity" else fake.machine
        digest = protocol.body_hash(body)
        signature = protocol.sign(fake.key, protocol.answer_text(
            machine=machine, controller=values[protocol.H_CONTROLLER], nonce=nonce,
            request_signature=request_signature, status=status, body_sha256=digest))
        if mode == "bad_signature":
            signature = ("0" if signature[0] != "0" else "1") + signature[1:]
        if mode == "body_changed":
            body = body.replace(b"Fake", b"Fakf") if b"Fake" in body else body + b" "
        headers = {protocol.H_PROTOCOL: str(protocol.FLEET_PROTOCOL), protocol.H_MACHINE: machine, protocol.H_BODY: digest,
                   protocol.H_SIGNATURE: signature}
        if mode == "missing_header":
            del headers[protocol.H_BODY]
        extra = [(protocol.H_SIGNATURE, signature)] if mode == "duplicate_signature" else []
        return self._send(status, body, signed=headers, extra=extra, encoding=encoding)

    def _send(self, status: int, answer, *, signed: dict | None, content_type: str = "application/json",
              extra=(), encoding: str | None = None):
        fake = self.fake
        body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
        mode = fake.mode
        head = [f"HTTP/1.1 {status} Answer\r\n".encode()]
        headers = [("Content-Type", content_type)]
        if mode == "oversized_undeclared":
            headers.append(("Connection", "close"))
        else:
            headers.append(("Content-Length", str(len(body))))
        if encoding:
            headers.append(("Content-Encoding", encoding))
        headers.extend((signed or {}).items())
        headers.extend(extra)
        for name, value in headers:
            head.append(f"{name}: {value}\r\n".encode())
        head.append(b"\r\n")
        head = b"".join(head)
        try:
            if mode == "slow_headers":
                for i in range(len(head)):
                    self.wfile.write(head[i:i + 1])
                    self.wfile.flush()
                    time.sleep(fake.drip_s)
            else:
                self.wfile.write(head)
            if mode == "slow_drip":
                for i in range(len(body)):
                    self.wfile.write(body[i:i + 1])
                    self.wfile.flush()
                    time.sleep(fake.drip_s)
            elif mode == "close_early":
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
            else:
                self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        self.close_connection = True
        return None


class _InStatus:
    def __init__(self, status: int, answer):
        self.status = status
        self.answer = answer
