"""The Agents lab's MCP client: it discovers a server's tools and calls them, in process.

A real MCP client sends each request over HTTP. This one builds the same request (the
JSON-RPC body and the 2026-07-28 headers) and hands its bytes to the lab's own MCP
handler, `mcp_server.protocol.handle`, in this process; the reply comes back as the
bytes the handler wrote. So the bytes the run saves are the real request and reply,
and no socket is ever opened: this module imports no network library, and it refuses
to be built on any transport but `InProcess`.

Two sources can be served: the practice records (authored, nobody's runs) and this
lab's own records, only while the person has switched the MCP server on in Settings.
The switch is read on every request, as the `/mcp` route reads it.
"""

import base64
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from modellab.mcp_server.protocol import Reply, handle
from modellab.mcp_server.records import LabRecords, PracticeRecords, Records
from modellab.mcp_server.tools import MODERN

# The most of a reply the client reads; the server's own cap is the same number.
MAX_REPLY_BYTES = 64 * 1024
CAPABILITIES: dict = {}
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"

SWITCHED_OFF = ("The lab's MCP server is switched off, so this lab's records are not served. "
                "Switch it on in Settings to use them.")


# ---- the seam with the `/mcp` endpoint's switch and call log (lab-lsz.7 phase 2) ----

def switch_on(data_dir: Path) -> bool:
    """Whether the person has switched the lab's MCP server on (setting `mcp_server`,
    default off). Read from `<data>/settings.json` every time."""
    from modellab.settings import read_settings

    try:
        return read_settings(Path(data_dir)).get("mcp_server") is True
    except Exception:  # noqa: BLE001 - a setting that cannot be read is the default, off (as the /mcp route reads it)
        return False


def call_log(app) -> Callable[..., None]:
    """The running lab's MCP call log (`mcp_server.calls.record` for ``app``), which lists
    the Agents lab's calls to this lab's records beside other programs' calls to `/mcp`."""
    from modellab.mcp_server import calls

    return lambda **entry: calls.record(app, **entry)


def _switch_refusal() -> Reply:
    body = json.dumps({"jsonrpc": "2.0", "error": {"code": -32600, "message": SWITCHED_OFF}},
                      separators=(",", ":")).encode()
    return Reply(403, {"content-type": "application/json; charset=utf-8", "cache-control": "no-store"}, body)


class InProcess:
    """The only transport: one request's headers and body bytes in, the handler's reply out.

    ``admit`` may refuse a request before the handler sees it (the switch, for this lab's
    records), and ``log`` is told of every exchange, with the keyword arguments of
    `mcp_server.calls.record` after its ``app``. ``handler`` is the lab's MCP handler."""

    def __init__(self, records: Records, *, admit: Callable[[], Reply | None] | None = None,
                 log: Callable[..., None] | None = None, handler=None):
        self.records, self.admit, self.log, self.handler = records, admit, log, handler or handle

    def __call__(self, headers: dict[str, str], body: bytes) -> tuple[Reply, bool]:
        """The reply, and whether it was a refusal made before the handler ran."""
        refusal = self.admit() if self.admit else None
        if refusal is not None:
            return refusal, True
        return self.handler("POST", headers, body, self.records), False


def _name_header(name: str) -> str:
    """`Mcp-Name` as the 2026-07-28 revision writes it: plain when printable ASCII, else base64."""
    if name.isascii() and name.isprintable():
        return name
    return "=?base64?" + base64.b64encode(name.encode("utf-8")).decode("ascii") + "?="


def _read(raw: bytes, status: int, request_id: int) -> tuple[dict | None, dict | None]:
    """The result object of a reply, or what was wrong with it: a JSON-RPC error from the
    server (`protocol`) or a reply the client cannot read (`bad_reply`)."""
    def bad(message):
        return None, {"kind": "bad_reply", "code": None, "message": message}

    if len(raw) > MAX_REPLY_BYTES:
        return bad(f"The reply was {len(raw)} bytes, more than the {MAX_REPLY_BYTES} the client reads.")
    try:
        message = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return bad(f"The reply (HTTP {status}) is not JSON.")
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return bad(f"The reply (HTTP {status}) is not a JSON-RPC reply.")
    error = message.get("error")
    if isinstance(error, dict):
        code = error.get("code") if type(error.get("code")) is int else None
        text = error.get("message") if isinstance(error.get("message"), str) else "The server gave no reason."
        return None, {"kind": "protocol", "code": code, "message": text[:500]}
    if message.get("id") != request_id:
        return bad("The reply answers another request (its id is not the one sent).")
    if not isinstance(message.get("result"), dict):
        return bad("The reply has no result object.")
    return message["result"], None


class McpClient:
    """Lists and calls one MCP server's tools, keeping each exchange's exact bytes."""

    def __init__(self, transport: InProcess):
        if not isinstance(transport, InProcess):
            # This ticket's client never opens a socket: only the in-process transport is accepted.
            raise ValueError("The Agents lab's MCP client works only in process (InProcess); it opens no socket.")
        self.transport = transport
        self._next_id = 0

    @classmethod
    def in_process(cls, source: str, data_dir: Path, *, log: Callable[..., None] | None = None) -> "McpClient":
        """A client for the practice records, or for this lab's records behind the switch.

        ``log`` (`call_log(app)`) is told of each call to this lab's records only: calls to
        the practice records are not calls to the person's MCP server, so its log never lists them."""
        if source == "practice":
            return cls(InProcess(PracticeRecords()))
        if source == "lab":
            return cls(InProcess(LabRecords(data_dir), admit=lambda: None if switch_on(data_dir) else _switch_refusal(),
                                 log=log))
        raise ValueError(f"No MCP source called {source!r}.")

    def list_tools(self) -> dict:
        return self._send("tools/list", {})

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self._send("tools/call", {"name": name, "arguments": arguments}, name=name)

    def _send(self, method: str, params: dict, *, name: str | None = None) -> dict:
        """One exchange: ``{"request", "response", "status", "headers", "result", "error", "ms"}``.

        ``request`` and ``response`` are the body bytes exactly as sent and received;
        ``headers`` are the request's headers (lower-case names)."""
        self._next_id += 1
        request_id = self._next_id
        body = {"jsonrpc": "2.0", "id": request_id, "method": method,
                "params": {**params, "_meta": {META_VERSION: MODERN, META_CAPABILITIES: CAPABILITIES}}}
        request = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {"content-type": "application/json", "accept": "application/json",
                   "mcp-protocol-version": MODERN, "mcp-method": method}
        if name is not None:
            headers["mcp-name"] = _name_header(name)
        started = perf_counter()
        reply, refused = self.transport(headers, request)
        ms = round((perf_counter() - started) * 1000, 2)
        result, error = _read(reply.body, reply.status, request_id)
        exchange = {"request": request, "response": reply.body, "status": reply.status, "headers": headers,
                    "result": result, "error": error, "ms": ms}
        if self.transport.log is not None:
            self.transport.log(
                origin="agents tab", method=method, tool=name,
                arguments=params.get("arguments") if name is not None else None,
                outcome="refused" if refused else ("error" if error else "answered"),
                reason=error["message"] if error else None, status=reply.status, size=len(reply.body),
                ms=round(ms))
        return exchange
