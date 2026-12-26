"""One MCP request answered: the HTTP method, headers and body in, a status, headers
and body out. Pure: no network, no clock, no state kept between requests, and it never
raises. The `/mcp` route wraps it after its admission checks; the Agents lab calls it in
process. Its structure follows Outpost's endpoint (`apps/server/src/modules/tools/mcp.ts`).

Two revisions are answered, as a "dual-era" server answers them: a request whose
`_meta` names a version (or whose `MCP-Protocol-Version` header says 2026-07-28) is
served as 2026-07-28, stateless, with its headers checked against its body; anything
else, `initialize` included, as 2025-11-25. No session is made in either.
"""

import base64
import binascii
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from modellab.mcp_server.records import Records
from modellab.mcp_server.tools import DEFINITIONS, INSTRUCTIONS, LEGACY, MODERN, NAMES, SERVER_INFO, VERSIONS

MAX_BODY_BYTES = 16 * 1024
MAX_REPLY_BYTES = 64 * 1024

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
UNSUPPORTED_VERSION = -32022

META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER = "io.modelcontextprotocol/serverInfo"

_JSON = "application/json; charset=utf-8"
_BASE64_NAME = re.compile(r"=\?base64\?([A-Za-z0-9+/]*={0,2})\?=")


@dataclass
class Reply:
    """What to send back: an HTTP status, headers (lower-case names) and the body."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""


class _RpcError(Exception):
    def __init__(self, status: int, id, code: int, message: str, data=None):
        super().__init__(message)
        self.status, self.id, self.code, self.message, self.data = status, id, code, message, data


def _clean(text: str, most: int = 80) -> str:
    """Caller text quoted in a message: cut short, without control characters."""
    return "".join(c for c in str(text)[:most] if c.isprintable())


def _reply(status: int, payload: dict | None = None, **headers: str) -> Reply:
    body = b""
    if payload is not None:
        try:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        except UnicodeEncodeError:
            # A caller's id can hold a lone surrogate, which UTF-8 cannot write: escape it.
            body = json.dumps(payload, separators=(",", ":")).encode()
    base = {"cache-control": "no-store"}
    if payload is not None:
        base["content-type"] = _JSON
    return Reply(status, {**base, **headers}, body)


def _error_reply(error: _RpcError) -> Reply:
    detail = {"code": error.code, "message": error.message, **({} if error.data is None else {"data": error.data})}
    return _reply(error.status, {"jsonrpc": "2.0", "id": error.id, "error": detail})


def _refusal(status: int, code: int, message: str, **headers: str) -> Reply:
    """A refusal of the whole request, before any message in it is read: no id."""
    return _reply(status, {"jsonrpc": "2.0", "error": {"code": code, "message": message}}, **headers)


def _tool_error(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _check_arguments(tool: dict, arguments: dict) -> str | None:
    """Why `arguments` do not fit the tool's input schema, or None when they do."""
    schema = tool["inputSchema"]
    for key in arguments:
        if key not in schema["properties"]:
            return f"{tool['name']} does not take {_clean(key, 40)}."
    for key in schema.get("required", []):
        if key not in arguments:
            return f"{tool['name']} needs {key}."
        if not isinstance(arguments[key], str):
            return f"{key} must be a string."
    return None


def call_tool(name: str, arguments: dict, records: Records) -> dict:
    """The MCP result of one tool call: structured content and the same JSON as text, or
    a tool execution error (`isError`) saying why in plain words. Never raises for a
    known tool; what a source raises is not quoted (it can hold paths)."""
    tool = next((tool for tool in DEFINITIONS if tool["name"] == name), None)
    if tool is None:
        return _tool_error("There is no tool of that name. Use tools/list to see the tools.")
    if not isinstance(arguments, dict):
        return _tool_error("The arguments must be an object.")
    if problem := _check_arguments(tool, arguments):
        return _tool_error(problem)
    try:
        if name == "list_runs":
            structured = {"runs": records.runs()}
        elif name == "list_datasets":
            structured = {"datasets": records.datasets()}
        elif name == "get_run":
            structured = records.run(arguments["run_id"])
            if structured is None:
                return _tool_error("No run has that id, or it could not be read. Use list_runs to see the ids.")
        else:
            structured = records.dataset(arguments["dataset_id"])
            if structured is None:
                return _tool_error("No dataset has that id, or it could not be read. Use list_datasets to see the ids.")
    except Exception:  # noqa: BLE001 - any failure of a source is one fixed answer
        return _tool_error("The lab could not read its records just now. Try again.")
    text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    return {"content": [{"type": "text", "text": text}], "structuredContent": structured, "isError": False}


def _call(id, params: dict, records: Records) -> dict:
    name = params.get("name")
    if not isinstance(name, str) or not name:
        raise _RpcError(200, id, INVALID_PARAMS, "tools/call needs the name of a tool.")
    arguments = params.get("arguments")
    if arguments is not None and not isinstance(arguments, dict):
        raise _RpcError(200, id, INVALID_PARAMS, "The arguments of tools/call must be an object.")
    if name not in NAMES:
        raise _RpcError(200, id, INVALID_PARAMS, f"Unknown tool: {_clean(name)}")
    return call_tool(name, arguments or {}, records)


def _server(records: Records) -> tuple[dict, str]:
    """The server info and instructions to send: the source's own (the practice records
    name themselves as practice), otherwise the lab's."""
    return getattr(records, "SERVER_INFO", SERVER_INFO), getattr(records, "INSTRUCTIONS", INSTRUCTIONS)


def _answer(id, method: str, params: dict, era: str, records: Records) -> dict:
    """The result of one request with an id; raises `_RpcError` for an error answer."""
    if method == "ping":
        return {}
    if method == "server/discover":
        return {"supportedVersions": list(VERSIONS), "capabilities": {"tools": {}}, "instructions": _server(records)[1]}
    if method == "tools/list":
        return {"tools": DEFINITIONS}
    if method == "tools/call":
        return _call(id, params, records)
    raise _RpcError(404 if era == "modern" else 200, id, METHOD_NOT_FOUND, f"Method not found: {_clean(method)}")


def _initialize(id, params: dict, records: Records) -> dict:
    asked = params.get("protocolVersion")
    if not isinstance(asked, str):
        raise _RpcError(200, id, INVALID_PARAMS, "initialize needs a protocolVersion.")
    # The same version when it is one answered by initialize, otherwise the newest of those.
    info, instructions = _server(records)
    return {"protocolVersion": asked if asked in LEGACY else LEGACY[0], "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": info, "instructions": instructions}


def _decode_name(value: str) -> str | None:
    """`Mcp-Name` may carry a name as `=?base64?...?=`; the name, or None when that is not valid."""
    match = _BASE64_NAME.fullmatch(value)
    if not match:
        return None if value.startswith("=?base64?") and value.endswith("?=") else value
    try:
        return base64.b64decode(match[1], validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None


def _header_mismatch(headers: Mapping[str, str], version: str, method: str, params: dict) -> str | None:
    """Why the request's headers do not match its body, or None when they do."""
    given = headers.get("mcp-protocol-version")
    if given is None:
        return "Header mismatch: the MCP-Protocol-Version header is missing."
    if given != version:
        return f"Header mismatch: MCP-Protocol-Version header value '{_clean(given, 40)}' does not match body value '{_clean(version, 40)}'"
    named = headers.get("mcp-method")
    if named is None:
        return "Header mismatch: the Mcp-Method header is missing."
    if named != method:
        return f"Header mismatch: Mcp-Method header value '{_clean(named)}' does not match body value '{_clean(method)}'"
    if method == "tools/call":
        name_header = headers.get("mcp-name")
        if name_header is None:
            return "Header mismatch: the Mcp-Name header is missing."
        name = _decode_name(name_header)
        if name is None:
            return "Header mismatch: the Mcp-Name header is not valid base64."
        if name != params.get("name"):
            return f"Header mismatch: Mcp-Name header value '{_clean(name)}' does not match body value '{_clean(params.get('name'))}'"
    return None


def _respond(headers: Mapping[str, str], body: bytes, records: Records) -> Reply:
    if len(body) > MAX_BODY_BYTES:
        return _refusal(413, INVALID_REQUEST, f"The request is larger than {MAX_BODY_BYTES // 1024} KiB.")
    try:
        message = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _RpcError(400, None, PARSE_ERROR, "The body is not valid JSON.") from None
    if isinstance(message, list):
        raise _RpcError(400, None, INVALID_REQUEST, "Send one JSON-RPC message per request; batches are not accepted.")
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        raise _RpcError(400, None, INVALID_REQUEST, "The body is not a JSON-RPC 2.0 message.")
    has_id = "id" in message
    raw_id = message.get("id")
    id = raw_id if isinstance(raw_id, str) or (type(raw_id) in (int, float) and raw_id == raw_id
                                                 and abs(raw_id) != float("inf")) else None
    method = message.get("method")
    if not isinstance(method, str):
        # A response from the client, to a request this server never sends: accepted and ignored.
        if has_id and ("result" in message or "error" in message):
            return _reply(202)
        raise _RpcError(400, id, INVALID_REQUEST, "The message has no method.")
    if not has_id:
        return _reply(202)  # a notification: nothing to answer
    if id is None:
        raise _RpcError(400, None, INVALID_REQUEST, "The id must be a string or a number.")
    params = message.get("params", {})
    if not isinstance(params, dict):
        raise _RpcError(400, id, INVALID_REQUEST, "params must be an object.")

    if method == "initialize":
        return _done(id, _initialize(id, params, records), {})
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else None
    header_version = headers.get("mcp-protocol-version")
    if not ((meta is not None and META_VERSION in meta) or header_version == MODERN):
        # An earlier revision. Its header, when sent, must name one answered here; a
        # request without it is taken as the earliest, which had no such header.
        if header_version is not None and header_version not in LEGACY:
            raise _RpcError(400, id, INVALID_REQUEST,
                            f"MCP-Protocol-Version {_clean(header_version, 40)} is not one this server speaks.",
                            {"supported": list(VERSIONS), "requested": _clean(header_version, 40)})
        return _done(id, _answer(id, method, params, "legacy", records), {})
    version = meta.get(META_VERSION) if meta is not None else None
    if not isinstance(version, str) or not isinstance(meta.get(META_CAPABILITIES), dict):
        raise _RpcError(400, id, INVALID_PARAMS, f'Every request must carry _meta["{META_VERSION}"] and '
                                                 f'_meta["{META_CAPABILITIES}"], or open with initialize.')
    if mismatch := _header_mismatch(headers, version, method, params):
        raise _RpcError(400, id, HEADER_MISMATCH, mismatch)
    if version != MODERN:
        raise _RpcError(400, id, UNSUPPORTED_VERSION, "Unsupported protocol version",
                        {"supported": list(VERSIONS), "requested": _clean(version, 40)})
    modern_fields = {"resultType": "complete", "_meta": {META_SERVER: _server(records)[0]}}
    return _done(id, _answer(id, method, params, "modern", records), modern_fields)


def _done(id, result: dict, extra: dict) -> Reply:
    reply = _reply(200, {"jsonrpc": "2.0", "id": id, "result": {**extra, **result}})
    if len(reply.body) > MAX_REPLY_BYTES and "isError" in result:
        too_big = _tool_error(f"The answer is larger than {MAX_REPLY_BYTES} bytes, so it was not sent.")
        reply = _reply(200, {"jsonrpc": "2.0", "id": id, "result": {**extra, **too_big}})
    return reply


# [excerpt: mcp_handle]
def handle(method: str, headers: Mapping[str, str], body: bytes, records: Records) -> Reply:
    """Answer one MCP request. Only POST is answered; every error is a JSON-RPC error with
    the HTTP status the revision asks for, and nothing raised escapes."""
    if method.upper() != "POST":
        # No stream to open and no session to end: 2026-07-28 says 405.
        return _refusal(405, INVALID_REQUEST, "Only POST is answered here.", allow="POST")
    lowered = {str(name).lower(): str(value) for name, value in headers.items()}
    try:
        return _respond(lowered, body, records)
    except _RpcError as error:
        return _error_reply(error)
    except Exception:  # noqa: BLE001 - the handler never raises; the reason may hold a path
        return _refusal(500, INTERNAL_ERROR, "Something went wrong in the lab's MCP server.")
# [/excerpt]
