"""The MCP protocol handler (`mcp_server/protocol.py`) against authored envelopes, in both
revisions it answers: 2026-07-28 (stateless, `_meta`, mirrored headers) and 2025-11-25
(opened with `initialize`, no session)."""

import base64
import json

import pytest

from modellab.mcp_server import protocol, tools
from modellab.mcp_server.protocol import MAX_BODY_BYTES, handle
from modellab.mcp_server.records import PracticeRecords

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}
_next_id = iter(range(1, 10**6))


def modern(method, params=None, name=None, header_version="2026-07-28", id=None):
    """Headers and body of a 2026-07-28 request."""
    body = {"jsonrpc": "2.0", "id": next(_next_id) if id is None else id, "method": method,
            "params": {**(params or {}), "_meta": META}}
    headers = {"Content-Type": "application/json", "MCP-Protocol-Version": header_version, "Mcp-Method": method}
    if name is not None:
        headers["Mcp-Name"] = name
    return headers, json.dumps(body).encode()


def legacy(method, params=None, header_version="2025-11-25"):
    """Headers and body of an earlier-revision request (no `_meta`)."""
    body = {"jsonrpc": "2.0", "id": next(_next_id), "method": method, **({"params": params} if params else {})}
    headers = {"Content-Type": "application/json"}
    if header_version is not None:
        headers["MCP-Protocol-Version"] = header_version
    return headers, json.dumps(body).encode()


def raw(body: bytes):
    return {"Content-Type": "application/json"}, body


def reply_of(request):
    return handle("POST", *request, PracticeRecords())


def call(request) -> dict:
    return json.loads(reply_of(request).body)


def status_code(request) -> tuple[int, int]:
    reply = reply_of(request)
    return reply.status, json.loads(reply.body)["error"]["code"]


def test_tools_list_modern():
    reply = handle("POST", *modern("tools/list"), PracticeRecords())
    body = json.loads(reply.body)
    assert reply.status == 200 and reply.headers["content-type"].startswith("application/json")
    assert body["result"]["resultType"] == "complete"
    assert body["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "model-lab"
    assert [t["name"] for t in body["result"]["tools"]] == ["list_runs", "get_run", "list_datasets", "get_dataset"]
    for tool in body["result"]["tools"]:
        assert set(tool) == {"name", "title", "description", "inputSchema", "outputSchema", "annotations"}
        assert tool["annotations"]["readOnlyHint"] is True and tool["annotations"]["destructiveHint"] is False
        assert tool["outputSchema"]["type"] == "object" and tool["inputSchema"]["type"] == "object"


def test_tools_call_gives_structured_content_and_the_same_json_as_text():
    body = call(modern("tools/call", {"name": "get_dataset", "arguments": {"dataset_id": "ds-recipes"}},
                       name="get_dataset"))
    result = body["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    assert result["structuredContent"]["train_chars"] == 30900


def _conforms(value, schema, where="") -> list[str]:
    """Where `value` breaks `schema`, for the parts of JSON Schema the tools use."""
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else kinds or []
    checks = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
              "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: type(v) is int, "number": lambda v: type(v) in (int, float),
              "null": lambda v: v is None}
    if kinds and not any(checks[k](value) for k in kinds):
        return [f"{where}: {value!r} is not {kinds}"]
    problems = []
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        problems += [f"{where}.{key}: missing" for key in schema.get("required", []) if key not in value]
        if schema.get("additionalProperties") is False:
            problems += [f"{where}.{key}: not allowed" for key in value if key not in properties]
        for key, item in value.items():
            if key in properties:
                problems += _conforms(item, properties[key], f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            problems += _conforms(item, schema["items"], f"{where}[{index}]")
    return problems


@pytest.mark.parametrize("name, arguments", [
    ("list_runs", {}), ("list_datasets", {}),
    *[("get_run", {"run_id": i}) for i in ("run-a", "run-b", "run-c", "run-d", "run-e")],
    *[("get_dataset", {"dataset_id": i}) for i in ("ds-garden", "ds-recipes", "ds-diary")],
])
def test_every_answer_conforms_to_its_output_schema(name, arguments):
    schema = next(tool["outputSchema"] for tool in tools.DEFINITIONS if tool["name"] == name)
    result = protocol.call_tool(name, arguments, PracticeRecords())
    assert result["isError"] is False
    assert _conforms(result["structuredContent"], schema) == []


def test_errors():
    assert status_code(modern("tools/list", header_version="2025-11-25")) == (400, -32020)  # header mismatch
    assert status_code(modern("nope/nope")) == (404, -32601)
    assert status_code(raw(b"not json")) == (400, -32700)
    assert status_code(raw(b"[]")) == (400, -32600)  # batch
    assert status_code(modern("tools/call", {"name": "drop_tables", "arguments": {}}, name="drop_tables")) == (200, -32602)
    unknown_id = call(modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-z"}}, name="get_run"))
    assert unknown_id["result"]["isError"] is True  # tool execution error
    assert "structuredContent" not in unknown_id["result"]
    assert handle("GET", {}, b"", PracticeRecords()).status == 405


@pytest.mark.parametrize("method", ["GET", "PUT", "PATCH", "DELETE"])
def test_only_post_is_answered(method):
    reply = handle(method, {}, b"", PracticeRecords())
    assert reply.status == 405 and reply.headers["allow"] == "POST"
    assert json.loads(reply.body)["error"]["code"] == -32600


def test_legacy_initialize_is_stateless():
    reply = handle("POST", *legacy("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                                  "clientInfo": {"name": "t", "version": "1"}}), PracticeRecords())
    result = json.loads(reply.body)["result"]
    assert result["protocolVersion"] == "2025-11-25" and result["serverInfo"]["name"] == "model-lab"
    assert result["capabilities"] == {"tools": {"listChanged": False}} and result["instructions"]
    assert "mcp-session-id" not in {k.lower() for k in reply.headers}
    assert call(legacy("tools/list"))["result"]["tools"]
    assert "resultType" not in call(legacy("tools/list"))["result"]


def test_legacy_initialize_with_an_unknown_version_is_offered_the_one_answered():
    body = call(legacy("initialize", {"protocolVersion": "2024-01-01", "capabilities": {}}))
    assert body["result"]["protocolVersion"] == "2025-11-25"
    assert status_code(legacy("initialize", {"capabilities": {}})) == (200, -32602)


def test_legacy_calls_and_an_unknown_legacy_header():
    body = call(legacy("tools/call", {"name": "list_datasets", "arguments": {}}))
    assert [d["id"] for d in body["result"]["structuredContent"]["datasets"]] == ["ds-diary", "ds-recipes", "ds-garden"]
    assert call(legacy("tools/list", header_version=None))["result"]["tools"]  # no header: the earliest revision
    reply = reply_of(legacy("tools/list", header_version="2030-01-01"))
    error = json.loads(reply.body)["error"]
    assert reply.status == 400 and error["code"] == -32600 and error["data"]["supported"] == ["2026-07-28", "2025-11-25"]
    assert reply_of(legacy("nope/nope")).status == 200


def test_a_notification_or_a_response_is_accepted_without_an_answer():
    notification = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode()
    reply = reply_of(raw(notification))
    assert reply.status == 202 and reply.body == b""
    response = json.dumps({"jsonrpc": "2.0", "id": 4, "result": {}}).encode()
    assert reply_of(raw(response)).status == 202


@pytest.mark.parametrize("body", [
    b'{"jsonrpc": "1.0", "id": 1, "method": "ping"}', b'"text"', b'{"id": 1, "method": "ping"}',
    b'{"jsonrpc": "2.0", "id": null, "method": "ping"}', b'{"jsonrpc": "2.0", "id": {}, "method": "ping"}',
    b'{"jsonrpc": "2.0", "id": 1}', b'{"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}',
])
def test_messages_that_are_not_single_json_rpc_requests(body):
    assert status_code(raw(body)) == (400, -32600)


def test_ping_and_discover():
    assert call(modern("ping"))["result"]["resultType"] == "complete"
    discovered = call(modern("server/discover"))["result"]
    assert discovered["supportedVersions"] == ["2026-07-28", "2025-11-25"]
    assert discovered["capabilities"] == {"tools": {}} and discovered["instructions"] == tools.INSTRUCTIONS


def test_arguments_that_are_not_an_object_or_no_tool_name():
    assert status_code(modern("tools/call", {"name": "get_run", "arguments": [1]}, name="get_run")) == (200, -32602)
    assert status_code(modern("tools/call", {"name": "", "arguments": {}}, name="")) == (200, -32602)
    body = call(modern("tools/call", {"name": "list_runs"}, name="list_runs"))  # no arguments at all
    assert body["result"]["isError"] is False and len(body["result"]["structuredContent"]["runs"]) == 5


@pytest.mark.parametrize("name, arguments, words", [
    ("get_run", {}, "needs run_id"),
    ("get_run", {"run_id": 7}, "run_id must be a string"),
    ("get_run", {"run_id": "run-a", "colour": "red"}, "does not take colour"),
    ("list_runs", {"limit": 3}, "does not take limit"),
    ("get_dataset", {"dataset_id": "ds-nope"}, "No dataset has that id"),
    ("get_run", {"run_id": "Robert'); DROP"}, "No run has that id"),
])
def test_wrong_arguments_are_a_tool_execution_error_with_the_reason(name, arguments, words):
    body = call(modern("tools/call", {"name": name, "arguments": arguments}, name=name))
    assert body["result"]["isError"] is True
    assert words in body["result"]["content"][0]["text"]


def test_an_unsupported_meta_version():
    headers, body = modern("tools/list", header_version="2099-01-01")
    message = json.loads(body)
    message["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = "2099-01-01"
    reply = reply_of((headers, json.dumps(message).encode()))
    error = json.loads(reply.body)["error"]
    assert reply.status == 400 and error["code"] == -32022
    assert error["data"]["supported"] == ["2026-07-28", "2025-11-25"]


def test_modern_requests_need_their_meta_and_headers():
    headers, body = modern("tools/list")
    message = json.loads(body)
    del message["params"]["_meta"]["io.modelcontextprotocol/clientCapabilities"]
    assert status_code((headers, json.dumps(message).encode())) == (400, -32602)
    without_method = {k: v for k, v in headers.items() if k != "Mcp-Method"}
    assert status_code((without_method, body)) == (400, -32020)
    wrong_method = {**headers, "Mcp-Method": "tools/call"}
    assert status_code((wrong_method, body)) == (400, -32020)
    request = modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-a"}})  # no Mcp-Name
    assert status_code(request) == (400, -32020)
    request = modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-a"}}, name="list_runs")
    assert status_code(request) == (400, -32020)


def test_headers_are_read_without_regard_to_case():
    headers, body = modern("tools/list")
    assert call(({k.lower(): v for k, v in headers.items()}, body))["result"]["tools"]
    assert call(({k.upper(): v for k, v in headers.items()}, body))["result"]["tools"]


def test_mcp_name_in_the_base64_form_is_decoded():
    encoded = "=?base64?" + base64.b64encode(b"get_run").decode() + "?="
    body = call(modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-a"}}, name=encoded))
    assert body["result"]["isError"] is False
    bad = modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-a"}}, name="=?base64?***?=")
    assert status_code(bad) == (400, -32020)


@pytest.mark.parametrize("request_", [
    modern("tools/list"), legacy("tools/list"), raw(b"not json"), raw(b"[]"),
    raw(b'{"jsonrpc": "2.0", "method": "notifications/initialized"}'),
])
def test_every_reply_says_no_store(request_):
    assert reply_of(request_).headers["cache-control"] == "no-store"
    assert handle("GET", {}, b"", PracticeRecords()).headers["cache-control"] == "no-store"


def test_a_reply_over_the_size_limit_is_a_tool_execution_error(monkeypatch):
    monkeypatch.setattr(protocol, "MAX_REPLY_BYTES", 600)
    reply = reply_of(modern("tools/call", {"name": "get_run", "arguments": {"run_id": "run-a"}}, name="get_run"))
    result = json.loads(reply.body)["result"]
    assert result["isError"] is True and "larger than 600 bytes" in result["content"][0]["text"]
    assert len(reply.body) <= 600


def test_a_body_over_the_limit_is_refused_unread():
    reply = reply_of(raw(b" " * (MAX_BODY_BYTES + 1)))
    assert reply.status == 413 and json.loads(reply.body)["error"]["code"] == -32600


def test_a_failing_source_is_an_internal_error_with_a_fixed_message():
    class Broken:
        def runs(self):
            raise OSError("/Users/someone/secret/path")

        run = datasets = dataset = runs

    reply = handle("POST", *modern("tools/call", {"name": "list_runs", "arguments": {}}, name="list_runs"), Broken())
    assert reply.status == 200 and "secret" not in reply.body.decode()
    assert json.loads(reply.body)["result"]["isError"] is True


def test_handle_never_raises(monkeypatch):
    def explode(*_):
        raise RuntimeError("/private/path")

    monkeypatch.setattr(protocol, "_answer", explode)
    reply = reply_of(modern("tools/list"))
    assert reply.status == 500 and json.loads(reply.body)["error"]["code"] == -32603
    assert "private" not in reply.body.decode()


def test_text_in_messages_is_cut_and_has_no_control_characters():
    reply = reply_of(modern("nope\x07" + "x" * 500))
    message = json.loads(reply.body)["error"]["message"]
    assert "\x07" not in message and len(message) < 200
