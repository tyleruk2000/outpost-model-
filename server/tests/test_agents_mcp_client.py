"""The Agents lab's MCP client (lab-lsz.7 phase 4): in process only, real bytes both ways."""

import ast
import json
import socket

import httpx
import pytest

from modellab.agents import mcp_client
from modellab.agents.mcp_client import InProcess, McpClient
from modellab.mcp_server import protocol, tools
from modellab.mcp_server.protocol import Reply, handle
from modellab.mcp_server.records import PracticeRecords
from modellab.paths import PACKAGE

NETWORK_MODULES = {"socket", "httpx", "urllib", "requests", "http", "ssl", "asyncio", "urllib3", "aiohttp"}


def practice() -> McpClient:
    return McpClient(InProcess(PracticeRecords()))


@pytest.mark.parametrize("transport", [httpx.HTTPTransport(), httpx.MockTransport(lambda r: httpx.Response(200)),
                                       lambda headers, body: Reply(200), None, PracticeRecords()])
def test_the_client_refuses_any_transport_but_the_in_process_one(transport):
    with pytest.raises(ValueError, match="in process"):
        McpClient(transport)


@pytest.mark.parametrize("module", ["mcp_client.py", "mcp_tools.py", "mcp_runs.py"])
def test_the_client_side_modules_import_no_network_library(module):
    tree = ast.parse((PACKAGE / "agents" / module).read_text(encoding="utf-8"))
    named = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            named |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            named.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            pytest.fail(f"{module} imports by name")
    assert not named & NETWORK_MODULES, named & NETWORK_MODULES


def test_listing_and_calling_open_no_socket(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the MCP client opened a socket")
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    client = practice()
    assert client.list_tools()["result"]["tools"]
    assert client.call_tool("get_run", {"run_id": "run-a"})["result"]["isError"] is False


def test_tools_list_sends_real_request_bytes_and_keeps_the_reply_bytes_exactly():
    exchange = practice().list_tools()
    sent = json.loads(exchange["request"])
    assert sent["jsonrpc"] == "2.0" and sent["method"] == "tools/list" and isinstance(sent["id"], int)
    assert sent["params"]["_meta"] == {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                                       "io.modelcontextprotocol/clientCapabilities": {}}
    assert exchange["headers"]["mcp-method"] == "tools/list" and exchange["headers"]["mcp-protocol-version"] == "2026-07-28"
    # The same request answered by the handler directly gives the same bytes the client kept.
    again = handle("POST", exchange["headers"], exchange["request"], PracticeRecords())
    assert exchange["response"] == again.body and exchange["status"] == 200
    assert exchange["result"]["tools"] == tools.DEFINITIONS and exchange["error"] is None
    assert exchange["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "model-lab-practice"


def test_tools_call_names_the_tool_in_its_headers_and_returns_the_result_as_sent():
    exchange = practice().call_tool("list_datasets", {})
    sent = json.loads(exchange["request"])
    assert sent["method"] == "tools/call" and sent["params"]["name"] == "list_datasets" and sent["params"]["arguments"] == {}
    assert exchange["headers"]["mcp-name"] == "list_datasets"
    result = exchange["result"]
    assert result["isError"] is False and result["content"][0]["text"] == json.dumps(
        result["structuredContent"], ensure_ascii=False, separators=(",", ":"))
    assert list(result["structuredContent"]) == ["datasets"]  # the wrapped list, as received


def test_each_request_gets_its_own_id():
    client = practice()
    ids = [json.loads(client.list_tools()["request"])["id"], json.loads(client.call_tool("list_runs", {})["request"])["id"]]
    assert ids == [1, 2]


def test_a_name_outside_plain_ascii_is_sent_in_the_base64_form():
    exchange = practice().call_tool("liste_é", {})
    assert exchange["headers"]["mcp-name"].startswith("=?base64?")
    assert exchange["error"]["kind"] == "protocol" and exchange["error"]["code"] == protocol.INVALID_PARAMS


def test_a_refusal_before_the_handler_is_a_protocol_error_with_the_servers_words():
    def switched_off():
        return Reply(403, {"content-type": "application/json"},
                     b'{"jsonrpc":"2.0","error":{"code":-32600,"message":"The MCP server is switched off."}}')
    exchange = McpClient(InProcess(PracticeRecords(), admit=switched_off)).list_tools()
    assert exchange["status"] == 403 and exchange["result"] is None
    assert exchange["error"] == {"kind": "protocol", "code": -32600, "message": "The MCP server is switched off."}


@pytest.mark.parametrize("body, words", [
    (b"not json", "not JSON"),
    (b'{"jsonrpc":"2.0","id":99,"result":{}}', "another request"),
    (b'{"jsonrpc":"2.0","id":1,"result":[]}', "no result object"),
    (b'{"jsonrpc":"2.0","id":1}', "no result object"),
    (b"[]", "not a JSON-RPC reply"),
    (b'{"jsonrpc":"2.0","id":1,"result":{"pad":"' + b"x" * mcp_client.MAX_REPLY_BYTES + b'"}}', "65536"),
])
def test_a_malformed_or_oversize_reply_is_a_bad_reply(body, words):
    exchange = McpClient(InProcess(PracticeRecords(), handler=lambda *a: Reply(200, {}, body))).list_tools()
    assert exchange["result"] is None and exchange["error"]["kind"] == "bad_reply"
    assert words in exchange["error"]["message"] and exchange["response"] == body


def test_every_exchange_is_offered_to_the_log():
    seen = []
    # The log is told with `mcp_server.calls.record`'s keyword arguments (after its app).
    client = McpClient(InProcess(PracticeRecords(), log=lambda **entry: seen.append(entry)))
    client.list_tools()
    client.call_tool("get_run", {"run_id": "run-b"})
    assert [(c["origin"], c["method"], c["tool"], c["outcome"], c["status"]) for c in seen] == [
        ("agents tab", "tools/list", None, "answered", 200), ("agents tab", "tools/call", "get_run", "answered", 200)]
    assert seen[1]["arguments"] == {"run_id": "run-b"} and seen[1]["size"] > 0 and type(seen[1]["ms"]) is int


def test_only_calls_to_this_labs_records_are_offered_to_the_log(tmp_path):
    seen = []
    McpClient.in_process("practice", tmp_path, log=lambda **entry: seen.append(entry)).list_tools()
    assert seen == []
    McpClient.in_process("lab", tmp_path, log=lambda **entry: seen.append(entry)).list_tools()
    assert [(c["method"], c["outcome"], c["status"]) for c in seen] == [("tools/list", "refused", 403)]  # switched off
