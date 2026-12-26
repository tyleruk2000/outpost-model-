"""An MCP server's tools as a backend of the agent runner, with the host's checks kept.

The run first asks the server for its tools (`tools/list`). Each listed entry becomes
an entry of Ollama's ``tools`` field (`ollama_tool`): its `inputSchema` is sent as
`parameters`; its `title`, `annotations` and `outputSchema` are not sent. When the
model asks for a tool, the host checks the request before anything is sent to the
server, as it checks the garden tools: the name must be one the server listed in this
run, and the arguments must fit that tool's listed `inputSchema` (strictly: no field it
does not name, every field it needs, each of the type it says). Only then is
`tools/call` sent. What goes back to the model is the text content the server sent,
exactly, up to `MAX_RESULT_CHARS` characters (past that, its start and a note saying
so); a refusal or an error is sent back in words, as the garden host does.

Every exchange's exact request and reply bytes are saved with the run (``store.save_mcp``),
with their sizes and SHA-256 in the record, and each tool step names its exchange.
"""

import json

from . import store
from .mcp_client import MAX_REPLY_BYTES
from .runner import END_REASONS, Ended

# The most of one tool result's text the host sends to the model. The design caps a reply
# at 64 KiB and says nothing of the model's side; a whole 64 KiB result would fill a small
# model's context window many times over. 16,000 characters keeps whole a 50-run
# `list_runs` answer of this lab's records (9,410 characters, measured on 26 December 2026
# with 32-character run ids; a test keeps it under the cap) and a 100-evaluation `get_run`
# (6,320). When the cap bites, the step records it (``capped``)
# and the model is told in words that the rest was not sent.
MAX_RESULT_CHARS = 16_000

# JSON Schema types a listed argument may have, and the Python values each accepts.
_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: type(v) is int,
    "number": lambda v: type(v) in (int, float),
    "boolean": lambda v: type(v) is bool,
    "null": lambda v: v is None,
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def ollama_tool(entry: dict) -> dict:
    """One `tools/list` entry as the entry of Ollama's ``tools`` field the tool loop sends:
    name, description and `inputSchema` (as `parameters`). `title`, `annotations` and
    `outputSchema` are dropped: Ollama's tools field has no place for them."""
    return {"type": "function", "function": {"name": entry["name"], "description": entry.get("description") or "",
                                             "parameters": entry["inputSchema"]}}


def check_arguments(tool: dict, arguments) -> str | None:
    """Why ``arguments`` do not fit the listed tool's `inputSchema`, or None when they do."""
    name, schema = tool["name"], tool["inputSchema"]
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = [k for k in schema.get("required") or [] if isinstance(k, str)]
    if not isinstance(arguments, dict):
        return f"{name} takes its arguments as an object."
    takes = (f"{name} takes no arguments." if not properties else
             f"{name} takes these arguments: {', '.join(properties)}" +
             (f" ({', '.join(required)} needed)." if required else "."))
    if any(key not in properties for key in arguments) or any(key not in arguments for key in required):
        return takes
    for key, value in arguments.items():
        rule = properties[key] if isinstance(properties[key], dict) else {}
        kinds = rule.get("type")
        kinds = [kinds] if isinstance(kinds, str) else kinds if isinstance(kinds, list) else None
        if kinds is not None and not any(_TYPES.get(kind, lambda v: False)(value) for kind in kinds):
            return f"{key} must be {' or '.join(kinds)}."
        if isinstance(rule.get("enum"), list) and value not in rule["enum"]:
            return f"{value!r} is not one of the allowed values for {key}."
    return None


def _text(result: dict) -> str | None:
    """The text content of a tool result, joined; None when the result has none."""
    content = result.get("content")
    if not isinstance(content, list):
        return None
    texts = [item["text"] for item in content if isinstance(item, dict) and item.get("type") == "text"
             and isinstance(item.get("text"), str)]
    return "\n".join(texts) if texts else None


def _host_says(text: str) -> str:
    """A message the host writes for the model, in the garden host's shape."""
    return json.dumps({"ok": False, "error": text}, ensure_ascii=False)


class McpTools:
    """The tools one MCP server listed in this run, checked by the host and called through ``client``."""

    def __init__(self, client, run):
        self.client, self.agent_run = client, run
        self.listed: dict[str, dict] = {}

    def _keep(self, exchange: dict, method: str, tool: str | None) -> int:
        """Save one exchange's bytes and its entry in the record; returns its number."""
        run = self.agent_run
        with run.lock:
            exchanges = run.record["mcp"]["exchanges"]
            number = len(exchanges) + 1
            store.save_mcp(run.data_dir, run.record["id"], number, exchange["request"], exchange["response"])
            exchanges.append({
                "n": number, "method": method, "tool": tool, "at_ms": run.clock(), "ms": exchange["ms"],
                "status": exchange["status"], "headers": exchange["headers"],
                "request_bytes": len(exchange["request"]), "request_sha256": store.sha256(exchange["request"]),
                "response_bytes": len(exchange["response"]), "response_sha256": store.sha256(exchange["response"]),
                "error": exchange["error"],
                "is_error": exchange["result"].get("isError") is True if exchange["result"] is not None else None,
            })
        run.save()
        return number

    def discover(self) -> None:
        """Ask the server for its tools (exchange 1). A run whose server lists none ends here."""
        exchange = self.client.list_tools()
        self._keep(exchange, "tools/list", None)
        result, error = exchange["result"], exchange["error"]
        tools = result.get("tools") if result is not None else None
        entries = [t for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)
                   and isinstance(t.get("inputSchema"), dict)] if isinstance(tools, list) else []
        if error is not None or not entries or len(entries) != len(tools):
            why = error["message"] if error else "Its reply did not hold a list of tools the host can read."
            raise Ended("mcp_unavailable", f"{END_REASONS['mcp_unavailable']} {why}")
        self.listed = {t["name"]: t for t in entries}
        info = (result.get("_meta") or {}).get("io.modelcontextprotocol/serverInfo") \
            if isinstance(result.get("_meta"), dict) else None
        with self.agent_run.lock:
            self.agent_run.record["mcp"].update(tools=list(self.listed), server=info if isinstance(info, dict) else None)

    def definitions(self) -> list[dict]:
        return [ollama_tool(entry) for entry in self.listed.values()]

    def run(self, name, arguments) -> dict:
        """Check one tool request against what the server listed; only then send `tools/call`.

        Returns the outcome the garden host returns (``verdict``, ``result`` or ``error``,
        ``content``) and ``mcp``, the number of the exchange (None when nothing was sent)."""
        if self.agent_run.stop.is_set():
            raise Ended("stopped", END_REASONS["stopped"])
        if not isinstance(name, str) or name not in self.listed:
            error = (f"There is no tool called {str(name)[:80]!r} on this MCP server. "
                     f"The tools it listed are: {', '.join(self.listed)}.")
            return {"verdict": "unknown_tool", "error": error, "content": _host_says(error), "mcp": None}
        if problem := check_arguments(self.listed[name], arguments):
            return {"verdict": "bad_arguments", "error": problem, "content": _host_says(problem), "mcp": None}
        exchange = self.client.call_tool(name, arguments)
        number = self._keep(exchange, "tools/call", name)
        result, error = exchange["result"], exchange["error"]
        if error is not None and error["kind"] == "protocol":
            words = f"The MCP server refused the call: {error['message']}"
            return {"verdict": "protocol_error", "error": words, "content": _host_says(words), "mcp": number}
        text = _text(result) if result is not None else None
        if error is not None or text is None or not isinstance(result.get("isError", False), bool):
            why = error["message"] if error else ("Its result holds no text content." if text is None
                                                  else "Its isError is neither true nor false.")
            words = f"The MCP server's reply could not be read. {why}"
            outcome = {"verdict": "bad_reply", "error": words, "content": _host_says(words), "mcp": number}
            if len(exchange["response"]) > MAX_REPLY_BYTES:
                # The cap bit: the reply was not read, so nothing of it reached the model.
                outcome["capped"] = {"reply_bytes": len(exchange["response"]), "limit": MAX_REPLY_BYTES}
            return outcome
        sent, capped = cap_for_model(text)
        if result.get("isError") is True:
            # The server's own words, as it sent them: a tool execution error the model can act on.
            outcome = {"verdict": "server_error", "error": text, "content": sent, "mcp": number}
        else:
            outcome = {"verdict": "ran", "result": result.get("structuredContent"), "content": sent, "mcp": number}
        if capped is not None:
            outcome["capped"] = capped
        return outcome


def cap_for_model(text: str) -> tuple[str, dict | None]:
    """The text sent to the model: whole, or its first `MAX_RESULT_CHARS` characters and a
    note saying the rest was not sent, with what the step records of the cut."""
    if len(text) <= MAX_RESULT_CHARS:
        return text, None
    note = (f"\n[The host sent only the first {MAX_RESULT_CHARS:,} of this result's {len(text):,} characters; "
            "the rest was not sent.]")
    return text[:MAX_RESULT_CHARS] + note, {"text_chars": len(text), "sent_chars": MAX_RESULT_CHARS,
                                            "limit": MAX_RESULT_CHARS}
