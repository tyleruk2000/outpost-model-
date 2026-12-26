"""The agents lab's tools: a small fixed set, safe by construction, and the host's checks.

A model cannot run anything. It can only write a request such as
``{"name": "calculate", "arguments": {"expression": "48 + 36"}}``. The program around
the model (the host) decides what happens to that request. Here the host:

1. looks the name up in a fixed list (an unknown name is refused),
2. checks the arguments against the tool's declared shape (wrong or missing fields
   are refused),
3. checks permission (a private notes entry is refused),
4. only then runs the tool, which is a pure function over authored data in
   ``fixtures/``: nothing here reaches the network, runs a shell or writes a file.

Every request gets a verdict, which is saved and shown, so a failed run can be traced
to the step that went wrong.
"""

import ast
import json
import math
import operator
from functools import cache
from pathlib import Path
from typing import Protocol

FIXTURES = Path(__file__).parent / "fixtures"
MAX_EXPRESSION_CHARS = 200
MAX_FILE_BYTES = 16 * 1024

# Verdicts the host gives a tool request, in plain words for the screen.
VERDICTS = {
    "ran": "The host checked the request and ran the tool.",
    "unknown_tool": "The model asked for a tool that does not exist; nothing ran.",
    "bad_arguments": "The arguments did not match the tool's declared shape; nothing ran.",
    "refused": "The host does not permit this; nothing ran.",
    "tool_error": "The tool ran and reported an error.",
    "needs_approval": "The action has a consequence, so the host stopped before it and waits for a person; nothing has happened yet.",
    # An MCP server's tools (agents/mcp_tools.py): the call reached the server, which answered or refused.
    "server_error": "The MCP server ran the tool and said it failed (isError); its words were sent back to the model.",
    "protocol_error": "The MCP server refused the request itself (a JSON-RPC error or a refusal such as switched off) and gave no tool result.",
    "bad_reply": "The MCP server's reply could not be read, or was larger than the host reads; nothing of it was sent to the model.",
}


@cache
def notes() -> dict:
    """The authored notes table: public entries and the private ones the host refuses."""
    return json.loads((FIXTURES / "notes.json").read_text(encoding="utf-8"))


@cache
def files() -> tuple[str, ...]:
    """The names of the authored files the reader may open. Nothing else is readable."""
    return tuple(sorted(p.name for p in (FIXTURES / "files").iterdir() if p.is_file()))


def definitions() -> list[dict]:
    """The tool descriptions sent to the model, in Ollama's ``tools`` format.

    The ``enum`` lists tell the model the only allowed values; the host still checks
    them, because a model can write any text it likes."""
    return [
        {"type": "function", "function": {
            "name": "calculate",
            "description": "Work out an arithmetic expression with numbers, + - * / and brackets. Returns the number.",
            "parameters": {"type": "object", "required": ["expression"], "properties": {
                "expression": {"type": "string", "description": "The arithmetic, for example (48 + 36) * 0.5"}}}}},
        {"type": "function", "function": {
            "name": "lookup_note",
            "description": "Read one entry of the garden's notes table by its key. Returns the entry's text.",
            "parameters": {"type": "object", "required": ["key"], "properties": {
                "key": {"type": "string", "description": "The entry's key", "enum": sorted(notes()["notes"])}}}}},
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read one of the garden's files by its name. Returns the file's text.",
            "parameters": {"type": "object", "required": ["name"], "properties": {
                "name": {"type": "string", "description": "The file's name", "enum": list(files())}}}}},
    ]


class ToolError(ValueError):
    """The tool ran but could not produce a result (for example, division by zero)."""


# [excerpt: agents_calculator]
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> float | int:
    """Work out arithmetic by walking Python's parse tree, never with ``eval``.

    Only numbers, + - * / and brackets are allowed. Powers are refused because a
    request like 9**9**9 would take the computer's time and memory (a cost blow-up
    a model could cause by accident)."""
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"The expression is longer than {MAX_EXPRESSION_CHARS} characters.")
    try:
        tree = ast.parse(expression.replace("×", "*").replace("÷", "/"), mode="eval")
    except SyntaxError:
        raise ToolError("The expression is not arithmetic the calculator can read.") from None

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ToolError("Division by zero.")
            return OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ToolError("Only numbers, + - * / and brackets are allowed.")

    value = walk(tree.body)
    if not math.isfinite(value):
        # 1e308 * 10 overflows to infinity; JSON has no way to write it, and it is no answer.
        raise ToolError("The result is too large for the calculator.")
    # 12 * 3.25 is exactly 39.0; show it as 39 so the model is not shown a needless ".0".
    # Other results keep 15 significant digits, so 0.1 + 0.2 shows as 0.3 and 1e-20 stays 1e-20.
    return int(value) if float(value).is_integer() else float(f"{value:.15g}")
# [/excerpt: agents_calculator]


def lookup_note(key: str) -> str:
    """One public entry of the notes table."""
    return notes()["notes"][key]


def read_file(name: str) -> str:
    """One authored file, by exact name from the fixed list (so no path can escape the folder)."""
    path = FIXTURES / "files" / name
    raw = path.read_bytes()[:MAX_FILE_BYTES]
    return raw.decode("utf-8", errors="replace")


FUNCTIONS = {"calculate": calculate, "lookup_note": lookup_note, "read_file": read_file}


# [excerpt: agents_host_check]
def run_tool(name, arguments) -> dict:
    """Check one tool request and, only if every check passes, run it.

    Returns ``{"verdict", "result" or "error", "content"}``. ``content`` is the exact
    text the host puts into the next request as the tool's result, so the model reads
    a refusal the same way it reads a result."""
    def outcome(verdict, **fields):
        body = {"ok": verdict == "ran", **({"result": fields["result"]} if "result" in fields else {"error": fields["error"]})}
        return {"verdict": verdict, **fields, "content": json.dumps(body, ensure_ascii=False)}

    if name not in FUNCTIONS:
        return outcome("unknown_tool", error=f"There is no tool called {name!r}. The tools are: {', '.join(FUNCTIONS)}.")
    spec = next(d["function"]["parameters"] for d in definitions() if d["function"]["name"] == name)
    if not isinstance(arguments, dict) or set(arguments) != set(spec["required"]):
        return outcome("bad_arguments", error=f"{name} takes exactly these arguments: {', '.join(spec['required'])}.")
    for field, rule in spec["properties"].items():
        value = arguments[field]
        if not isinstance(value, str):
            return outcome("bad_arguments", error=f"{field} must be text.")
        if name == "lookup_note" and value in notes()["private"]:
            return outcome("refused", error=f"The entry {value!r} is private. The host does not release it.")
        if "enum" in rule and value not in rule["enum"]:
            return outcome("bad_arguments", error=f"{value!r} is not one of the allowed values for {field}.")
    try:
        result = FUNCTIONS[name](**arguments)
    except ToolError as error:
        return outcome("tool_error", error=str(error))
    return outcome("ran", result=result)
# [/excerpt: agents_host_check]


class Backend(Protocol):
    """Where a run's tools come from: the descriptions sent to the model (Ollama's
    ``tools`` format) and the host's check-then-run of one request, which returns the
    outcome dict ``run_tool`` returns (``verdict``, ``result`` or ``error``, ``content``)."""

    def definitions(self) -> list[dict]: ...
    def run(self, name, arguments) -> dict: ...


class GardenTools:
    """The three garden tools above, unchanged: the runner's default backend. (An MCP
    server's tools are the other backend, ``agents/mcp_tools.McpTools``.)"""

    def definitions(self) -> list[dict]:
        return definitions()

    def run(self, name, arguments) -> dict:
        return run_tool(name, arguments)


GARDEN = GardenTools()
