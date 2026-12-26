"""The typed interface: an MCP tool list written as Python-style signatures for a code-mode program.

The model is given this text in its instructions; the program it writes calls these
names, and the lab's interpreter binds each to a tool call through the host. The text is
for reading: it is never run. A tool whose name or arguments a program could not call
safely (a built-in's name, a name with two underscores, a Python keyword) is refused
here, so it is never offered.
"""

import json
import keyword
import unicodedata
from collections.abc import Mapping, Sequence

from modellab.agents.code_mode.interpreter import BUILTINS

_TYPES = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "array": "list",
          "object": "dict", "null": "None"}
_SHAPE_DEPTH = 4


def _name(name: object, what: str) -> str:
    if (type(name) is not str or not name.isidentifier() or not name.isascii() or keyword.iskeyword(name)
            or "__" in name or name in BUILTINS):
        raise ValueError(f"{what} {name!r} cannot be offered to a program")
    return name


def _properties(schema: object) -> dict:
    properties = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
    return dict(properties) if isinstance(properties, Mapping) else {}


def parameters(tools: Sequence[Mapping]) -> dict[str, list[str]]:
    """Each tool's parameter names in signature order: required ones first, each group as the schema lists them."""
    result: dict[str, list[str]] = {}
    for tool in tools:
        name = _name(tool.get("name"), "the tool name")
        if name in result:
            raise ValueError(f"the tool name {name!r} is given twice")
        schema = tool.get("inputSchema", {})
        properties = _properties(schema)
        required = set(schema.get("required", ())) if isinstance(schema, Mapping) else set()
        names = [_name(p, "the argument") for p in properties]
        result[name] = [p for p in names if p in required] + [p for p in names if p not in required]
    return result


def _type(schema: object) -> str:
    kind = schema.get("type") if isinstance(schema, Mapping) else None
    kinds = kind if isinstance(kind, list) else [kind]
    names = [_TYPES.get(k, "object") if isinstance(k, str) else "object" for k in kinds if k is not None]
    return " | ".join(dict.fromkeys(names)) or "object"


def _list_property(tool: Mapping) -> str | None:
    """The one array property a list tool wraps its answer in (MCP structured content is an object)."""
    schema = tool.get("outputSchema")
    properties = _properties(schema)
    if len(properties) == 1:
        (name, inner), = properties.items()
        if isinstance(inner, Mapping) and inner.get("type") == "array":
            return name
    return None


def _shape(schema: object, depth: int = 0) -> str:
    kind = schema.get("type") if isinstance(schema, Mapping) else None
    if depth < _SHAPE_DEPTH and kind == "object" and _properties(schema):
        return "{" + ", ".join(f"{json.dumps(k)}: {_shape(v, depth + 1)}" for k, v in _properties(schema).items()) + "}"
    if depth < _SHAPE_DEPTH and kind == "array" and isinstance(schema.get("items"), Mapping):
        return "[" + _shape(schema["items"], depth + 1) + "]"
    return _type(schema)


def _docstring(text: str, indent: str) -> str:
    """The text as part of a docstring: it cannot end the docstring early or start a line of its own.

    A server's text is the model's to read, so it stays as it is except that backslashes and
    triple quotes are escaped, every kind of line break becomes a new line indented as the
    docstring is (so nothing it says can look like another `def`), and any other control
    character is written as an escape.
    """
    text = text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    lines = ["".join(c if c == "\t" or not unicodedata.category(c).startswith("C") or c.isprintable()
                     else f"\\x{ord(c):02x}" if ord(c) < 256 else f"\\u{ord(c):04x}" for c in line)
             for line in text.splitlines()]
    return ("\n" + indent).join(lines)


def binding_result(tool: Mapping, structured: object) -> object:
    """What the program's call returns: a list tool's one array, otherwise the structured content itself.

    A list tool (an output schema with one array property) is written `-> list` in the
    interface, so its result must be exactly that one array; anything else raises
    ValueError, which the host sends to the program as the tool's error.
    """
    wrapped = _list_property(tool)
    if wrapped is None:
        return structured
    if isinstance(structured, Mapping) and set(structured) == {wrapped} and type(structured[wrapped]) is list:
        return structured[wrapped]
    raise ValueError(f"the result is not the one list {wrapped!r} that the tool's output schema promises")


def typed_interface(tools: Sequence[Mapping]) -> str:
    """The tools as `def` lines with docstrings (description, arguments, returns) and `...` bodies."""
    names = parameters(tools)
    blocks = []
    for tool in tools:
        name = tool["name"]
        schema = tool.get("inputSchema", {})
        properties = _properties(schema)
        required = set(schema.get("required", ())) if isinstance(schema, Mapping) else set()
        signature = ", ".join(f"{p}: {_type(properties[p])}" + ("" if p in required else " = None")
                              for p in names[name])
        wrapped = _list_property(tool)
        output = tool.get("outputSchema")
        if wrapped is not None:
            returns, shape = "list", _shape(_properties(output)[wrapped])
        else:
            returns, shape = ("dict", _shape(output)) if isinstance(output, Mapping) else ("dict", None)
        description = _docstring(str(tool.get("description", "")), "    ")
        lines = [f"def {name}({signature}) -> {returns}:", '    """' + description]
        if names[name]:
            lines += ["", "    Arguments:"]
            for p in names[name]:
                described = properties[p].get("description") if isinstance(properties[p], Mapping) else None
                lines.append(f"        {p}: " + _docstring(str(described or _type(properties[p])), " " * 12))
        if shape:
            lines += ["", "    Returns:", f"        {_docstring(shape, ' ' * 8)}"]
        lines += ['    """', "    ..."]
        blocks.append("\n".join(lines))
    return "\n\n\n".join(blocks) + "\n"
