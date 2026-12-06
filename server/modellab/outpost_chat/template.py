"""Write out the text Ollama builds from a chat request, for the one checked Qwen3 template.

Ollama turns a chat request (messages, tools, think) into one long text using the
model's chat template, then tokenises that text. It never returns the text. This
module follows the installed ``qwen3:0.6b`` / ``qwen3:1.7b`` template (identified by
its SHA-256) branch by branch, and keeps track of which labelled part of the request
each run of characters came from, so tokens can be counted per part.

Each piece of output is ``(owner, text)``: ``owner`` is a part ID from the splitter,
``"template"`` for the wrapping text the template adds (``<|im_start|>user`` and so on),
or ``"tools_block"`` for the text around the tool list.

Checked against Ollama 0.40.16's ``prompt_eval_count``: without tools, the rendered text
gave exactly Ollama's count in every case tried (system prompts, history, passages, tool
calls and results, thinking text, non-English text). With tools it did not: Ollama prints
each tool in a form this module could not reproduce, so tool definitions are not counted
here but worked out from Ollama's own total.
Before the template runs, Ollama joins every system message into one system text and
merges neighbouring messages with the same role (except tool results) with a blank line
between them, so this module does the same.
"""

import json

# The template blob's digest, the same for qwen3:0.6b and qwen3:1.7b as installed here.
QWEN3_TEMPLATE_SHA256 = "ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4"
TOOLS_INTRO = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
TOOLS_OUTRO = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
               "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
               "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")


def go_json(value) -> str:
    """JSON as Go's encoding/json writes it: compact, map keys sorted, and <, > and &
    escaped as \\u003c, \\u003e and \\u0026."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _property(spec: dict) -> dict:
    out = {}
    if spec.get("type") not in (None, "", []):
        kind = spec["type"]
        out["type"] = kind[0] if isinstance(kind, list) and len(kind) == 1 else kind
    for key in ("items", "description", "enum"):
        if spec.get(key) not in (None, "", []):
            out[key] = spec[key]
    return out


def tool_function_json(function: dict) -> str:
    """One tool's function as Ollama prints it: fields in Go's struct order
    (name, description, parameters), unknown fields dropped."""
    params = function.get("parameters") or {}
    parts = [f"\"name\":{go_json(function.get('name', ''))}"]
    if function.get("description"):
        parts.append(f"\"description\":{go_json(function['description'])}")
    fields = [f"\"type\":{go_json(params.get('type', ''))}"]
    for key, name in (("$defs", "$defs"), ("items", "items")):
        if params.get(key) not in (None, "", []):
            fields.append(f"\"{name}\":{go_json(params[key])}")
    if params.get("required"):
        fields.append(f"\"required\":{go_json(params['required'])}")
    props = params.get("properties")
    if props is None:
        fields.append("\"properties\":null")
    else:
        inner = ",".join(f"{go_json(k)}:{_property_json(v)}" for k, v in sorted(props.items()))
        fields.append("\"properties\":{" + inner + "}")
    parts.append("\"parameters\":{" + ",".join(fields) + "}")
    return "{" + ",".join(parts) + "}"


def _property_json(spec) -> str:
    p = _property(spec if isinstance(spec, dict) else {})
    order = [k for k in ("type", "items", "description", "enum") if k in p]
    return "{" + ",".join(f"\"{k}\":{go_json(p[k])}" for k in order) + "}"


def _collate(messages: list[dict]) -> tuple[list[tuple[str, str]], list[dict]]:
    """Ollama's step before the template: gather system texts, merge same-role neighbours.

    Returns the system pieces and the merged message list. A merged message keeps a
    list of (owner, text) pieces for its content."""
    system: list[tuple[str, str]] = []
    merged: list[dict] = []
    for message in messages:
        pieces = message["pieces"]
        if message["role"] == "system":
            if system:
                system.append(("template", "\n\n"))
            system.extend(pieces)
        if merged and merged[-1]["role"] == message["role"] and message["role"] != "tool":
            merged[-1]["pieces"] = merged[-1]["pieces"] + [("template", "\n\n")] + pieces
        else:
            merged.append({**message, "pieces": list(pieces)})
    return system, merged


def _has_text(pieces) -> bool:
    return any(text for _, text in pieces)


# [excerpt: outpost_template]
def render(messages: list[dict], tools: list[dict], think) -> list[tuple[str, str]]:
    """Render the checked Qwen3 template. ``messages`` are dicts with ``role``, ``pieces``
    (owner and text pairs whose texts join to the content), and optional ``tool_calls``
    (with an ``owner``) and ``thinking``. ``tools`` are dicts with ``owner`` and
    ``function``. ``think`` is the request's think field: True, False or None (not set)."""
    out: list[tuple[str, str]] = []
    think_set = think is not None
    system, merged = _collate(messages)
    last_user = max((i for i, m in enumerate(merged) if m["role"] == "user"), default=-1)
    if _has_text(system) or tools:
        out.append(("template", "<|im_start|>system\n"))
        if _has_text(system):
            out.append(("template", "\n"))
            out.extend(system)
        if tools:
            # Ollama's own text for the tool list could not be reproduced exactly (see
            # count() in context.py), so this whole block is marked "tools_block".
            out.append(("tools_block", TOOLS_INTRO))
            for tool in tools:
                out.append(("tools_block", "\n{\"type\": \"function\", \"function\": "))
                out.append((tool["owner"], tool_function_json(tool["function"])))
                out.append(("tools_block", "}"))
            out.append(("tools_block", TOOLS_OUTRO))
        out.append(("template", "<|im_end|>\n"))
    for i, m in enumerate(merged):
        last = i == len(merged) - 1
        if m["role"] == "user":
            out.append(("template", "<|im_start|>user\n"))
            out.extend(m["pieces"])
            if think_set and i == last_user:
                out.append(("template", " /think" if think else " /no_think"))
            out.append(("template", "<|im_end|>\n"))
        elif m["role"] == "assistant":
            out.append(("template", "<|im_start|>assistant\n"))
            if think_set and m.get("thinking") and (last or i > last_user):
                out.append(("template", "<think>"))
                out.append((m.get("thinking_owner", "template"), m["thinking"]))
                out.append(("template", "</think>\n"))
            if _has_text(m["pieces"]):
                out.extend(m["pieces"])
            elif m.get("tool_calls"):
                out.append(("template", "<tool_call>\n"))
                for call in m["tool_calls"]:
                    function = call.get("function") or {}
                    out.append((m["tool_calls_owner"], "{\"name\": \"" + str(function.get("name", "")) + "\", \"arguments\": "
                                + go_json(function.get("arguments") or {}) + "}\n"))
                out.append(("template", "</tool_call>"))
            if not last:
                out.append(("template", "<|im_end|>\n"))
        elif m["role"] == "tool":
            out.append(("template", "<|im_start|>user\n<tool_response>\n"))
            out.extend(m["pieces"])
            out.append(("template", "\n</tool_response><|im_end|>\n"))
        if m["role"] != "assistant" and last:
            out.append(("template", "<|im_start|>assistant\n"))
            if think_set and not think:
                out.append(("template", "<think>\n\n</think>\n\n"))
    return out
# [/excerpt: outpost_template]
