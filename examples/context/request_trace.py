#!/usr/bin/env python3
"""Execute a tiny offline host lookup and print the original authored wire bodies.

The responses and tool proposal are scripted. The lookup really reads the
authored Python register. No model, service or external source is used.
"""

import json

MODEL = "authored-context-example:local"
REGISTER = {"Falcon": "Falcon uses three servers."}
TOOL = {
    "type": "function",
    "function": {
        "name": "read_register",
        "description": "Read one project note from the authored register.",
        "parameters": {
            "type": "object",
            "properties": {"project": {"type": "string"}},
            "required": ["project"],
        },
    },
}


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def one_lookup(proposal: dict) -> dict:
    """Allow only this read and an exact project name in the authored register."""
    tool = proposal["function"]
    arguments = tool["arguments"]
    if tool["name"] != TOOL["function"]["name"] or set(arguments) != {"project"}:
        raise ValueError("This host permits one register lookup")
    project = arguments["project"]
    if not isinstance(project, str) or project not in REGISTER:
        raise ValueError("This project has no record")
    return {"record": f"{project} register", "text": REGISTER[project]}


def exchange(messages: list[dict], reply: dict) -> dict:
    """Freeze one request and one response without constructing token readings."""
    request = compact({"model": MODEL, "messages": messages, "tools": [TOOL], "stream": True})
    response = compact({"message": reply, "done": True, "done_reason": "stop"}) + "\n"
    return {
        "request": request, "response": response,
        "request_bytes": len(request.encode("utf-8")), "response_bytes": len(response.encode("utf-8")),
        "message_content_bytes": [len(message["content"].encode("utf-8")) for message in messages],
    }


def build_trace() -> dict:
    """Run the actual host step between two explicitly authored replies."""
    messages = [
        {"role": "system", "content": "Use the register when the question needs a fact."},
        {"role": "user", "content": "Use the Falcon note for the next question."},
        {"role": "assistant", "content": "The next question is about Falcon."},
        {"role": "user", "content": "How many servers does it use?"},
    ]
    proposal = {"function": {"name": "read_register", "arguments": {"project": "Falcon"}}}
    call = {"role": "assistant", "content": "", "tool_calls": [proposal]}
    first = exchange(messages, call)
    result = one_lookup(proposal)
    returned = {"role": "tool", "tool_name": "read_register", "content": compact(result)}
    second = exchange([*messages, call, returned], {
        "role": "assistant", "content": "Falcon uses three servers [1].",
    })
    return {
        "evidence": "Authored protocol example with scripted replies and an executed local register read.",
        "source": {"title": "Falcon register", "text": REGISTER["Falcon"]},
        "tool_read": result, "exchanges": [first, second],
    }


if __name__ == "__main__":
    print(json.dumps(build_trace(), indent=2, ensure_ascii=False))
