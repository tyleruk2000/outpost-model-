"""The child process that runs one code-mode program in the lab's interpreter.

Started by `host.py` as `python -I -S -B child.py <server folder>`: isolated mode, so no
environment variable, user folder or working directory chooses what code runs; the
server folder is put at the end of the path by hand, for the interpreter only. It talks JSON
lines on its pipes, one frame per line:

  parent -> child  {"source", "tools", "limits", "cpu_seconds", "memory_bytes"}
  child -> parent  {"started": {"cpu": bool, "memory": bool}}   (the limits it could set)
  child -> parent  {"call": {"name", "arguments"}}
  parent -> child  {"result": value} or {"error": text}
  child -> parent  {"end": "done" | "refused" | "not_called" | "limit" | "error", "printed", "steps", "calls", ...}

Nothing else is ever written to its output; its errors go nowhere.
"""

import json
import sys

import resource

LINE_BYTES = 65536


class _HostGone(Exception):
    """The parent's answer was missing or malformed: the child stops without a word."""


def _send(frame: dict) -> None:
    sys.stdout.buffer.write(json.dumps(frame, separators=(",", ":"), allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.flush()


def _refuse_constant(name: str) -> None:
    raise ValueError(f"{name} is not plain data")


def _receive() -> dict:
    line = sys.stdin.buffer.readline(LINE_BYTES + 1)
    if not line.endswith(b"\n") or len(line) > LINE_BYTES:
        raise _HostGone
    try:
        frame = json.loads(line, parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        raise _HostGone from None
    if type(frame) is not dict:
        raise _HostGone
    return frame


def _limit_resources(cpu_seconds: int, memory_bytes: int) -> dict:
    """Set the operating system's limits this platform enforces; say which were set."""
    enforced = {"cpu": False, "memory": False}
    used = resource.getrusage(resource.RUSAGE_SELF)
    soft = int(used.ru_utime + used.ru_stime) + 1 + cpu_seconds
    try:
        # The soft limit sends SIGXCPU, which ends the child; the hard limit a second later kills it.
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 1))
        enforced["cpu"] = True
    except (ValueError, OSError):
        pass
    # No core file and no file written: the program has no way to write one, and this keeps it so.
    for limit in (resource.RLIMIT_CORE, resource.RLIMIT_FSIZE):
        try:
            resource.setrlimit(limit, (0, 0))
        except (ValueError, OSError):
            pass
    # macOS accepts RLIMIT_AS but does not enforce it, so it is set, and reported, on Linux only.
    if sys.platform.startswith("linux"):
        try:
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            enforced["memory"] = True
        except (ValueError, OSError):
            pass
    return enforced


def main() -> int:
    # After Python's own library, so a file in the server folder cannot stand in for `ast` or `time`.
    sys.path.append(sys.argv[1])
    from modellab.agents.code_mode import interpreter

    try:
        request = _receive()
        source, tools = request["source"], request["tools"]
        limits = interpreter.Limits.from_dict(request["limits"])
        cpu_seconds, memory_bytes = int(request["cpu_seconds"]), int(request["memory_bytes"])
        if type(source) is not str or type(tools) is not dict or not all(
                type(names) is list and all(type(n) is str for n in names) for names in tools.values()):
            raise _HostGone
    except (_HostGone, KeyError, TypeError, ValueError):
        return 2
    _send({"started": _limit_resources(cpu_seconds, memory_bytes)})

    def call(name: str, arguments: dict) -> object:
        _send({"call": {"name": name, "arguments": arguments}})
        answer = _receive()
        if set(answer) == {"result"}:
            return answer["result"]
        if set(answer) == {"error"} and type(answer["error"]) is str:
            raise interpreter.ToolFailed(answer["error"])
        raise _HostGone

    try:
        outcome = interpreter.run(source, tools, call, limits)
    except interpreter.Refused as ending:
        frame = {"end": "refused", "refusal": {"line": ending.line, "column": ending.column,
                                               "construct": ending.construct, "message": ending.message}}
        _send({**frame, "printed": ending.printed, "steps": ending.steps, "calls": ending.calls})
    except interpreter.NotCalled as ending:
        _send({"end": "not_called", "message": ending.message, "printed": ending.printed, "steps": ending.steps,
               "calls": ending.calls})
    except interpreter.LimitReached as ending:
        frame = {"end": "limit", "limit": ending.limit, "message": ending.message, "line": ending.line}
        _send({**frame, "printed": ending.printed, "steps": ending.steps, "calls": ending.calls})
    except interpreter.ProgramError as ending:
        frame = {"end": "error", "message": ending.message, "line": ending.line}
        _send({**frame, "printed": ending.printed, "steps": ending.steps, "calls": ending.calls})
    except _HostGone:
        return 3
    else:
        _send({"end": "done", **outcome})
    return 0


if __name__ == "__main__":
    sys.exit(main())
