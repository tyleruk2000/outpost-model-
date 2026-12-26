"""The parent's side of code mode: run one program in a child process and answer its tool calls.

The server never interprets model text itself: `run_program` starts `child.py` in its own
process group with the lab's minimal environment, sends it the program, answers each
tool call it asks for through the caller's `call`, and ends with one of seven states:

  done      the program finished
  refused   it used something outside the subset (found before it ran)
  not_called  it only defines functions and calls none of them, so nothing ran (found before it ran)
  limit     it reached a limit (`limit` names which: the interpreter's, or `cpu` or `wall`)
  error     it went wrong while running, or a tool call failed
  stopped   the caller's `stop` was set
  crashed   the child ended without a well-formed ending, or broke the line protocol

This is the two-way exchange `child_exchange.exchange` (one request, one reply) cannot
do; it uses that module's process helpers, so every ending signals the child's whole
group, collects it and closes the pipes. The child is trusted for nothing: every line
is capped at 65,536 bytes and checked, and every deadline is the parent's own.
"""

import json
import os
import selectors
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import monotonic

from modellab import child_exchange
from modellab.agents.code_mode.interpreter import LIMIT_NAMES, Limits, limit_message

CHILD = Path(__file__).resolve().with_name("child.py")
LINE_BYTES = 65536
STARTUP_SECONDS = 30.0  # Python starting on a busy machine; the program's own time starts after it.
GRACE_SECONDS = 1.0  # past the wall limit, for the child to report it itself before it is killed
CPU_SECONDS = 5
MEMORY_BYTES = 512 * 1024 * 1024
POLL_SECONDS = 0.05
LIMITS = LIMIT_NAMES | {"cpu"}

Call = Callable[[str, dict], Mapping]


class _Stopped(Exception):
    pass


class _Deadline(Exception):
    pass


class _Crashed(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def child_program() -> list[str]:
    """Isolated mode (-I), no site packages (-S), no bytecode written (-B); the script by its full path."""
    return [sys.executable, "-I", "-S", "-B", str(CHILD), str(child_exchange.SERVER_ROOT)]


def _clean(value: object) -> object:
    """Text from the program made valid UTF-8: a lone surrogate, which JSON carries but UTF-8 cannot, becomes "?"."""
    if type(value) is str:
        return value.encode("utf-8", "replace").decode("utf-8")
    if type(value) is list:
        return [_clean(item) for item in value]
    if type(value) is dict:
        return {_clean(key): _clean(item) for key, item in value.items()}
    return value


def _within(value: object, most: int) -> bool:
    """Whether parsed JSON is nested at most `most` lists and dicts deep."""
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if type(item) in (list, dict):
            if depth >= most:
                return False
            stack.extend((part, depth + 1) for part in (item.values() if type(item) is dict else item))
    return True


def _refuse_constant(name: str) -> None:
    raise ValueError(f"{name} is not plain data")


class _Channel:
    """JSON lines to and from the child, each bounded, each read or written before a deadline."""

    def __init__(self, child: subprocess.Popen, stop: threading.Event) -> None:
        assert child.stdin is not None and child.stdout is not None
        self.child, self.stop = child, stop
        self.write_fd, self.read_fd = child.stdin.fileno(), child.stdout.fileno()
        os.set_blocking(self.write_fd, False)
        os.set_blocking(self.read_fd, False)
        self.buffer = bytearray()

    def wait(self, fd: int, event: int, deadline: float) -> bool:
        with selectors.DefaultSelector() as selector:
            selector.register(fd, event)
            while True:
                if self.stop.is_set():
                    raise _Stopped
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise _Deadline
                if selector.select(min(POLL_SECONDS, remaining)):
                    return True

    def send(self, frame: Mapping, deadline: float) -> None:
        data = memoryview(json.dumps(frame, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        while data:
            self.wait(self.write_fd, selectors.EVENT_WRITE, deadline)
            try:
                sent = os.write(self.write_fd, data[:child_exchange.CHUNK_BYTES])
            except BlockingIOError:
                continue
            except BrokenPipeError:
                raise _Crashed("the program's process stopped reading") from None
            data = data[sent:]

    def receive(self, deadline: float) -> dict:
        while b"\n" not in self.buffer:
            if len(self.buffer) > LINE_BYTES:
                raise _Crashed("the program's process sent a line longer than 65,536 bytes")
            self.wait(self.read_fd, selectors.EVENT_READ, deadline)
            try:
                chunk = os.read(self.read_fd, LINE_BYTES)
            except BlockingIOError:
                continue
            if not chunk:
                raise _Crashed("the program's process ended without saying how the program ended")
            self.buffer.extend(chunk)
        end = self.buffer.index(b"\n")
        if end > LINE_BYTES:
            raise _Crashed("the program's process sent a line longer than 65,536 bytes")
        line = bytes(self.buffer[:end])
        del self.buffer[:end + 1]
        try:
            frame = _clean(json.loads(line, parse_constant=_refuse_constant))
        except (ValueError, RecursionError):
            raise _Crashed("the program's process sent a line that is not JSON") from None
        if type(frame) is not dict:
            raise _Crashed("the program's process sent something other than a frame")
        return frame


def _answer_in_thread(call: Call, name: str, arguments: dict, deadline: float, stop: threading.Event) -> Mapping:
    """Run the caller's tool call beside the wait, so a stop or the deadline is never held up by it.

    A call still running when the program ends finishes on its own; nothing it returns is used.
    """
    box: dict[str, object] = {}

    def work() -> None:
        try:
            box["answer"] = call(name, arguments)
        except BaseException as error:  # handed to the caller's thread below
            box["error"] = error

    worker = threading.Thread(target=work, name="code-mode-tool-call", daemon=True)
    worker.start()
    while worker.is_alive():
        if stop.is_set():
            raise _Stopped
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _Deadline
        worker.join(min(POLL_SECONDS, remaining))
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["answer"]  # type: ignore[return-value]


def _answer_line(answer: object) -> dict:
    """The caller's answer as the frame sent to the child; a malformed answer is the caller's fault."""
    if not isinstance(answer, Mapping) or not (set(answer) == {"result"} or (
            set(answer) == {"error"} and type(answer["error"]) is str)):
        raise ValueError('a tool call must answer {"result": value} or {"error": text}')
    try:
        size = len(json.dumps(dict(answer), separators=(",", ":"), allow_nan=False).encode())
    except (TypeError, ValueError):
        return {"error": "the tool's result is not plain JSON data"}
    if size + 1 > LINE_BYTES:
        return {"error": "the tool's result is larger than 65,536 bytes, the most a program can be sent"}
    return dict(answer)


def _ending(frame: dict, limits: Limits, calls: int) -> dict:
    """The child's last frame, checked field by field; anything else means it crashed."""
    common = {"end", "printed", "steps", "calls"}
    extra = {"done": set(), "refused": {"refusal"}, "not_called": {"message"}, "limit": {"limit", "message", "line"},
             "error": {"message", "line"}}.get(frame.get("end"))
    if extra is None or set(frame) != common | extra:
        raise _Crashed("the program's process sent a malformed ending")
    if (type(frame["printed"]) is not str or len(frame["printed"]) > limits.output_chars
            or type(frame["steps"]) is not int or not 0 <= frame["steps"] <= limits.steps + 1
            or type(frame["calls"]) is not int or frame["calls"] != calls):
        raise _Crashed("the program's process sent a malformed ending")
    if frame["end"] == "refused":
        refusal = frame["refusal"]
        if (type(refusal) is not dict or set(refusal) != {"line", "column", "construct", "message"}
                or type(refusal["line"]) is not int or type(refusal["column"]) is not int
                or type(refusal["construct"]) is not str or type(refusal["message"]) is not str
                or len(refusal["construct"]) > 200 or len(refusal["message"]) > 20000 or calls):
            raise _Crashed("the program's process sent a malformed refusal")
    elif frame["end"] == "not_called":
        # Found before anything ran: nothing printed, no step and no call.
        if (type(frame["message"]) is not str or len(frame["message"]) > 20000 or frame["printed"]
                or frame["steps"] or calls):
            raise _Crashed("the program's process sent a malformed ending")
    elif frame["end"] in ("limit", "error"):
        if (type(frame["message"]) is not str or len(frame["message"]) > 20000 or type(frame["line"]) is not int
                or (frame["end"] == "limit" and frame["limit"] not in LIMITS)):
            raise _Crashed("the program's process sent a malformed ending")
    return frame


def run_program(source: str, tools: Mapping[str, Sequence[str]], call: Call, stop: threading.Event,
                limits: Limits | None = None, *, startup: float = STARTUP_SECONDS) -> dict:
    """Run `source` in a fresh child; return the program's record.

    `tools` maps each offered tool to its parameter names in order. `call(name, arguments)`
    runs one tool call and answers `{"result": value}` or `{"error": text}`. The record is
    `{"state", "printed", "steps", "calls", "refusal", "limit", "message", "line",
    "wall_ms", "enforced"}`; `calls` lists each answered call as `{"name", "arguments",
    "result_bytes", "at_ms"}`, and `enforced` says which operating-system limits the child set.
    """
    limits = limits or Limits()
    if type(source) is not str:
        raise TypeError("source must be text")
    request = {"source": source, "tools": {name: list(names) for name, names in tools.items()},
               "limits": limits.to_dict(), "cpu_seconds": CPU_SECONDS, "memory_bytes": MEMORY_BYTES}
    record: dict = {"state": "crashed", "printed": "", "steps": 0, "calls": [], "refusal": None, "limit": None,
                    "message": None, "line": None, "wall_ms": 0.0, "enforced": {"cpu": False, "memory": False}}
    if stop.is_set():
        return {**record, "state": "stopped", "message": "Stopped before the program started."}
    if len(source) > limits.program_chars:
        # Said here, as the child would say it: a long enough program could not be sent to it.
        return {**record, "state": "limit", "limit": "program_size",
                "message": limit_message("program_size", limits)}
    began: float | None = None
    child = None
    try:
        with subprocess.Popen(child_program(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env=child_exchange.lab_environment(), close_fds=True,
                              start_new_session=True) as child:
            try:
                channel = _Channel(child, stop)
                start_by = monotonic() + startup
                try:
                    channel.send(request, start_by)
                    started = channel.receive(start_by)
                except _Deadline:
                    raise _Crashed(f"the program's process did not start within {startup:g} seconds") from None
                enforced = started.get("started")
                if (set(started) != {"started"} or type(enforced) is not dict or set(enforced) != {"cpu", "memory"}
                        or not all(type(v) is bool for v in enforced.values())):
                    raise _Crashed("the program's process did not start properly")
                record["enforced"] = enforced
                began = monotonic()
                deadline = began + limits.wall_seconds + GRACE_SECONDS
                while True:
                    frame = channel.receive(deadline)
                    if "end" in frame:
                        ending = _ending(frame, limits, len(record["calls"]))
                        break
                    asked = frame.get("call")
                    # Only a call the interpreter could have made: an offered tool, its own argument
                    # names, values no deeper than the interpreter lets a program pass.
                    if (set(frame) != {"call"} or type(asked) is not dict or set(asked) != {"name", "arguments"}
                            or asked["name"] not in tools or type(asked["arguments"]) is not dict
                            or not set(asked["arguments"]) <= set(tools[asked["name"]])
                            or not _within(asked["arguments"], limits.value_nesting + 1)):
                        raise _Crashed("the program's process sent a malformed tool call")
                    if len(record["calls"]) >= limits.tool_calls:
                        raise _Crashed("the program's process asked for more tool calls than its limit")
                    answer = _answer_line(_answer_in_thread(call, asked["name"], asked["arguments"], deadline, stop))
                    line = json.dumps(answer, separators=(",", ":"))
                    record["calls"].append({"name": asked["name"], "arguments": asked["arguments"],
                                            "result_bytes": len(line.encode()),
                                            "at_ms": round((monotonic() - began) * 1000, 3)})
                    channel.send(answer, deadline)
            finally:
                child_exchange.reap(child)
    except _Stopped:
        record.update(state="stopped", message="Stopped while the program was running.")
    except _Deadline:
        record.update(state="limit", limit="wall", message=(
            f"The program ran for more than {limits.wall_seconds:g} seconds, counting its tool calls."))
    except _Crashed as crash:
        if child is not None and child.returncode == -signal.SIGXCPU:
            record.update(state="limit", limit="cpu",
                          message=f"The program used more than {CPU_SECONDS} seconds of processor time.")
        else:
            record.update(state="crashed", message=crash.message[0].upper() + crash.message[1:] + ".")
    except OSError as error:
        record.update(state="crashed", message=f"The program's process could not run ({type(error).__name__}).")
    else:
        record.update(printed=ending["printed"], steps=ending["steps"])
        if ending["end"] == "done":
            record["state"] = "done"
        elif ending["end"] == "refused":
            record.update(state="refused", refusal=ending["refusal"], message=ending["refusal"]["message"],
                          line=ending["refusal"]["line"])
        elif ending["end"] == "not_called":
            record.update(state="not_called", message=ending["message"])
        else:
            record.update(state=ending["end"], limit=ending.get("limit"), message=ending["message"],
                          line=ending["line"])
    if began is not None:
        record["wall_ms"] = round((monotonic() - began) * 1000, 3)
    return record
