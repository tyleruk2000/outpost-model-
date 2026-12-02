"""The bounded JSON Lines contract used by the lab and the optional MiniLM process.

This module is shared with the standalone Python 3.13 environment and uses only
the standard library.
"""

import json
import math
import re

VERSION = 1
MAX_FRAME = 64 * 1024
MAX_STEP = 120
MAX_INSPECT_INPUT = 512 * 1024
MAX_INSPECT_OUTPUT = 16 * 1024**2
MAX_EVALUATION_OUTPUT = 32 * 1024**2
OPERATIONS = frozenset({
    "ready", "prepare", "start", "restore", "update", "save", "close",
    "inspect_base", "inspect_checkpoint", "evaluate_checkpoint", "export",
})
ERROR_CODES = frozenset({
    "runtime", "assets", "inputs", "empty", "checkpoint", "protocol", "private", "worker", "selection",
})
REQUEST_KEYS = frozenset({"version", "op", "run_id", "request_id", "expected_step", "arguments"})
REPLY_KEYS = (REQUEST_KEYS - {"arguments"}) | {"completed_step", "status", "result"}
_RUN_ID = re.compile(r"[0-9a-f]{12}")
_REQUEST_ID = re.compile(r"[0-9a-f]{32}")


class FrameError(ValueError):
    """A frame was malformed, too large, or inconsistent with the outstanding command."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FrameError("Duplicate JSON field.")
        result[key] = value
    return result


def _finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise FrameError("Non-finite JSON number.")
    return result


def encode_frame(value: dict) -> bytes:
    """Encode a single bounded frame, including the terminating newline."""
    try:
        data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as error:
        raise FrameError("Unserialisable message.") from error
    if len(data) > MAX_FRAME:
        raise FrameError("Oversized frame.")
    return data + b"\n"


def decode_frame(raw: bytes) -> dict:
    """Read exactly one frame, refusing duplicate keys and non-finite JSON numbers."""
    if len(raw) > MAX_FRAME + 1 or not raw.endswith(b"\n") or b"\n" in raw[:-1]:
        raise FrameError("Expected one bounded JSON line.")
    return decode_object(raw)


def decode_object(raw: bytes) -> dict:
    """Decode bytes already checked against their transport or artifact size limit."""
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
    except (ValueError, RecursionError) as error:
        raise FrameError("Invalid JSON frame.") from error
    if type(value) is not dict:
        raise FrameError("Expected a JSON object.")
    return value


def check_request(message: dict) -> None:
    """Verify a closed command envelope before interpreting its operation arguments."""
    if (message.keys() != REQUEST_KEYS or type(message["version"]) is not int or message["version"] != VERSION
            or type(message["op"]) is not str or message["op"] not in OPERATIONS
            or type(message["run_id"]) is not str or not _RUN_ID.fullmatch(message["run_id"])
            or type(message["request_id"]) is not str or not _REQUEST_ID.fullmatch(message["request_id"])
            or type(message["expected_step"]) is not int or not 0 <= message["expected_step"] <= MAX_STEP
            or type(message["arguments"]) is not dict):
        raise FrameError("Invalid command envelope.")


def make_request(run_id: str, request_id: str, op: str, step: int, arguments: dict) -> dict:
    """Create a command for the precise run and step."""
    command = {"version": VERSION, "op": op, "run_id": run_id, "request_id": request_id,
               "expected_step": step, "arguments": arguments}
    check_request(command)
    return command


def make_reply(command: dict, *, result: dict | None = None, error: str | None = None) -> dict:
    """Echo a validated command with its result or a fixed, non-sensitive error code."""
    reply = {key: value for key, value in command.items() if key != "arguments"}
    if error is None:
        reply.update(status="ok", completed_step=command["expected_step"] + (command["op"] == "update"),
                     result=result if result is not None else {})
    else:
        reply.update(status="error", completed_step=command["expected_step"], result={"code": error})
    check_reply(command, reply)
    return reply


def check_reply(command: dict, reply: dict) -> None:
    """Refuse responses that cannot be the result of the sole outstanding command."""
    if (reply.keys() != REPLY_KEYS or any(type(reply[key]) is not type(command[key]) or reply[key] != command[key]
            for key in REQUEST_KEYS - {"arguments"}) or type(reply["completed_step"]) is not int
            or not 0 <= reply["completed_step"] <= MAX_STEP or type(reply["result"]) is not dict):
        raise FrameError("Unexpected reply identity.")
    if reply["status"] == "ok":
        if reply["completed_step"] != command["expected_step"] + (command["op"] == "update"):
            raise FrameError("Unexpected completed step.")
    elif reply["status"] == "error":
        result = reply["result"]
        if (reply["completed_step"] != command["expected_step"] or result.keys() != {"code"}
                or type(result["code"]) is not str or result["code"] not in ERROR_CODES):
            raise FrameError("Invalid error reply.")
    else:
        raise FrameError("Unknown response status.")
