"""The process that runs one wake of an agent that sleeps.

The lab's server starts it through ``child_exchange.exchange`` (``python -B -P -m
modellab.agents.actor_worker``) with the lab's minimal environment and the two Ollama
settings only. It:

1. imports what it needs, then writes ``READY`` (the parent measures the cold start up
   to these bytes);
2. reads one request: a 4-byte big-endian length, then ``{"version": 1, "data_dir",
   "actor", "crash_at", "parent"}``;
3. watches its parent: from then on, every 50 ms, if ``os.getppid()`` is no longer the
   process that started it (the lab was killed), it ends at once with ``ORPHANED``,
   before it writes anything more (a whole-file write in progress lands or does not);
4. takes the actor's lock (``actor_state.take_lock``) without waiting; if another process
   holds it, it reports ``outcome: "locked"`` and touches nothing; if the folder cannot be
   locked at all, it reports ``outcome: "failed"`` with the reason and touches nothing;
5. runs ``actor_turn.handle_wake`` and writes its report as one JSON object, then exits:
   that exit is the agent going to sleep. Nothing of the agent is kept anywhere but in
   its files.

A crash at a chosen point is this process sending itself SIGKILL (``actor_turn.crash``).
"""

import json
import os
import struct
import sys
import threading
import time

READY = b"actor-ready\n"
LENGTH = struct.Struct(">I")
MAX_REQUEST = 8 * 1024
# The exit status when the lab that started this process has gone.
ORPHANED = 75
WATCH_SECONDS = 0.05


def _read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise SystemExit(2)
        data.extend(chunk)
    return bytes(data)


def _request(stream) -> dict:
    (size,) = LENGTH.unpack(_read_exact(stream, LENGTH.size))
    if size > MAX_REQUEST:
        raise SystemExit(2)
    request = json.loads(_read_exact(stream, size))
    if not isinstance(request, dict) or request.get("version") != 1 or not isinstance(request.get("data_dir"), str) \
            or not isinstance(request.get("actor"), str) or type(request.get("parent")) is not int \
            or not (request.get("crash_at") is None or isinstance(request["crash_at"], str)):
        raise SystemExit(2)
    return request


def watch_parent(parent: int) -> None:
    """End this process at once if the process that started it is no longer its parent."""
    if os.getppid() != parent:
        os._exit(ORPHANED)

    def watch():
        while True:
            time.sleep(WATCH_SECONDS)
            if os.getppid() != parent:
                os._exit(ORPHANED)

    threading.Thread(target=watch, name="actor-parent-watch", daemon=True).start()


def main() -> int:
    from pathlib import Path

    from modellab.agents import actor_state, actor_turn
    from modellab.agents.ollama_tools import AgentOllama
    from modellab.errors import LabError

    out = sys.stdout.buffer
    out.write(READY)
    out.flush()
    ready_cpu = time.process_time()
    request = _request(sys.stdin.buffer)
    watch_parent(request["parent"])
    data_dir, name = Path(request["data_dir"]), request["actor"]
    try:
        lock = actor_state.take_lock(data_dir, name)
    except LabError as refused:  # the folder cannot be locked: nothing is read or written
        report = {"version": 1, "turns": [], "measures": None, "outcome": "failed",
                  "error": {"code": refused.code, "message": refused.message, "hint": refused.hint}}
    else:
        if lock is None:
            holder = actor_state.lock_holder(data_dir, name) or {}
            report = {"version": 1, "turns": [], "measures": None, "outcome": "locked",
                      "error": {"code": "actor_locked", "message": f"Another process ({holder.get('pid', 'not known')}) still holds this agent.",
                                "hint": "Wait for it to finish."}}
        else:
            actor_state.note_holder(lock, {"pid": os.getpid(), "parent": request["parent"]})
            report = actor_turn.handle_wake(data_dir, name, AgentOllama(), crash_at=request["crash_at"])
    report.update(ready_cpu_s=round(ready_cpu, 4), pid=os.getpid())
    out.write(json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
