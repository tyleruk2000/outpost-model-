"""`/api/agents/mcp`: the MCP tab's tasks and sources, tool discovery, and a run's MCP bytes.

Nothing here contacts Ollama. Listing the tools sends one `tools/list` to the lab's own
MCP handler in process (no socket) and saves nothing; reading a run's MCP exchange reads
its saved file, checked against the SHA-256 in the record, and calls nothing.
"""

from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from modellab.errors import LabError

from . import mcp_runs, store, tools
from .code_mode import host as code_mode_host
from .code_mode import pattern as code_mode
from .code_mode.interpreter import SUBSET, Limits
from .mcp_client import MAX_REPLY_BYTES, call_log, switch_on
from .mcp_tools import MAX_RESULT_CHARS
from .service import MAX_BUDGET, MAX_REPEATS

router = APIRouter(prefix="/api/agents")


class ListRequest(BaseModel):
    """Which server to ask for its tools."""
    model_config = ConfigDict(extra="forbid")
    source: Literal["practice", "lab"]


@router.get("/mcp")
def overview(request: Request):
    """The tasks with their worked-out checks, the methods, limits and which sources can be used now."""
    return {
        "tasks": [{**t, "rule": mcp_runs.describe(t)} for t in mcp_runs.tasks()],
        "methods": mcp_runs.METHODS, "system": mcp_runs.SYSTEM, "verdicts": tools.VERDICTS,
        "code_mode": {"rules": code_mode.RULES, "subset": SUBSET, "extraction": code_mode.EXTRACTION,
                      "limits": Limits().to_dict(),
                      # The operating system's limits on the program's process (`code_mode/child.py`):
                      # CPU everywhere it can be set; memory only on Linux (macOS does not enforce it).
                      "process": {"cpu_seconds": code_mode_host.CPU_SECONDS,
                                  "memory_bytes": code_mode_host.MEMORY_BYTES}},
        "limits": {"repeats": MAX_REPEATS, "budget": MAX_BUDGET, "max_reply_bytes": MAX_REPLY_BYTES,
                   "max_result_chars": MAX_RESULT_CHARS},
        "sources": {"practice": True, "lab": switch_on(request.app.state.data_dir)},
    }


@router.post("/mcp/list")
def list_tools(body: ListRequest, request: Request):
    """Send `tools/list` to the chosen server in process and show both sides; nothing is saved."""
    return mcp_runs.discover(body.source, request.app.state.data_dir, log=call_log(request.app))


@router.get("/runs/{run_id}/mcp/{number}/{side}")
def raw(run_id: str, number: int, side: Literal["request", "response"], request: Request):
    """The exact bytes of one MCP exchange of a saved run, as sent or received."""
    return Response(store.load_mcp(request.app.state.data_dir, run_id, number, side), media_type="application/json")


@router.get("/mcp/compare")
def compare(request: Request):
    """The two methods compared over this lab's saved MCP runs; reads files only. Each run is read
    as its own page reads it, so one a stopped lab left running is marked ``left_running``."""
    lab = request.app.state.agents
    records = []
    for name in store.names(request.app.state.data_dir):
        try:
            records.append(lab.record(name))
        except LabError:
            continue
    return mcp_runs.compare(records)
