"""Agent runs against an MCP server: the tasks, their checks, and the tool-loop method.

A run of kind ``mcp`` asks the server for its tools (exchange 1), offers them to the
model through Ollama's tools field, and runs the tool loop with the host's checks
(`mcp_tools.McpTools`). The server is the lab's own MCP handler, called in process
(`mcp_client`): the practice records by default, or this lab's own records while the
person has switched the MCP server on in Settings. A run on this lab's records holds
the person's records (counts, losses, public dataset names), so its record says so.

Each task's answer is worked out by code from the records the server serves, when the
task is read, never typed by hand: for the practice records it is the same every time,
and a test works it out again from the fixture file. A run passes when its answer holds
that number (and run id) and the server answered every tool call a right run needs.
"""

import json
from functools import cache
from pathlib import Path

from modellab.errors import LabError
from modellab.mcp_server.records import LabRecords, PracticeRecords, Records

from .mcp_client import McpClient, switch_on
from .mcp_tools import McpTools
from .runner import END_REASONS, Ended, Run, finish, tool_loop
from .tasks import describe_rule

SOURCES = ("practice", "lab")
SYSTEM = ("You answer questions about a model lab's training runs and datasets. Use the tools; never guess a number. "
          "When you know the answer, reply in one or two sentences.")
METHODS = {
    "tool_loop": {"title": "Tool calls", "short": "The model asks for one or more tools in each reply, through Ollama's tools field, until it answers."},
}


@cache
def _data() -> dict:
    return json.loads((Path(__file__).parent / "mcp_tasks.json").read_text(encoding="utf-8"))


# ---- answers worked out from the records ----

def _dataset_named(records: Records, name: str) -> dict | None:
    return next((d for d in records.datasets() if d["name"] == name), None)


def _final_val_loss(run: dict | None) -> float | None:
    evaluations = [e for e in (run or {}).get("evaluations") or [] if e.get("val_loss") is not None]
    return evaluations[-1]["val_loss"] if evaluations else None


def answer(spec: dict, records: Records) -> tuple[dict, list[dict]] | str:
    """A task's check rule and the tool calls a right run needs, worked out from ``records``;
    or why the records cannot answer it."""
    kind = spec["kind"]
    if kind == "train_chars":
        found = _dataset_named(records, spec["dataset"])
        if found is None or found["train_chars"] is None:
            return f"These records hold no dataset named “{spec['dataset']}” with a training split."
        return {"number": found["train_chars"]}, [{"tool": "list_datasets", "arguments": {}}]
    if kind == "lowest_final_val_loss":
        found = _dataset_named(records, spec["dataset"])
        if found is None:
            return f"These records hold no dataset named “{spec['dataset']}”."
        ids = [r["id"] for r in records.runs() if r["dataset_id"] == found["id"]]
        finals = [(loss, run_id) for run_id in ids if (loss := _final_val_loss(records.run(run_id))) is not None]
        if not finals:
            return f"No run in these records trained on “{spec['dataset']}” has an evaluation."
        loss, best = min(finals)
        needs = [{"tool": "list_datasets", "arguments": {}}, {"tool": "list_runs", "arguments": {}},
                 *({"tool": "get_run", "arguments": {"run_id": run_id}} for run_id in ids)]
        return {"number": loss, "text": [best]}, needs
    if kind == "val_loss_drop":
        evaluations = [e for e in (records.run(spec["run"]) or {}).get("evaluations") or [] if e.get("val_loss") is not None]
        if len(evaluations) < 2:
            return f"These records hold no run {spec['run']} with two evaluations."
        drop = round(evaluations[0]["val_loss"] - evaluations[-1]["val_loss"], 6)
        return {"number": drop}, [{"tool": "get_run", "arguments": {"run_id": spec["run"]}}]
    raise ValueError(f"Unknown answer kind {kind!r}")


def _records(source: str, data_dir: Path) -> Records:
    return PracticeRecords() if source == "practice" else LabRecords(data_dir)


def _with_answer(task: dict, records: Records) -> dict:
    worked = answer(task["answer"], records)
    if isinstance(worked, str):
        return {**task, "check": None, "needs_calls": [], "unanswerable": worked}
    rule, needs = worked
    return {**task, "check": rule, "needs_calls": needs, "unanswerable": None}


def tasks() -> list[dict]:
    """Every task with its answer worked out from the practice records."""
    records = PracticeRecords()
    return [_with_answer(t, records) for t in _data()["tasks"]]


def task_for(task_id: str, source: str, data_dir: Path) -> dict:
    """One task, its answer worked out from the records this run's server will serve."""
    found = next((t for t in _data()["tasks"] if t["id"] == task_id), None)
    if found is None:
        raise LabError("agents_task_missing", "There is no MCP task with this id.", status=404)
    if source not in SOURCES:
        raise LabError("agents_settings", "Choose practice records or this lab's records.", status=422)
    if source == "lab" and not switch_on(data_dir):
        raise refused_while_off()
    return _with_answer(found, _records(source, data_dir))


def refused_while_off() -> LabError:
    return LabError("agents_mcp_off", "This lab's records are served only while the lab's MCP server is switched on.",
                    "Switch it on in Settings, or choose the practice records.", 403)


def describe(task: dict) -> str:
    """The check in one sentence: the answer's rule and the calls a right run needs."""
    if task["check"] is None:
        # The reason itself is the check's reason (`_finish`), so the screen says it once.
        return "No check: the records this run's server serves cannot answer the task."
    calls = ", ".join(f"{c['tool']}({', '.join(f'{k}={v}' for k, v in c['arguments'].items())})" for c in task["needs_calls"])
    return describe_rule(task["check"])[:-1] + f", and the server answered {calls}."


# ---- one run ----

def _finish(run: Run, answer_text: str | None, task: dict) -> None:
    """The code check on the answer (``tasks.check``), then the trajectory check: every
    tool call a right run needs was sent and answered by the server (verdict ran)."""
    finish(run, answer_text, task["check"] or {})
    record = run.record
    if task["check"] is None:
        record["check"] = {"passed": None, "reasons": [task["unanswerable"]], "rule": describe(task)}
    else:
        answered = [{"tool": s["tool"], "arguments": s["arguments"]} for s in record["steps"]
                    if s["kind"] == "tool" and s["verdict"] == "ran"]
        missing = [need for need in task["needs_calls"] if need not in answered]
        reasons = record["check"]["reasons"] + [
            f"The server never answered {need['tool']} {json.dumps(need['arguments'])}, which a right run needs."
            for need in missing]
        record["check"] = {"passed": not reasons, "reasons": reasons, "rule": describe(task),
                           "trajectory": {"needed": task["needs_calls"], "missing": missing}}
    run.save()


def execute(run: Run, task: dict, log=None) -> None:
    """One run of the tool-loop method on one task, against the run's MCP source.

    ``log`` is the running lab's MCP call log (`mcp_client.call_log`), told of calls to this lab's records."""
    source = run.settings["source"]
    with run.lock:
        run.record["mcp"] = {"source": source, "server": None, "tools": [], "exchanges": []}
        if source == "lab":
            run.record["holds_lab_records"] = True
    run.save()
    backend = McpTools(McpClient.in_process(source, run.data_dir, log=log), run)
    answer_text = None
    try:
        backend.discover()
        answer_text = tool_loop(run, task["question"], system=SYSTEM, backend=backend)
        run.record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        run.record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason,
                          ended_detail=end.detail)
    _finish(run, answer_text, task)


def discover(source: str, data_dir: Path, log=None) -> dict:
    """`tools/list` sent for the screen, nothing saved and nothing sent to a model: the
    exact bytes both ways, the tools as listed, and the Ollama tools field they become."""
    from .mcp_tools import ollama_tool

    if source not in SOURCES:
        raise LabError("agents_settings", "Choose practice records or this lab's records.", status=422)
    if source == "lab" and not switch_on(data_dir):
        raise refused_while_off()
    exchange = McpClient.in_process(source, data_dir, log=log).list_tools()
    listed = (exchange["result"] or {}).get("tools")
    listed = [t for t in listed if isinstance(t, dict)] if isinstance(listed, list) else []
    readable = [t for t in listed if isinstance(t.get("name"), str) and isinstance(t.get("inputSchema"), dict)]
    return {"source": source, "status": exchange["status"], "headers": exchange["headers"],
            "request": exchange["request"].decode("utf-8"), "response": exchange["response"].decode("utf-8", "replace"),
            "request_bytes": len(exchange["request"]), "response_bytes": len(exchange["response"]),
            "error": exchange["error"], "tools": listed, "ollama_tools": [ollama_tool(t) for t in readable]}
