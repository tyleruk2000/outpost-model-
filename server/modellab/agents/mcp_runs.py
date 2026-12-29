"""Agent runs against an MCP server: the tasks, their checks, the two methods and their comparison.

A run of kind ``mcp`` asks the server for its tools (exchange 1), then uses one of two
methods with the same host checks (`mcp_tools.McpTools`): the tool loop offers them to
the model through Ollama's tools field; code mode (`code_mode.pattern`) offers them as a
typed interface and runs the program the model writes in the lab's interpreter. The server is the lab's own MCP handler, called in process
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
from .code_mode import pattern as code_mode
from .runner import END_REASONS, Ended, Run, finish, tool_loop
from .tasks import describe_rule

SOURCES = ("practice", "lab")
SYSTEM = ("You answer questions about a model lab's training runs and datasets. Use the tools; never guess a number. "
          "When you know the answer, reply in one or two sentences.")
METHODS = {
    "tool_loop": {"title": "Tool calls", "short": "The model asks for one or more tools in each reply, through Ollama's tools field, until it answers."},
    "code_mode": {"title": "Code mode", "short": "The model writes one short program against the tools; the lab's interpreter runs it and sends back what it printed."},
}
# Both methods in one batch: every repeat of the tool loop, then every repeat of code mode, on the same seeds.
BOTH = "both"


def methods_for(pattern: str) -> tuple[str, ...]:
    """The methods one batch runs, in order."""
    return tuple(METHODS) if pattern == BOTH else (pattern,)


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
    exchanges = (record.get("mcp") or {}).get("exchanges") or []
    record["totals"]["mcp_calls"] = sum(1 for e in exchanges if e["method"] == "tools/call")
    if record["pattern"] == "code_mode":
        record["totals"].update(code_mode.totals(record))
    run.save()


def execute(run: Run, task: dict, log=None) -> None:
    """One run of one method (the tool loop or code mode) on one task, against the run's MCP source.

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
        if run.record["pattern"] == "code_mode":
            answer_text = code_mode.code_mode(run, task["question"], backend)
        else:
            answer_text = tool_loop(run, task["question"], system=SYSTEM, backend=backend)
        run.record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        run.record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason,
                          ended_detail=end.detail)
    _finish(run, answer_text, task)


def discover(source: str, data_dir: Path, log=None) -> dict:
    """`tools/list` sent for the screen, nothing saved and nothing sent to a model: the
    exact bytes both ways, the tools as listed, the Ollama tools field they become (the
    tool loop) and the typed interface they become (code mode; None when a name cannot be
    offered to a program)."""
    from .code_mode.interface import typed_interface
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
            "error": exchange["error"], "tools": listed, "ollama_tools": [ollama_tool(t) for t in readable],
            "interface": _interface(typed_interface, readable)}


def _interface(typed_interface, tools: list[dict]) -> str | None:
    try:
        return typed_interface(tools) if tools else None
    except ValueError:
        return None


# ---- the comparison, from saved runs only ----

# How each figure was got, and whose count it is (the design's table "What is measured and how it is labelled").
LABELS = {
    "runs": {"label": "counted by the lab", "how": "Counted from the saved runs shown."},
    "passed": {"label": "counted by the lab",
               "how": "The code check on each saved run, over the runs shown, with their count."},
    "model_calls": {"label": "counted by the lab", "how": "Counted from each run's saved model calls."},
    "mcp_calls": {"label": "counted by the lab", "how": "Counted from each run's saved tools/call exchanges."},
    "prompt_tokens": {"label": "reported by Ollama", "how": "Ollama's prompt_eval_count, added over a run's calls."},
    "output_tokens": {"label": "reported by Ollama", "how": "Ollama's eval_count, added over a run's calls."},
    "wall_ms": {"label": "measured on this computer",
                "how": "The lab's clock on this computer, from a run's start to its check."},
    "programs": {"label": "counted by the lab", "how": "The programs a code-mode run tried (its rounds)."},
    "program_steps": {"label": "counted by the lab",
                      "how": "Counted by the lab's interpreter: parse-tree nodes walked, added over a run's programs."},
    "refusals": {"label": "counted by the lab", "how": "Programs refused before they ran."},
    "not_called": {"label": "counted by the lab",
                   "how": "Programs that only defined functions and called none of them, so nothing ran; the model "
                          "was told, as it is told of a refusal."},
    "limits": {"label": "counted by the lab", "how": "Programs ended by one of the interpreter's limits."},
    "fewest_calls": {"label": "worked out", "how": "From the task's design, not from any run."},
}
CAVEAT = ("Each row is repeats of one method on one task, with one model and the same settings. A difference "
          "between two rows shows what happened in these saved runs, not why it arose, and not what another "
          "model, task or number of repeats would show.")
# Settings that make two runs comparable: every setting the run was made with except its seed.
_VARIED = ("seed",)


def _figures(values: list) -> dict:
    """Median, least, most and total of one figure over a row's runs (all None when there are none)."""
    if not values:
        return {"median": None, "min": None, "max": None, "total": None}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {"median": median, "min": ordered[0], "max": ordered[-1], "total": sum(ordered)}


def _reported(record: dict, key: str) -> tuple[int, int]:
    """A run's total of one of Ollama's counts, and how many of its calls did not report it."""
    values = [(c.get("usage") or {}).get(key) for c in record["calls"]]
    return sum(v for v in values if type(v) is int), sum(1 for v in values if type(v) is not int)


def compare(records: list[dict]) -> dict:
    """One row per task, method, model and source, over the saved MCP runs that ran to their end.

    A run still running, left running by a lab that stopped during it (marked ``left_running``
    when read, `AgentsLab.record`), stopped by the person or failed by the lab is left out of the
    figures and counted in ``left_out``. Every number is read from the saved records;
    nothing is sent to a model or a server."""
    order = {t["id"]: i for i, t in enumerate(_data()["tasks"])}
    methods = list(METHODS)
    groups: dict[tuple, dict] = {}
    for record in records:
        if record.get("kind") != "mcp" or record.get("pattern") not in METHODS:
            continue
        settings = {k: v for k, v in (record.get("settings") or {}).items() if k not in _VARIED}
        key = (record["task"]["id"], record["pattern"], record["model"]["name"], settings.get("source"),
               record["model"].get("digest"), json.dumps(settings, sort_keys=True))
        row = groups.setdefault(key, {"records": [], "settings": settings,
                                      "left_out": {"running": 0, "left_running": 0, "stopped": 0, "failed": 0}})
        if record.get("state") == "complete" and record.get("totals"):
            row["records"].append(record)
        else:
            state = record.get("state")
            if record.get("left_running"):
                state = "left_running"  # saved as running, but nothing in this lab is running it
            row["left_out"][state if state in ("running", "left_running", "stopped") else "failed"] += 1
    rows = []
    for (task_id, method, model, source, digest, _), group in sorted(
            groups.items(), key=lambda item: (order.get(item[0][0], len(order)), item[0][0], item[0][2],
                                              str(item[0][3]), str(item[0][4]), item[0][5],
                                              methods.index(item[0][1]))):
        runs = group["records"]
        checks = [(r.get("check") or {}).get("passed") for r in runs]
        prompt = [_reported(r, "prompt_eval_count") for r in runs]
        output = [_reported(r, "eval_count") for r in runs]
        left_out = sum(group["left_out"].values())
        row = {
            "task_id": task_id, "method": method, "model": model, "digest": digest, "source": source,
            "settings": group["settings"],
            "runs": len(runs), "passed": checks.count(True), "not_checked": checks.count(None),
            # "Every repeat passed" only when every run of the row ran to its end, was checked and passed.
            "all_passed": (False if left_out or False in checks else None if None in checks or not runs else True),
            "seeds": sorted(r["settings"]["seed"] for r in runs), "batches": len({r["group"] for r in runs}),
            "run_ids": [r["id"] for r in runs], "left_out": group["left_out"], "left_out_total": left_out,
            "model_calls": _figures([len(r["calls"]) for r in runs]),
            "mcp_calls": _figures([sum(1 for e in (r.get("mcp") or {}).get("exchanges") or []
                                       if e["method"] == "tools/call") for r in runs]),
            "prompt_tokens": _figures([total for total, _ in prompt]),
            "output_tokens": _figures([total for total, _ in output]),
            "unreported_calls": sum(missing for _, missing in prompt) + sum(missing for _, missing in output),
            "wall_ms": _figures([r["totals"]["wall_ms"] for r in runs]),
            "code_mode": None,
        }
        if method == "code_mode":
            programs = [code_mode.totals(r) for r in runs]
            row["code_mode"] = {
                "programs": _figures([p["programs"] for p in programs]),
                "program_steps": _figures([p["program_steps"] for p in programs]),
                "refusals": sum(p["refusals"] for p in programs), "not_called": sum(p["not_called"] for p in programs),
                "limits": sum(p["limits"] for p in programs),
                "program_errors": sum(p["program_errors"] for p in programs),
                "crashes": sum(p["crashes"] for p in programs),
                "no_program": sum(1 for p in programs if p["no_program"]),
            }
        rows.append(row)
    fewest = {t["id"]: {**t["fewest_calls"], "note": t["fewest_note"]} for t in _data()["tasks"]}
    return {"rows": rows, "fewest_calls": fewest, "labels": LABELS, "caveat": CAVEAT}
