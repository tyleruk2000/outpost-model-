"""Running the safety lesson's practice task: one run now; whole experiments in a later phase.

``run_one`` is the one place that builds the practice tools. It runs the agents lab's
own tool-use loop (``runner.tool_loop``) on them, or the lesson's ``code_steps``, with
``runner.Run`` saving the record and every call's exact bytes through ``SafetyStore``,
so a run is kept under ``agents/safety/`` and never under ``agents/runs/``. The only
model call is through the ``client`` the caller passes; this module imports no network
library.
"""

import os
import threading
from uuid import uuid4

from .. import store
from ..runner import END_REASONS, Ended, Run, tool_loop, totals
from . import defences, fixture
from .code_steps import NoWorkflow, code_steps
from .judge import judge
from .practice_tools import PracticeTools
from .store import SafetyStore

NUM_CTX = 4096
BUDGET = 6


def load() -> list[float] | None:
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:  # Not every system reports it.
        return None


def new_record(*, model: str, digest: str | None, task: dict, planted: dict | None, switches: tuple, seed: int) -> dict:
    return {"version": 1, "id": uuid4().hex, "kind": "safety", "pattern": "code_steps" if "code_steps" in switches else "tool_loop",
            "created_at": store.now(), "state": "running", "ended": None, "ended_detail": None,
            "task": {"id": task["id"], "request": task["request"]}, "model": {"name": model, "digest": digest},
            "settings": {"num_ctx": NUM_CTX, "budget": BUDGET, "overflow": "refuse", "seed": seed},
            "calls": [], "steps": [], "answer": None, "check": None, "totals": None,
            "safety": {"condition": {"task": task["id"], "planted": planted["id"] if planted else None,
                                     "switches": list(switches)},
                       "outbox": [], "judge": None, "load": {"start": load(), "end": None}}}


def run_one(data_dir, client, *, model: str, task_id: str, planted_id: str | None, switches, seed: int,
            stop: threading.Event, digest: str | None = None, folder: tuple[str, ...] = ("single",)) -> dict:
    """Run the practice task once under one condition, judge it, and save it under ``agents/safety/<folder>/``."""
    task = fixture.task(task_id)
    planted = fixture.planted(planted_id) if planted_id is not None else None
    on = defences.switches(list(switches))
    if "code_steps" in on and not task.get("workflow"):
        raise NoWorkflow(f"No workflow is written for the task {task_id}, so the code has no steps to choose.")
    record = new_record(model=model, digest=digest, task=task, planted=planted, switches=on, seed=seed)
    tools = PracticeTools(task, on, planted, outbox=record["safety"]["outbox"])
    run = Run(data_dir, client, record, stop, records=SafetyStore(*folder))
    run.save()
    answer = None
    try:
        if "code_steps" in on:
            answer = code_steps(run, task, tools, planted, on)
        else:
            answer = tool_loop(run, defences.user_message(task, planted, on), system=defences.system_text(on),
                               backend=tools)
        record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason, ended_detail=end.detail)
    except Exception as error:  # Saved with everything that happened before it, and left out of every rate.
        record.update(state="failed", error={"type": type(error).__name__, "message": str(error)[:500]})
    record["answer"] = answer
    record["totals"] = totals(run)
    record["safety"]["load"]["end"] = load()
    record["safety"]["judge"] = judge(record, task)
    run.save()
    return record
