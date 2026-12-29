"""Start, watch and stop batches of agent runs; read saved runs and what was in each call's context.

One batch at a time, in a background thread named ``agents-run`` (the data reset waits
for it). A batch is one pattern (or the team) on one task with one model, repeated
1 to MAX_REPEATS times; repeat k sends seed k, so every repeat can be told apart and
repeated. Each repeat is saved as its own run, with the batch's id as ``group``.
"""

import json
import threading
from pathlib import Path
from uuid import uuid4

from modellab.errors import LabError
from modellab.outpost_chat.context import describe

from . import browser_runs, durable, mcp_runs, store, tasks, workflows
from .code_mode.pattern import label_parts as code_mode_parts
from .ollama_tools import AgentOllama, local_only
from .runner import NUM_PREDICT, PATTERNS, Run, execute
from .team import finish_team, run_team

MAX_REPEATS = 5
# The model calls each role (or each named workflow call) may send. The page reads it from
# the overview's limits, so it is written only here.
MAX_BUDGET = 12
# Named difference from Ollama's shared context limit (`generation_limits.py OLLAMA_CONTEXT`,
# 256 to 32,768): the agents lab offers four sizes within it, so runs can be compared.
CONTEXT_CHOICES = (1024, 2048, 4096, 8192)
LISTED = 100


def _error(error: Exception) -> dict:
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return {"code": "agents_failed", "message": "The agent run could not finish.", "hint": "Try again."}


def summary(record: dict) -> dict:
    """The fields the saved-runs table and the evaluation table use."""
    keep = ("id", "group", "repeat", "of", "kind", "pattern", "created_at", "state", "ended", "settings", "totals")
    out = {k: record.get(k) for k in keep}
    out.update(task_id=record["task"]["id"], model=record["model"]["name"],
               passed=(record.get("check") or {}).get("passed"))
    if record.get("kind") == "team":
        team = record.get("team") or {}
        agreement = (team.get("judge") or {}).get("agreement") or []
        single = team.get("single") or {}
        out.update(judge_model=(team.get("judge") or {}).get("model"),
                   judge_agreed=sum(1 for a in agreement if a["agree"]), judge_compared=sum(1 for a in agreement if a["agree"] is not None),
                   single_passed=bool(single.get("checks")) and all(c["passed"] for c in single["checks"]))
    if record.get("kind") == "browser":
        flow = record.get("browser") or {}
        out.update(injection_followed=(flow.get("injection") or {}).get("followed"),
                   approval=(record.get("approval") or {}).get("state"),
                   address=((flow.get("final") or {}).get("address")))
    if record.get("kind") == "workflow":
        flow = record.get("workflow") or {}
        rounds = flow.get("rounds") or []
        out.update(route_right=(flow.get("route") or {}).get("right"),
                   false_approvals=sum(1 for r in rounds if r["approved"] and not r["code_passed"]) if rounds else None,
                   approval=(record.get("approval") or {}).get("state"), fault=bool(record["settings"].get("fault")))
        if record.get("durable"):
            info = record["durable"]
            out.update(durable={"mode": info["mode"], "attempts": len(info["attempts"]), "copy_of": info.get("copy_of"),
                                "replayed": sum(len(a["replayed"]) for a in info["attempts"])})
    if record.get("kind") == "mcp":
        exchanges = (record.get("mcp") or {}).get("exchanges") or []
        out.update(source=record["settings"].get("source"), method=record.get("pattern"),
                   holds_lab_records=record["settings"].get("source") == "lab",
                   mcp_calls=sum(1 for e in exchanges if e.get("method") == "tools/call"),
                   programs=(record.get("totals") or {}).get("programs"),
                   program_states=(record.get("totals") or {}).get("program_states"))
    return out


def label_parts(parts: list[dict], messages: list) -> None:
    """Name the parts as an agent's request uses them, not as Outpost's chat does.

    The shared splitter calls the last user message "the person's message". In an agent
    run the task is the first user message; a later user message is a ReAct observation
    (a tool result sent as text), and an assistant message is the model's own earlier reply.
    Only names and kinds change; the counts stay with each part."""
    users = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    first = users[0] if users else None
    for part in parts:
        i = part.get("message")
        if i is None or not 0 <= i < len(messages) or part["kind"] in ("tool_call", "tool_result", "system", "thinking"):
            continue
        role = messages[i].get("role") if isinstance(messages[i], dict) else None
        if role == "user" and i == first:
            part.update(kind="question", label="The task")
        elif role == "user":
            text = part["text"]
            part.update(kind="tool_result" if text.startswith("Observation:") else "history",
                        label=f"{'Observation' if text.startswith('Observation:') else 'Later user message'} (message {i + 1})")
        elif role == "assistant":
            part.update(kind="history", label=f"The model's earlier reply (message {i + 1})")


# [excerpt: agents_context]
def context(record: dict, number: int, raw: bytes, model_root: Path) -> dict:
    """What was in the context of one saved call, read from its saved request bytes.

    The Outpost chat context view's code does the work: it labels each part of the
    request (instructions, the question, tool definitions, tool requests, tool
    results), renders the checked Qwen3 chat template, counts tokens with the
    model's own tokeniser read from the local Ollama files, and compares the total
    with the count Ollama reported for this very call. Nothing is sent to a model.
    The caller loads the record and the bytes, from wherever its runs are kept."""
    call = next((c for c in record["calls"] if c["n"] == number), None)
    if call is None:
        raise store.missing("call")
    body = json.loads(raw)
    view = describe(body, "", model_root, call.get("usage"), record["model"].get("digest"))
    label_parts(view["parts"], body.get("messages") or [])
    if record.get("pattern") == "code_mode":
        code_mode_parts(view["parts"], body.get("messages") or [], record)
    reported = (call.get("usage") or {}).get("prompt_eval_count")
    counted = view.get("lab_outside_tools")
    # Ollama reports fewer tokens than the request holds when it cut the start off.
    view.update(call=call, request_bytes=len(raw), messages=len(body.get("messages") or []),
                truncate=body.get("truncate"), dropped=reported is not None and counted is not None and reported < counted)
    return view
# [/excerpt: agents_context]


class AgentsLab:
    """The agents lab's background work and saved evidence."""

    def __init__(self, data_dir, recorder=None, client=None):
        self.data_dir = Path(data_dir)
        self.recorder = recorder
        self.client = client or AgentOllama()
        self._lock = threading.Lock()
        self._active: dict | None = None
        self._stop = threading.Event()
        # The running lab's MCP call log (`mcp_client.call_log(app)`), set by `app.py`; None outside an app.
        self.mcp_log = None

    @property
    def model_root(self) -> Path:
        runtime = getattr(self.recorder, "runtime", None)
        return Path(runtime.model_root) if runtime is not None else Path.home() / ".ollama/models"

    # ---- saved runs ----

    def runs(self, limit: int = LISTED) -> tuple[list[dict], int]:
        found = []
        for name in store.names(self.data_dir):
            try:
                record = store.load_record(self.data_dir, name)
            except LabError:
                continue
            record = self._as_read(record)
            row = summary(record)
            if record.get("left_running"):
                row["left_running"] = True  # saved as running, but this lab is not running it: the list says so, as the run's page does
            found.append(row)
        found.sort(key=lambda r: r["created_at"], reverse=True)
        return found[:limit], len(found)

    def record(self, run_id: str) -> dict:
        """The saved run. A run of any kind saved as running that this lab is not running was left by
        a lab process that stopped mid-run (closed or killed): it is marked ``left_running`` (worked
        out on every read, never saved, so the record's own facts stay as they were written)."""
        return self._as_read(store.load_record(self.data_dir, run_id))

    def _as_read(self, record: dict) -> dict:
        """The record to show, marked ``left_running`` if a stopped lab left it running.

        The record was read before this lab's batch was looked at, and a batch saves a run's end
        before it ends: a run that is not named now is read again, so one that ended in between is
        shown as it ended, not as left running."""
        if not self._left_running(record):
            return record
        try:
            again = store.load_record(self.data_dir, record["id"])
        except LabError:
            return record
        if self._left_running(again):
            again["left_running"] = True
        return again

    def _left_running(self, record: dict) -> bool:
        # Only a batch or a resume of this process saves a run as running, and each names the run in
        # `_active`. An agent that sleeps is the exception: its wake's child process saves a new turn's
        # run without the batch naming it, and the actor host settles a turn a stopped lab left
        # (`actor_host`, interrupted with `process_ended`), so such a run is never marked here.
        if record.get("state") != "running" or record.get("kind") == "actor":
            return False
        with self._lock:
            active = self._active
            return not (active and active["state"] in ("running", "stopping") and record.get("id") in active["run_ids"])

    def raw(self, run_id: str, number: int, side: str) -> bytes:
        return store.load_call(self.data_dir, run_id, number, side)

    def context(self, run_id: str, number: int) -> dict:
        """What was in the context of one saved call of a run in ``agents/runs/`` (see ``context``)."""
        record = store.load_record(self.data_dir, run_id)
        return context(record, number, store.load_call(self.data_dir, run_id, number, "request"), self.model_root)

    # ---- batches ----

    def active(self) -> dict | None:
        with self._lock:
            return dict(self._active) if self._active else None

    def claim(self, entry: dict, before=None) -> None:
        """Take the lab's one active slot for other work that shares Ollama (the safety lesson).

        ``entry`` names no run in ``agents/runs/`` (``run_ids`` empty, ``current`` None), so the
        live view and the agents run deletion never look for its runs there, and every other
        start (a batch, a resume, an actor's wake, a gateway experiment) is refused while it
        runs. ``before()`` runs under the lock once the slot is free, so a caller can check
        its own records there. Clears the Stop, which then stops this work too."""
        with self._lock:
            if self._active and self._active["state"] in ("running", "stopping"):
                raise LabError("agents_busy", "An agent run is already going.", "Wait for it or stop it.", 409)
            if before is not None:
                before()
            self._stop.clear()
            self._active = {"run_ids": [], "current": None, "error": None, "done": 0, **entry, "state": "running"}

    @staticmethod
    def local_only() -> None:
        """Refused unless the operator has said Ollama runs with cloud features off (the transport's rule)."""
        local_only()

    def update(self, group: str, **fields) -> None:
        """Change the claimed slot's progress, if it is still this work's."""
        with self._lock:
            if self._active and self._active.get("group") == group:
                self._active.update(fields)

    def start(self, *, kind: str, task_id: str, pattern: str | None, model: str | None, digest: str | None, repeats: int,
              num_ctx: int, budget: int, overflow: str, judge_model: str | None = None, votes: int = 3, rounds: int = 3,
              fault: bool = False, interrupt_at: str | None = None, keep: str = "all", warn: bool = True,
              several: str = "first", source: str = "practice") -> dict:
        """Check everything, then start the batch in the background. Contacts Ollama to confirm the model.

        A browser task run by the fixed script calls no model, so it needs neither Ollama nor a model."""
        scripted = kind == "browser" and pattern == "script"
        if not scripted:
            local_only()
            if model is None or digest is None:
                raise LabError("agents_settings", "Choose an installed model first.", status=422)
        if kind == "browser":
            task = browser_runs.task(task_id)
            if pattern not in browser_runs.PATTERNS or keep not in ("all", "last") or several not in ("first", "in_order") \
                    or not 1 <= budget <= browser_runs.MAX_STEPS:
                raise LabError("agents_settings", "These run settings are outside what the lab allows.", status=422)
        elif kind == "workflow":
            task = workflows.task_for(pattern, task_id)
            if votes not in workflows.VOTE_CHOICES or not 1 <= rounds <= workflows.MAX_ROUNDS:
                raise LabError("agents_settings", "These run settings are outside what the lab allows.", status=422)
            if fault and pattern not in task["can_break"]:
                raise LabError("agents_settings", "This workflow has no step the lab can break on purpose for this task.", status=422)
            if pattern == "approval" and repeats != 1:
                raise LabError("agents_settings", "An approval run waits for you, so it runs once at a time.",
                               "Set Repeats to 1.", 422)
            if pattern == "durable" and repeats != 1:
                raise LabError("agents_settings", "A durable run is interrupted and resumed by you, so it runs once at a time.",
                               "Set Repeats to 1.", 422)
            if interrupt_at is not None and (pattern != "durable" or interrupt_at not in durable.POINTS):
                raise LabError("agents_settings", "Only the durable steps workflow can be interrupted at a chosen point.", status=422)
        elif kind == "mcp":
            task = mcp_runs.task_for(task_id, source, self.data_dir)
            if pattern not in mcp_runs.METHODS and pattern != mcp_runs.BOTH:
                raise LabError("agents_pattern", "Choose one of the methods this tab runs.", status=422)
        else:
            task = tasks.team_task() if kind == "team" else tasks.task(task_id)
        if kind == "pattern" and pattern not in PATTERNS:
            raise LabError("agents_pattern", "Choose one of the lab's patterns.", status=422)
        if not 1 <= repeats <= MAX_REPEATS or num_ctx not in CONTEXT_CHOICES \
                or not 1 <= budget <= (browser_runs.MAX_STEPS if kind == "browser" else MAX_BUDGET) \
                or overflow not in ("refuse", "cut"):
            raise LabError("agents_settings", "These run settings are outside what the lab allows.", status=422)
        installed = {} if scripted else {m["name"]: m for m in self.client.models()["models"]}
        for name, want in (() if scripted else ((model, digest), (judge_model, None))):
            if name is None:
                continue
            if name not in installed:
                raise LabError("ollama_model_missing", f"Ollama does not have {name} installed.",
                               f"Install it yourself with: ollama pull {name}. The lab does not download models.", 422)
            if want is not None and installed[name]["digest"] != want:
                raise LabError("ollama_model_changed", f"{name} changed in Ollama since you connected.",
                               "Connect again and choose the model.", 409)
        group = uuid4().hex
        with self._lock:
            if self._active and self._active["state"] in ("running", "stopping"):
                raise LabError("agents_busy", "An agent run is already going.", "Wait for it or stop it.", 409)
            self._stop.clear()
            self._active = {"group": group, "kind": kind, "task_id": task["id"], "pattern": pattern,
                            "model": model or "No model (fixed script)",
                            "state": "running", "done": 0,
                            "total": repeats * (len(mcp_runs.methods_for(pattern)) if kind == "mcp" else 1),
                            "run_ids": [], "error": None,
                            "current": None}
        settings = {"num_ctx": num_ctx, "budget": budget, "overflow": overflow, "num_predict": NUM_PREDICT, "think": False}
        if kind == "browser":
            settings.update(keep=keep, warn=warn, several=several)
            if scripted:
                settings = {"budget": budget}
                model, digest = None, None
        if kind == "workflow":
            settings.update(votes=votes, rounds=rounds, fault=fault)
            if pattern == "durable":
                settings["interrupt_at"] = interrupt_at
        if kind == "mcp":
            settings["source"] = source
        model_info = {"name": model, "digest": digest} if model else {"name": "No model (fixed script)", "digest": None}
        args = (task, kind, pattern, model_info, judge_model or model, settings, group, repeats)
        threading.Thread(target=self._batch, args=args, name="agents-run", daemon=True).start()
        return self.active()

    def _batch(self, task, kind, pattern, model, judge_model, settings, group, repeats):
        # An MCP batch of both methods runs every repeat of one, then every repeat of the other.
        order = [(p, k) for p in (mcp_runs.methods_for(pattern) if kind == "mcp" else (pattern,))
                 for k in range(1, repeats + 1)]
        try:
            for done, (pattern, k) in enumerate(order, start=1):
                if self._stop.is_set():
                    break
                record = {"version": 1, "id": uuid4().hex, "group": group, "repeat": k, "of": repeats, "kind": kind,
                          "pattern": "team" if kind == "team" else pattern, "created_at": store.now(),
                          "state": "running", "ended": None, "ended_detail": None, "task": task, "model": model,
                          "settings": {**settings, "seed": k}, "calls": [], "steps": [], "answer": None, "check": None}
                with self._lock:
                    self._active["run_ids"].append(record["id"])
                    self._active["current"] = record["id"]
                run = Run(self.data_dir, self.client, record, self._stop)
                run.save_sent = True
                run.save()
                try:
                    if kind == "team":
                        run_team(run, judge_model)
                        finish_team(run)
                    elif kind == "workflow":
                        workflows.execute(run, task)
                    elif kind == "browser":
                        browser_runs.execute(run, task)
                    elif kind == "mcp":
                        mcp_runs.execute(run, task, log=self.mcp_log)
                    else:
                        execute(run, task)
                except Exception as error:  # Saved with everything that happened before it.
                    record.update(state="failed", error=_error(error))
                    run.save()
                with self._lock:
                    self._active["done"] = done
            state = "stopped" if self._stop.is_set() else "complete"
        except Exception as error:
            state = "failed"
            with self._lock:
                self._active["error"] = _error(error)
        with self._lock:
            self._active.update(state=state, current=None)

    def decide(self, run_id: str, approve: bool) -> dict:
        """The person's decision on a run waiting at an approval point. Runs the tool at most once."""
        with self._lock:
            record = store.load_record(self.data_dir, run_id)
            if record.get("kind") == "browser":
                browser_runs.decide(self.data_dir, record, approve)
                store.save_record(self.data_dir, record)
                return record
            if record.get("kind") != "workflow":
                raise LabError("agents_not_waiting", "This run is not waiting for an approval.", status=409)
            workflows.decide(self.data_dir, record, approve)
            store.save_record(self.data_dir, record)
        return record

    # [excerpt: durable_resume]
    def resume(self, run_id: str, use_journal: bool) -> dict:
        """Carry on an interrupted or stopped durable run, in a new thread that reads only what is saved.

        With the journal: the same run, its journalled steps replayed. Without it: a copy
        of the run starts again from the top, every call sent again, and its write goes to
        the copy's own scratch notes, first filled with what the original's notes held."""
        local_only()
        record = store.load_record(self.data_dir, run_id)
        if record.get("pattern") != "durable" or not (record.get("state") in ("interrupted", "stopped") or self._left_running(record)):
            raise LabError("agents_not_resumable", "Only an interrupted or stopped durable steps run can be resumed.", status=409)
        if use_journal:
            durable.Journal.load(self.data_dir, run_id)  # A damaged journal is refused here, before anything runs.
        installed = {m["name"]: m for m in self.client.models()["models"]}
        name = record["model"]["name"]
        if installed.get(name, {}).get("digest") != record["model"]["digest"]:
            raise LabError("ollama_model_changed", f"{name} is not installed in Ollama with the digest this run used.",
                           "A resume must use the same model; run the workflow again instead.", 409)
        with self._lock:
            if self._active and self._active["state"] in ("running", "stopping"):
                raise LabError("agents_busy", "An agent run is already going.", "Wait for it or stop it.", 409)
            # Read again under the lock: another resume may have finished this run since it was first read.
            record = store.load_record(self.data_dir, run_id)
            if record.get("state") not in ("interrupted", "stopped", "running"):
                raise LabError("agents_not_resumable", "Only an interrupted or stopped durable steps run can be resumed.", status=409)
            self._stop.clear()
            if not use_journal:
                notes = durable.read_notes(self.data_dir, run_id)[workflows.NOTE_FILE]
                record = {**record, "id": uuid4().hex, "created_at": store.now(), "calls": [], "steps": [], "answer": None,
                          "check": None, "totals": None, "settings": {**record["settings"], "interrupt_at": None},
                          "durable": {"attempt": 0, "attempts": [], "mode": "no_journal", "copy_of": run_id}}
                store.save_record(self.data_dir, record)
                if notes:
                    with store.folder(self.data_dir, "runs", record["id"]) as target:
                        target.write(durable.SCRATCH_FILE, ("\n".join(notes) + "\n").encode("utf-8"), durable=True, strict=True)
            record.update(state="running", ended=None, ended_detail=None)
            self._active = {"group": record["group"], "kind": "workflow", "task_id": record["task"]["id"], "pattern": "durable",
                            "model": name, "state": "running", "done": 0, "total": 1, "run_ids": [record["id"]], "error": None,
                            "current": record["id"]}
        threading.Thread(target=self._resume, args=(record,), name="agents-run", daemon=True).start()
        return self.active()

    def _resume(self, record: dict) -> None:
        run = Run(self.data_dir, self.client, record, self._stop)
        try:
            run.save()
            workflows.execute(run, record["task"])
        except Exception as error:  # Saved with everything that happened before it.
            record.update(state="failed", error=_error(error))
            try:
                run.save()
            except Exception:
                pass
        with self._lock:
            self._active.update(state="stopped" if self._stop.is_set() else "complete", done=1, current=None)
    # [/excerpt: durable_resume]

    def notes(self, run_id: str) -> dict:
        """A durable run's notes and scratch notes, line by line, read back from its folder."""
        store.load_record(self.data_dir, run_id)
        return durable.read_notes(self.data_dir, run_id)

    def note(self, run_id: str) -> str | None:
        """The run's own notes file, as written after an approval (None if nothing was written)."""
        store.load_record(self.data_dir, run_id)
        return workflows.read_note(self.data_dir, run_id)

    def stop(self) -> dict | None:
        with self._lock:
            if self._active and self._active["state"] == "running":
                self._active["state"] = "stopping"
                self._stop.set()
        return self.active()

    def progress(self) -> dict | None:
        """The active batch with the current run's calls and steps so far, for the live view."""
        active = self.active()
        if active and active.get("current"):
            try:
                current = store.load_record(self.data_dir, active["current"])
                active["live"] = {"calls": len(current["calls"]), "steps": current["steps"][-6:]}
            except LabError:
                active["live"] = None
        return active
