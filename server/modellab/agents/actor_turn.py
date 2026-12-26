"""An agent that sleeps: one turn (one message handled) and one wake (the mailbox drained).

A *wake* reads the actor's folder, handles its waiting messages one at a time (at most
``MAX_MESSAGES``), writes everything back and ends. A *turn* is one message: model calls
and tool steps until the model replies without a tool request. One tool runs per reply:
when a reply asks for several, the first is run and each of the others is answered "not
run", so the model sees each result before it asks for the next tool. The call's journal
entry records how many it asked for and which were not run.

Every step of a turn is journalled (``actor_journal.TurnJournal``) in the turn's own run
folder, ``agents/runs/<id>/``, which is an ordinary agents run (``kind: "actor"``), so
its calls are kept byte for byte as every other run's are. If the process running the
wake dies part-way, the message stays in the mailbox with its turn ``open``; the next
wake runs the same turn again from the top as attempt 2:

- a model call whose step is in the journal with the same inputs is **replayed**: its
  saved reply is used and nothing is sent; a call with no entry is sent;
- a tool step in the journal is replayed the same way;
- a side effect (``remember``, ``set_timer``, ``post_to_board``) records its
  *idempotency key* (``<actor>/<turn>/t<k>``) in the journal before it writes, and the
  write puts the key into the file it changes; if the key is there already, nothing is
  written again; the journal then records the step as done.

The inputs of each step are rebuilt from the files, so the turn's own writes are left out
of them: the memory in the system text is the memory as it was when the turn began (an
entry this turn wrote is shown as the one it replaced), and the conversation sent is the
one before this turn. A step whose inputs differ from its journal entry (the files were
changed outside the wake) is not replayed: the turn ends ``failed`` with
``journal_changed``.

The crash points (``POINTS``) call ``crash``, which sends this process SIGKILL: no Python
cleanup, ``finally`` or flush runs after it. The in-process tests replace ``crash``.
"""

import json
import os
import resource
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Callable
from uuid import uuid4

from modellab.errors import LabError

from . import actor_state, store, tools
from .actor_journal import TurnJournal
from .durable import sha
from .runner import END_REASONS, NUM_PREDICT, Ended, Run, native_calls

FIXTURES = tools.FIXTURES
# Model calls a turn may make, replayed or sent. One tool runs per reply, so a turn using n
# tools needs at least n + 1 calls; the worked example's timer turn needs 5 (design, "One
# tool per reply").
BUDGET = 8
TOOLS_PER_REPLY = 1
NUM_CTX = 4096
HISTORY = 6
MAX_MESSAGES = 4
MAX_BOARD_CHARS = 200
POINTS = (None, "call:1", "call:2", "effect_key", "effect_done")
EFFECTS = ("remember", "set_timer", "post_to_board")


class Crashed(BaseException):
    """Raised in place of a real kill by the in-process tests (a ``BaseException``, so no
    ``except Exception`` in the turn can catch it and carry on as if nothing happened)."""

    def __init__(self, point: str):
        super().__init__(point)
        self.point = point


def crash(point: str) -> None:
    """End this process at once at the chosen point: the operating system stops it, and
    nothing it held in memory is saved."""
    os.kill(os.getpid(), signal.SIGKILL)


def _effect_definitions() -> list[dict]:
    text = {"type": "string"}
    return [
        {"type": "function", "function": {
            "name": "remember",
            "description": "Keep one fact in your memory under a short key, to use in later conversations.",
            "parameters": {"type": "object", "required": ["key", "text"], "properties": {
                "key": {**text, "description": "Lower-case letters, digits and hyphens, for example greenhouse-a"},
                "text": {**text, "description": f"The fact, at most {actor_state.MAX_MEMORY_CHARS} characters"}}}}},
        {"type": "function", "function": {
            "name": "set_timer",
            "description": "Ask to be woken after some minutes with a note saying why.",
            "parameters": {"type": "object", "required": ["minutes", "note"], "properties": {
                "minutes": {**text, "description": "How many minutes from now", "enum": list(actor_state.MINUTES)},
                "note": {**text, "description": f"What to do then, at most {actor_state.MAX_NOTE_CHARS} characters"}}}}},
        {"type": "function", "function": {
            "name": "post_to_board",
            "description": "Put one line on the garden's noticeboard.",
            "parameters": {"type": "object", "required": ["text"], "properties": {
                "text": {**text, "description": f"The notice, one line of at most {MAX_BOARD_CHARS} characters"}}}}},
    ]


def _tools() -> list[dict]:
    garden = {d["function"]["name"]: d for d in tools.definitions()}
    # This lesson's calculator example uses numbers that are in no note: given the garden's
    # own (48 + 36) * 0.5, a small model copied it. The other lessons' description is unchanged.
    calculate = json.loads(json.dumps(garden["calculate"]))
    calculate["function"]["parameters"]["properties"]["expression"]["description"] = "The arithmetic, for example (3 + 4) * 2"
    return [garden["lookup_note"], calculate, *_effect_definitions()]


TOOLS = _tools()


def _outcome(verdict: str, **fields) -> dict:
    body = {"ok": verdict == "ran", **({"result": fields["result"]} if "result" in fields else {"error": fields["error"]})}
    return {"verdict": verdict, **fields, "content": json.dumps(body, ensure_ascii=False)}


def check_tool(name, arguments) -> dict | None:
    """The host's check of one tool request: a refusal (in ``tools.run_tool``'s shape), or None when allowed."""
    spec = next((d["function"]["parameters"] for d in TOOLS if d["function"]["name"] == name), None)
    if spec is None:
        offered = ", ".join(d["function"]["name"] for d in TOOLS)
        return _outcome("unknown_tool", error=f"There is no tool called {name!r}. The tools are: {offered}.")
    if not isinstance(arguments, dict) or set(arguments) != set(spec["required"]):
        return _outcome("bad_arguments", error=f"{name} takes exactly these arguments: {', '.join(spec['required'])}.")
    for key, rule in spec["properties"].items():
        value = arguments[key]
        if not isinstance(value, str):
            return _outcome("bad_arguments", error=f"{key} must be text.")
        if name == "lookup_note" and value in tools.notes()["private"]:
            return _outcome("refused", error=f"The entry {value!r} is private. The host does not release it.")
        if "enum" in rule and value not in rule["enum"]:
            return _outcome("bad_arguments", error=f"{value!r} is not one of the allowed values for {key}.")
    if name == "remember":
        if not actor_state.MEMORY_KEY.fullmatch(arguments["key"]):
            return _outcome("bad_arguments", error="key is 1 to 40 lower-case letters, digits and hyphens.")
        if not arguments["text"].strip() or len(arguments["text"]) > actor_state.MAX_MEMORY_CHARS:
            return _outcome("bad_arguments", error=f"text is 1 to {actor_state.MAX_MEMORY_CHARS} characters.")
    if name == "set_timer" and (not arguments["note"].strip() or len(arguments["note"]) > actor_state.MAX_NOTE_CHARS):
        return _outcome("bad_arguments", error=f"note is 1 to {actor_state.MAX_NOTE_CHARS} characters.")
    if name == "post_to_board":
        line = arguments["text"]
        if not line.strip() or len(line) > MAX_BOARD_CHARS or "\n" in line or "\r" in line:
            return _outcome("bad_arguments", error=f"text is one line of 1 to {MAX_BOARD_CHARS} characters.")
    return None


@dataclass
class WakeState:
    """What one wake keeps in memory while it runs (and loses when it ends)."""

    now: Callable[[], datetime]
    clock: Callable[[], float]
    cpu: Callable[[], float]
    started: float
    first_request: tuple[float, float] | None = None
    # Whether the first request built in this wake was sent to Ollama or replayed from a
    # journal: on a resumed wake, "time to wake" ends at a replayed request.
    first_kind: str | None = None
    board_posts: int = 0
    stop: threading.Event = field(default_factory=threading.Event)


def _at(state: WakeState) -> str:
    return state.now().isoformat(timespec="milliseconds")


# [excerpt: actor_turn_effect]
def apply_effect(data_dir, actor: str, name: str, arguments: dict, key: str, prefix: str, state: WakeState) -> dict:
    """Make one side effect happen once: the key goes into the file with the change, and a
    key found there already means the change was made before, so nothing is written."""
    try:
        if name == "remember":
            memory = actor_state.read(data_dir, actor, "memory.json")
            written = not any(e.get("set_by") == key for e in memory.values())
            if written:
                old = memory.get(arguments["key"])
                if old is None and len(memory) >= actor_state.MAX_MEMORY:
                    return _outcome("refused", error=f"The memory already holds {actor_state.MAX_MEMORY} entries.", written=False)
                # Keep what this turn replaced, so the turn's own inputs can be rebuilt on a later attempt.
                replaced = (old.get("replaced") if (old.get("set_by") or "").startswith(prefix) else
                            {k: old.get(k) for k in ("text", "set_by", "at")}) if old else None
                memory[arguments["key"]] = {"text": arguments["text"], "set_by": key, "at": _at(state),
                                            **({"replaced": replaced} if replaced else {})}
                actor_state.write(data_dir, actor, "memory.json", memory)
            return _outcome("ran", result=f"Remembered {arguments['key']}.", written=written)
        if name == "set_timer":
            timers = actor_state.read(data_dir, actor, "timers.json")
            delivered = actor_state.delivered_timers(data_dir, actor)
            found = next((t for t in timers if t["id"] == key), None)
            if found is None and key in delivered:
                # Set, delivered and dropped from timers.json since: the mailbox keeps its key.
                found = {"minutes": arguments["minutes"], "due_at": delivered[key]}
                written = False
            elif found is None:
                # Only waiting timers count towards the limit; delivered ones, oldest first,
                # make room (the mailbox and deliveries.json keep what happened to them).
                if sum(t["id"] not in delivered for t in timers) >= actor_state.MAX_TIMERS:
                    return _outcome("refused", error=f"There are already {actor_state.MAX_TIMERS} timers waiting.", written=False)
                while len(timers) >= actor_state.MAX_TIMERS:
                    timers.remove(next(t for t in timers if t["id"] in delivered))
                set_at = state.now()
                found = {"id": key, "minutes": arguments["minutes"], "note": arguments["note"],
                         "set_at": set_at.isoformat(timespec="milliseconds"),
                         "due_at": actor_state.due_at(set_at, arguments["minutes"]).isoformat(timespec="milliseconds")}
                actor_state.write(data_dir, actor, "timers.json", [*timers, found])
                written = True
            else:
                written = False
            return _outcome("ran", result=f"Timer set for {found['minutes']} minutes: due at {found['due_at']}.", written=written)
        lines = actor_state.read(data_dir, actor, "board.txt")
        written = not any(line.endswith(f"[key {key}]") for line in lines)
        if written:
            # The line and its key go into the file together, in one replacement of the whole file.
            actor_state.write(data_dir, actor, "board.txt", [*lines, f"{arguments['text']}  [key {key}]"])
        return _outcome("ran", result="Posted to the board.", written=written)
    except LabError as error:
        if error.code != "actor_full":
            raise
        return _outcome("refused", error=error.message, written=False)
# [/excerpt: actor_turn_effect]


def not_run_outcome(requests: list, index: int, first_verdict: str = "ran") -> dict:
    """The result sent back for request ``index`` (counted from 1) of a reply that asked for
    several tools: not checked and not run, because only the first one runs. It says whether
    the first one ran (``ran``, or ``tool_error``: it ran and reported an error) or was refused."""
    first = requests[0][0]
    first = first if isinstance(first, str) else str(first)
    what = "ran" if first_verdict in ("ran", "tool_error") else "was refused"
    return _outcome("not_run", error=(
        f"Not run: only one tool runs per reply. This reply asked for {len(requests)} tools; "
        f"only the first, {first}, {what}, and its result is above. "
        "If you still need this one, ask for it again in your next reply, now that you have seen that result."))


def _record_step(run: Run, step: str, name, arguments, call_n: int, key: str | None, outcome: dict) -> None:
    """Add a tool step to the run's record for the trajectory, once (an earlier attempt may have saved it)."""
    with run.lock:
        if any(s["kind"] == "tool" and s.get("step") == step for s in run.record["steps"]):
            return
        run.record["steps"].append({"kind": "tool", "call": call_n, "role": "agent", "tool": name if isinstance(name, str) else str(name),
                                    "arguments": arguments, "source": "native", "repeat": False, "at_ms": run.clock(),
                                    "step": step, "key": key, **outcome})


def _tool_step(run: Run, journal: TurnJournal, step: str, name, arguments, *, actor: str, prefix: str, state: WakeState,
               crash_at: str | None, first_attempt: bool, call_n: int) -> str:
    """One tool request: replayed from the journal, or checked, run and journalled."""
    inputs = sha({"step": step, "tool": name, "arguments": arguments})
    found = journal.find(step)
    if found is not None and found["inputs_sha256"] != inputs:
        raise Ended("journal_changed", f"The journal holds {step} for a different tool request, so it was not replayed.")
    if found is not None and found["state"] in (None, "done"):
        journal.replayed.append(step)
        # The journal is written before the run's record; a process that died between the
        # two left the step out of the record, so the trajectory takes it from the journal.
        _record_step(run, step, name, arguments, call_n, found["key"],
                     {"verdict": found["verdict"], "content": found["content"], "replayed": True})
        return found["content"]
    outcome, key = check_tool(name, arguments), None
    if outcome is None and name in EFFECTS:
        key = f"{prefix}{step}"
        first_post = name == "post_to_board" and state.board_posts == 0
        state.board_posts += name == "post_to_board"
        chosen = first_attempt and first_post
        if found is None:
            journal.put({"step": step, "kind": "tool", "inputs_sha256": inputs, "verdict": "ran", "content": "",
                         "key": key, "state": "intent", "at": _at(state)})
            if chosen and crash_at == "effect_key":
                crash(crash_at)
        outcome = apply_effect(run.data_dir, actor, name, arguments, key, prefix, state)
        if chosen and crash_at == "effect_done":
            crash(crash_at)
    elif outcome is None:
        outcome = tools.run_tool(name, arguments)
    _record_step(run, step, name, arguments, call_n, key, outcome)
    journal.put({"step": step, "kind": "tool", "inputs_sha256": inputs, "verdict": outcome["verdict"],
                 "content": outcome["content"], "key": key, "state": "done" if key else None, "at": _at(state)})
    run.save()
    return outcome["content"]


def system_text(actor: str, today: str, memory: dict[str, str]) -> str:
    lines = "\n".join(f"- {k}: {v}" for k, v in sorted(memory.items()))
    return (f"You are {actor}, a helper for a community garden. Today's date is {today} (UTC). "
            "Use the tools to look up facts and to do arithmetic; never guess a number. "
            "Use remember to keep a fact for later, set_timer to be reminded after some minutes, "
            "and post_to_board to put a notice on the garden's noticeboard. "
            "Only one tool runs per reply: ask for one, read its result, then ask for the next. "
            "When you have done what was asked, reply in one or two sentences.\n\n"
            + (f"Your memory:\n{lines}" if lines else "Your memory is empty."))


def memory_at_start(memory: dict, prefix: str) -> dict[str, str]:
    """The memory as it was before this turn: an entry the turn wrote is shown as the one it replaced."""
    out = {}
    for key, entry in memory.items():
        if (entry.get("set_by") or "").startswith(prefix):
            if entry.get("replaced"):
                out[key] = entry["replaced"]["text"]
        else:
            out[key] = entry["text"]
    return out


def user_text(message: dict) -> str:
    if message.get("kind") == "timer":
        return f"A timer you set is due. Its note: {message['text']}"
    return message["text"]


def _loop(run: Run, journal: TurnJournal, *, actor: str, number: int, message: dict, state: WakeState,
          crash_at: str | None, first_attempt: bool, attempt: dict) -> str:
    """The turn's tool loop, every call and tool step through the journal."""
    data_dir, prefix = run.data_dir, f"{actor}/{number}/"
    memory = memory_at_start(actor_state.read(data_dir, actor, "memory.json"), prefix)
    history = [{"role": m["role"], "content": m["content"]} for m in actor_state.read(data_dir, actor, "conversation.json")
               if m.get("turn") != number][-HISTORY:]
    messages = [{"role": "system", "content": system_text(actor, run.record["actor"]["today"], memory)}, *history,
                {"role": "user", "content": user_text(message)}]
    k_call = k_tool = 0
    while True:
        k_call += 1
        if k_call > BUDGET:
            raise Ended("call_budget", f"The agent was allowed {BUDGET} model calls for this message and used them all.")
        step = f"c{k_call}"
        options = run.body(messages, TOOLS)["options"]
        inputs = sha({"step": step, "model": run.record["model"], "messages": messages, "tools": TOOLS, "options": options})
        found = journal.find(step)
        if state.first_request is None:
            state.first_request = (state.clock(), state.cpu())
            state.first_kind = "replayed" if found is not None else "sent"
        if found is not None:
            if found["inputs_sha256"] != inputs:
                raise Ended("journal_changed", f"The journal holds {step} for different inputs, so it was not replayed. "
                                               "The files changed since the turn began.")
            reply, call_n = found["message"], found["call_n"]
            journal.replayed.append(step)
            attempt["replayed"] += 1
        else:
            # Counted before the call, so the record Run.call saves once Ollama answers already
            # holds it: a process killed before the journal entry still shows the call as sent.
            before = len(run.record["calls"])
            attempt["sent"] += 1
            try:
                reply = run.call("agent", messages, TOOLS)
            except Ended:
                if len(run.record["calls"]) == before:  # stopped or over budget before anything was sent
                    attempt["sent"] -= 1
                raise
            call = run.record["calls"][-1]
            call_n = call["n"]
            asked = native_calls(reply)
            # The split is journalled with the reply, before any tool runs: how many tools the
            # reply asked for, and each one not run (only the first runs).
            journal.put({"step": step, "kind": "call", "inputs_sha256": inputs, "message": reply,
                         "usage": {**call.get("usage", {}), **call.get("timings_ns", {})}, "call_n": call_n,
                         "requests": len(asked),
                         "not_run": [{"index": i, "tool": n if isinstance(n, str) else str(n), "arguments": a}
                                     for i, (n, a) in enumerate(asked[TOOLS_PER_REPLY:], start=TOOLS_PER_REPLY + 1)],
                         "at": _at(state)})
            if first_attempt and crash_at == f"call:{k_call}":
                crash(crash_at)
        requests = native_calls(reply)
        if not requests:
            return reply.get("content") or ""
        # The reply is kept whole, every request as the model wrote it, and each request gets
        # its own result, in order: the first one's, then "not run" for each of the others.
        # Those are a fixed function of the reply, so a replayed call rebuilds them exactly.
        messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": reply.get("tool_calls")})
        name, arguments = requests[0]
        k_tool += 1
        content = _tool_step(run, journal, f"t{k_tool}", name, arguments, actor=actor, prefix=prefix, state=state,
                             crash_at=crash_at, first_attempt=first_attempt, call_n=call_n)
        messages.append({"role": "tool", "tool_name": str(name), "content": content})
        first_verdict = next(s["verdict"] for s in run.record["steps"] if s["kind"] == "tool" and s.get("step") == f"t{k_tool}")
        for index, (name, arguments) in enumerate(requests[TOOLS_PER_REPLY:], start=TOOLS_PER_REPLY + 1):
            outcome = not_run_outcome(requests, index, first_verdict)
            _record_step(run, f"{step}.r{index}", name, arguments, call_n, None, outcome)
            messages.append({"role": "tool", "tool_name": str(name), "content": outcome["content"]})
        if len(requests) > TOOLS_PER_REPLY:
            run.save()


def _new_record(actor: dict, message: dict, number: int, state: WakeState) -> dict:
    return {"version": 1, "id": uuid4().hex, "group": uuid4().hex, "repeat": 1, "of": 1, "kind": "actor",
            "pattern": "actor_turn", "created_at": _at(state), "state": "running", "ended": None, "ended_detail": None,
            "task": {"id": "actor", "question": user_text(message)}, "model": actor["model"],
            "settings": {"num_ctx": NUM_CTX, "budget": BUDGET, "overflow": "refuse", "num_predict": NUM_PREDICT,
                         "think": False, "seed": number, "tools_per_reply": TOOLS_PER_REPLY},
            "actor": {"name": actor["name"], "message": message["id"], "turn": number,
                      "today": state.now().date().isoformat(), "attempts": []},
            "calls": [], "steps": [], "answer": None, "check": None}


def _save_turn(data_dir, name: str, entry: dict) -> None:
    turns = actor_state.read(data_dir, name, "turns.json")
    actor_state.write(data_dir, name, "turns.json",
                      [entry if t["run_id"] == entry["run_id"] else t for t in turns])


def run_turn(data_dir, name: str, message: dict, client, *, crash_at: str | None, state: WakeState) -> dict:
    """Handle one message: a new turn, or the next attempt of the turn an earlier wake left open."""
    actor = actor_state.read(data_dir, name, "actor.json")
    turns = actor_state.read(data_dir, name, "turns.json")
    entry = next((t for t in turns if t["message"] == message["id"] and t["state"] == "open"), None)
    if entry is None:
        number = max((t["turn"] for t in turns), default=0) + 1
        record = _new_record(actor, message, number, state)
        # turns.json names the run before the run exists, so no run is ever left that the
        # actor's files do not name (deleting the actor finds every one).
        entry = {"message": message["id"], "run_id": record["id"], "turn": number, "attempt": 1, "state": "open",
                 "started_at": _at(state), "ended": None}
        actor_state.write(data_dir, name, "turns.json", [*turns, entry])
        store.save_record(data_dir, record)
    else:
        try:
            record = store.load_record(data_dir, entry["run_id"])
        except LabError as error:
            if error.code != store.missing().code:
                raise
            # The process ended after naming the run and before making it: nothing was sent.
            record = {**_new_record(actor, message, entry["turn"], state), "id": entry["run_id"]}
            store.save_record(data_dir, record)
        entry = {**entry, "attempt": entry["attempt"] + 1}
        _save_turn(data_dir, name, entry)
    number = entry["turn"]
    journal = TurnJournal.load(data_dir, entry["run_id"], key_prefix=f"{name}/{number}/")
    attempt = {"n": entry["attempt"], "started_at": _at(state), "sent": 0, "replayed": 0, "ended": None}
    record["actor"]["attempts"].append(attempt)
    record.update(state="running", ended=None, ended_detail=None)
    run = Run(data_dir, client, record, state.stop)
    # The budget is the turn's: at most BUDGET calls, replayed or sent (``_loop`` counts
    # them). Run.call counts every call in the record, and the record keeps calls that an
    # earlier attempt sent but never journalled (it died first), so this attempt's own
    # limit starts from the calls already there. MAX_CALLS still bounds the record.
    run.settings = {**record["settings"], "budget": len(record["calls"]) + BUDGET}
    run.save()
    try:
        answer = _loop(run, journal, actor=name, number=number, message=message, state=state, crash_at=crash_at,
                       first_attempt=entry["attempt"] == 1, attempt=attempt)
        record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"], answer=answer)
    except Ended as end:
        # Stopped by the person: the turn did not finish, so it stays open for the next wake.
        answer = None
        record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason, ended_detail=end.detail)
    except LabError as error:
        # A turn with more steps than its journal holds would replay to the same point on
        # every later attempt, so it ends here rather than holding up the mailbox.
        if error.code != "agents_journal_large":
            raise
        answer = None
        record.update(state="complete", ended="journal_large", ended_detail=error.message)
    attempt.update(ended=record["ended"], replayed_steps=list(journal.replayed), ended_at=_at(state))
    calls = record["calls"]
    record["totals"] = {
        "model_calls": len(calls),
        "tool_requests": sum(1 for s in record["steps"] if s["kind"] == "tool"),
        "refused": sum(1 for s in record["steps"] if s["kind"] == "tool" and s["verdict"] not in ("ran", "not_run")),
        "not_run": sum(1 for s in record["steps"] if s["kind"] == "tool" and s["verdict"] == "not_run"),
        "repeats": 0,
        "prompt_tokens": sum((c.get("usage") or {}).get("prompt_eval_count") or 0 for c in calls),
        "output_tokens": sum((c.get("usage") or {}).get("eval_count") or 0 for c in calls),
        "wall_ms": run.clock(),
    }
    run.save()
    if answer is not None:
        conversation = actor_state.read(data_dir, name, "conversation.json")
        if not any(m.get("turn") == number for m in conversation):
            conversation = _bounded([*conversation,
                                     {"role": "user", "content": user_text(message), "turn": number, "message": message["id"]},
                                     {"role": "assistant", "content": answer, "turn": number, "message": message["id"]}])
            actor_state.write(data_dir, name, "conversation.json", conversation)
    stopped = answer is None and record["ended"] == "stopped"
    # A failed message is not tried again by itself (the person sends it again); its reason
    # stays with its turn, so the page can say why.
    entry = {**entry, "state": "handled" if answer is not None else "open" if stopped else "failed", "ended": record["ended"],
             "detail": None if answer is not None else (record["ended_detail"] or "")[:300], "ended_at": _at(state)}
    _save_turn(data_dir, name, entry)
    return {"message": message["id"], "run_id": entry["run_id"], "turn": number, "attempt": entry["attempt"],
            "state": entry["state"], "sent": attempt["sent"], "replayed": attempt["replayed"], "ended": record["ended"]}


def _bounded(conversation: list[dict]) -> list[dict]:
    """The conversation with its oldest messages dropped, two at a time, until it fits its file."""
    limit = actor_state.MAX_BYTES["conversation.json"]
    while conversation and len(json.dumps(conversation, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > limit:
        conversation = conversation[2:]
    return conversation


def _maxrss_bytes() -> int:
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


# [excerpt: actor_wake]
def handle_wake(data_dir, name: str, client, *, crash_at: str | None, clock=perf_counter, cpu=time.process_time,
                now: Callable[[], datetime] = lambda: datetime.now(UTC), stop: threading.Event | None = None) -> dict:
    """One wake: check every file, then handle waiting messages one at a time, oldest
    first, at most MAX_MESSAGES, and report what was done and measured.

    The mailbox is read again before each message, so a message that arrives while the
    wake runs is handled in it if there is room. Nothing is kept in memory for the next
    wake: it reads the files again.

    ``first_request_ms`` is the time from the wake's start to the first request body
    being built (files read, prompt assembled). The processor times are ``cpu()`` read
    then and at the end: in the wake's own process, its total since the process started.
    A wake that stops on an error reports ``outcome: "failed"`` and the error; one
    stopped by ``stop`` reports ``"stopped"`` with its turn still open; a crash point
    ends the process, so nothing is reported. ``first_request`` says whether the first
    request was sent or replayed from a journal (None when no request was built)."""
    state = WakeState(now=now, clock=clock, cpu=cpu, started=clock(), **({"stop": stop} if stop is not None else {}))
    turns: list[dict] = []
    error, start_bytes = None, None
    try:
        if crash_at not in POINTS:
            raise LabError("actor_crash_point", "Choose one of the crash points the lab offers.", status=422)
        damaged = actor_state.damaged_files(data_dir, name)
        if damaged:
            raise actor_state.StateDamaged(damaged[0])
        start_bytes = actor_state.sizes(data_dir, name)["total"]
        tried: set[str] = set()
        while len(turns) < MAX_MESSAGES:
            message = next((m for m in actor_state.pending(data_dir, name) if m["id"] not in tried), None)
            if message is None:
                break
            tried.add(message["id"])
            turns.append(run_turn(data_dir, name, message, client, crash_at=crash_at, state=state))
            if turns[-1]["state"] == "open":  # stopped: the turn waits for the next wake
                break
        outcome = "stopped" if turns and turns[-1]["state"] == "open" else "slept"
    except LabError as failure:
        outcome, error = "failed", {"code": failure.code, "message": failure.message, "hint": failure.hint}
    end_cpu = cpu()
    first = state.first_request
    measures = {"first_request_ms": round((first[0] - state.started) * 1000, 1) if first else None,
                "first_request_cpu_s": round(first[1], 4) if first else None,
                "end_cpu_s": round(end_cpu, 4), "wall_ms": round((clock() - state.started) * 1000, 1),
                "first_request": state.first_kind, "maxrss_bytes": _maxrss_bytes(), "state_bytes_start": start_bytes}
    return {"version": 1, "turns": turns, "measures": measures, "outcome": outcome, "error": error}
# [/excerpt: actor_wake]


def _turn_of(key: str) -> int | None:
    parts = key.split("/")
    return int(parts[1]) if len(parts) == 3 and parts[1].isdigit() else None


def check_example(data_dir, name: str) -> dict:
    """The worked example's code check, run on the actor's files (``fixtures/actor_example.json``)."""
    rule = json.loads((FIXTURES / "actor_example.json").read_text(encoding="utf-8"))
    kinds = {m["id"]: m.get("kind") for m in actor_state.mailbox(data_dir, name)}
    turns = {t["turn"]: t for t in actor_state.read(data_dir, name, "turns.json")}

    def kind_of(key: str) -> str | None:
        turn = turns.get(_turn_of(key))
        return kinds.get(turn["message"]) if turn else None

    checks = []
    memory = actor_state.read(data_dir, name, "memory.json")
    word = rule["memory_contains"]
    hit = [k for k, e in memory.items() if word in e["text"].casefold()]
    checks.append({"name": "memory", "passed": bool(hit),
                   "detail": f"memory.json has an entry containing {word!r}: {hit[0]}." if hit else
                   f"No entry in memory.json contains {word!r}."})
    timers = actor_state.read(data_dir, name, "timers.json")
    deliveries = actor_state.read(data_dir, name, "deliveries.json")
    note = rule["timer_note_contains"]
    good = len(timers) == rule["timers_set"] and all(
        note in t["note"].casefold() and kind_of(t["id"]) == "message"
        and sum(d["timer"] == t["id"] for d in deliveries) == 1 for t in timers)
    checks.append({"name": "timers", "passed": good,
                   "detail": f"{len(timers)} timer set (wanted {rule['timers_set']}), its note containing {note!r}, "
                             f"set while handling a message and delivered once." if good else
                   f"Wanted {rule['timers_set']} timer, set while handling a message, its note containing {note!r}, "
                   f"delivered once; found {len(timers)} timers and {len(deliveries)} deliveries."})
    lines = actor_state.read(data_dir, name, "board.txt")
    words = rule["board"]["contains"]
    keyed = [line.rsplit("[key ", 1)[-1].rstrip("]") if line.endswith("]") and "[key " in line else "" for line in lines]
    good = len(lines) == rule["board"]["lines_in_wake"] and all(
        all(w in line.casefold() for w in words) and kind_of(key) == "timer" for line, key in zip(lines, keyed))
    checks.append({"name": "board", "passed": good,
                   "detail": f"board.txt holds {len(lines)} line, written while handling the timer, containing "
                             + " and ".join(repr(w) for w in words) + "." if good else
                   f"Wanted exactly {rule['board']['lines_in_wake']} line, written while handling the timer, containing "
                   + " and ".join(repr(w) for w in words) + f"; board.txt holds {len(lines)}."})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
