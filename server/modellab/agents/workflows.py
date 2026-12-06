"""Workflows: models and tools joined by code paths written in advance.

Anthropic's "Building effective agents" (19 December 2024) separates *workflows*, "systems
where LLMs and tools are orchestrated through predefined code paths", from *agents*, where
the model directs its own process and tool use. Every function here is a workflow: the
code decides each step, and the model is called for one bounded job at a time.

All of them use the agents lab's own ``Run`` (budgets, Stop, every request and reply
saved byte for byte), its three read-only tools, and its tasks with known answers:

- ``single``: the baseline. The code gathers the facts; one call answers.
- ``chain``: prompt chaining. Three calls, each fed the last one's output, with a gate in
  code after each that can stop the chain.
- ``routing``: one call classifies the question; the code sends it to one specialised
  prompt with only that route's facts.
- ``sections``: parallelisation by sectioning. Fixed parts, one call each, sent together;
  the code joins the answers.
- ``votes``: parallelisation by voting. The same call several times with different seeds;
  the code takes the majority.
- ``evaluator``: evaluator-optimiser. A generator and an evaluator in a loop, for at most
  a set number of rounds. The code checks each draft too, so the evaluator is graded.
- ``approval``: a human approval point. The workflow stops before a tool that writes a
  file and waits, in its saved record, for the person to approve or reject it.

Orchestrator-workers, where a model decides the parts at run time, is ``team.py``.

Each run's record gains ``workflow``: the stages the screen draws, each with its input,
output, the model calls it made and its state.
"""

import json
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from modellab.errors import LabError

from . import store, tasks, tools
from .runner import END_REASONS, Ended, Run

MAX_PARALLEL = 3
VOTE_CHOICES = (3, 5)
MAX_ROUNDS = 4
NOTE_FILE = "notes.txt"
MAX_NOTE_CHARS = 200

WORKFLOWS = {
    "single": {"title": "One call with the facts", "short": "The code gathers the facts the question needs; one model call answers. The baseline every workflow is measured against."},
    "chain": {"title": "Prompt chaining", "short": "Three calls in a fixed order, each given the previous one's output, with a check in code after each that can stop the chain."},
    "routing": {"title": "Routing", "short": "One call classifies the question; the code sends it to one specialised prompt that sees only that route's facts."},
    "sections": {"title": "Parallel sections", "short": "The code splits the task into fixed parts, sends one call per part at the same time, and joins the answers."},
    "votes": {"title": "Parallel votes", "short": "The same call several times with different seeds, sent at the same time; the code takes the answer most of them agree on."},
    "evaluator": {"title": "Evaluator and optimiser", "short": "A generator call writes a draft, an evaluator call approves it or says what to fix, and the loop repeats for a set number of rounds."},
    "approval": {"title": "Human approval point", "short": "The workflow stops before a tool that writes a file, and goes on only when you approve the exact action."},
    "durable": {"title": "Durable steps", "short": "The prompt chain with a journal saved after every model call, then a write to the run's notes. Interrupt it, resume it, and see which steps were replayed and that the write happened once."},
}

# What a run can end with, beyond the agents lab's own endings.
END_REASONS.update({
    "gate": "A check in the code stopped the workflow before the next step.",
    "no_majority": "No answer was given by more than half of the votes.",
    "rounds": "The evaluator approved no draft within the rounds allowed; the last draft is the answer.",
    "rejected": "You rejected the action, so nothing was written.",
    "approved": "You approved the action; the code wrote the line to the run's notes file once.",
})


@cache
def _data() -> dict:
    return json.loads((Path(__file__).parent / "workflows.json").read_text(encoding="utf-8"))


def routes() -> dict:
    """The routes a router chooses between, each with its prompt and the facts it reads."""
    return _data()["routes"]


def runs_on() -> dict[str, list[str]]:
    """For each workflow, the task ids it can run, first one first."""
    return _data()["runs_on"]


def all_tasks() -> list[dict]:
    """Every task a workflow can run: the agents lab's, the team's and the workflows' own."""
    extra = _data()["tasks"]
    known = {t["id"]: t for t in [*tasks.tasks(), tasks.team_task(), *extra]}
    ids = list(dict.fromkeys(i for ids in runs_on().values() for i in ids))
    out = []
    for task_id in ids:
        task = dict(known[task_id])
        task["route"] = task.get("route") or _data()["task_routes"].get(task_id)
        task["rule"] = team_rule(task) if "parts" in task else tasks.describe_rule(task["check"])
        task["workflows"] = [w for w, on in runs_on().items() if task_id in on]
        task["can_break"] = [w for w in ("chain", "evaluator") if task_id in _data()["faults"][w]]
        out.append(task)
    return out


def task_for(workflow: str, task_id: str) -> dict:
    """The task, if this workflow can run it; otherwise a 422 the screen can show."""
    if workflow not in WORKFLOWS:
        raise LabError("agents_pattern", "Choose one of the lab's workflows.", status=422)
    if task_id not in runs_on()[workflow]:
        raise LabError("agents_task_missing", "This workflow does not run that task.", status=422)
    return next(t for t in all_tasks() if t["id"] == task_id)


def team_rule(task: dict) -> str:
    wanted = ", ".join(f"{p['check']['number']:g}" if "number" in p["check"] else f"“{p['check']['text'][0]}”" for p in task["parts"])
    return f"Passes when the answer contains each of: {wanted}."


def check_task(task: dict, answer: str | None) -> dict:
    """The task's rule applied to the answer; a task with parts passes only if every part does."""
    if "parts" not in task:
        return tasks.check(task["check"], answer, [])
    parts = [tasks.check(p["check"], answer, []) for p in task["parts"]]
    reasons = list(dict.fromkeys(r for p in parts for r in p["reasons"]))
    return {"passed": all(p["passed"] for p in parts), "reasons": reasons, "rule": team_rule(task),
            "parts": [p["passed"] for p in parts]}


# ---- stages: what the screen draws ----

def stage(run: Run, sid: str, label: str, kind: str, given: str = "") -> dict:
    """Open one stage of the drawing: ``kind`` is call, code, gate, approval or tool."""
    item = {"id": sid, "label": label, "kind": kind, "state": "running", "calls": [], "input": given,
            "output": "", "detail": "", "started_ms": run.clock(), "ended_ms": None}
    with run.lock:
        run.record["workflow"]["stages"].append(item)
    run.save()
    return item


def close(run: Run, item: dict, state: str, output: str = "", detail: str = "") -> dict:
    with run.lock:
        item.update(state=state, output=output, detail=detail, ended_ms=run.clock())
    run.save()
    return item


def ask(run: Run, item: dict, role: str, system: str, user: str, **options) -> str:
    """One model call for a stage: the call's number is kept on the stage; its text is returned.

    A durable run (``durable.py``) has a journal: the call goes through it, and a step the
    journal already holds is replayed from it instead of being sent."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    before = len(run.record["calls"])

    def send() -> str:
        return run.call(role, messages, **options).get("content") or ""
    try:
        if getattr(run, "journal", None) is not None:
            from .durable import journalled_call
            return journalled_call(run, item, role, messages, options, send)
        return send()
    finally:
        number = next((c["n"] for c in reversed(run.record["calls"][before:]) if c["role"] == role), None)
        if number is not None and number not in item["calls"]:
            item["calls"].append(number)


def facts(run: Run, steps: list[dict], role: str = "code") -> str:
    """The code runs fixed tool steps and returns their results as lines: retrieval done by code."""
    lines = []
    for item in steps:
        if item["tool"] == "calculate":
            continue  # The baseline gives the model the facts, not the arithmetic.
        result = run.tool(None, role, item["tool"], item["arguments"], "fixed")
        lines.append(str(result.get("result", result.get("error"))).strip())
    return "\n".join(lines)


def last_number(text: str) -> float | None:
    """The number after the last "Answer:" if there is one, otherwise the last number in the text."""
    tail = text.rsplit("Answer:", 1)[1] if "Answer:" in text else text
    found = tasks.numbers_in(tail)
    return found[-1] if found else None


def right(task: dict, text: str | None) -> bool:
    """Whether a draft or a vote is right: its final number (after "Answer:") is the known one.

    Stricter than the task's own rule, which passes any text containing the number: a
    draft such as "84 / 2 = 44. Answer: 44" contains 84 but answers 44."""
    if not text:
        return False
    if "number" not in task["check"]:
        return tasks.check(task["check"], text, [])["passed"]
    value = last_number(text)
    return value is not None and abs(value - task["check"]["number"]) < 1e-6


def _json(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


ANSWER = "Answer the question in one or two sentences, using only the facts given."


def single(run: Run, task: dict) -> str:
    """The baseline: the facts gathered by code, then one call."""
    item = stage(run, "facts", "The code reads the facts", "code")
    if "parts" in task:
        text = "\n".join(facts(run, s["steps"]) for s in _data()["sections"])
    else:
        text = facts(run, task["fixed_steps"])
    close(run, item, "done", text)
    item = stage(run, "answer", "One call answers", "call", f"{task['question']}\n\nFacts:\n{text}")
    answer = ask(run, item, "answer", ANSWER, item["input"])
    close(run, item, "done", answer)
    return answer


# [excerpt: workflows_chain]
# The first real runs (6 December 2026) used "value": 0 as the example here; both models copied
# the 0, or listed a total they had worked out, and Gate 1 stopped every run. The wording now
# asks only for numbers written in the facts and gives no number to copy.
EXTRACT = ("List the numbers written in the facts that the question needs. Copy each one exactly; do not work anything "
           "out. Reply only with JSON: {\"numbers\": [{\"name\": \"what it counts\", \"value\": the number}]}.")
EXTRACT_SCHEMA = {"type": "object", "required": ["numbers"], "properties": {"numbers": {"type": "array", "minItems": 1, "maxItems": 6,
                  "items": {"type": "object", "required": ["name", "value"], "properties": {"name": {"type": "string"}, "value": {"type": "number"}}}}}}
FORMULA = ("Write one arithmetic expression that answers the question, using only the numbers given and + - * / and "
           "brackets. Reply only with JSON: {\"expression\": \"...\"}.")
FORMULA_SCHEMA = {"type": "object", "required": ["expression"], "properties": {"expression": {"type": "string"}}}


def chain(run: Run, task: dict) -> str:
    """Prompt chaining: extract the numbers, write the arithmetic, write the sentence.

    After each call a gate in code decides whether the chain may go on. Gate 1: every
    number the model listed must appear in the facts (it did not invent one). Gate 2:
    the expression must be arithmetic the calculator reads, using only those numbers; the
    calculator (code, not the model) works it out. Gate 3: the sentence must contain the
    calculator's result. A gate that fails ends the run there, with its reason."""
    item = stage(run, "facts", "The code reads the facts", "code")
    known = facts(run, task["fixed_steps"])
    close(run, item, "done", known)

    item = stage(run, "extract", "Call 1: list the numbers", "call", f"{task['question']}\n\nFacts:\n{known}")
    text = ask(run, item, "extract", EXTRACT, item["input"], format=EXTRACT_SCHEMA)
    if run.record["settings"].get("fault"):
        text = json.dumps(_data()["faults"]["chain"][task["id"]])  # The lab's deliberate wrong output.
        item["altered"] = "The lab replaced this call's output with a wrong one on purpose (greenhouse A or the price changed)."
    close(run, item, "done", text)

    gate = stage(run, "gate-1", "Gate 1: are the numbers in the facts?", "gate", text)
    listed = (_json(text) or {}).get("numbers")
    values = [n.get("value") for n in listed or [] if isinstance(n, dict)]
    in_facts = tasks.numbers_in(known)
    invented = [v for v in values if not isinstance(v, int | float) or not any(abs(v - f) < 1e-9 for f in in_facts)]
    if not values or invented:
        close(run, gate, "failed", detail=f"Stopped: {', '.join(map(str, invented)) or 'no numbers'} "
                                          f"{'is' if len(invented) == 1 else 'are'} not in the facts.")
        raise Ended("gate", gate["detail"])
    close(run, gate, "done", detail="Passed: every number listed appears in the facts.")

    named = "\n".join(f"- {n.get('name')}: {n.get('value'):g}" for n in listed if isinstance(n, dict))
    item = stage(run, "formula", "Call 2: write the arithmetic", "call", f"{task['question']}\n\nNumbers:\n{named}")
    text = ask(run, item, "formula", FORMULA, item["input"], format=FORMULA_SCHEMA)
    close(run, item, "done", text)

    gate = stage(run, "gate-2", "Gate 2: is it arithmetic on those numbers?", "gate", text)
    expression = (_json(text) or {}).get("expression")
    used = tasks.numbers_in(expression) if isinstance(expression, str) else []
    strangers = [u for u in used if not any(abs(u - v) < 1e-9 for v in values)]
    worked = run.tool(None, "code", "calculate", {"expression": expression}, "fixed") if isinstance(expression, str) and not strangers else None
    if worked is None or worked["verdict"] != "ran":
        why = ("the reply has no expression" if not isinstance(expression, str) else
               f"it uses {', '.join(f'{s:g}' for s in strangers)}, which call 1 did not list" if strangers else worked["error"])
        close(run, gate, "failed", detail=f"Stopped: {why}.")
        raise Ended("gate", gate["detail"])
    result = worked["result"]
    close(run, gate, "done", f"{expression} = {result:g}", "Passed: the calculator in the code worked it out.")

    item = stage(run, "write", "Call 3: write the answer", "call", f"{task['question']}\n\nThe worked-out result: {result:g}")
    answer = ask(run, item, "write", "Answer the question in one sentence using the worked-out result.", item["input"])
    close(run, item, "done", answer)

    gate = stage(run, "gate-3", "Gate 3: does the answer keep the result?", "gate", answer)
    if not any(abs(n - result) < 1e-9 for n in tasks.numbers_in(answer)):
        close(run, gate, "failed", detail=f"Stopped: the sentence does not contain {result:g}.")
        raise Ended("gate", gate["detail"])
    close(run, gate, "done", detail=f"Passed: the sentence contains {result:g}.")
    return answer
# [/excerpt: workflows_chain]


# [excerpt: workflows_route]
def router_prompt() -> str:
    lines = "\n".join(f"- {key}: {r['describe']}" for key, r in routes().items())
    return f"Choose the one route whose notes can answer the question. Routes:\n{lines}\nReply only with JSON: {{\"route\": \"...\"}}."


def routing(run: Run, task: dict) -> str:
    """Routing: one call classifies, then one specialised call that sees only its route's facts.

    The route is chosen by the model but the paths are fixed by the code: three prompts,
    each with its own facts. A wrong route is not caught here; it costs the classifier's
    call and an answer from facts that cannot hold it. The code compares the route with
    the one the task was written for, so a misroute is counted."""
    schema = {"type": "object", "required": ["route"], "properties": {"route": {"type": "string", "enum": list(routes())}}}
    item = stage(run, "classify", "Call 1: choose a route", "call", task["question"])
    text = ask(run, item, "router", router_prompt(), task["question"], format=schema)
    chosen = (_json(text) or {}).get("route")
    right = chosen == task.get("route")
    with run.lock:
        run.record["workflow"]["route"] = {"chosen": chosen, "expected": task.get("route"), "right": right}
    if chosen not in routes():
        close(run, item, "failed", text, "The reply did not name one of the routes.")
        raise Ended("invalid_output", "The router's reply did not name one of the routes.")
    close(run, item, "done", text, f"Chose {routes()[chosen]['title']}. The task was written for "
                                   f"{routes()[task['route']]['title']}: {'right' if right else 'a misroute'}.")
    route = routes()[chosen]
    item = stage(run, f"route-{chosen}", f"Call 2: {route['title']}", "call")
    known = facts(run, route["steps"])
    item["input"] = f"{task['question']}\n\nNotes:\n{known}"
    answer = ask(run, item, f"route {chosen}", route["system"], item["input"])
    close(run, item, "done", answer)
    return answer
# [/excerpt: workflows_route]


# [excerpt: workflows_parallel]
def fan_out(run: Run, jobs: list) -> list:
    """Send jobs at the same time, at most MAX_PARALLEL at once, in threads named for the data reset.

    The lab sends them together; whether Ollama computes them at the same time is its own
    setting (OLLAMA_NUM_PARALLEL), so the screen compares the stage's span with Ollama's
    reported working time instead of assuming."""
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL, thread_name_prefix="agents-worker") as pool:
        return list(pool.map(lambda job: job(), jobs))


def _one(run: Run, item: dict, role: str, system: str, user: str, **options) -> str | None:
    """One branch of a fan-out: a stopped or failed branch is kept as no answer, not raised."""
    try:
        text = ask(run, item, role, system, user, **options)
    except Ended as end:
        if end.reason == "stopped":
            close(run, item, "stopped", detail=end.detail)
        else:
            close(run, item, "failed", detail=end.detail)
        return None
    close(run, item, "done", text)
    return text


def sections(run: Run, task: dict) -> str:
    """Sectioning: the code splits the task into its fixed parts; one call per part; code joins them."""
    items = []
    for i, (part, section) in enumerate(zip(task["parts"], _data()["sections"]), 1):
        known = facts(run, section["steps"], role=f"section {i}")
        items.append((i, part, stage(run, f"section-{i}", f"Section {i}", "call", f"{part['question']}\n\nFacts:\n{known}")))
    answers = fan_out(run, [lambda i=i, item=item: _one(run, item, f"section {i}", ANSWER, item["input"]) for i, _, item in items])
    if run.stop.is_set():
        raise Ended("stopped", END_REASONS["stopped"])
    joined = "\n".join(f"{i}. {a or '(no answer)'}" for i, a in enumerate(answers, 1))
    item = stage(run, "join", "The code joins the answers", "code", "\n".join(a or "" for a in answers))
    with run.lock:
        run.record["workflow"]["sections"] = [{"index": i, "question": p["question"], "answer": a,
                                               "passed": tasks.check(p["check"], a, [])["passed"]}
                                              for (i, p, _), a in zip(items, answers)]
    close(run, item, "done", joined)
    return joined


VOTE = "Answer the question from the facts. Show the arithmetic in one line, then end with a line: Answer: <number>"


def votes(run: Run, task: dict) -> str:
    """Voting: the same call N times with seeds 100k+1 ... 100k+N; the answer more than half agree on wins."""
    count = run.record["settings"]["votes"]
    item = stage(run, "facts", "The code reads the facts", "code")
    known = facts(run, task["fixed_steps"])
    close(run, item, "done", known)
    user = f"{task['question']}\n\nFacts:\n{known}"
    base = run.record["settings"]["seed"] * 100
    items = [stage(run, f"vote-{i}", f"Vote {i}", "call", user) for i in range(1, count + 1)]
    texts = fan_out(run, [lambda i=i, item=item: _one(run, item, f"vote {i}", VOTE, user, seed=base + i)
                          for i, item in enumerate(items, 1)])
    if run.stop.is_set():
        raise Ended("stopped", END_REASONS["stopped"])
    picked = [last_number(t) if t else None for t in texts]
    tally = Counter(p for p in picked if p is not None)
    top, top_count = tally.most_common(1)[0] if tally else (None, 0)
    item = stage(run, "tally", "The code counts the votes", "code", "\n".join(f"Vote {i}: {'—' if p is None else f'{p:g}'}" for i, p in enumerate(picked, 1)))
    with run.lock:
        run.record["workflow"]["votes"] = [{"index": i, "seed": base + i, "value": p, "passed": right(task, t)}
                                           for i, (p, t) in enumerate(zip(picked, texts), 1)]
        run.record["workflow"]["majority"] = {"value": top, "count": top_count, "of": count}
    if top_count * 2 <= count:
        close(run, item, "failed", detail=f"No answer reached more than half of {count} votes.")
        raise Ended("no_majority", item["detail"])
    answer = f"{top:g} ({top_count} of {count} votes)"
    close(run, item, "done", answer, f"{top:g} was given by {top_count} of {count} votes, more than half.")
    return answer
# [/excerpt: workflows_parallel]


# [excerpt: workflows_evaluator]
REVIEW = ("You are a strict reviewer. Check the draft answer against the facts and redo its arithmetic. Reply only with JSON: "
          "{\"approved\": true or false, \"feedback\": \"what is wrong, or why it is right\"}.")
REVIEW_SCHEMA = {"type": "object", "required": ["approved", "feedback"],
                 "properties": {"approved": {"type": "boolean"}, "feedback": {"type": "string"}}}


def evaluator(run: Run, task: dict) -> str:
    """Evaluator-optimiser: draft, review, redraft with the feedback, for at most ``rounds`` rounds.

    The loop stops at the first approval. The code also checks every draft against the
    known answer, which the evaluator never sees, so each verdict is graded: an approval
    of a wrong draft, or a rejection of a right one, is recorded as such."""
    rounds = run.record["settings"]["rounds"]
    item = stage(run, "facts", "The code reads the facts", "code")
    known = facts(run, task["fixed_steps"])
    close(run, item, "done", known)
    base = f"{task['question']}\n\nFacts:\n{known}"
    history = run.record["workflow"]["rounds"] = []
    draft, feedback = "", ""
    for r in range(1, rounds + 1):
        given = base if r == 1 else f"{base}\n\nYour last draft:\n{draft}\n\nThe reviewer said:\n{feedback}\n\nWrite a better draft."
        item = stage(run, f"draft-{r}", f"Draft {r}", "call", given)
        if r == 1 and run.record["settings"].get("fault"):
            draft = _data()["faults"]["evaluator"][task["id"]]  # A wrong first draft, written by the lab on purpose.
            item["altered"] = "The lab wrote this draft, wrong on purpose; no model call was made for it."
        else:
            draft = ask(run, item, "generator", VOTE, given)
        close(run, item, "done", draft)
        item = stage(run, f"review-{r}", f"Review {r}", "call", f"{base}\n\nDraft answer:\n{draft}")
        text = ask(run, item, "evaluator", REVIEW, item["input"], format=REVIEW_SCHEMA)
        verdict = _json(text) or {}
        approved = verdict.get("approved") if type(verdict.get("approved")) is bool else None
        feedback = str(verdict.get("feedback", ""))[:500]
        code = right(task, draft)
        history.append({"round": r, "draft": draft, "approved": approved, "feedback": feedback, "code_passed": code,
                        "agree": None if approved is None else approved == code})
        if approved is None:
            close(run, item, "failed", text, "The reviewer's reply was not the JSON asked for.")
            raise Ended("invalid_output", "The reviewer's reply was not the JSON asked for.")
        close(run, item, "done", text, f"{'Approved' if approved else 'Asked for changes'}; the code says the draft is "
                                       f"{'right' if code else 'wrong'}.")
        if approved:
            return draft
    raise Ended("rounds", END_REASONS["rounds"])
# [/excerpt: workflows_evaluator]


# [excerpt: workflows_approval]
WRITE_LINE = ("Work out the answer from the facts and write it as one short line for the garden's notes. "
              "Reply only with JSON: {\"line\": \"...\"}.")


def one_line(line) -> bool:
    """One line of printable text, 1 to MAX_NOTE_CHARS characters: no line breaks of any kind,
    no control or formatting characters (such as escape codes or bidirectional overrides)."""
    return (isinstance(line, str) and 0 < len(line) <= MAX_NOTE_CHARS and line == line.strip()
            and not any(unicodedata.category(c)[0] == "C" or unicodedata.category(c) in ("Zl", "Zp") for c in line))


def approval(run: Run, task: dict) -> None:
    """A human approval point: everything up to the side effect runs; then the run waits.

    The pending action is saved in the run's record (state ``waiting``), so it survives a
    reload or a restart. Nothing is written until ``decide`` is called with the person's
    approval; the model is never offered the writing tool and cannot call it."""
    item = stage(run, "facts", "The code reads the facts", "code")
    known = facts(run, task["fixed_steps"])
    close(run, item, "done", known)
    item = stage(run, "line", "Call 1: write the line", "call", f"{task['question']}\n\nFacts:\n{known}")
    text = ask(run, item, "writer", WRITE_LINE, item["input"],
               format={"type": "object", "required": ["line"], "properties": {"line": {"type": "string"}}})
    close(run, item, "done", text)
    gate = stage(run, "gate", "Gate: one short line?", "gate", text)
    line = (_json(text) or {}).get("line")
    line = line.strip() if isinstance(line, str) else line
    if not one_line(line):
        close(run, gate, "failed", detail=f"Stopped: the reply is not one line of plain text of at most {MAX_NOTE_CHARS} "
                                          "characters (no line breaks or control characters).")
        raise Ended("gate", gate["detail"])
    close(run, gate, "done", detail="Passed: one line of text.")
    stage(run, "approve", "Waiting for your approval", "approval",
          f"write_run_note({json.dumps({'line': line}, ensure_ascii=False)})")
    with run.lock:
        run.record["approval"] = {"state": "waiting", "tool": "write_run_note", "arguments": {"line": line},
                                  "file": NOTE_FILE, "asked_ms": run.clock()}
        run.record.update(state="waiting", answer=line)


def decide(data_dir, record: dict, approve: bool) -> dict:
    """Carry out (or refuse) the waiting action of a saved run, once. Called only by the person's button."""
    pending = record.get("approval") or {}
    if record.get("state") != "waiting" or pending.get("state") != "waiting":
        raise LabError("agents_not_waiting", "This run is not waiting for an approval.",
                       "It was decided already; a saved run never runs a tool again.", 409)
    stages = record["workflow"]["stages"]
    waiting = next(s for s in stages if s["id"] == "approve")
    line = (pending.get("arguments") or {}).get("line")
    if not one_line(line):  # The saved record was changed outside the lab: write nothing.
        raise store.damaged()
    pending.update(state="approved" if approve else "rejected", decided_at=store.now())
    waiting.update(state="done" if approve else "failed",
                   detail="You approved it." if approve else "You rejected it; nothing was written.")
    if approve:
        # The run's own folder, which must still exist: a data reset since loading the record
        # leaves nothing to write into, and the lab does not make the folder again.
        try:
            with store.folder(data_dir, "runs", store.check_id(record["id"])) as target:
                target.write(NOTE_FILE, (line + "\n").encode("utf-8"), durable=True, strict=True)
        except FileNotFoundError:
            raise store.missing() from None
        content = json.dumps({"ok": True, "result": f"Wrote 1 line to {NOTE_FILE}."})
        record["steps"].append({"kind": "tool", "call": None, "role": "code", "tool": "write_run_note",
                                "arguments": {"line": line}, "source": "approved", "repeat": False, "at_ms": None,
                                "verdict": "ran", "result": f"Wrote 1 line to {NOTE_FILE}.", "content": content})
        stages.append({"id": "write", "label": "The code writes the line", "kind": "tool", "state": "done", "calls": [],
                       "input": line, "output": f"{NOTE_FILE} now holds: {line}", "detail": "", "started_ms": None, "ended_ms": None})
        record.update(state="complete", ended="approved", ended_detail=END_REASONS["approved"])
    else:
        record.update(state="complete", ended="rejected", ended_detail=END_REASONS["rejected"])
    result = check_task(record["task"], line)
    if not approve:
        result = {**result, "passed": False, "reasons": [*result["reasons"], "Nothing was written: you rejected it."]}
    record["check"] = result
    return record
# [/excerpt: workflows_approval]


def read_note(data_dir, run_id: str) -> str | None:
    """The run's own notes file, if its approval wrote one."""
    try:
        with store.folder(data_dir, "runs", store.check_id(run_id)) as source:
            raw = source.read(NOTE_FILE)
    except FileNotFoundError:
        return None
    return raw.decode("utf-8", errors="replace") if raw is not None else None


FUNCTIONS = {"single": single, "chain": chain, "routing": routing, "sections": sections, "votes": votes,
             "evaluator": evaluator, "approval": approval}


def execute(run: Run, task: dict) -> None:
    """Run one workflow on one task, then check the answer and add up the totals.

    A durable run may be one attempt of several: ``durable.begin`` loads its journal
    first, and ``durable.finish`` records what this attempt replayed and ran."""
    record = run.record
    durable = None
    if record["pattern"] == "durable":
        from . import durable
        durable.begin(run)
    record["workflow"] = {"pattern": record["pattern"], "stages": []}
    answer = None
    try:
        answer = (durable.durable if durable else FUNCTIONS[record["pattern"]])(run, task)
        if record["pattern"] == "approval":
            record["totals"] = totals(record, run.clock())
            run.save()
            return
        record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        if end.reason == "rounds":
            answer = record["workflow"]["rounds"][-1]["draft"] if record["workflow"].get("rounds") else None
        halted = end.reason in ("stopped", "interrupted")
        record.update(state=end.reason if halted else "complete", ended=end.reason, ended_detail=end.detail)
        for item in record["workflow"]["stages"]:
            if item["state"] == "running":
                item.update(state="stopped" if halted else "failed", detail=item["detail"] or end.detail,
                            ended_ms=run.clock())
    record["answer"] = answer
    # An interrupted run has not finished, so there is nothing to check yet.
    record["check"] = None if record["state"] == "interrupted" else check_answer(record, task, answer)
    record["totals"] = totals(record, run.clock())
    if durable:
        durable.finish(run)
    run.save()


def check_answer(record: dict, task: dict, answer: str | None) -> dict:
    """The task's rule, applied to what the workflow decided.

    For votes the answer reads like "39 (3 of 5 votes)", which contains 3 and 5 as well as
    the voted value; a known answer of 3 or 5 would pass on the tally alone. So the rule
    is applied to the voted value itself."""
    majority = (record.get("workflow") or {}).get("majority")
    if record["pattern"] == "votes" and answer is not None and majority and majority.get("value") is not None:
        return check_task(task, f"{majority['value']:g}")
    return check_task(task, answer)


def totals(record: dict, wall_ms: float) -> dict:
    calls = record["calls"]
    return {
        "model_calls": len(calls),
        "tool_requests": 0,
        "prompt_tokens": sum((c.get("usage") or {}).get("prompt_eval_count") or 0 for c in calls),
        "output_tokens": sum((c.get("usage") or {}).get("eval_count") or 0 for c in calls),
        "wall_ms": wall_ms,
    }
