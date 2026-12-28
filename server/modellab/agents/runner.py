"""One agent run: model calls with budgets, tool requests checked by the host, and the record.

``Run`` is what every pattern shares. ``Run.call`` sends one chat request, saves its
exact bytes, and appends the call to the trajectory; ``Run.tool`` checks and runs one
tool request and appends the verdict and result. A run ends with a final answer, or
when a budget is spent (model calls), the context is too long, Ollama fails, or the
person presses Stop. Stop takes effect between calls: a call already sent runs to
its end, which the output limit bounds.
"""

import json
import threading
from time import perf_counter

from . import store, tools
from .tasks import check


class Ended(Exception):
    """The run stopped before a final answer. ``reason`` is one of the END_REASONS keys."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


END_REASONS = {
    "answer": "The model gave a final answer.",
    "call_budget": "The run used every model call it was allowed before giving a final answer.",
    "context": "Ollama refused a request: it held more tokens than the context window.",
    "invalid_output": "The model's reply could not be read as the pattern requires.",
    "mcp_unavailable": "The MCP server did not list its tools, so the model was not called.",
    "no_program": "The model's first reply held no program, so the lab's interpreter ran nothing.",
    "ollama_error": "Ollama returned an error.",
    "stopped": "The person pressed Stop.",
}

# Every call in a run sends these settings; the screen shows them. Temperature, top-k and
# top-p are not sent, so Ollama uses the model's own defaults: repeats differ because
# sampling is random, and each repeat's seed is recorded so a run can be repeated.
NUM_PREDICT = 512
MAX_CALLS = 60


class Run:
    """The shared state of one run: its record, its budget and the evidence it saves."""

    # Set on a run whose record a screen polls (the agents lab's batches): the record is also
    # saved when a call is sent, so the call shows running. A sleeping agent's wake does not.
    save_sent = False

    def __init__(self, data_dir, client, record: dict, stop: threading.Event, *, records=store):
        """``records`` saves the record and each call's bytes (``save_record``, ``save_call``):
        ``store`` (under ``agents/runs/``) unless a lesson keeps its runs in a folder of its own."""
        self.data_dir, self.client, self.record, self.stop = data_dir, client, record, stop
        self.records = records
        self.lock = threading.Lock()
        self.started = perf_counter()
        self.settings = record["settings"]

    def clock(self) -> float:
        """Milliseconds since the run started, on the lab's own clock."""
        return round((perf_counter() - self.started) * 1000, 1)

    def save(self) -> None:
        with self.lock:
            self.records.save_record(self.data_dir, self.record)

    def step(self, **step) -> dict:
        with self.lock:
            self.record["steps"].append(step)
        return step

    def body(self, messages, tool_list=None, *, model=None, stop=None, format=None, seed=None) -> dict:
        """The exact chat request: messages, tools and the run's fixed settings (a vote sends its own seed)."""
        options = {"num_ctx": self.settings["num_ctx"], "num_predict": NUM_PREDICT,
                   "seed": self.settings["seed"] if seed is None else seed}
        if stop:
            options["stop"] = stop
        body = {"model": model or self.record["model"]["name"], "messages": messages, "stream": False,
                "think": False, "options": options}
        if tool_list:
            body["tools"] = tool_list
        if format is not None:
            body["format"] = format
        if self.settings["overflow"] == "refuse":
            # Without these, Ollama silently drops the start of a request that does not fit.
            body.update(truncate=False, shift=False)
        return body

    # [excerpt: agents_run_call]
    def call(self, role: str, messages: list[dict], tool_list=None, *, model=None, stop=None, format=None, seed=None) -> dict:
        """Send one model call within the budget, save both sides, and return Ollama's message.

        ``role`` names who is calling (agent, planner, worker 2, judge...). Each role
        has its own budget of model calls, and the whole run at most MAX_CALLS. A role
        that reaches its budget ends without a final answer, which is how a loop of
        repeated tool requests is stopped."""
        if self.stop.is_set():
            raise Ended("stopped", END_REASONS["stopped"])
        body = self.body(messages, tool_list, model=model, stop=stop, format=format, seed=seed)
        with self.lock:
            used = sum(1 for c in self.record["calls"] if c["role"] == role)
            if used >= self.settings["budget"] or len(self.record["calls"]) >= MAX_CALLS:
                raise Ended("call_budget", f"{role.capitalize()} was allowed {self.settings['budget']} model calls "
                                           f"(and the run {MAX_CALLS}) and used them all.")
            number = len(self.record["calls"]) + 1
            entry = {"n": number, "role": role, "model": body["model"], "started_ms": self.clock(), "ended_ms": None,
                     "messages": len(messages), "tools": len(tool_list or []), "state": "sent"}
            self.record["calls"].append(entry)
        if self.save_sent:
            # Saved as sent, so a screen reading the record while the call is out shows it running.
            self.save()
        try:
            result = self.client.chat(body)
        except Exception:
            # No reply to keep (Ollama not answering, too slow, too large): the call ends
            # failed, so it does not look still sent, and the run fails with the reason.
            with self.lock:
                entry.update(ended_ms=self.clock(), state="failed")
            raise
        reply = result["reply"] or {}
        message = reply.get("message") if isinstance(reply.get("message"), dict) else {}
        with self.lock:
            self.records.save_call(self.data_dir, self.record["id"], number, result["request"], result["response"])
            entry.update(
                ended_ms=self.clock(), wall_ms=result["wall_ms"], status=result["status"], error=result["error"],
                state="failed" if result["error"] else "complete",
                request_sha256=store.sha256(result["request"]), request_bytes=len(result["request"]),
                response_sha256=store.sha256(result["response"]), response_bytes=len(result["response"]),
                done_reason=reply.get("done_reason"),
                usage={k: reply.get(k) for k in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")},
                timings_ns={k: reply.get(k) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")},
                reply={"content": message.get("content") or "", "thinking": message.get("thinking") or "",
                       "tool_calls": message.get("tool_calls") or []})
            self.record["steps"].append({"kind": "model_call", "call": number, "role": role})
        self.save()
        if result["error"]:
            reason = "context" if "exceeds the available context size" in result["error"] else "ollama_error"
            raise Ended(reason, result["error"])
        return message
    # [/excerpt: agents_run_call]

    def tool(self, call_number: int | None, role: str, name, arguments, source: str, backend=tools.GARDEN) -> dict:
        """Check and run one tool request; note whether the same request was made before in this role."""
        outcome = backend.run(name, arguments)
        with self.lock:
            earlier = [s for s in self.record["steps"] if s["kind"] == "tool" and s["role"] == role
                       and s["tool"] == name and s["arguments"] == arguments]
            step = {"kind": "tool", "call": call_number, "role": role, "tool": name if isinstance(name, str) else str(name),
                    "arguments": arguments, "source": source, "repeat": bool(earlier), "at_ms": self.clock(), **outcome}
            self.record["steps"].append(step)
        self.save()
        return step

    def requested_calls(self) -> list[dict]:
        """Every tool request the model made in this run (ran or refused), for the check."""
        return [{"tool": s["tool"], "arguments": s["arguments"]} for s in self.record["steps"]
                if s["kind"] == "tool" and s["source"] != "fixed"]


def native_calls(message: dict) -> list[tuple[str, object]]:
    """The tool requests in an Ollama reply's ``tool_calls`` field, as (name, arguments)."""
    out = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") if isinstance(item, dict) else None
        function = function if isinstance(function, dict) else {}
        out.append((function.get("name"), function.get("arguments")))
    return out


SYSTEM = ("You help run a community garden. Use the tools to look up facts and to do arithmetic; never guess a number. "
          "When you know the answer, reply with a short final answer in one or two sentences.")


# [excerpt: agents_tool_loop]
def tool_loop(run: Run, question: str, role: str = "agent", system: str = SYSTEM, backend=tools.GARDEN) -> str:
    """The tool-use loop: ask, run what the model requests, add the results, ask again.

    Each round sends the whole conversation so far: the instructions, the question,
    the model's earlier tool requests and every tool result. The model keeps nothing
    between calls; everything it can use is in the request. The loop ends when a reply
    has no tool request (its text is the answer) or the call budget is spent."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    while True:
        message = run.call(role, messages, backend.definitions())
        requests = native_calls(message)
        if not requests:
            return message.get("content") or ""
        messages.append({"role": "assistant", "content": message.get("content") or "",
                         "tool_calls": message.get("tool_calls")})
        number = _last_call(run, role)
        for name, arguments in requests:
            step = run.tool(number, role, name, arguments, "native", backend)
            messages.append({"role": "tool", "tool_name": str(name), "content": step["content"]})
# [/excerpt: agents_tool_loop]


def _last_call(run: Run, role: str) -> int:
    with run.lock:
        return next(c["n"] for c in reversed(run.record["calls"]) if c["role"] == role)


def fixed_workflow(run: Run, task: dict) -> str:
    """A fixed workflow: the code, not the model, chooses every tool call, in an authored order.

    The model is used once, at the end, to write the answer from the results. It is
    sent no tools, so nothing it reads can make it call one."""
    lines = []
    for item in task["fixed_steps"]:
        step = run.tool(None, "workflow", item["tool"], item["arguments"], "fixed")
        lines.append(f"- {item['tool']} {json.dumps(item['arguments'])}: {step['content']}")
    messages = [{"role": "system", "content": "Answer the question in one or two sentences, using only the tool results given."},
                {"role": "user", "content": f"{task['question']}\n\nTool results:\n" + "\n".join(lines)}]
    return run.call("writer", messages).get("content") or ""


REACT_FORMAT = """You help run a community garden. You can use these tools:
- calculate: arguments {{"expression": "..."}}. Works out arithmetic with numbers, + - * / and brackets.
- lookup_note: arguments {{"key": "..."}}. Reads one entry of the notes table. Keys: {keys}.
- read_file: arguments {{"name": "..."}}. Reads one file. Files: {files}.

Work one step at a time, in exactly this format:
Thought: what you will do next and why
Action: the tool name
Action Input: the arguments as JSON

Then stop. You will be sent the result as "Observation: ...". When you know the answer, write:
Thought: why you are sure
Final Answer: the answer in one or two sentences"""


def react_prompt() -> str:
    return REACT_FORMAT.format(keys=", ".join(sorted(tools.notes()["notes"])), files=", ".join(tools.files()))


# [excerpt: agents_react]
def parse_react(text: str) -> dict:
    """Read one ReAct reply: a final answer, or an action with JSON arguments, or why not.

    Returns ``{"final": text}``, ``{"action": name, "arguments": value}`` or
    ``{"error": reason}``. Without the native tools field the request is plain text,
    so a small model's slip (a missing line, broken JSON) is a parse error here."""
    if "Final Answer:" in text:
        return {"final": text.split("Final Answer:", 1)[1].strip()}
    if "Action:" not in text or "Action Input:" not in text:
        return {"error": "The reply has neither a Final Answer line nor an Action and Action Input."}
    name = text.split("Action:", 1)[1].split("\n", 1)[0].strip()
    raw = text.split("Action Input:", 1)[1].strip()
    start, end = raw.find("{"), raw.rfind("}")
    try:
        arguments = json.loads(raw[start:end + 1]) if start != -1 and end > start else None
    except ValueError:
        arguments = None
    if not isinstance(arguments, dict):
        return {"error": "The Action Input is not a JSON object."}
    return {"action": name, "arguments": arguments}
# [/excerpt: agents_react]


def react(run: Run, question: str) -> str:
    """Reason, act, observe in text: the model writes a thought and an action; the host
    runs the action and sends back the observation as the next message."""
    messages = [{"role": "system", "content": react_prompt()}, {"role": "user", "content": question}]
    while True:
        # The stop text keeps the model from writing an observation of its own.
        message = run.call("agent", messages, stop=["Observation:"])
        text = message.get("content") or ""
        number = run.record["calls"][-1]["n"]
        parsed = parse_react(text)
        messages.append({"role": "assistant", "content": text})
        if "final" in parsed:
            return parsed["final"]
        if "error" in parsed:
            run.step(kind="parse_error", call=number, role="agent", error=parsed["error"])
            observation = json.dumps({"ok": False, "error": parsed["error"] + " Use the format exactly."})
        else:
            observation = run.tool(number, "agent", parsed["action"], parsed["arguments"], "text")["content"]
        messages.append({"role": "user", "content": f"Observation: {observation}"})


PLAN_SCHEMA = {"type": "object", "required": ["steps"],
               "properties": {"steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6}}}


def read_plan(text: str, key: str, limit: int) -> list[str] | None:
    """The list of strings under ``key`` in a JSON reply, or None if it is not one (1 to limit items)."""
    try:
        value = json.loads(text).get(key)
    except (ValueError, AttributeError):
        return None
    if not isinstance(value, list) or not 1 <= len(value) <= limit or not all(isinstance(v, str) and v.strip() for v in value):
        return None
    return [v.strip() for v in value]


def plan_execute(run: Run, question: str) -> str:
    """Plan then execute: one call writes the plan; each step is then done by its own short
    tool loop that sees the plan step and the results so far; a last call writes the answer."""
    planner = [{"role": "system", "content": "Break the question into short steps that use the tools calculate, lookup_note "
                                             "and read_file. Reply only with JSON: {\"steps\": [\"...\", \"...\"]}."},
               {"role": "user", "content": question}]
    reply = run.call("planner", planner, format=PLAN_SCHEMA)
    steps = read_plan(reply.get("content") or "", "steps", 6)
    run.step(kind="plan", call=run.record["calls"][-1]["n"], role="planner", items=steps,
             valid=steps is not None)
    if steps is None:
        raise Ended("invalid_output", "The plan was not a JSON list of one to six steps.")
    results = []
    for i, item in enumerate(steps, 1):
        done = "\n".join(f"- Step {j}: {r}" for j, r in enumerate(results, 1)) or "(none yet)"
        prompt = (f"The question: {question}\nThe plan step to do now: {item}\nResults of earlier steps:\n{done}\n"
                  "Do only this step, using a tool if needed, then reply with the step's result in one line.")
        results.append(tool_loop(run, prompt, role=f"step {i}", system=SYSTEM))
    writer = [{"role": "system", "content": "Answer the question in one or two sentences from the step results."},
              {"role": "user", "content": f"{question}\n\nStep results:\n" + "\n".join(
                  f"- Step {j}: {r}" for j, r in enumerate(results, 1))}]
    return run.call("writer", writer).get("content") or ""


PATTERNS = {
    "fixed": {"title": "Fixed workflow", "short": "The code calls the tools in a fixed order; the model only writes the answer."},
    "tool_loop": {"title": "Tool-use loop", "short": "The model chooses each tool call through Ollama's tools field, until it answers."},
    "react": {"title": "Reason, act, observe (ReAct)", "short": "The model writes a thought and an action as text; the host reads the action and replies with the observation."},
    "plan_execute": {"title": "Plan, then execute", "short": "One call writes a plan; each step is done by its own short tool loop; a last call writes the answer."},
}


def execute(run: Run, task: dict) -> None:
    """Run one pattern on one task, then check the answer and fill in the totals."""
    pattern = run.record["pattern"]
    answer = None
    try:
        if pattern == "fixed":
            answer = fixed_workflow(run, task)
        elif pattern == "tool_loop":
            answer = tool_loop(run, task["question"])
        elif pattern == "react":
            answer = react(run, task["question"])
        else:
            answer = plan_execute(run, task["question"])
        run.record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        run.record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason,
                          ended_detail=end.detail)
    finish(run, answer, task["check"])


def finish(run: Run, answer: str | None, rule: dict) -> None:
    """Record the answer, the code check and the totals the evaluation table adds up."""
    record = run.record
    record["answer"] = answer
    record["check"] = check(rule, answer, run.requested_calls())
    record["totals"] = totals(run)
    run.save()


def totals(run: Run) -> dict:
    """The run's counts and time, which the evaluation table adds up."""
    record = run.record
    calls = record["calls"]
    return {
        "model_calls": len(calls),
        "tool_requests": sum(1 for s in record["steps"] if s["kind"] == "tool" and s["source"] != "fixed"),
        "refused": sum(1 for s in record["steps"] if s["kind"] == "tool" and s["verdict"] != "ran"),
        "repeats": sum(1 for s in record["steps"] if s["kind"] == "tool" and s["repeat"]),
        "prompt_tokens": sum((c.get("usage") or {}).get("prompt_eval_count") or 0 for c in calls),
        "output_tokens": sum((c.get("usage") or {}).get("eval_count") or 0 for c in calls),
        "wall_ms": run.clock(),
    }
