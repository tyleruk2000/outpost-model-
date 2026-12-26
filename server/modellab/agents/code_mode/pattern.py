"""Code mode, the second method of an MCP run: the model writes one short program against the tools.

The run has already asked the server for its tools (exchange 1, `mcp_tools.McpTools.discover`),
as the tool loop does, so both methods start from the same `tools/list` reply. Code mode
then differs in one thing: how the model calls the tools.

1. The model is sent no `tools` field. Its system message holds the rules below, the
   interpreter's subset in one paragraph (`interpreter.SUBSET`) and the typed interface
   (`interface.typed_interface`) written from this run's own `tools/list` result.
2. The program is taken from the reply by `extract_program` (the rule is `EXTRACTION`).
3. The host runs it only through `host.run_program`, in a child process. Each tool call the
   program makes comes back to this process and goes through the same host checks and the
   same MCP client as a tool-loop request (`Run.tool` with the run's `McpTools`): the name
   must be one this run's server listed, the arguments must fit its listed schema, Stop is
   honoured, and the exchange's exact bytes are saved. Each call is a tool step.
4. What the program printed, or how it ended, is sent back as the next user message, cut as
   a tool result is (`mcp_tools.cap_for_model`). The model may write another program
   (design D10) within the run's model-call budget; each program is one round. A program
   that only defines functions and calls none (`interpreter.NotCalled`) is not run: the
   model is told so, as it is told of a refusal, and the step's state is ``not_called``. A
   reply with no program after a program has been tried (run, refused, not called or failed) is the final answer.

A tool error, or a result that is not what the tool's output schema promises, reaches the
program as the tool's failure, in words the host or the server wrote: the program ends
with an error, and the model is told. No exception text of the host's is ever sent.
"""

import threading

from modellab.agents.code_mode import host, interface
from modellab.agents.code_mode.interpreter import SUBSET
from modellab.agents.mcp_tools import cap_for_model
from modellab.agents.runner import END_REASONS, Ended, Run

ROLE = "agent"

RULES = ("You answer questions about a model lab's training runs and datasets by writing one short program. "
         "Reply with the program in one fenced block that starts with a line ```python and ends with a line ```. "
         "The program can call only the functions below, the built-ins listed and the functions it defines; it "
         "must print what the answer "
         "needs. You will be sent what it printed. Then reply with the answer in one or two sentences, with no "
         "program. If a program is refused or fails, you are told why, and you may write another.")

EXTRACTION = ("The program is the text of the first fenced block whose opening line is three or more backticks, "
              "or three or more tildes, followed by nothing or by python, py or python3 (in any case, spaces around "
              "allowed), up to the next line that holds only the same mark, at least as many times. Each line of it "
              "loses as much leading space as the opening line had. A block in another language, a block of blank "
              "lines and every block after the program are not run. A fence opened and never closed is not a "
              "program. The reply's text is searched as Ollama returned it, any <think> part in it included; "
              "thinking that Ollama returns apart from the text is not searched. If the first reply holds no "
              "program, the run ends (no program). Once a program has been tried, whether it ran, was refused, "
              "was not run because it only defined functions and called none, or failed, a reply with no program "
              "is the final answer.")

LANGUAGES = ("", "python", "py", "python3")
MARKS = "`~"

# A tool call still running when its program ended (Stop, or the wall limit) is let finish,
# so its saved exchange and step are complete before the run goes on; at most this long.
DRAIN_SECONDS = 30.0

_ENDINGS = {"refused": "The program was refused", "not_called": "The program's functions were never called",
            "limit": "The program stopped at a limit",
            "error": "The program failed", "crashed": "The program's process failed"}


def _opening(line: str) -> tuple[str, int, str, int] | None:
    """A fence's opening line as (mark, how many, info text, indent), or None when the line opens no fence."""
    stripped = line.lstrip(" \t")
    indent = len(line) - len(stripped)
    stripped = stripped.rstrip(" \t")
    for mark in MARKS:
        count = len(stripped) - len(stripped.lstrip(mark))
        if count >= 3:
            info = stripped[count:].strip(" \t")
            # A backtick in the info text makes the line inline code, as in ```print(1)```.
            return None if mark == "`" and "`" in info else (mark, count, info, indent)
    return None


def _closes(line: str, mark: str, count: int) -> bool:
    stripped = line.strip(" \t")
    return len(stripped) >= count and set(stripped) == {mark}


def _dedent(line: str, indent: int) -> str:
    """The line less at most ``indent`` characters of leading space."""
    kept = len(line) - len(line.lstrip(" \t"))
    return line[min(kept, indent):]


def extract_program(text: str) -> dict:
    """The program in a reply by the rule `EXTRACTION`: ``{"source", "blocks", "unclosed"}``.

    ``source`` is the program (None when there is none); ``blocks`` counts every closed
    fenced block in the reply, of any language; ``unclosed`` says a fence was opened and
    never closed (a reply cut short, for example)."""
    lines = text.splitlines()
    source, blocks, unclosed, i = None, 0, False, 0
    while i < len(lines):
        opening = _opening(lines[i])
        if opening is None:
            i += 1
            continue
        mark, count, info, indent = opening
        end = next((j for j in range(i + 1, len(lines)) if _closes(lines[j], mark, count)), None)
        if end is None:
            unclosed = True
            break
        blocks += 1
        body = [_dedent(line, indent) for line in lines[i + 1:end]]
        if source is None and info.lower() in LANGUAGES and any(line.strip() for line in body):
            source = "\n".join(body)
        i = end + 1
    return {"source": source, "blocks": blocks, "unclosed": unclosed}


def system_message(interface_text: str) -> str:
    return f"{RULES}\n\n{SUBSET}\n\nThe functions you can call:\n\n{interface_text}"


def feedback(outcome: dict) -> str:
    """The message the model is sent after a program: what it printed, or how it ended and why."""
    printed = outcome["printed"]
    if outcome["state"] == "done":
        return "Program output:\n" + (printed if printed else "(The program printed nothing.)")
    text = f"{_ENDINGS[outcome['state']]}: {outcome['message']}"
    if printed:
        text += f"\nIt printed this before it ended:\n{printed}"
    return text


class _ProgramTools:
    """The run's MCP tools as one program sees them: the same checks and client, each outcome marked with its round."""

    def __init__(self, backend, round_number: int):
        self.backend, self.round = backend, round_number

    def run(self, name, arguments) -> dict:
        return {**self.backend.run(name, arguments), "round": self.round}


class _Caller:
    """Answers the program's tool calls (in the host's worker thread) through `Run.tool`."""

    def __init__(self, run: Run, backend, call_number: int, round_number: int):
        self.run, self.backend, self.call_number = run, backend, call_number
        self.tools = _ProgramTools(backend, round_number)
        self.exchanges: list[int] = []
        self._busy = threading.Condition()
        self._running = 0

    def __call__(self, name: str, arguments: dict) -> dict:
        with self._busy:
            self._running += 1
        try:
            return self._answer(name, arguments)
        finally:
            with self._busy:
                self._running -= 1
                self._busy.notify_all()

    def _answer(self, name: str, arguments: dict) -> dict:
        try:
            step = self.run.tool(self.call_number, ROLE, name, arguments, "program", self.tools)
        except Ended:
            # Stop was pressed: nothing was sent, and the host, which watches the same Stop, ends the program.
            return {"error": "The person pressed Stop."}
        if step.get("mcp") is not None:
            self.exchanges.append(step["mcp"])
        if step["verdict"] != "ran":
            return {"error": step["error"]}
        structured = step.get("result")
        if not isinstance(structured, dict):
            return {"error": "the server's result holds no structured content, so a program cannot read it"}
        try:
            return {"result": interface.binding_result(self.backend.listed[name], structured)}
        except ValueError:
            # The interface's own words are not used: only this fixed sentence reaches the program.
            return {"error": "its result is not the list that its output schema promises"}

    def drain(self) -> int:
        """Wait for a tool call still running in the background, so its step is saved before the run goes on;
        how many were still running when the wait ended (at most `DRAIN_SECONDS`)."""
        with self._busy:
            self._busy.wait_for(lambda: self._running == 0, timeout=DRAIN_SECONDS)
            return self._running


def _last_call(run: Run) -> int:
    with run.lock:
        return run.record["calls"][-1]["n"]


# [excerpt: code_mode_loop]
def code_mode(run: Run, question: str, backend) -> str:
    """Ask for a program, run it in the lab's interpreter, send back what it printed, until an answer.

    ``backend`` is the run's `McpTools`, which has already listed the server's tools. Each
    round sends the whole conversation so far; the tool results themselves never enter it,
    only what the program printed."""
    tools = list(backend.listed.values())
    try:
        typed = interface.typed_interface(tools)
        parameters = interface.parameters(tools)
    except ValueError:
        raise Ended("mcp_unavailable", "The MCP server listed a tool or an argument whose name a program cannot "
                                       "call (a built-in's name, a Python keyword or a name with two underscores), "
                                       "so the model was not called.") from None
    system = system_message(typed)
    with run.lock:
        run.record["code_mode"] = {"interface": typed, "subset": SUBSET, "rules": RULES, "extraction": EXTRACTION,
                                   "rounds": 0}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    rounds = 0
    while True:
        reply = run.call(ROLE, messages).get("content") or ""
        number = _last_call(run)
        found = extract_program(reply)
        messages.append({"role": "assistant", "content": reply})
        if found["source"] is None:
            if rounds:
                return reply
            run.step(kind="program", call=number, round=None, state="no_program", source=None,
                     blocks=found["blocks"], unclosed=found["unclosed"], printed="", calls=[], steps=0,
                     refusal=None, limit=None, message=None, line=None, wall_ms=0.0, sent=None, capped=None)
            raise Ended("no_program", END_REASONS["no_program"])
        rounds += 1
        with run.lock:
            run.record["code_mode"]["rounds"] = rounds
        step = run.step(kind="program", call=number, round=rounds, state="running", source=found["source"],
                        blocks=found["blocks"], unclosed=found["unclosed"])
        run.save()
        caller = _Caller(run, backend, number, rounds)
        outcome = host.run_program(found["source"], parameters, caller, run.stop)
        unfinished = caller.drain()
        stopped = outcome["state"] == "stopped"
        sent, capped = (None, None) if stopped else cap_for_model(feedback(outcome))
        with run.lock:
            step.update(state=outcome["state"], printed=outcome["printed"], calls=caller.exchanges,
                        answered=len(outcome["calls"]), steps=outcome["steps"], refusal=outcome["refusal"],
                        limit=outcome["limit"], message=outcome["message"], line=outcome["line"],
                        wall_ms=outcome["wall_ms"], enforced=outcome["enforced"], sent=sent, capped=capped,
                        unfinished_calls=unfinished)
        run.save()
        if stopped:
            raise Ended("stopped", END_REASONS["stopped"])
        messages.append({"role": "user", "content": sent})
# [/excerpt: code_mode_loop]


def totals(record: dict) -> dict:
    """What a code-mode run's programs did, added to its totals: rounds, interpreter steps and endings."""
    programs = [s for s in record["steps"] if s["kind"] == "program" and s["state"] != "no_program"]
    states = [s["state"] for s in programs]
    return {"programs": len(programs), "program_steps": sum(s.get("steps") or 0 for s in programs),
            "program_states": states, "refusals": states.count("refused"), "not_called": states.count("not_called"),
            "limits": states.count("limit"),
            "program_errors": states.count("error"), "crashes": states.count("crashed"),
            "no_program": any(s["state"] == "no_program" for s in record["steps"] if s["kind"] == "program")}


def label_parts(parts: list[dict], messages: list, record: dict) -> None:
    """Name a code-mode request's parts: the system message holds the typed interface (its place
    in the text is given as ``contains``), a later user message is the program's output, and an
    assistant message is the model's earlier reply, with or without a program. Kinds stay those
    of the shared splitter (system, question, history, tool_result); only labels change."""
    typed = (record.get("code_mode") or {}).get("interface")
    for part in parts:
        i = part.get("message")
        if i is None or not 0 <= i < len(messages) or not isinstance(messages[i], dict):
            continue
        role = messages[i].get("role")
        if role == "system":
            part["label"] = "Instructions, the interpreter's subset and the typed interface"
            start = part["text"].find(typed) if typed else -1
            if start >= 0:
                part["contains"] = [{"what": "typed_interface", "label": "The typed interface",
                                     "start": start, "end": start + len(typed)}]
        elif role == "user" and part["kind"] != "question":
            output = part["text"].startswith("Program output:")
            part.update(kind="tool_result",
                        label=f"{'Program output' if output else 'How the program ended'} (message {i + 1})")
        elif role == "assistant":
            holds = extract_program(part["text"])["source"] is not None
            part.update(kind="history",
                        label=f"The model's earlier reply{', with a program' if holds else ''} (message {i + 1})")
