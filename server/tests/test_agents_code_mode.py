"""Code mode, the second method of an MCP run (lab-lsz.7 phase 5), with the scripted fake Ollama.

The model's replies are authored here; the programs they hold run in the lab's real
interpreter in a real child process (`code_mode.host`), and each tool call the program
makes goes to the lab's own MCP handler in process, as in the tool loop. Nothing here
contacts a real Ollama or opens a socket for MCP. Every child process a test starts is
reaped by the host before the run goes on; no assertion depends on how fast this machine is.
"""

import ast
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from modellab.agents import mcp_client, mcp_runs, store
from modellab.agents.code_mode import host, interface, interpreter, pattern
from modellab.mcp_server import protocol, tools as mcp_tools_list
from modellab.mcp_server.records import PracticeRecords
from test_agents import DIGEST, agents, reply  # noqa: F401 - the fixture is used by name
from test_agents_mcp import _replying, mcp_bytes, script, start, tool_steps

# The design's worked example (2026-12-26 design, "One worked example"), written against
# the bindings: a list tool's call returns its one list (`interface.binding_result`).
WORKED = """ds = [d for d in list_datasets() if d["name"] == "Garden notes"][0]
best = None
for r in list_runs():
    if r["dataset_id"] == ds["id"]:
        last = get_run(r["id"])["evaluations"][-1]["val_loss"]
        if best is None or last < best[1]:
            best = (r["id"], last)
print(best)"""
ONE_DATASET = """for d in list_datasets():
    if d["name"] == "Recipe cards":
        print(d["train_chars"])"""
LOSS_DROP = """e = get_run("run-b")["evaluations"]
print(round(e[0]["val_loss"] - e[-1]["val_loss"], 2))"""


def fenced(source: str, before: str = "Here is the program.") -> str:
    return f"{before}\n```python\n{source}\n```\n"


def says(*texts):
    """The model's replies in order, each plain text (a program is a fenced block in it)."""
    replies = iter(texts)
    return lambda body: reply(next(replies))


def programs(record):
    return [s for s in record["steps"] if s["kind"] == "program"]


@pytest.fixture
def launched(monkeypatch):
    """Every child process the host starts in these tests."""
    children = []
    real = subprocess.Popen

    def watched(program, **options):
        child = real(program, **options)
        children.append(child)
        return child

    monkeypatch.setattr(host.subprocess, "Popen", watched)
    return children


# ---- taking the program from the reply ----

@pytest.mark.parametrize("text, source, blocks, unclosed", [
    ("```python\nprint(1)\n```", "print(1)", 1, False),
    ("Some words.\n```\nprint(1)\n```\nMore words.", "print(1)", 1, False),
    ("```py\nprint(1)\n```", "print(1)", 1, False),
    ("  ```Python3  \nprint(1)\n  ```", "print(1)", 1, False),
    ("```python\nprint(1)\n```\n```python\nprint(2)\n```", "print(1)", 2, False),   # the first block only
    ("```json\n{\"a\": 1}\n```\n```python\nprint(2)\n```", "print(2)", 2, False),   # a block of another language is not run
    ("```python\nprint(1)", None, 0, True),                                       # opened, never closed
    ("print(1)", None, 0, False),                                                 # no fence: no program
    ("The answer is 30900.", None, 0, False),
    ("~~~python\nprint(1)\n~~~", "print(1)", 1, False),                            # a tilde fence is a fence
    ("````python\nprint(1)\n````", "print(1)", 1, False),                          # so is a longer one
    ("````python\nx = '```'\nprint(x)\n````", "x = '```'\nprint(x)", 1, False),     # closed only by as many marks
    ("```python   \r\nprint(1)\r\n```  \r\n", "print(1)", 1, False),               # Windows line ends, spaces
    ("1. Run this:\n   ```python\n   n = 1\n   if n:\n       print(n)\n   ```",
     "n = 1\nif n:\n    print(n)", 1, False),                                     # a fence's indent is taken off
    ("```python title=x.py\nprint(1)\n```", None, 1, False),                     # another info string: not run
    ("```python\n```", None, 1, False),                                           # an empty block is not a program
    ("```python\n\n```\n```python\nprint(2)\n```", "print(2)", 2, False),
    ("> ```python\n> print(1)\n> ```", None, 0, False),                          # a quoted fence is not a fence
    ("<think>\n```python\nprint(0)\n```\n</think>\n```python\nprint(1)\n```", "print(0)", 2, False),
    ("```python\nprint(1)\n```\nSo the answer is 30900.", "print(1)", 1, False),
    ("Use ```print(1)``` here.", None, 0, False),                                 # a fence is a line of its own
    ("```print(1)```", None, 0, False),
])
def test_the_program_is_the_first_fenced_python_block(text, source, blocks, unclosed):
    assert pattern.extract_program(text) == {"source": source, "blocks": blocks, "unclosed": unclosed}


# ---- the worked example, and the comparison's point on fixtures ----

def test_the_worked_example_passes_in_two_model_calls_with_five_mcp_calls(agents):
    lab, fake = agents
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    active, [run] = start(lab, task_id="best-run", pattern="code_mode")
    assert run.get("error") is None, run.get("error")
    assert active["state"] == "complete" and run["ended"] == "answer" and run["check"]["passed"], run["check"]
    [program] = programs(run)
    assert program["state"] == "done" and program["printed"] == "('run-a', 2.31)\n" and program["round"] == 1
    assert program["source"] == WORKED and program["calls"] == [2, 3, 4, 5, 6] and program["answered"] == 5
    assert program["steps"] > 0 and program["refusal"] is None and program["sent"] == "Program output:\n('run-a', 2.31)\n"
    assert run["totals"]["model_calls"] == 2 and run["totals"]["mcp_calls"] == 5 and run["totals"]["programs"] == 1
    # Each tool call the program made is a step, checked and sent by the host as in the tool loop, its bytes saved.
    steps = tool_steps(run)
    assert [s["tool"] for s in steps] == ["list_datasets", "list_runs", "get_run", "get_run", "get_run"]
    assert all(s["verdict"] == "ran" and s["source"] == "program" and s["call"] == 1 and s["round"] == 1 for s in steps)
    assert [s["mcp"] for s in steps] == program["calls"]
    for entry in run["mcp"]["exchanges"]:
        for side in ("request", "response"):
            raw = mcp_bytes(lab, run["id"], entry["n"], side)
            assert hashlib.sha256(raw).hexdigest() == entry[f"{side}_sha256"]
    called = [json.loads(mcp_bytes(lab, run["id"], n, "request"))["params"] for n in program["calls"]]
    assert [(c["name"], c["arguments"]) for c in called] == [(s["tool"], s["arguments"]) for s in steps]
    assert sorted(c["arguments"]["run_id"] for c in called[2:]) == ["run-a", "run-b", "run-c"]
    # What the model was sent: no tools field; the typed interface of this run's tools/list in the system message.
    first, second = fake.chats
    assert "tools" not in first and "tools" not in second
    listed = json.loads(mcp_bytes(lab, run["id"], 1, "response"))["result"]["tools"]
    assert first["messages"][0]["content"] == pattern.system_message(interface.typed_interface(listed))
    assert interpreter.SUBSET in first["messages"][0]["content"] and run["code_mode"]["interface"] in first["messages"][0]["content"]
    assert second["messages"][-1] == {"role": "user", "content": "Program output:\n('run-a', 2.31)\n"}
    assert second["messages"][-2] == {"role": "assistant", "content": fenced(WORKED)}
    # The tool results never entered the model's input: neither a dataset's counts nor a run's earlier losses.
    assert not any(seen in json.dumps(second) for seen in ("48210", "2.91", "2.47", "2.44"))
    summary = lab.client.get("/api/agents").json()["runs"][0]
    assert (summary["method"], summary["mcp_calls"], summary["programs"], summary["program_states"]) == (
        "code_mode", 5, 1, ["done"])


def test_best_run_takes_fewer_model_calls_by_code_mode_and_the_record_shows_the_rounds(agents):
    lab, fake = agents
    # The tool loop at its fewest (the model asks for several tools at once): 3 model calls.
    fake.script = script([("list_datasets", {}), ("list_runs", {})],
                         [("get_run", {"run_id": r}) for r in ("run-c", "run-b", "run-a")],
                         "run-a has the lowest final validation loss, 2.31.")
    _, [loop] = start(lab, task_id="best-run", pattern="tool_loop")
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    _, [code] = start(lab, task_id="best-run", pattern="code_mode")
    assert loop["check"]["passed"] and code["check"]["passed"]
    assert (loop["totals"]["model_calls"], code["totals"]["model_calls"]) == (3, 2)
    # Why, in the saved records: the tool loop's five calls came in two model rounds, code mode's in one program.
    assert [s["call"] for s in tool_steps(loop)] == [1, 1, 2, 2, 2]
    assert [s["call"] for s in tool_steps(code)] == [1, 1, 1, 1, 1] and code["totals"]["programs"] == 1
    assert loop["totals"]["mcp_calls"] == code["totals"]["mcp_calls"] == 5
    rows = lab.client.get("/api/agents/mcp/compare").json()["rows"]
    by_method = {r["method"]: r for r in rows if r["task_id"] == "best-run"}
    assert by_method["tool_loop"]["model_calls"]["median"] == 3 and by_method["code_mode"]["model_calls"]["median"] == 2
    assert by_method["code_mode"]["code_mode"]["programs"]["total"] == 1 and by_method["tool_loop"]["code_mode"] is None


@pytest.mark.parametrize("task_id, calls, program, answer", [
    ("one-dataset", [("list_datasets", {})], ONE_DATASET, "The Recipe cards dataset holds 30900 training characters."),
    ("loss-drop", [("get_run", {"run_id": "run-b"})], LOSS_DROP, "It fell by 0.4."),
])
def test_a_one_call_task_takes_two_model_calls_by_either_method(agents, task_id, calls, program, answer):
    lab, fake = agents
    fake.script = script(calls, answer)
    _, [loop] = start(lab, task_id=task_id, pattern="tool_loop")
    fake.script = says(fenced(program), answer)
    _, [code] = start(lab, task_id=task_id, pattern="code_mode")
    assert loop["check"]["passed"] and code["check"]["passed"], (loop["check"], code["check"])
    assert loop["totals"]["model_calls"] == code["totals"]["model_calls"] == 2
    assert loop["totals"]["mcp_calls"] == code["totals"]["mcp_calls"] == 1
    # Code mode's instructions are longer: the interface and the subset go in the system message.
    assert len(fake.chats[2]["messages"][0]["content"]) > len(fake.chats[0]["messages"][0]["content"])


# ---- programs that fail, each a recorded outcome ----

def test_a_refused_program_is_sent_back_and_the_model_may_write_another(agents):
    lab, fake = agents
    fake.script = says(fenced("import os\nprint(os.getcwd())"), fenced(ONE_DATASET), "30900 characters.")
    _, [run] = start(lab, pattern="code_mode")
    assert run["check"]["passed"], run["check"]
    refused, done = programs(run)
    assert (refused["round"], refused["state"], refused["calls"], refused["refusal"]["construct"], refused["line"]) == (
        1, "refused", [], "import", 1)
    assert refused["message"].startswith("line 1: `import` is outside the lab's interpreter.")
    assert fake.chats[1]["messages"][-1]["content"] == f"The program was refused: {refused['message']}"
    assert (done["round"], done["state"], done["printed"]) == (2, "done", "30900\n")
    assert run["totals"]["model_calls"] == 3 and run["totals"]["programs"] == 2 and run["totals"]["refusals"] == 1
    assert run["code_mode"]["rounds"] == 2
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list", "tools/call"]


def test_a_program_that_only_defines_functions_is_sent_back_as_not_called_and_counted_apart(agents):
    """lab-559: qwen3:1.7b wrote `def main():` and never called it; the model is now told, as of a refusal."""
    lab, fake = agents
    uncalled = "def main():\n" + "\n".join("    " + line for line in ONE_DATASET.splitlines())
    fake.script = says(fenced(uncalled), fenced(ONE_DATASET), "30900 characters.")
    _, [run] = start(lab, pattern="code_mode")
    assert run["check"]["passed"], run["check"]
    first, done = programs(run)
    assert (first["round"], first["state"], first["calls"], first["refusal"], first["line"], first["printed"]) == (
        1, "not_called", [], None, None, "")
    assert first["message"] == (
        "the program defines `main()` but never calls it, so nothing ran and nothing was printed. Call `main()` "
        "at the top level, or write its statements at the top level, outside any function.")
    sent = f"The program's functions were never called: {first['message']}"
    assert first["sent"] == sent and fake.chats[1]["messages"][-1]["content"] == sent
    assert (done["round"], done["state"], done["printed"]) == (2, "done", "30900\n")
    totals = run["totals"]
    assert (totals["programs"], totals["not_called"], totals["refusals"], totals["program_states"]) == (
        2, 1, 0, ["not_called", "done"])
    [row] = lab.client.get("/api/agents/mcp/compare").json()["rows"]
    assert (row["code_mode"]["not_called"], row["code_mode"]["refusals"]) == (1, 0)


def test_the_rules_name_the_programs_own_functions_among_what_it_can_call():
    assert ("The program can call only the functions below, the built-ins listed and the functions it defines; "
            "it must print what the answer needs.") in pattern.RULES


def test_the_extraction_rule_names_every_way_a_tried_program_can_end_before_the_final_answer():
    """The tab shows this rule; a program of functions alone (lab-559) also counts as tried."""
    assert ("Once a program has been tried, whether it ran, was refused, was not run because it only defined "
            "functions and called none, or failed, a reply with no program is the final answer.") in pattern.EXTRACTION


def test_a_reply_without_a_program_ends_the_run_as_it_happened(agents):
    lab, fake = agents
    fake.script = says("The Recipe cards dataset holds 30900 training characters.")
    _, [run] = start(lab, pattern="code_mode")
    assert run.get("error") is None and run["state"] == "complete" and run["ended"] == "no_program"
    assert run["ended_detail"] == "The model's first reply held no program, so the lab's interpreter ran nothing."
    [step] = programs(run)
    assert step["state"] == "no_program" and step["source"] is None and step["round"] is None and step["call"] == 1
    assert run["answer"] is None and run["check"]["passed"] is False
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list"] and len(fake.chats) == 1
    assert run["totals"]["programs"] == 0 and run["totals"]["no_program"] is True
    assert lab.client.get("/api/agents").json()["end_reasons"]["no_program"] == run["ended_detail"]


def test_a_program_that_loops_for_ever_stops_at_the_step_limit(agents):
    lab, fake = agents
    fake.script = says(fenced("n = 0\nfor i in range(10 ** 12):\n    n += 1"), "I could not work it out.")
    _, [run] = start(lab, pattern="code_mode")
    [step] = programs(run)
    assert step["state"] == "limit" and step["limit"] == "steps" and "20,000 steps" in step["message"]
    assert fake.chats[1]["messages"][-1]["content"] == f"The program stopped at a limit: {step['message']}"
    assert run["totals"]["limits"] == 1 and run["ended"] == "answer" and not run["check"]["passed"]


def test_a_program_that_calls_a_tool_not_listed_is_refused_before_any_call(agents, monkeypatch):
    lab, fake = agents
    # get_run is a tool of this server, but this run's tools/list did not list it.
    _replying(monkeypatch, listed={"list_runs", "list_datasets"})
    fake.script = says(fenced('print(get_run("run-b"))'), fenced('print(delete_run("run-b"))'), "I cannot.")
    _, [run] = start(lab, task_id="loss-drop", pattern="code_mode")
    first, second = programs(run)
    assert first["state"] == second["state"] == "refused"
    assert "get_run" in first["message"] and "delete_run" in second["message"]
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list"]
    system = fake.chats[0]["messages"][0]["content"]
    assert "def list_runs()" in system and "def list_datasets()" in system and "def get_run(" not in system


def test_a_program_that_prints_too_much_stops_at_the_output_limit(agents):
    lab, fake = agents
    fake.script = says(fenced('print("x" * 3000)\nprint("y" * 3000)'), "It printed too much.")
    _, [run] = start(lab, pattern="code_mode")
    [step] = programs(run)
    assert step["state"] == "limit" and step["limit"] == "output"
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent == step["sent"] and sent.startswith("The program stopped at a limit: ")
    assert len(sent) <= len(step["message"]) + 4000 + 80 and "y" * 3000 not in sent


def test_a_tool_error_reaches_the_program_as_its_failure_in_the_servers_words(agents):
    lab, fake = agents
    fake.script = says(fenced('print(get_run("run-z"))'), "There is no run-z.")
    _, [run] = start(lab, task_id="loss-drop", pattern="code_mode")
    [step] = programs(run)
    [tool] = tool_steps(run)
    assert tool["verdict"] == "server_error" and tool["mcp"] == 2 and step["calls"] == [2]
    assert step["state"] == "error" and step["message"] == (
        "line 1: the tool get_run failed: No run has that id, or it could not be read. Use list_runs to see the ids.")
    assert fake.chats[1]["messages"][-1]["content"] == f"The program failed: {step['message']}"
    saved = (lab.data_dir / "agents" / "runs" / run["id"] / "record.json").read_text()
    for host_words in ("Traceback", "Error(", "ValueError", "Exception", str(Path(host.__file__).parent)):
        assert host_words not in saved and host_words not in json.dumps(fake.chats)


def test_a_result_unlike_its_output_schema_reaches_the_program_as_a_fixed_sentence(agents, monkeypatch):
    lab, fake = agents
    real = protocol.handle

    def unwrapped(method, headers, body, records):
        if headers.get("mcp-name") != "list_runs":
            return real(method, headers, body, records)
        message = {"jsonrpc": "2.0", "id": json.loads(body)["id"], "result": {
            "content": [{"type": "text", "text": "{}"}], "structuredContent": {"items": []}, "isError": False}}
        return protocol.Reply(200, {}, json.dumps(message).encode())
    monkeypatch.setattr(mcp_client, "handle", unwrapped)
    fake.script = says(fenced("print(list_runs())"), "I could not read the runs.")
    _, [run] = start(lab, pattern="code_mode")
    [step] = programs(run)
    assert tool_steps(run)[0]["verdict"] == "ran"  # the server answered; the binding refused what it answered
    assert step["state"] == "error" and step["message"] == (
        "line 1: the tool list_runs failed: its result is not the list that its output schema promises")
    saved = (lab.data_dir / "agents" / "runs" / run["id"] / "record.json").read_text()
    assert "ValueError" not in saved and "'runs'" not in saved
    assert "ValueError" not in json.dumps(fake.chats) and "'runs'" not in json.dumps(fake.chats)


def test_the_call_budget_ends_a_run_of_bad_programs(agents):
    lab, fake = agents
    fake.script = lambda body: reply(fenced("import os"))
    _, [run] = start(lab, pattern="code_mode", budget=3)
    assert run["ended"] == "call_budget" and len(run["calls"]) == 3
    assert [(p["round"], p["state"]) for p in programs(run)] == [(1, "refused"), (2, "refused"), (3, "refused")]
    assert run["totals"]["refusals"] == 3 and run["code_mode"]["rounds"] == 3


def test_the_call_budget_ends_a_run_of_programs_whose_functions_are_never_called(agents):
    """lab-559: a program of functions alone is told and counted like a refusal, so it cannot loop for ever."""
    lab, fake = agents
    fake.script = lambda body: reply(fenced("def main():\n    print(1)"))
    _, [run] = start(lab, pattern="code_mode", budget=3)
    assert run["ended"] == "call_budget" and len(run["calls"]) == 3
    assert [(p["round"], p["state"]) for p in programs(run)] == [(1, "not_called"), (2, "not_called"), (3, "not_called")]
    assert (run["totals"]["not_called"], run["totals"]["refusals"], run["code_mode"]["rounds"]) == (3, 0, 3)


def test_stop_ends_the_program_waiting_on_a_tool_and_the_child_is_gone(agents, monkeypatch, launched):
    lab, fake = agents
    real = protocol.handle

    def slow(method, headers, body, records):
        if headers.get("mcp-method") == "tools/call":
            lab.client.delete("/api/agents/active")  # Stop, pressed while the program waits on this call
            time.sleep(0.5)
        return real(method, headers, body, records)
    monkeypatch.setattr(mcp_client, "handle", slow)
    fake.script = says(fenced(WORKED))
    active, [run] = start(lab, task_id="best-run", pattern="code_mode")
    assert run.get("error") is None, run.get("error")
    assert active["state"] == "stopped" and run["state"] == "stopped" and run["ended"] == "stopped"
    [step] = programs(run)
    assert step["state"] == "stopped" and step["answered"] == 0 and step["sent"] is None and step["unfinished_calls"] == 0
    # The call already sent finished in the background: saved as it happened; its result never reached the program.
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list", "tools/call"] and step["calls"] == [2]
    assert len(fake.chats) == 1
    [child] = launched
    assert child.returncode is not None


def test_a_tool_call_still_running_after_the_wait_is_said_in_the_record(agents, monkeypatch, launched):
    lab, fake = agents
    real, release = protocol.handle, threading.Event()
    monkeypatch.setattr(pattern, "DRAIN_SECONDS", 0.2)

    def stuck(method, headers, body, records):
        if headers.get("mcp-method") == "tools/call":
            lab.client.delete("/api/agents/active")
            release.wait(10)
        return real(method, headers, body, records)
    monkeypatch.setattr(mcp_client, "handle", stuck)
    fake.script = says(fenced(WORKED))
    try:
        active, [run] = start(lab, task_id="best-run", pattern="code_mode")
    finally:
        release.set()
    [step] = programs(run)
    assert run["state"] == "stopped" and step["state"] == "stopped" and step["unfinished_calls"] == 1
    assert step["calls"] == []
    [child] = launched
    assert child.returncode is not None


# ---- the comparison's arithmetic, against records written by hand ----

def _record(task_id, method, seed, *, passed, calls, mcp, wall, state="complete", programs_=(), model="qwen3:0.6b",
            group="g1"):
    """A saved run with only what the comparison reads. ``calls`` is a list of (prompt, output) counts."""
    steps = [{"kind": "program", "call": 1, "round": i + 1, "state": s, "steps": n} for i, (s, n) in enumerate(programs_)]
    return {"version": 1, "id": hashlib.md5(f"{task_id}{method}{seed}{state}{model}".encode()).hexdigest(),
            "group": group, "repeat": seed, "of": 3, "kind": "mcp", "pattern": method, "created_at": f"2026-12-26T10:0{seed}",
            "state": state, "ended": "answer", "ended_detail": "", "task": {"id": task_id}, "model": {"name": model, "digest": DIGEST},
            "settings": {"source": "practice", "seed": seed}, "steps": steps, "answer": "x",
            "calls": [{"n": i + 1, "usage": {"prompt_eval_count": p, "eval_count": o}} for i, (p, o) in enumerate(calls)],
            "mcp": {"exchanges": [{"method": "tools/list"}] + [{"method": "tools/call"}] * mcp},
            "check": {"passed": passed}, "totals": {"wall_ms": wall}}


def test_the_comparison_adds_up_as_worked_out_by_hand():
    records = [
        # best-run, tool loop: model calls 3, 4, 6 (median 4); prompt tokens 1100, 1600, 2400; output 60, 40, 60.
        _record("best-run", "tool_loop", 1, passed=True, calls=[(300, 20), (400, 30), (400, 10)], mcp=5, wall=900.0),
        _record("best-run", "tool_loop", 2, passed=False, calls=[(400, 10)] * 4, mcp=4, wall=1200.0),
        _record("best-run", "tool_loop", 3, passed=True, calls=[(400, 10)] * 6, mcp=5, wall=2100.0),
        # best-run, code mode: two runs (median of 2 and 3 is 2.5); the second ran two programs, one refused.
        _record("best-run", "code_mode", 1, passed=True, calls=[(900, 120), (950, 15)], mcp=5, wall=700.0,
                programs_=[("done", 400)]),
        _record("best-run", "code_mode", 2, passed=True, calls=[(900, 100), (980, 90), (1000, 10)], mcp=5, wall=1500.0,
                programs_=[("refused", 0), ("done", 410)]),
        # Left out of the figures: a stopped run and one the lab failed.
        _record("best-run", "code_mode", 3, passed=None, calls=[(900, 100)], mcp=0, wall=10.0, state="stopped"),
        _record("best-run", "code_mode", 4, passed=None, calls=[], mcp=0, wall=1.0, state="failed"),
        # one-dataset, code mode: a run with no program, and one whose second call reported no counts.
        _record("one-dataset", "code_mode", 1, passed=False, calls=[(800, 40)], mcp=0, wall=300.0,
                programs_=[("no_program", 0)]),
        _record("one-dataset", "code_mode", 2, passed=True, calls=[(800, 60), (None, None)], mcp=1, wall=500.0,
                programs_=[("not_called", 0), ("limit", 20001)]),
    ]
    out = mcp_runs.compare(records)
    rows = {(r["task_id"], r["method"]): r for r in out["rows"]}
    assert [(r["task_id"], r["method"]) for r in out["rows"]] == [
        ("one-dataset", "code_mode"), ("best-run", "tool_loop"), ("best-run", "code_mode")]  # the tasks' own order
    loop = rows["best-run", "tool_loop"]
    assert (loop["runs"], loop["passed"], loop["all_passed"], loop["seeds"]) == (3, 2, False, [1, 2, 3])
    assert loop["model_calls"] == {"median": 4, "min": 3, "max": 6, "total": 13}
    assert loop["mcp_calls"] == {"median": 5, "min": 4, "max": 5, "total": 14}
    assert loop["prompt_tokens"] == {"median": 1600, "min": 1100, "max": 2400, "total": 5100}
    assert loop["output_tokens"] == {"median": 60, "min": 40, "max": 60, "total": 160}
    assert loop["wall_ms"] == {"median": 1200.0, "min": 900.0, "max": 2100.0, "total": 4200.0}
    assert loop["code_mode"] is None and loop["left_out"] == {"running": 0, "left_running": 0, "stopped": 0, "failed": 0}
    code = rows["best-run", "code_mode"]
    # Both runs shown passed, but two of the batch's runs are left out: "every repeat passed" is not true.
    assert (code["runs"], code["passed"], code["all_passed"], code["left_out"]) == (
        2, 2, False, {"running": 0, "left_running": 0, "stopped": 1, "failed": 1})
    assert code["model_calls"] == {"median": 2.5, "min": 2, "max": 3, "total": 5}
    assert code["prompt_tokens"] == {"median": 2365, "min": 1850, "max": 2880, "total": 4730}
    assert code["output_tokens"] == {"median": 167.5, "min": 135, "max": 200, "total": 335}
    assert code["code_mode"]["programs"] == {"median": 1.5, "min": 1, "max": 2, "total": 3}
    assert code["code_mode"]["program_steps"] == {"median": 405, "min": 400, "max": 410, "total": 810}
    assert (code["code_mode"]["refusals"], code["code_mode"]["limits"], code["code_mode"]["no_program"]) == (1, 0, 0)
    assert code["code_mode"]["not_called"] == 0
    small = rows["one-dataset", "code_mode"]
    assert (small["passed"], small["runs"], small["unreported_calls"]) == (1, 2, 2)
    assert small["prompt_tokens"] == {"median": 800, "min": 800, "max": 800, "total": 1600}
    assert small["code_mode"]["programs"] == {"median": 1, "min": 0, "max": 2, "total": 2}
    assert (small["code_mode"]["no_program"], small["code_mode"]["limits"], small["code_mode"]["not_called"]) == (1, 1, 1)
    assert small["code_mode"]["refusals"] == 0
    assert out["fewest_calls"]["best-run"]["tool_loop"] == 3 and out["fewest_calls"]["best-run"]["code_mode"] == 2
    # Whose count each figure is: the lab counted the calls; Ollama reported the tokens.
    labels = {name: label["label"] for name, label in out["labels"].items()}
    assert labels["model_calls"] == labels["mcp_calls"] == labels["programs"] == labels["passed"] == "counted by the lab"
    assert labels["prompt_tokens"] == labels["output_tokens"] == "reported by Ollama"
    assert labels["fewest_calls"] == "worked out" and labels["wall_ms"] == "measured on this computer"
    assert set(labels.values()) == {"counted by the lab", "reported by Ollama", "measured on this computer", "worked out"}
    assert out["caveat"] == mcp_runs.CAVEAT and "not why" in out["caveat"]


def test_the_comparison_puts_runs_in_one_row_only_when_task_model_source_and_settings_match():
    base = _record("loss-drop", "tool_loop", 1, passed=True, calls=[(100, 10)] * 2, mcp=1, wall=50.0)
    settings = {"source": "practice", "num_ctx": 4096, "budget": 6, "overflow": "refuse", "num_predict": 512,
                "think": False}
    records = []
    for seed, change in enumerate([{}, {}, {"budget": 8}, {"num_ctx": 8192}, {"overflow": "shift"},
                                   {"source": "lab"}], start=1):
        record = json.loads(json.dumps(base))
        record["id"] = f"{seed:032x}"
        record["settings"] = {**settings, **change, "seed": seed}
        records.append(record)
    other_digest = json.loads(json.dumps(records[0]))
    other_digest.update(id="f" * 32, model={"name": "qwen3:0.6b", "digest": "0" * 64})
    rows = mcp_runs.compare([*records, other_digest])["rows"]
    assert sorted(r["runs"] for r in rows) == [1, 1, 1, 1, 1, 2]
    [pair] = [r for r in rows if r["runs"] == 2]
    assert pair["seeds"] == [1, 2] and pair["settings"] == settings | {"source": "practice"} and pair["digest"] == DIGEST
    assert {r["source"] for r in rows} == {"practice", "lab"}


def test_the_compare_route_reads_saved_runs_only(agents):
    lab, fake = agents
    assert lab.client.get("/api/agents/mcp/compare").json()["rows"] == []
    for record in (_record("loss-drop", "tool_loop", 1, passed=True, calls=[(100, 10), (120, 5)], mcp=1, wall=50.0),
                   _record("loss-drop", "tool_loop", 2, passed=True, calls=[(100, 10), (130, 5)], mcp=1, wall=70.0)):
        record["id"] = record["id"][:32]
        store.save_record(lab.data_dir, record)
    [row] = lab.client.get("/api/agents/mcp/compare").json()["rows"]
    assert (row["runs"], row["passed"], row["all_passed"], row["prompt_tokens"]["total"]) == (2, 2, True, 450)
    assert fake.requests == []


def test_a_run_a_stopped_lab_left_running_is_counted_as_left_running_not_running(agents):
    """A run saved as running that this lab is not running (the lab was closed or killed during
    it) is marked ``left_running`` when read; the comparison counts it so, apart from a run that
    is going now, and the row's left-out total still adds up (lab-ft7)."""
    lab, fake = agents
    left = _record("loss-drop", "tool_loop", 1, passed=None, calls=[(100, 10)], mcp=1, wall=50.0, state="running")
    done = _record("loss-drop", "tool_loop", 2, passed=True, calls=[(100, 10), (120, 5)], mcp=1, wall=70.0)
    for record in (left, done):
        record["id"] = record["id"][:32]
        store.save_record(lab.data_dir, record)
    [row] = lab.client.get("/api/agents/mcp/compare").json()["rows"]
    assert row["left_out"] == {"running": 0, "left_running": 1, "stopped": 0, "failed": 0}
    assert (row["runs"], row["left_out_total"], row["all_passed"]) == (1, 1, False)
    assert row["left_out_total"] == sum(row["left_out"].values())
    # The same record read as this lab's own live run is counted as running.
    out = mcp_runs.compare([left, done])
    assert out["rows"][0]["left_out"] == {"running": 1, "left_running": 0, "stopped": 0, "failed": 0}
    assert mcp_runs.compare([{**left, "left_running": True}, done])["rows"][0]["left_out"]["left_running"] == 1
    assert "left_running" not in store.load_record(lab.data_dir, left["id"])  # worked out when read, never saved
    assert fake.requests == []


def test_both_methods_run_in_one_batch_on_the_same_seeds(agents):
    lab, fake = agents

    def either(body):
        if "tools" in body:
            return reply("30900") if len(body["messages"]) > 2 else reply(calls=[("list_datasets", {})])
        return reply("30900") if len(body["messages"]) > 2 else reply(fenced(ONE_DATASET))
    fake.script = either
    active, runs = start(lab, pattern="both", repeats=2)
    assert active["total"] == 4 and active["done"] == 4 and len({r["group"] for r in runs}) == 1
    assert [(r["pattern"], r["settings"]["seed"]) for r in runs] == [
        ("tool_loop", 1), ("tool_loop", 2), ("code_mode", 1), ("code_mode", 2)]
    assert all(r["check"]["passed"] for r in runs)
    rows = lab.client.get("/api/agents/mcp/compare").json()["rows"]
    assert [(r["method"], r["runs"], r["all_passed"]) for r in rows] == [("tool_loop", 2, True), ("code_mode", 2, True)]


# ---- replay, deletion and the context view ----

def test_a_saved_code_mode_run_replays_with_no_model_call_no_mcp_call_and_no_child(agents, monkeypatch):
    lab, fake = agents
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    _, [run] = start(lab, task_id="best-run", pattern="code_mode")
    before = len(fake.requests)
    fail = lambda *a, **k: pytest.fail("called during replay")  # noqa: E731
    for target, name in ((protocol, "handle"), (mcp_client, "handle"), (protocol, "call_tool"),
                         (host, "run_program"), (host.subprocess, "Popen"), (pattern.host, "run_program")):
        monkeypatch.setattr(target, name, fail)
    for path in ("", "/calls/1/context", "/calls/2/context", "/calls/2/request", "/calls/2/response",
                 "/mcp/1/request", "/mcp/6/response"):
        assert lab.client.get(f"/api/agents/runs/{run['id']}{path}").status_code == 200, path
    assert lab.client.get("/api/agents").status_code == 200
    assert lab.client.get("/api/agents/mcp/compare").status_code == 200
    assert len(fake.requests) == before


def test_the_deletion_preview_counts_every_file_of_a_code_mode_run(agents):
    lab, fake = agents
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    _, [run] = start(lab, task_id="best-run", pattern="code_mode")
    folder = lab.data_dir / "agents" / "runs" / run["id"]
    files = [p for p in folder.rglob("*") if p.is_file()]
    assert len(files) == 1 + 2 * 2 + 2 * 6  # the record, two model calls, six MCP exchanges
    preview = lab.client.get(f"/api/deletions/agent-run/{run['id']}").json()
    assert preview["files"] == len(files) and preview["bytes"] == sum(p.stat().st_size for p in files)
    assert "MCP code_mode on task best-run" in preview["items"][0]["name"]


def test_the_context_view_accounts_for_every_part_of_a_code_mode_request(agents):
    lab, fake = agents
    fake.script = says(fenced("import os"), fenced(WORKED), "run-a, with 2.31.")
    _, [run] = start(lab, task_id="best-run", pattern="code_mode")
    view = lab.client.get(f"/api/agents/runs/{run['id']}/calls/3/context").json()
    sent = json.loads(lab.client.get(f"/api/agents/runs/{run['id']}/calls/3/request").content)
    assert {p["message"] for p in view["parts"] if p["message"] is not None} == set(range(len(sent["messages"])))
    assert "".join(p["text"] for p in view["parts"]) == "".join(m["content"] for m in sent["messages"])
    kinds = [p["kind"] for p in view["parts"]]
    assert kinds == ["system", "question", "history", "tool_result", "history", "tool_result"]
    system = view["parts"][0]
    [contains] = system["contains"]
    assert system["text"][contains["start"]:contains["end"]] == run["code_mode"]["interface"]
    assert contains["what"] == "typed_interface" and "typed interface" in system["label"]
    refused, output = view["parts"][3], view["parts"][5]
    assert refused["text"] == programs(run)[0]["sent"] and refused["label"] == "How the program ended (message 4)"
    assert output["text"] == programs(run)[1]["sent"] and output["label"] == "Program output (message 6)"
    assert view["parts"][2]["label"] == "The model's earlier reply, with a program (message 3)"
    assert all(p["tokens"] > 0 for p in view["parts"]) and view["counting"]["state"] == "counted"


def test_the_tabs_overview_and_tool_list_show_code_mode_without_sending_anything(agents):
    lab, fake = agents
    overview = lab.client.get("/api/agents/mcp").json()
    assert list(overview["methods"]) == ["tool_loop", "code_mode"]
    assert overview["code_mode"]["subset"] == interpreter.SUBSET and overview["code_mode"]["extraction"] == pattern.EXTRACTION
    assert overview["code_mode"]["limits"]["steps"] == 20000
    # The operating system's limits come from the host, so the page never types them by hand.
    assert overview["code_mode"]["process"] == {"cpu_seconds": host.CPU_SECONDS, "memory_bytes": host.MEMORY_BYTES}
    listed = lab.client.post("/api/agents/mcp/list", json={"source": "practice"}).json()
    assert listed["interface"] == interface.typed_interface(mcp_tools_list.DEFINITIONS)
    assert fake.requests == []


# ---- model text runs only in the child ----

def test_no_server_process_code_runs_the_interpreter_on_model_text(agents, monkeypatch):
    lab, fake = agents
    for name in ("run", "check"):
        monkeypatch.setattr(interpreter, name, lambda *a, **k: pytest.fail("the interpreter ran in the server process"))
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    _, [run] = start(lab, task_id="best-run", pattern="code_mode")
    assert run.get("error") is None and programs(run)[0]["state"] == "done"


def test_only_the_child_calls_the_interpreter_and_nothing_evaluates_model_text():
    package = Path(interpreter.__file__).resolve().parents[2]
    callers = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                    and (node.module or "").endswith("interpreter") for alias in node.names}
        # Every name the interpreter module itself is bound to here, under any alias.
        modules = {"interpreter"} | {alias.asname or alias.name for node in ast.walk(tree)
                                     if isinstance(node, ast.ImportFrom) for alias in node.names
                                     if alias.name == "interpreter"} | {
            alias.asname for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
            if alias.name.endswith(".interpreter") and alias.asname}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in modules \
                    and func.attr in ("run", "check"):
                callers.append(path.relative_to(package).as_posix())
            if isinstance(func, ast.Attribute) and func.attr in ("run", "check") and isinstance(func.value, ast.Attribute) \
                    and func.value.attr == "interpreter":
                callers.append(path.relative_to(package).as_posix())
            if isinstance(func, ast.Name) and func.id in ({"run", "check"} & imported):
                callers.append(path.relative_to(package).as_posix())
    assert callers == ["agents/code_mode/child.py"]
    # The pattern that handles model text neither evaluates it nor parses it as Python.
    calls = [node.func for node in ast.walk(ast.parse(Path(pattern.__file__).read_text(encoding="utf-8")))
             if isinstance(node, ast.Call)]
    assert not [f for f in calls if isinstance(f, ast.Name) and f.id in ("exec", "eval", "compile", "__import__")]
    assert not [f for f in calls if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and (f.value.id, f.attr) == ("ast", "parse")]
