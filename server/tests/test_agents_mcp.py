"""Agent runs against an MCP server (lab-lsz.7 phase 4), with the scripted fake Ollama.

The server is the lab's own MCP handler called in process: the practice records, or this
lab's records while the MCP switch is on. Nothing here contacts a real Ollama or opens a
socket for MCP.
"""

import hashlib
import json
import time

import pytest

from modellab import settings as lab_settings
from modellab.agents import mcp_client, mcp_runs
from modellab.agents.mcp_tools import check_arguments, ollama_tool
from modellab.mcp_server import protocol, tools as mcp_tools_list
from modellab.mcp_server.records import PracticeRecords
from test_agents import DIGEST, agents, reply  # noqa: F401 - the fixture is used by name

PRACTICE_FILE = PracticeRecords.PATH


def start(lab, **over):
    body = {"kind": "mcp", "task_id": "one-dataset", "pattern": "tool_loop", "model": "qwen3:0.6b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse", **over}
    response = lab.client.post("/api/agents/runs", json=body)
    assert response.status_code == 202, response.text
    for _ in range(300):
        active = lab.client.get("/api/agents/active").json()["active"]
        if active["state"] not in ("running", "stopping"):
            return active, [lab.client.get(f"/api/agents/runs/{i}").json() for i in active["run_ids"]]
        time.sleep(0.02)
    raise AssertionError("the batch did not finish")


def script(*steps):
    """Replies in order: a list of (tool, arguments) pairs asks for tools; a string answers."""
    replies = iter(steps)

    def answer(body):
        step = next(replies)
        return reply(step) if isinstance(step, str) else reply(calls=step)
    return answer


def switch(lab, monkeypatch, on: bool) -> None:
    """Set the MCP server switch (setting `mcp_server`) as Settings does. The default is
    added here too, so the test does not depend on the switch's own phase (lab-lsz.7 phase 2)."""
    monkeypatch.setitem(lab_settings.DEFAULTS, "mcp_server", False)
    lab_settings.update_settings(lab.data_dir, {"mcp_server": on})


def mcp_bytes(lab, run_id, n, side) -> bytes:
    response = lab.client.get(f"/api/agents/runs/{run_id}/mcp/{n}/{side}")
    assert response.status_code == 200, response.text
    return response.content


def tool_steps(record):
    return [s for s in record["steps"] if s["kind"] == "tool"]


# ---- translation and the host's checks ----

def test_a_listed_tool_becomes_the_ollama_entry_with_its_input_schema_as_parameters():
    for entry in mcp_tools_list.DEFINITIONS:
        translated = ollama_tool(entry)
        assert translated == {"type": "function", "function": {"name": entry["name"], "description": entry["description"],
                                                               "parameters": entry["inputSchema"]}}
        assert set(translated) == {"type", "function"} and set(translated["function"]) == {"name", "description", "parameters"}


@pytest.mark.parametrize("name, arguments, words", [
    ("get_run", {"run_id": "run-a"}, None),
    ("list_runs", {}, None),
    ("get_run", {}, "get_run takes these arguments: run_id (run_id needed)."),
    ("get_run", {"run_id": "run-a", "extra": 1}, "get_run takes these arguments: run_id (run_id needed)."),
    ("get_run", {"run_id": 3}, "run_id must be string."),
    ("get_run", {"run_id": None}, "run_id must be string."),
    ("get_run", "run-a", "get_run takes its arguments as an object."),
    ("list_runs", {"limit": 5}, "list_runs takes no arguments."),
    ("list_runs", None, "list_runs takes its arguments as an object."),
])
def test_arguments_are_checked_strictly_against_the_listed_input_schema(name, arguments, words):
    tool = next(t for t in mcp_tools_list.DEFINITIONS if t["name"] == name)
    assert check_arguments(tool, arguments) == words


# ---- the tab's routes: nothing reaches Ollama ----

def test_the_overview_and_the_tool_list_send_nothing_to_ollama(agents):
    lab, fake = agents
    overview = lab.client.get("/api/agents/mcp").json()
    assert [t["id"] for t in overview["tasks"]] == ["one-dataset", "best-run", "loss-drop"]
    assert overview["sources"] == {"practice": True, "lab": False}
    body = lab.client.post("/api/agents/mcp/list", json={"source": "practice"}).json()
    assert [t["function"]["name"] for t in body["ollama_tools"]] == ["list_runs", "get_run", "list_datasets", "get_dataset"]
    assert "outputSchema" not in json.dumps(body["ollama_tools"]) and "annotations" not in json.dumps(body["ollama_tools"])
    assert body["tools"] == mcp_tools_list.DEFINITIONS
    assert json.loads(body["request"])["method"] == "tools/list" and body["request_bytes"] == len(body["request"].encode())
    assert json.loads(body["response"])["result"]["tools"] == mcp_tools_list.DEFINITIONS
    assert fake.requests == [] and not (lab.data_dir / "agents").exists()


def test_this_labs_records_are_refused_while_the_switch_is_off(agents, monkeypatch):
    lab, fake = agents
    refused = lab.client.post("/api/agents/mcp/list", json={"source": "lab"})
    assert refused.status_code == 403 and "Settings" in refused.json()["error"]["hint"]
    body = {"kind": "mcp", "task_id": "one-dataset", "pattern": "tool_loop", "model": "qwen3:0.6b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse", "source": "lab"}
    assert lab.client.post("/api/agents/runs", json=body).status_code == 403
    switch(lab, monkeypatch, True)
    assert lab.client.get("/api/agents/mcp").json()["sources"]["lab"] is True
    listed = lab.client.post("/api/agents/mcp/list", json={"source": "lab"}).json()
    assert json.loads(listed["response"])["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "model-lab"
    assert fake.chats == []


def test_an_mcp_run_refuses_a_pattern_that_is_not_one_of_its_methods(agents):
    lab, fake = agents
    body = {"kind": "mcp", "task_id": "one-dataset", "pattern": "react", "model": "qwen3:0.6b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse"}
    assert lab.client.post("/api/agents/runs", json=body).status_code == 422 and fake.chats == []


# ---- tool-loop runs on the practice records ----

def test_a_tool_loop_run_saves_every_mcp_exchange_exactly_and_passes(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "The Recipe cards dataset holds 30,900 training characters.")
    active, [run] = start(lab)
    assert run.get("error") is None, run.get("error")
    assert active["state"] == "complete" and run["ended"] == "answer" and run["check"]["passed"], run["check"]
    assert run["kind"] == "mcp" and run["pattern"] == "tool_loop" and run["settings"]["source"] == "practice"
    assert run["mcp"]["server"]["name"] == "model-lab-practice" and run["mcp"]["tools"] == mcp_tools_list.NAMES
    assert "holds_lab_records" not in run
    # Exchange 1 is the tools/list, exchange 2 the one tools/call; each saved exactly, its hash in the record.
    listed, called = run["mcp"]["exchanges"]
    assert (listed["n"], listed["method"], called["n"], called["method"], called["tool"]) == (1, "tools/list", 2, "tools/call", "list_datasets")
    for entry in (listed, called):
        for side in ("request", "response"):
            raw = mcp_bytes(lab, run["id"], entry["n"], side)
            assert hashlib.sha256(raw).hexdigest() == entry[f"{side}_sha256"] and len(raw) == entry[f"{side}_bytes"]
    request = json.loads(mcp_bytes(lab, run["id"], 2, "request"))
    assert request["method"] == "tools/call" and request["params"]["name"] == "list_datasets"
    # The reply bytes are what the handler gives for these very request bytes.
    again = protocol.handle("POST", called["headers"], mcp_bytes(lab, run["id"], 2, "request"), PracticeRecords())
    assert again.body == mcp_bytes(lab, run["id"], 2, "response")
    [step] = tool_steps(run)
    assert step["verdict"] == "ran" and step["mcp"] == 2 and step["source"] == "native"
    server_text = json.loads(again.body)["result"]["content"][0]["text"]
    assert step["content"] == server_text and json.loads(server_text) == step["result"]  # the wrapped list, as received
    # What the model was sent: the translated tools, and the server's text as the tool result.
    first, second = fake.chats
    assert first["tools"] == [ollama_tool(t) for t in mcp_tools_list.DEFINITIONS]
    assert first["messages"][0]["content"] == mcp_runs.SYSTEM
    assert second["messages"][-1] == {"role": "tool", "tool_name": "list_datasets", "content": server_text}
    summary = lab.client.get("/api/agents").json()["runs"][0]
    assert (summary["kind"], summary["source"], summary["method"], summary["holds_lab_records"], summary["mcp_calls"]) == (
        "mcp", "practice", "tool_loop", False, 1)


def test_best_run_needs_several_dependent_calls(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {}), ("list_runs", {})],
                         [("get_run", {"run_id": r}) for r in ("run-a", "run-b", "run-c")],
                         "run-a has the lowest final validation loss, 2.31.")
    _, [run] = start(lab, task_id="best-run")
    assert run["check"]["passed"], run["check"]
    assert [s["tool"] for s in tool_steps(run)] == ["list_datasets", "list_runs", "get_run", "get_run", "get_run"]
    assert [e["n"] for e in run["mcp"]["exchanges"]] == [1, 2, 3, 4, 5, 6]
    assert run["check"]["trajectory"]["missing"] == [] and len(run["check"]["trajectory"]["needed"]) == 5
    assert run["totals"]["model_calls"] == 3


def test_a_right_number_without_the_calls_fails_the_trajectory_check(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "run-a, with 2.31.")
    _, [run] = start(lab, task_id="best-run")
    assert not run["check"]["passed"]
    missing = run["check"]["trajectory"]["missing"]
    assert {"tool": "list_runs", "arguments": {}} in missing and len(missing) == 4
    assert any("get_run" in reason and "a right run needs" in reason for reason in run["check"]["reasons"])


def test_loss_drop_is_a_single_call(agents):
    lab, fake = agents
    fake.script = script([("get_run", {"run_id": "run-b"})], "It fell by 0.40.")
    _, [run] = start(lab, task_id="loss-drop")
    assert run["check"]["passed"] and run["task"]["check"] == {"number": 0.4}


def test_unknown_tools_and_bad_arguments_are_refused_by_the_host_before_any_mcp_call(agents):
    lab, fake = agents
    fake.script = script([("drop_tables", {}), ("get_run", {"run_id": 3}), ("get_run", {"run": "run-a"}),
                          ("list_runs", {"limit": 5}), (None, {})], "I could not find it.")
    _, [run] = start(lab)
    assert [s["verdict"] for s in tool_steps(run)] == ["unknown_tool", "bad_arguments", "bad_arguments", "bad_arguments",
                                                       "unknown_tool"]
    assert all(s["mcp"] is None for s in tool_steps(run))
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list"]  # nothing else was sent to the server
    assert "list_runs, get_run, list_datasets, get_dataset" in tool_steps(run)[0]["content"]
    assert json.loads(tool_steps(run)[1]["content"]) == {"ok": False, "error": "run_id must be string."}
    assert run["totals"]["refused"] == 5 and not run["check"]["passed"]


def test_a_tool_execution_error_from_the_server_is_a_server_error_with_its_words(agents):
    lab, fake = agents
    fake.script = script([("get_run", {"run_id": "run-z"})], "There is no such run.")
    _, [run] = start(lab, task_id="loss-drop")
    [step] = tool_steps(run)
    assert step["verdict"] == "server_error" and step["mcp"] == 2
    assert step["content"] == step["error"] == "No run has that id, or it could not be read. Use list_runs to see the ids."
    assert run["mcp"]["exchanges"][1]["is_error"] is True
    assert fake.chats[1]["messages"][-1]["content"] == step["content"]


def test_an_oversize_or_malformed_reply_is_a_bad_reply_and_the_cap_is_recorded(agents, monkeypatch):
    lab, fake = agents
    real = protocol.handle

    def large(method, headers, body, records):
        if headers.get("mcp-method") != "tools/call":
            return real(method, headers, body, records)
        pad = {"jsonrpc": "2.0", "id": json.loads(body)["id"], "result": {"content": [
            {"type": "text", "text": "x" * mcp_client.MAX_REPLY_BYTES}], "isError": False}}
        return protocol.Reply(200, {}, json.dumps(pad).encode())
    monkeypatch.setattr(mcp_client, "handle", large)
    fake.script = script([("list_datasets", {})], "I could not read it.")
    _, [run] = start(lab)
    [step] = tool_steps(run)
    assert step["verdict"] == "bad_reply" and step["capped"]["limit"] == 65536 and step["capped"]["reply_bytes"] > 65536
    assert "x" * 100 not in fake.chats[1]["messages"][-1]["content"]  # nothing of it reached the model
    assert len(mcp_bytes(lab, run["id"], 2, "response")) == step["capped"]["reply_bytes"]  # still saved as received


def test_the_call_budget_still_ends_a_loop(agents):
    lab, fake = agents
    fake.script = lambda body: reply(calls=[("list_runs", {})])
    _, [run] = start(lab, budget=3)
    assert run["ended"] == "call_budget" and len(run["calls"]) == 3 and len(run["mcp"]["exchanges"]) == 4
    assert [s["repeat"] for s in tool_steps(run)] == [False, True, True]


def test_stop_pressed_while_tool_calls_wait_sends_no_further_mcp_call(agents):
    lab, fake = agents

    def stopping(body):
        lab.client.delete("/api/agents/active")
        return reply(calls=[("get_run", {"run_id": r}) for r in ("run-a", "run-b")])
    fake.script = stopping
    active, [run] = start(lab, task_id="best-run")
    assert active["state"] == "stopped" and run["state"] == "stopped" and run["ended"] == "stopped"
    assert [e["method"] for e in run["mcp"]["exchanges"]] == ["tools/list"] and tool_steps(run) == []


def test_saved_mcp_bytes_are_checked_against_their_hash(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [run] = start(lab)
    path = lab.data_dir / "agents" / "runs" / run["id"] / "calls" / "002-mcp-response.json"
    path.write_bytes(path.read_bytes().replace(b"30900", b"30901"))
    damaged = lab.client.get(f"/api/agents/runs/{run['id']}/mcp/2/response")
    assert damaged.status_code == 409 and damaged.json()["error"]["code"] == "agents_damaged"
    assert lab.client.get(f"/api/agents/runs/{run['id']}/mcp/9/response").status_code == 404
    assert lab.client.get(f"/api/agents/runs/{run['id']}/mcp/1/other").status_code == 422


def test_replaying_a_saved_run_reads_files_and_calls_nothing(agents, monkeypatch):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [run] = start(lab)
    before = len(fake.requests)
    fail = lambda *a, **k: pytest.fail("the MCP handler was called during replay")  # noqa: E731
    monkeypatch.setattr(protocol, "handle", fail)
    monkeypatch.setattr(mcp_client, "handle", fail)
    monkeypatch.setattr(protocol, "call_tool", fail)
    for path in ("", "/calls/1/context", "/calls/2/context", "/calls/2/request", "/mcp/1/request", "/mcp/2/response"):
        assert lab.client.get(f"/api/agents/runs/{run['id']}{path}").status_code == 200, path
    assert lab.client.get("/api/agents").status_code == 200
    assert len(fake.requests) == before


def test_the_context_view_accounts_for_every_part_of_an_mcp_runs_request(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [run] = start(lab)
    view = lab.client.get(f"/api/agents/runs/{run['id']}/calls/2/context").json()
    sent = json.loads(lab.client.get(f"/api/agents/runs/{run['id']}/calls/2/request").content)
    kinds = [p["kind"] for p in view["parts"]]
    assert kinds.count("tool_definition") == len(sent["tools"]) == 4
    assert kinds.count("tool_result") == 1 and kinds.count("tool_call") == 1
    assert kinds.count("system") == 1 and kinds.count("question") == 1
    # Every message of the request is one part or more; nothing is left out of the account.
    assert {p["message"] for p in view["parts"] if p["message"] is not None} == set(range(len(sent["messages"])))
    result = next(p for p in view["parts"] if p["kind"] == "tool_result")
    assert result["text"] == tool_steps(run)[0]["content"] and result["tokens"] > 0
    assert view["counting"]["state"] == "counted" and view["messages"] == 4


# ---- this lab's records, behind the switch ----

def test_a_run_on_this_labs_records_is_marked_and_the_switch_turned_off_mid_run_is_a_protocol_error(agents, monkeypatch):
    lab, fake = agents
    switch(lab, monkeypatch, True)

    def off_after_listing(body):
        if len(fake.chats) == 1:
            lab_settings.update_settings(lab.data_dir, {"mcp_server": False})
            return reply(calls=[("list_datasets", {})])
        return reply("The server refused, so I cannot say.")
    fake.script = off_after_listing
    active, [run] = start(lab, source="lab")
    assert active["error"] is None and run["state"] == "complete" and run["ended"] == "answer"
    assert run["holds_lab_records"] is True and run["settings"]["source"] == "lab"
    assert run["mcp"]["server"]["name"] == "model-lab"
    [step] = tool_steps(run)
    assert step["verdict"] == "protocol_error" and mcp_client.SWITCHED_OFF in step["error"] and step["mcp"] == 2
    assert json.loads(fake.chats[1]["messages"][-1]["content"]) == {"ok": False, "error": step["error"]}
    assert run["mcp"]["exchanges"][1]["status"] == 403
    assert [(c["method"], c["outcome"]) for c in agents_tab_calls(lab)] == [("tools/list", "answered"), ("tools/call", "refused")]
    # An empty lab has no dataset named "Recipe cards": the task has no known answer here, and says so.
    assert run["check"]["passed"] is None and "Recipe cards" in run["check"]["reasons"][0]
    summary = lab.client.get("/api/agents").json()["runs"][0]
    assert summary["holds_lab_records"] is True and summary["source"] == "lab"
    preview = lab.client.get(f"/api/deletions/agent-run/{run['id']}").json()
    assert "MCP tool_loop on task one-dataset" in preview["items"][0]["name"]
    assert "holding what this lab's MCP server sent of your records" in preview["items"][0]["name"]
    assert preview["items"][0]["path"] == f"agents/runs/{run['id']}"


def test_a_lab_run_whose_listing_is_refused_ends_without_calling_the_model(agents, monkeypatch):
    lab, fake = agents
    # On when the run is started (the check the service makes), off by the time it lists the tools.
    monkeypatch.setattr(mcp_runs, "switch_on", lambda data_dir: True)
    switch(lab, monkeypatch, False)
    _, [run] = start(lab, source="lab")
    assert run.get("error") is None, run.get("error")
    assert run["ended"] == "mcp_unavailable" and mcp_client.SWITCHED_OFF in run["ended_detail"]
    assert fake.chats == [] and run["mcp"]["exchanges"][0]["status"] == 403


# ---- the tasks' checks come from the fixture ----

def test_the_task_checks_are_worked_out_from_the_practice_records_file():
    stored = json.loads(PRACTICE_FILE.read_text(encoding="utf-8"))
    by_name = {d["name"]: d for d in stored["datasets"]}
    garden = [r for r in stored["runs"] if r["dataset_id"] == by_name["Garden notes"]["id"]]
    final = {r["id"]: r["evaluations"][-1]["val_loss"] for r in garden}
    best = min(final, key=final.get)
    run_b = next(r for r in stored["runs"] if r["id"] == "run-b")["evaluations"]
    expected = {
        "one-dataset": ({"number": by_name["Recipe cards"]["train_chars"]}, [{"tool": "list_datasets", "arguments": {}}]),
        "best-run": ({"number": final[best], "text": [best]},
                     [{"tool": "list_datasets", "arguments": {}}, {"tool": "list_runs", "arguments": {}},
                      *({"tool": "get_run", "arguments": {"run_id": r["id"]}} for r in
                        sorted(garden, key=lambda r: r["created_at"], reverse=True))]),
        "loss-drop": ({"number": round(run_b[0]["val_loss"] - run_b[-1]["val_loss"], 6)},
                      [{"tool": "get_run", "arguments": {"run_id": "run-b"}}]),
    }
    worked = {t["id"]: (t["check"], t["needs_calls"]) for t in mcp_runs.tasks()}
    assert worked == expected
    # The design's table (2026-12-26 design, "Tasks"): the same answers.
    assert worked["one-dataset"][0] == {"number": 30900}
    assert worked["best-run"][0] == {"number": 2.31, "text": ["run-a"]}
    assert worked["loss-drop"][0] == {"number": 0.4}
    assert all(t["fewest_calls"].keys() == {"tool_loop", "code_mode"} for t in mcp_runs.tasks())


# ---- review (lab-lsz.7 phase 4): the cap on text sent to the model, the host's checks, routes, privacy ----

def _replying(monkeypatch, *, listed=None, text=None):
    """The real handler, except that `tools/list` lists only the tools named in ``listed``
    and `tools/call` answers ``text`` as a tool result; every request it sees is kept."""
    real, seen = protocol.handle, []

    def handler(method, headers, body, records):
        answer = real(method, headers, body, records)
        if headers.get("mcp-method") == "tools/list" and listed is not None:
            message = json.loads(answer.body)
            message["result"]["tools"] = [t for t in message["result"]["tools"] if t["name"] in listed]
            answer = protocol.Reply(answer.status, answer.headers, json.dumps(message).encode())
        elif headers.get("mcp-method") == "tools/call" and text is not None:
            message = {"jsonrpc": "2.0", "id": json.loads(body)["id"],
                       "result": {"content": [{"type": "text", "text": text}], "structuredContent": {"runs": []},
                                  "isError": False}}
            answer = protocol.Reply(200, {}, json.dumps(message).encode())
        seen.append((headers.get("mcp-method"), body, answer.body))
        return answer
    monkeypatch.setattr(mcp_client, "handle", handler)
    return seen


def test_a_long_tool_result_is_cut_for_the_model_and_the_cut_is_recorded(agents, monkeypatch):
    from modellab.agents.mcp_tools import MAX_RESULT_CHARS

    lab, fake = agents
    long = "y" * (MAX_RESULT_CHARS + 4_000)
    _replying(monkeypatch, text=long)
    fake.script = script([("list_runs", {})], "I read the start of it.")
    _, [run] = start(lab)
    [step] = tool_steps(run)
    assert step["verdict"] == "ran" and step["capped"] == {"text_chars": len(long), "sent_chars": MAX_RESULT_CHARS,
                                                           "limit": MAX_RESULT_CHARS}
    sent = fake.chats[1]["messages"][-1]["content"]
    assert sent == step["content"] and sent.startswith("y" * MAX_RESULT_CHARS) and "y" * (MAX_RESULT_CHARS + 1) not in sent
    assert sent.endswith(f"only the first 16,000 of this result's {len(long):,} characters; the rest was not sent.]")
    # The reply the server sent is still saved whole.
    assert long in json.loads(mcp_bytes(lab, run["id"], 2, "response"))["result"]["content"][0]["text"]
    assert lab.client.get("/api/agents/mcp").json()["limits"]["max_result_chars"] == MAX_RESULT_CHARS


def test_a_fifty_run_list_of_a_labs_records_is_sent_to_the_model_whole(tmp_path):
    from modellab.agents.mcp_tools import MAX_RESULT_CHARS
    from modellab.mcp_server.records import LabRecords
    from modellab.training.runs import RunStore

    store = RunStore(tmp_path)
    for i in range(60):
        run = store.create("gpt", {"dataset_id": "0123456789ab", "tokeniser_id": "abcdefabcdef", "steps": 5000})
        store.set_status(run.id, "finished")
    answer = protocol.call_tool("list_runs", {}, LabRecords(tmp_path))
    text = answer["content"][0]["text"]
    assert len(answer["structuredContent"]["runs"]) == 50
    assert len(text) < MAX_RESULT_CHARS, len(text)


def test_a_tool_the_server_did_not_list_in_this_run_is_refused_before_any_call(agents, monkeypatch):
    lab, fake = agents
    seen = _replying(monkeypatch, listed={"list_runs"})
    # get_run is a real tool of this server, listed in other runs, but not in this one's tools/list.
    fake.script = script([("get_run", {"run_id": "run-b"})], "I cannot read run-b.")
    _, [run] = start(lab, task_id="loss-drop")
    [step] = tool_steps(run)
    assert step["verdict"] == "unknown_tool" and step["mcp"] is None
    assert "The tools it listed are: list_runs." in step["error"]
    assert [m for m, _, _ in seen] == ["tools/list"] and run["mcp"]["tools"] == ["list_runs"]
    assert [t["function"]["name"] for t in fake.chats[0]["tools"]] == ["list_runs"]
    assert not run["check"]["passed"]


@pytest.mark.parametrize("kind, value, ok", [
    ("integer", 3, True), ("integer", "3", False), ("integer", 3.0, False), ("integer", True, False),
    ("number", 2.5, True), ("number", 2, True), ("number", "2.5", False), ("number", False, False),
    ("boolean", True, True), ("boolean", 1, False), ("string", "x", True), ("string", 1, False),
])
def test_argument_types_are_strict_with_no_conversion(kind, value, ok):
    tool = {"name": "t", "inputSchema": {"type": "object", "properties": {"a": {"type": kind}}, "required": ["a"]}}
    assert (check_arguments(tool, {"a": value}) is None) is ok


def test_the_mcp_bytes_route_checks_the_run_number_and_side_before_any_path(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [run] = start(lab)
    fake.script = lambda body: reply("84")
    _, [garden] = start_garden(lab)
    base = f"/api/agents/runs/{run['id']}/mcp"
    for path, status in [(f"{base}/0/request", 404), (f"{base}/-1/request", 404), (f"{base}/1000/request", 404),
                         (f"{base}/{10**30}/request", 404), (f"{base}/3/request", 404),
                         (f"{base}/1/..%2F..%2Frecord", 404), (f"{base}/1/record", 422), (f"{base}/x/request", 422),
                         ("/api/agents/runs/..%2F..%2Fsettings/mcp/1/request", 404),
                         (f"/api/agents/runs/{'0' * 32}/mcp/1/request", 404),
                         (f"/api/agents/runs/{garden['id']}/mcp/1/request", 404)]:
        assert lab.client.get(path).status_code == status, path
    assert lab.client.get(f"{base}/1/request").status_code == 200


def start_garden(lab):
    from test_agents import start as garden_start
    return garden_start(lab)


def test_a_run_on_this_labs_records_saves_only_what_the_allow_list_lets_out(agents, monkeypatch, tmp_path):
    from modellab.mcp_server.records import LabRecords
    from test_mcp_records import MARK, _marked_lab

    lab, fake = agents
    (tmp_path / "marked").mkdir()
    marked, run_ids, dataset_ids = _marked_lab(tmp_path / "marked")
    monkeypatch.setattr(mcp_client, "LabRecords", lambda data_dir: LabRecords(marked))
    monkeypatch.setattr(mcp_runs, "LabRecords", lambda data_dir: LabRecords(marked))
    switch(lab, monkeypatch, True)
    seen = _replying(monkeypatch)
    fake.script = script([("list_runs", {}), ("list_datasets", {})],
                         [("get_run", {"run_id": i}) for i in run_ids] + [("get_dataset", {"dataset_id": i}) for i in dataset_ids],
                         "That is all I found.")
    _, [run] = start(lab, source="lab")
    assert [s["verdict"] for s in tool_steps(run)] == ["ran"] * 6, [s.get("error") for s in tool_steps(run)]
    # The saved bytes are exactly those exchanged, in order.
    folder = lab.data_dir / "agents" / "runs" / run["id"]
    for n, (_, request, response) in enumerate(seen, start=1):
        assert (folder / "calls" / f"{n:03d}-mcp-request.json").read_bytes() == request
        assert (folder / "calls" / f"{n:03d}-mcp-response.json").read_bytes() == response
        assert hashlib.sha256(response).hexdigest() == run["mcp"]["exchanges"][n - 1]["response_sha256"]
    everything = b"".join(p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file())
    assert MARK.encode() not in everything and MARK.lower().encode() not in everything.lower()
    assert run["holds_lab_records"] is True
    # The deletion preview lists the run's folder with every file in it, and says what it holds.
    preview = lab.client.get(f"/api/deletions/agent-run/{run['id']}").json()
    assert "your records" in preview["items"][0]["name"]
    files = [p for p in folder.rglob("*") if p.is_file()]
    assert preview["files"] == len(files) and preview["bytes"] == sum(p.stat().st_size for p in files)


def test_the_context_view_of_an_mcp_run_agrees_with_ollamas_count(agents):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [run] = start(lab)
    view = lab.client.get(f"/api/agents/runs/{run['id']}/calls/2/context").json()
    sent = json.loads(lab.client.get(f"/api/agents/runs/{run['id']}/calls/2/request").content)
    definitions = [p for p in view["parts"] if p["kind"] == "tool_definition"]
    assert [d["text"] for d in definitions] == [json.dumps(t, ensure_ascii=False) for t in sent["tools"]] or \
        all(t["function"]["name"] in d["text"] for d, t in zip(definitions, sent["tools"], strict=True))
    assert view["reported"]["prompt_eval_count"] == 100
    assert view["tools_derived_tokens"] == 100 - view["lab_outside_tools"]


# ---- the lab server's call log (reconciling phases 2 and 4) ----

def agents_tab_calls(lab) -> list[dict]:
    """The lab MCP server's call log entries made by the Agents lab, oldest first."""
    return [c for c in reversed(lab.client.get("/api/mcp-server").json()["calls"]) if c["from"] == "agents tab"]


def test_the_call_log_lists_the_agents_labs_calls_to_this_labs_records_and_none_to_the_practice_records(agents, monkeypatch):
    lab, fake = agents
    fake.script = script([("list_datasets", {})], "30900")
    _, [practice] = start(lab)
    assert practice.get("error") is None, practice.get("error")
    assert lab.client.post("/api/agents/mcp/list", json={"source": "practice"}).status_code == 200
    assert agents_tab_calls(lab) == []  # calls to the practice records are not calls to the person's server
    switch(lab, monkeypatch, True)
    fake.script = script([("list_datasets", {})], "I found no such dataset.")
    _, [mine] = start(lab, source="lab")
    assert mine.get("error") is None, mine.get("error")
    entries = agents_tab_calls(lab)
    assert [(c["method"], c["tool"], c["outcome"], c["status"]) for c in entries] == [
        ("tools/list", None, "answered", 200), ("tools/call", "list_datasets", "answered", 200)]
    assert entries[1]["arguments"] == "{}" and all(type(c["ms"]) is int and c["bytes"] > 0 for c in entries)
    assert entries[1]["bytes"] == mine["mcp"]["exchanges"][1]["response_bytes"]
    assert lab.client.post("/api/agents/mcp/list", json={"source": "lab"}).status_code == 200
    assert [c["method"] for c in agents_tab_calls(lab)] == ["tools/list", "tools/call", "tools/list"]
