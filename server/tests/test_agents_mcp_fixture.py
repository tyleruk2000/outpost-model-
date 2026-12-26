"""The web fixture for the MCP and code mode tab (lab-lsz.7 phase 6), made by the lab's own server code.

Every run in `web/src/features/agents/mcpFixture.json` is made here through the real
routes, against the tests' scripted fake Ollama (`test_agents.FakeOllama`): the model's
replies are authored, so its token counts (100 read and 10 written on every call) are
not a real model's and no claim may be made from them. Everything else is the lab's
code doing what it does: the MCP handler answering in process, the host's checks, the
programs run in the lab's interpreter in real child processes, the saved bytes, the
context views and the comparison.

Without `MODELLAB_WRITE_MCP_FIXTURE=1` the runs are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_MCP_FIXTURE=1 uv run --offline pytest tests/test_agents_mcp_fixture.py -q
"""

import json
import os
import time
from pathlib import Path

from modellab import settings as lab_settings
from modellab.agents import mcp_client
from modellab.mcp_server import protocol
from test_agents import agents, reply  # noqa: F401 - the fixture is used by name
from test_agents_code_mode import LOSS_DROP, ONE_DATASET, WORKED, fenced, says
from test_agents_mcp import script, start, switch

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "mcpFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_agents_mcp_fixture.py) through its real routes, "
         "against the tests' scripted fake Ollama: the model's replies were written by hand and its token counts "
         "(100 read and 10 written on every call) are not a real model's, so no claim about tokens may be made from "
         "them. The MCP exchanges, the host's checks, the programs run in the lab's interpreter in real child "
         "processes, the context views and the comparison are the code's own output. Times are from the machine that "
         "made it. Remake it with MODELLAB_WRITE_MCP_FIXTURE=1.")


def _make(lab, fake, monkeypatch) -> dict:
    get = lambda path: lab.client.get(path).json()  # noqa: E731
    out = {"about": ABOUT, "made_with": "scripted fake Ollama", "real_model": False}
    out["mcp_overview"] = get("/api/agents/mcp")
    out["compare_empty"] = get("/api/agents/mcp/compare")
    out["list"] = lab.client.post("/api/agents/mcp/list", json={"source": "practice"}).json()
    runs: dict[str, dict] = {}

    # The tool loop at its fewest on best-run: two rounds of tool requests, then the answer.
    fake.script = script([("list_datasets", {}), ("list_runs", {})],
                         [("get_run", {"run_id": r}) for r in ("run-a", "run-b", "run-c")],
                         "run-a has the lowest final validation loss, 2.31.")
    _, [runs["loop_best"]] = start(lab, task_id="best-run", pattern="tool_loop")
    # The design's worked example by code mode.
    fake.script = says(fenced(WORKED), "run-a, with 2.31.")
    _, [runs["code_best"]] = start(lab, task_id="best-run", pattern="code_mode")
    # A refused program, then a program that runs, then the answer: the same settings, so the same row.
    fake.script = says(fenced("import os\nprint(os.listdir('.'))"), fenced(WORKED), "run-a, with 2.31.")
    _, [runs["code_refused"]] = start(lab, task_id="best-run", pattern="code_mode")
    # Both methods in one batch on one-dataset.
    replies = iter([reply(calls=[("list_datasets", {})]), reply("The Recipe cards dataset holds 30900 training characters."),
                    reply(fenced(ONE_DATASET)), reply("It holds 30900 training characters.")])
    fake.script = lambda body: next(replies)
    _, both = start(lab, task_id="one-dataset", pattern="both")
    runs["both_loop"], runs["both_code"] = both
    # A first reply with no program.
    fake.script = says("The Recipe cards dataset holds 30900 training characters.")
    _, [runs["code_no_program"]] = start(lab, task_id="one-dataset", pattern="code_mode")
    # A program stopped at the step limit.
    fake.script = says(fenced("n = 0\nfor i in range(10 ** 12):\n    n += 1"), "I could not work it out.")
    _, [runs["code_limit"]] = start(lab, task_id="one-dataset", pattern="code_mode")
    # A tool execution error reaches the program as its failure.
    fake.script = says(fenced('print(get_run("run-z"))'), "There is no run-z.")
    _, [runs["code_error"]] = start(lab, task_id="loss-drop", pattern="code_mode")
    # A program that only defines a function and never calls it (lab-559): told so, then a program that runs.
    uncalled = "def main():\n" + "\n".join("    " + line for line in LOSS_DROP.splitlines())
    fake.script = says(fenced(uncalled), fenced(LOSS_DROP), "It fell by 0.4.")
    _, [runs["code_not_called"]] = start(lab, task_id="loss-drop", pattern="code_mode")
    # The tool loop: the host refuses wrong arguments before any call; the server reports an error; then the answer.
    fake.script = script([("get_run", {"run": "run-b"})], [("get_run", {"run_id": "run-z"})],
                         [("get_run", {"run_id": "run-b"})], "It fell by 0.4.")
    _, [runs["loop_refusals"]] = start(lab, task_id="loss-drop", pattern="tool_loop")
    # Stop pressed while a program waits on a tool call.
    real = protocol.handle

    def slow(method, headers, body, records):
        if headers.get("mcp-method") == "tools/call":
            lab.client.delete("/api/agents/active")
            time.sleep(0.3)
        return real(method, headers, body, records)
    monkeypatch.setattr(mcp_client, "handle", slow)
    fake.script = says(fenced(WORKED))
    _, [runs["code_stopped"]] = start(lab, task_id="best-run", pattern="code_mode")
    monkeypatch.setattr(mcp_client, "handle", real)
    # This lab's records: switched on to start, switched off after the listing; the call is refused.
    switch(lab, monkeypatch, True)
    out["mcp_overview_lab_on"] = get("/api/agents/mcp")

    def off_after_listing(body):
        if len(fake.chats) == chats_before + 1:
            lab_settings.update_settings(lab.data_dir, {"mcp_server": False})
            return reply(calls=[("list_datasets", {})])
        return reply("The server refused, so I cannot say.")
    chats_before = len(fake.chats)
    fake.script = off_after_listing
    _, [runs["lab_refused"]] = start(lab, task_id="one-dataset", pattern="tool_loop", source="lab")

    out["runs"] = runs
    out["mcp"] = {name: {str(e["n"]): {side: lab.client.get(f"/api/agents/runs/{r['id']}/mcp/{e['n']}/{side}").text
                                        for side in ("request", "response")}
                         for e in r["mcp"]["exchanges"]}
                  for name, r in runs.items()}
    out["contexts"] = {"loop_best_2": get(f"/api/agents/runs/{runs['loop_best']['id']}/calls/2/context"),
                       "code_refused_3": get(f"/api/agents/runs/{runs['code_refused']['id']}/calls/3/context")}
    out["compare"] = get("/api/agents/mcp/compare")
    out["summaries"] = get("/api/agents")["runs"]
    return out


def test_the_web_fixture_is_made_by_the_server_against_the_fake(agents, monkeypatch):
    lab, fake = agents
    made = _make(lab, fake, monkeypatch)
    runs = made["runs"]
    programs = lambda name: [s for s in runs[name]["steps"] if s["kind"] == "program"]  # noqa: E731
    assert runs["loop_best"]["check"]["passed"] and runs["code_best"]["check"]["passed"]
    assert [p["state"] for p in programs("code_refused")] == ["refused", "done"]
    assert [p["state"] for p in programs("code_no_program")] == ["no_program"]
    assert [p["state"] for p in programs("code_limit")] == ["limit"]
    assert [p["state"] for p in programs("code_error")] == ["error"]
    assert [p["state"] for p in programs("code_not_called")] == ["not_called", "done"]
    assert [p["state"] for p in programs("code_stopped")] == ["stopped"] and runs["code_stopped"]["state"] == "stopped"
    assert [s["verdict"] for s in runs["loop_refusals"]["steps"] if s["kind"] == "tool"] == [
        "bad_arguments", "server_error", "ran"]
    assert [s["verdict"] for s in runs["lab_refused"]["steps"] if s["kind"] == "tool"] == ["protocol_error"]
    # One row per task, method, model, source and settings; "lab" sorts before "practice"; the stopped run is left out.
    assert [(r["task_id"], r["method"], r["source"], r["runs"], r["left_out_total"]) for r in made["compare"]["rows"]] == [
        ("one-dataset", "tool_loop", "lab", 1, 0), ("one-dataset", "tool_loop", "practice", 1, 0),
        ("one-dataset", "code_mode", "practice", 3, 0), ("best-run", "tool_loop", "practice", 1, 0),
        ("best-run", "code_mode", "practice", 2, 1), ("loss-drop", "tool_loop", "practice", 1, 0),
        ("loss-drop", "code_mode", "practice", 2, 0)]
    if os.environ.get("MODELLAB_WRITE_MCP_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert set(saved) == set(made) and set(saved["runs"]) == set(runs)
    for name, record in runs.items():
        assert set(saved["runs"][name]) == set(record), name
        assert [s["kind"] for s in saved["runs"][name]["steps"]] == [s["kind"] for s in record["steps"]], name
    assert [(r["task_id"], r["method"], r["runs"]) for r in saved["compare"]["rows"]] == [
        (r["task_id"], r["method"], r["runs"]) for r in made["compare"]["rows"]]
    assert saved["compare"]["labels"] == made["compare"]["labels"] and saved["compare"]["caveat"] == made["compare"]["caveat"]
    assert saved["mcp_overview"] == made["mcp_overview"] and saved["list"] == made["list"]
