"""The web fixture for the MCP tab's pair of flows (lab-e5i phase 4), made by the lab's own server code.

`web/src/features/agents/mcpFlowFixture.json` holds two batches of both methods, each made
through the real routes against the tests' scripted fake Ollama (`test_agents.FakeOllama`):
the model's replies are authored, so its token counts (100 read and 10 written on every call)
are not a real model's and no claim may be made from them. The MCP exchanges, the host's
checks, the programs run in the lab's interpreter, the ends and the checks are the code's own.
Times are from the machine that made it.

- `both`: best-run by tool calls (two rounds of tools, then the answer), then by code mode (one
  program, then the answer), the same seed in one batch. `live` holds that batch read back
  through the routes while each of its model calls was out, as the tab's poll sees it (the
  record is saved when a call is sent), each read with the batch's `active` at that moment.
- `refusals`: loss-drop by tool calls (the host refuses wrong arguments, then a call runs),
  then by code mode (a refused program, then one that runs).
- `summaries`: the saved runs as `GET /api/agents` lists them, from which the tab finds a run's
  partner by the other method.

Without `MODELLAB_WRITE_MCP_FLOW_FIXTURE=1` the batches are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_MCP_FLOW_FIXTURE=1 uv run --offline pytest tests/test_agents_mcp_flow_fixture.py -q
"""

import json
import os
from pathlib import Path

from test_agents import agents, reply  # noqa: F401 - the fixture is used by name
from test_agents_code_mode import LOSS_DROP, WORKED, fenced
from test_agents_mcp import start

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "mcpFlowFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_agents_mcp_flow_fixture.py) through its real routes, "
         "against the tests' scripted fake Ollama: the model's replies were written by hand and its token counts "
         "(100 read and 10 written on every call) are not a real model's, so no claim about tokens may be made from "
         "them. The MCP exchanges, the host's checks, the programs run in the lab's interpreter, the ends and the "
         "checks are the code's own output. Times are from the machine that made it. "
         "Remake it with MODELLAB_WRITE_MCP_FLOW_FIXTURE=1.")


def _make(lab, fake) -> dict:
    get = lambda path: lab.client.get(path).json()  # noqa: E731
    out = {"about": ABOUT, "made_with": "scripted fake Ollama", "real_model": False}

    # Both methods on best-run, read back while each model call was out.
    live: list[dict] = []
    replies = iter([reply(calls=[("list_datasets", {}), ("list_runs", {})]),
                    reply(calls=[("get_run", {"run_id": r}) for r in ("run-a", "run-b", "run-c")]),
                    reply("run-a has the lowest final validation loss, 2.31."),
                    reply(fenced(WORKED)), reply("run-a, with 2.31.")])

    def watched(body):
        active = get("/api/agents/active")["active"]
        live.append({"active": active, "record": get(f"/api/agents/runs/{active['current']}")})
        return next(replies)
    fake.script = watched
    _, both = start(lab, task_id="best-run", pattern="both")

    # Both methods on loss-drop, each refused once before it got there.
    replies2 = iter([reply(calls=[("get_run", {"run": "run-b"})]), reply(calls=[("get_run", {"run_id": "run-b"})]),
                     reply("It fell by 0.4."),
                     reply(fenced("import os\nprint(os.listdir('.'))")), reply(fenced(LOSS_DROP)), reply("It fell by 0.4.")])
    fake.script = lambda body: next(replies2)
    _, refusals = start(lab, task_id="loss-drop", pattern="both")

    out["both"] = dict(zip(("tool_loop", "code_mode"), both))
    out["refusals"] = dict(zip(("tool_loop", "code_mode"), refusals))
    out["live"] = live
    out["summaries"] = get("/api/agents")["runs"]
    out["methods"] = get("/api/agents/mcp")["methods"]
    return out


def _shape(record: dict) -> dict:
    """What the drift check compares: everything the flows draw, without times or ids."""
    return {"pattern": record["pattern"], "state": record["state"], "ended": record["ended"], "task": record["task"]["id"],
            "seed": record["settings"]["seed"], "check": None if record["check"] is None else record["check"]["passed"],
            "calls": [[c["n"], c["state"]] for c in record["calls"]],
            "steps": [[s["kind"], s.get("call"), s.get("tool"), s.get("verdict"), s.get("state"), s.get("source"), s.get("round")]
                      for s in record["steps"]],
            "exchanges": [[e["n"], e["method"], e["tool"], e["status"]] for e in (record.get("mcp") or {}).get("exchanges", [])]}


def test_the_mcp_flow_fixture_is_made_by_the_server_against_the_fake(agents):
    lab, fake = agents
    made = _make(lab, fake)
    # No machine's folder in what is saved in the repository.
    text = json.dumps(made)
    assert str(lab.data_dir) not in text and "/private/" not in text and "/Users/" not in text and "/home/" not in text
    both, refusals = made["both"], made["refusals"]
    assert [r["pattern"] for r in both.values()] == ["tool_loop", "code_mode"]
    assert both["tool_loop"]["group"] == both["code_mode"]["group"]
    assert both["tool_loop"]["settings"] == both["code_mode"]["settings"]
    assert all(r["check"]["passed"] for r in both.values())
    assert [len(r["calls"]) for r in both.values()] == [3, 2]
    assert [r["totals"]["mcp_calls"] for r in both.values()] == [5, 5]
    assert [s["verdict"] for s in refusals["tool_loop"]["steps"] if s["kind"] == "tool"] == ["bad_arguments", "ran"]
    assert [s["state"] for s in refusals["code_mode"]["steps"] if s["kind"] == "program"] == ["refused", "done"]
    # The live reads: one while each of the five calls was out, the call already saved as sent, without its step.
    assert [(r["record"]["pattern"], len(r["record"]["calls"])) for r in made["live"]] == [
        ("tool_loop", 1), ("tool_loop", 2), ("tool_loop", 3), ("code_mode", 1), ("code_mode", 2)]
    for read in made["live"]:
        record, active = read["record"], read["active"]
        assert record["state"] == "running" and record["calls"][-1]["state"] == "sent"
        assert not any(s["kind"] == "model_call" and s["call"] == record["calls"][-1]["n"] for s in record["steps"])
        assert active["kind"] == "mcp" and active["current"] == record["id"] and active["group"] == record["group"]
    if os.environ.get("MODELLAB_WRITE_MCP_FLOW_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert set(saved) == set(made)
    for batch in ("both", "refusals"):
        for method, record in made[batch].items():
            assert set(saved[batch][method]) == set(record), (batch, method)
            assert _shape(saved[batch][method]) == _shape(record), (batch, method)
    assert [_shape(r["record"]) for r in saved["live"]] == [_shape(r["record"]) for r in made["live"]]
    assert [sorted(r["active"]) for r in saved["live"]] == [sorted(r["active"]) for r in made["live"]]
    assert [(s["task_id"], s["method"], s["state"]) for s in saved["summaries"]] == [
        (s["task_id"], s["method"], s["state"]) for s in made["summaries"]]
    assert saved["methods"] == made["methods"]
