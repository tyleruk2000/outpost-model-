"""The web fixture for the agent patterns' flow (lab-e5i phase 3), made by the lab's own server code.

Every run in `web/src/features/agents/patternFixture.json` is made here through the real
routes, against the tests' scripted fake Ollama (`test_agents.FakeOllama`): the model's
replies are authored, so its token counts (100 read and 10 written on every call) are not a
real model's and no claim may be made from them. The loop, the host's verdicts, the tool
results, the plan check, the ends and the code's check are the code's own output. Times are
from the machine that made it.

`live` holds a tool-use loop read back through the routes while each of its model calls was
out, as the tab's poll sees it: the record is saved when a call is sent, so a call still out
is in it, "sent", before its reply.

Without `MODELLAB_WRITE_PATTERN_FIXTURE=1` the runs are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_PATTERN_FIXTURE=1 uv run --offline pytest tests/test_agents_pattern_fixture.py -q
"""

import json
import os
from pathlib import Path

from test_agents import agents, reply, start  # noqa: F401 - the fixture is used by name

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "patternFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_agents_pattern_fixture.py) through its real routes, "
         "against the tests' scripted fake Ollama: the model's replies were written by hand and its token counts "
         "(100 read and 10 written on every call) are not a real model's, so no claim about tokens may be made from "
         "them. The loop, the host's verdicts, the tool results, the plan check, the ends and the check are the "
         "code's own output. Times are from the machine that made it. Remake it with MODELLAB_WRITE_PATTERN_FIXTURE=1.")


def said(*replies):
    """The fake's replies in order, one per call."""
    left = iter(replies)
    return lambda body: next(left)


def _make(lab, fake) -> dict:
    get = lambda path: lab.client.get(path).json()  # noqa: E731
    out = {"about": ABOUT, "made_with": "scripted fake Ollama", "real_model": False}
    runs: dict[str, dict] = {}

    fake.script = said(reply("Greenhouses A and B have 84 plants."))
    _, [runs["fixed"]] = start(lab, pattern="fixed")
    # Two tools in one reply, then a refused one (no such tool), then the sum, then the answer.
    fake.script = said(reply(calls=[("lookup_note", {"key": "greenhouse-a"}), ("lookup_note", {"key": "greenhouse-b"})]),
                       reply(calls=[("run_shell", {"command": "ls"})]),
                       reply(calls=[("calculate", {"expression": "48 + 36"})]),
                       reply("Greenhouses A and B have 84 plants."))
    _, [runs["tool_loop"]] = start(lab, pattern="tool_loop")
    # ReAct: an action, a reply it cannot read, then the final answer.
    fake.script = said(reply('Thought: look up A\nAction: lookup_note\nAction Input: {"key": "greenhouse-a"}'),
                       reply("I think it is about 80."),
                       reply("Thought: done\nFinal Answer: 84 plants."))
    _, [runs["react"]] = start(lab, pattern="react")
    # Plan, then execute: a plan of two steps, each a short loop, then the writer.
    fake.script = said(reply(json.dumps({"steps": ["Look up greenhouse A", "Look up greenhouse B and add"]})),
                       reply(calls=[("lookup_note", {"key": "greenhouse-a"})]), reply("48 plants."),
                       reply(calls=[("lookup_note", {"key": "greenhouse-b"})]), reply("36 plants, 84 in all."),
                       reply("Greenhouses A and B have 84 plants."))
    _, [runs["plan_execute"]] = start(lab, pattern="plan_execute")
    # A plan that is not the JSON asked for ends the run at the plan check.
    fake.script = said(reply("First look things up, then add."))
    _, [runs["plan_invalid"]] = start(lab, pattern="plan_execute")
    # The loop that never answers: three requests a reply until the largest call budget runs out (too many steps to draw).
    fake.script = lambda body: reply(calls=[("lookup_note", {"key": "greenhouse-a"}), ("lookup_note", {"key": "greenhouse-b"}),
                                            ("calculate", {"expression": "48 + 36"})])
    _, [runs["budget"]] = start(lab, pattern="tool_loop", budget=12)

    # A tool-use loop read back while each of its calls was out: the poll's view of a running run.
    live: list[dict] = []
    replies = iter([reply(calls=[("lookup_note", {"key": "greenhouse-a"})]), reply(calls=[("lookup_note", {"key": "greenhouse-b"})]),
                    reply(calls=[("calculate", {"expression": "48 + 36"})]), reply("Greenhouses A and B have 84 plants.")])

    def watched(body):
        current = get("/api/agents/active")["active"]["current"]
        live.append(get(f"/api/agents/runs/{current}"))
        return next(replies)
    fake.script = watched
    _, [finished] = start(lab, pattern="tool_loop")
    live.append(finished)

    out["runs"] = runs
    out["live"] = live
    overview = get("/api/agents")
    out["overview"] = {k: overview[k] for k in ("patterns", "verdicts", "end_reasons", "limits")}
    return out


def _shape(record: dict) -> dict:
    """What the drift check compares: everything the flow draws, without times."""
    return {"pattern": record["pattern"], "state": record["state"], "ended": record["ended"],
            "check": None if record["check"] is None else record["check"]["passed"],
            "calls": [[c["n"], c["role"], c["state"]] for c in record["calls"]],
            "steps": [[s["kind"], s.get("call"), s.get("tool"), s.get("verdict"), s.get("valid")] for s in record["steps"]]}


def test_the_web_fixture_is_made_by_the_server_against_the_fake(agents):
    lab, fake = agents
    made = _make(lab, fake)
    runs = made["runs"]
    kinds = lambda name: [s["kind"] for s in runs[name]["steps"]]  # noqa: E731
    assert kinds("fixed") == ["tool", "tool", "tool", "model_call"] and runs["fixed"]["check"]["passed"]
    assert [s.get("verdict") for s in runs["tool_loop"]["steps"]] == [None, "ran", "ran", None, "unknown_tool", None, "ran", None]
    assert runs["tool_loop"]["check"]["passed"]
    assert kinds("react") == ["model_call", "tool", "model_call", "parse_error", "model_call"]
    assert kinds("plan_execute")[:2] == ["model_call", "plan"] and runs["plan_execute"]["ended"] == "answer"
    assert runs["plan_invalid"]["ended"] == "invalid_output" and kinds("plan_invalid") == ["model_call", "plan"]
    assert runs["budget"]["ended"] == "call_budget" and len(runs["budget"]["calls"]) == 12
    # The live reads: each made while a call was out, which the record already holds as sent, without its step.
    reads = made["live"][:-1]
    assert [len(r["calls"]) for r in reads] == [1, 2, 3, 4]
    assert all(r["state"] == "running" and r["calls"][-1]["state"] == "sent" and r["calls"][-1]["ended_ms"] is None for r in reads)
    assert all(not any(s["kind"] == "model_call" and s["call"] == r["calls"][-1]["n"] for s in r["steps"]) for r in reads)
    assert made["live"][-1]["state"] == "complete"
    if os.environ.get("MODELLAB_WRITE_PATTERN_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert set(saved) == set(made) and set(saved["runs"]) == set(runs)
    for name, record in runs.items():
        assert set(saved["runs"][name]) == set(record), name
        assert _shape(saved["runs"][name]) == _shape(record), name
    assert [_shape(r) for r in saved["live"]] == [_shape(r) for r in made["live"]]
    assert saved["overview"] == made["overview"]
