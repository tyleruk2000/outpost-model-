"""The web fixture for the Workflows tab's flow (lab-e5i phase 2), made by the lab's own server code.

Every run in `web/src/features/agents/workflowFixture.json` is made here through the real
routes, against the tests' scripted fake Ollama (`test_agents.FakeOllama`): the model's
replies are authored, so its token counts (100 read and 10 written on every call) are not a
real model's and no claim may be made from them. The stages, the gates, the route, the
votes, the rounds, the approval, the journal and the check are the code's own output. Times
are from the machine that made it.

The flow's plan (`workflowFlow.ts`, written in the web) is checked against these runs' stage
ids, so the plan cannot drift from `server/modellab/agents/workflows.py`. `live` holds a
chain read back through the routes while each of its calls was out, so the web can grow a
running flow one record at a time, as the tab's poll sees it.

Without `MODELLAB_WRITE_WORKFLOW_FIXTURE=1` the runs are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_WORKFLOW_FIXTURE=1 uv run --offline pytest tests/test_agents_workflow_fixture.py -q
"""

import json
import os
from pathlib import Path

from test_agents import agents, reply  # noqa: F401 - the fixture is used by name
from test_agents_workflows import chain_script, evaluator_script, router, run_workflow, system_of, user_of

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "workflowFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_agents_workflow_fixture.py) through its real routes, "
         "against the tests' scripted fake Ollama: the model's replies were written by hand and its token counts "
         "(100 read and 10 written on every call) are not a real model's, so no claim about tokens may be made from "
         "them. The stages, gates, route, votes, rounds, approval, journal and check are the code's own output. Times "
         "are from the machine that made it. Remake it with MODELLAB_WRITE_WORKFLOW_FIXTURE=1.")


def _make(lab, fake) -> dict:
    get = lambda path: lab.client.get(path).json()  # noqa: E731
    out = {"about": ABOUT, "made_with": "scripted fake Ollama", "real_model": False}
    runs: dict[str, dict] = {}

    fake.script = lambda body: reply("Together they need 42 litres a day.")
    [runs["single"]] = run_workflow(lab, "single", "water-needed")
    fake.script = chain_script()
    [runs["chain"]] = run_workflow(lab, "chain", "water-needed")
    [runs["chain_fault"]] = run_workflow(lab, "chain", "water-needed", fault=True)
    fake.script = router("garden_counts", "Priya waters 48 plants in greenhouse A.")
    [runs["routing"]] = run_workflow(lab, "routing", "rota-trap")
    fake.script = router("rota", "The rota does not say how many plants Priya waters.")
    [runs["routing_misroute"]] = run_workflow(lab, "routing", "rota-trap")
    answers = {"plants": "84 plants.", "seed": "39 pounds.", "Tuesday": "Priya."}
    fake.script = lambda body: reply(next(a for k, a in answers.items() if k in user_of(body)))
    [runs["sections"]] = run_workflow(lab, "sections", "three-questions")
    said = iter(["12 * 3.25 = 39\nAnswer: 39", "12 * 3.25 = 36\nAnswer: 36", "Answer: 39", "Answer: 39", "Answer: 41"])
    fake.script = lambda body: reply(next(said))
    [runs["votes"]] = run_workflow(lab, "votes", "seed-cost", votes=5)
    said = iter(["Answer: 39", "Answer: 36", "Answer: 40"])
    fake.script = lambda body: reply(next(said))
    [runs["votes_no_majority"]] = run_workflow(lab, "votes", "seed-cost", votes=3)
    fake.script = evaluator_script(["84 * 0.5 = 42\nAnswer: 42"], [(False, "84 * 0.5 is 42, not 44."), (True, "Right.")])
    [runs["evaluator"]] = run_workflow(lab, "evaluator", "water-needed", rounds=3, fault=True)
    fake.script = evaluator_script(["Answer: 40", "Answer: 41"], [(False, "No."), (False, "Still no.")])
    [runs["evaluator_rounds"]] = run_workflow(lab, "evaluator", "water-needed", rounds=2)
    fake.script = lambda body: reply(json.dumps({"line": "Greenhouses A and B need 42 litres of water a day."}))
    [runs["approval_waiting"]] = run_workflow(lab, "approval", "record-water")
    [waiting] = run_workflow(lab, "approval", "record-water")
    runs["approval_approved"] = lab.client.post(f"/api/agents/runs/{waiting['id']}/approval", json={"approve": True}).json()
    [waiting] = run_workflow(lab, "approval", "record-water")
    runs["approval_rejected"] = lab.client.post(f"/api/agents/runs/{waiting['id']}/approval", json={"approve": False}).json()
    fake.script = chain_script()
    [runs["durable"]] = run_workflow(lab, "durable", "water-needed")

    # A chain read back while each call was out: the poll's view of a running run.
    live: list[dict] = []
    answer = chain_script()

    def watched(body):
        current = get("/api/agents/active")["active"]["current"]
        live.append(get(f"/api/agents/runs/{current}"))
        return answer(body)
    fake.script = watched
    [finished] = run_workflow(lab, "chain", "water-needed")
    live.append(finished)

    out["runs"] = runs
    out["live"] = live
    overview = get("/api/agents")
    out["overview"] = {k: overview[k] for k in ("workflows", "routes", "limits", "end_reasons")}
    return out


def _shape(record: dict) -> dict:
    """What the drift check compares: everything the flow draws, without times."""
    flow = record["workflow"]
    return {"pattern": record["pattern"], "state": record["state"], "ended": record["ended"],
            "check": None if record["check"] is None else record["check"]["passed"],
            "stages": [[s["id"], s["label"], s["kind"], s["state"], len(s["calls"]), s.get("source"), bool(s.get("altered"))]
                       for s in flow["stages"]],
            "route": flow.get("route"), "votes": len(flow.get("votes") or []), "rounds": len(flow.get("rounds") or []),
            "calls": len(record["calls"])}


def test_the_web_fixture_is_made_by_the_server_against_the_fake(agents):
    lab, fake = agents
    made = _make(lab, fake)
    runs = made["runs"]
    ids = lambda name: [s["id"] for s in runs[name]["workflow"]["stages"]]  # noqa: E731
    # Every step of each workflow is reached in one run, so the plan's ids can be checked against them.
    assert ids("single") == ["facts", "answer"]
    assert ids("chain") == ["facts", "extract", "gate-1", "formula", "gate-2", "write", "gate-3"]
    assert ids("chain_fault")[-1] == "gate-1" and runs["chain_fault"]["ended"] == "gate"
    assert ids("routing") == ["classify", "route-garden_counts"] and runs["routing_misroute"]["workflow"]["route"]["right"] is False
    assert ids("sections") == ["section-1", "section-2", "section-3", "join"]
    assert ids("votes") == ["facts", "vote-1", "vote-2", "vote-3", "vote-4", "vote-5", "tally"]
    assert runs["votes_no_majority"]["ended"] == "no_majority"
    assert ids("evaluator") == ["facts", "draft-1", "review-1", "draft-2", "review-2"] and runs["evaluator"]["check"]["passed"]
    assert ids("evaluator_rounds")[-1] == "review-2" and runs["evaluator_rounds"]["ended"] == "rounds"
    assert runs["approval_waiting"]["state"] == "waiting" and ids("approval_waiting")[-1] == "approve"
    assert ids("approval_approved") == ["facts", "line", "gate", "approve", "write"]
    assert runs["approval_rejected"]["ended"] == "rejected"
    assert ids("durable") == [*ids("chain"), "note"]
    # The live reads: one while each call was out, each with that call's stage running, then the finished run.
    assert [r["state"] for r in made["live"]] == ["running"] * 3 + ["complete"]
    assert [r["workflow"]["stages"][-1]["id"] for r in made["live"][:3]] == ["extract", "formula", "write"]
    assert all(r["workflow"]["stages"][-1]["state"] == "running" for r in made["live"][:3])
    assert system_of(fake.chats[-1]).startswith("Answer the question")
    if os.environ.get("MODELLAB_WRITE_WORKFLOW_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert set(saved) == set(made) and set(saved["runs"]) == set(runs)
    for name, record in runs.items():
        assert set(saved["runs"][name]) == set(record), name
        assert _shape(saved["runs"][name]) == _shape(record), name
    assert [_shape(r) for r in saved["live"]] == [_shape(r) for r in made["live"]]
    assert saved["overview"] == made["overview"]
