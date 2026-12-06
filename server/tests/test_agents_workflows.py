"""Agents lab workflows: chaining, routing, sections, votes, evaluator-optimiser and approval.

A scripted fake Ollama answers every call, so nothing here needs a daemon or the network.
An optional test at the end runs each workflow on the real local Ollama when
MODELLAB_TEST_REAL_OLLAMA=1.
"""

import json
import time

import pytest

from modellab.agents import workflows
from prerequisites import needs_local_ollama_qwen3
from test_agents import DIGEST, agents, reply  # noqa: F401 (agents is a fixture)


def run_workflow(lab, pattern, task_id, **over):
    body = {"kind": "workflow", "task_id": task_id, "pattern": pattern, "model": "qwen3:0.6b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse", **over}
    response = lab.client.post("/api/agents/runs", json=body)
    assert response.status_code == 202, response.text
    for _ in range(400):
        active = lab.client.get("/api/agents/active").json()["active"]
        if active["state"] not in ("running", "stopping"):
            return [lab.client.get(f"/api/agents/runs/{i}").json() for i in active["run_ids"]]
        time.sleep(0.02)
    raise AssertionError("the batch did not finish")


def system_of(body):
    return body["messages"][0]["content"]


def user_of(body):
    return body["messages"][1]["content"]


def stages(record):
    return {s["id"]: s for s in record["workflow"]["stages"]}


def test_overview_lists_workflows_tasks_and_routes_without_contacting_ollama(agents):
    lab, fake = agents
    overview = lab.client.get("/api/agents").json()
    assert list(overview["workflows"]) == ["single", "chain", "routing", "sections", "votes", "evaluator", "approval"]
    ids = [t["id"] for t in overview["workflow_tasks"]]
    assert "rota-trap" in ids and "record-water" in ids and "three-questions" in ids
    trap = next(t for t in overview["workflow_tasks"] if t["id"] == "rota-trap")
    assert trap["route"] == "garden_counts" and "routing" in trap["workflows"]
    assert set(overview["routes"]) == {"garden_counts", "seed_order", "rota"}
    assert fake.requests == []


def test_single_call_gets_the_facts_from_code_and_no_tools(agents):
    lab, fake = agents
    fake.script = lambda body: reply("Together they need 42 litres a day.")
    [record] = run_workflow(lab, "single", "water-needed")
    assert record["check"]["passed"] and record["ended"] == "answer"
    [chat] = fake.chats
    assert "tools" not in chat and "48 tomato plants" in user_of(chat) and "0.5 litres" in user_of(chat)
    # Retrieval is code: the tool steps are fixed, and the calculator is not used by the baseline.
    assert [s["tool"] for s in record["steps"] if s["kind"] == "tool"] == ["lookup_note"] * 3
    assert [s["id"] for s in record["workflow"]["stages"]] == ["facts", "answer"]
    assert stages(record)["answer"]["calls"] == [1]


def chain_script(numbers=None, expression="(48 + 36) * 0.5", sentence="They need 42 litres a day."):
    numbers = numbers or [{"name": "A", "value": 48}, {"name": "B", "value": 36}, {"name": "per plant", "value": 0.5}]

    def script(body):
        system = system_of(body)
        if system.startswith("List every number"):
            assert body["format"]["required"] == ["numbers"]
            return reply(json.dumps({"numbers": numbers}))
        if system.startswith("Write one arithmetic"):
            return reply(json.dumps({"expression": expression}))
        return reply(sentence)
    return script


def test_prompt_chain_passes_every_gate(agents):
    lab, fake = agents
    fake.script = chain_script()
    [record] = run_workflow(lab, "chain", "water-needed")
    assert record["check"]["passed"]
    got = stages(record)
    assert [got[g]["state"] for g in ("gate-1", "gate-2", "gate-3")] == ["done"] * 3
    assert got["gate-2"]["output"] == "(48 + 36) * 0.5 = 42"
    # Call 3 is given the calculator's result, not the model's arithmetic.
    assert "The worked-out result: 42" in user_of(fake.chats[2])


@pytest.mark.parametrize("script, stopped_at, why", [
    (chain_script(numbers=[{"name": "A", "value": 46}, {"name": "B", "value": 36}]), "gate-1", "46 is not in the facts"),
    (chain_script(expression="(48 + 36) * 2"), "gate-2", "uses 2, which call 1 did not list"),
    (chain_script(expression="48 +"), "gate-2", "not arithmetic"),
    (chain_script(sentence="They need about forty litres."), "gate-3", "does not contain 42"),
])
def test_a_gate_stops_the_chain_at_a_bad_intermediate_result(agents, script, stopped_at, why):
    lab, fake = agents
    fake.script = script
    [record] = run_workflow(lab, "chain", "water-needed")
    assert record["ended"] == "gate" and not record["check"]["passed"]
    assert stages(record)[stopped_at]["state"] == "failed" and why in stages(record)[stopped_at]["detail"]
    later = {"gate-1": "formula", "gate-2": "write", "gate-3": None}[stopped_at]
    assert later is None or later not in stages(record)


def test_breaking_step_one_on_purpose_is_caught_and_labelled(agents):
    lab, fake = agents
    fake.script = chain_script()
    [record] = run_workflow(lab, "chain", "water-needed", fault=True)
    assert record["ended"] == "gate" and "46 is not in the facts" in stages(record)["gate-1"]["detail"]
    assert "on purpose" in stages(record)["extract"]["altered"]
    assert record["settings"]["fault"] is True
    # Only workflows with an authored wrong output can be broken.
    assert lab.client.post("/api/agents/runs", json={"kind": "workflow", "task_id": "water-needed", "pattern": "single",
                                                     "model": "qwen3:0.6b", "digest": DIGEST, "repeats": 1, "num_ctx": 4096,
                                                     "budget": 6, "overflow": "refuse", "fault": True}).status_code == 422


def router(route, answer):
    def script(body):
        if system_of(body).startswith("Choose the one route"):
            assert body["format"]["properties"]["route"]["enum"] == ["garden_counts", "seed_order", "rota"]
            return reply(json.dumps({"route": route}))
        return reply(answer(body) if callable(answer) else answer)
    return script


def test_routing_sends_the_question_to_one_specialised_prompt(agents):
    lab, fake = agents
    fake.script = router("garden_counts", "Priya waters 48 plants in greenhouse A.")
    [record] = run_workflow(lab, "routing", "rota-trap")
    assert record["check"]["passed"] and record["workflow"]["route"] == {"chosen": "garden_counts", "expected": "garden_counts", "right": True}
    handler = fake.chats[1]
    assert system_of(handler).startswith("You answer questions about the garden's plants") and "48 tomato plants" in user_of(handler)
    assert [c["role"] for c in record["calls"]] == ["router", "route garden_counts"]


def test_a_misroute_is_counted_and_its_handler_never_sees_the_facts(agents):
    lab, fake = agents
    fake.script = router("rota", "The rota does not say how many plants Priya waters.")
    [record] = run_workflow(lab, "routing", "rota-trap")
    assert not record["check"]["passed"] and record["workflow"]["route"]["right"] is False
    assert "48" not in user_of(fake.chats[1])
    assert "a misroute" in stages(record)["classify"]["detail"]
    summary = lab.client.get("/api/agents").json()["runs"][0]
    assert summary["route_right"] is False and summary["kind"] == "workflow"


def test_an_unreadable_route_ends_the_run(agents):
    lab, fake = agents
    fake.script = router("weather", "unused")
    [record] = run_workflow(lab, "routing", "plants-total")
    assert record["ended"] == "invalid_output" and len(record["calls"]) == 1


def test_sections_are_sent_together_and_joined_by_code(agents):
    lab, fake = agents
    answers = {"plants": "84 plants.", "seed": "39 pounds.", "Tuesday": "Priya."}

    def script(body):
        time.sleep(0.05)
        return reply(next(a for k, a in answers.items() if k in user_of(body)))

    fake.script = script
    [record] = run_workflow(lab, "sections", "three-questions")
    assert record["check"]["passed"] and record["answer"] == "1. 84 plants.\n2. 39 pounds.\n3. Priya."
    assert {c["role"] for c in record["calls"]} == {"section 1", "section 2", "section 3"}
    # Each section sees only its own facts.
    seed = next(c for c in fake.chats if "seed" in user_of(c))
    assert "3.25" in user_of(seed) and "Priya" not in user_of(seed)
    # Sent together: every section call was sent before the first reply arrived.
    calls = record["calls"]
    assert max(c["started_ms"] for c in calls) < min(c["ended_ms"] for c in calls)
    assert [s["passed"] for s in record["workflow"]["sections"]] == [True, True, True]


def test_votes_send_different_seeds_and_take_the_majority(agents):
    lab, fake = agents
    said = iter(["12 * 3.25 = 39\nAnswer: 39", "12 * 3.25 = 36\nAnswer: 36", "Answer: 39", "Answer: 39", "Answer: 41"])
    fake.script = lambda body: reply(next(said))
    [record] = run_workflow(lab, "votes", "seed-cost", votes=5)
    assert sorted(c["options"]["seed"] for c in fake.chats) == [101, 102, 103, 104, 105]
    assert record["workflow"]["majority"] == {"value": 39, "count": 3, "of": 5}
    assert record["answer"] == "39 (3 of 5 votes)" and record["check"]["passed"]


def test_votes_without_a_majority_give_no_answer(agents):
    lab, fake = agents
    said = iter(["Answer: 39", "Answer: 36", "Answer: 40"])
    fake.script = lambda body: reply(next(said))
    [record] = run_workflow(lab, "votes", "seed-cost", votes=3)
    assert record["ended"] == "no_majority" and record["answer"] is None and not record["check"]["passed"]
    assert lab.client.post("/api/agents/runs", json={"kind": "workflow", "task_id": "seed-cost", "pattern": "votes",
                                                     "model": "qwen3:0.6b", "digest": DIGEST, "repeats": 1, "num_ctx": 4096,
                                                     "budget": 6, "overflow": "refuse", "votes": 4}).status_code == 422


def evaluator_script(drafts, verdicts):
    drafts, verdicts = iter(drafts), iter(verdicts)

    def script(body):
        if system_of(body).startswith("You are a strict reviewer"):
            approved, feedback = next(verdicts)
            return reply(json.dumps({"approved": approved, "feedback": feedback}))
        return reply(next(drafts))
    return script


def test_evaluator_loop_redrafts_with_feedback_until_approved(agents):
    lab, fake = agents
    fake.script = evaluator_script(["84 * 0.5 = 44\nAnswer: 44", "84 * 0.5 = 42\nAnswer: 42"],
                                   [(False, "84 * 0.5 is 42."), (True, "Right.")])
    [record] = run_workflow(lab, "evaluator", "water-needed", rounds=3)
    assert record["check"]["passed"] and record["answer"].endswith("Answer: 42")
    rounds = record["workflow"]["rounds"]
    assert [(r["approved"], r["code_passed"], r["agree"]) for r in rounds] == [(False, False, True), (True, True, True)]
    # The second draft is given the first and the reviewer's words.
    assert "84 * 0.5 is 42." in user_of(fake.chats[2])


def test_an_evaluator_that_approves_a_wrong_draft_is_caught_by_the_code(agents):
    lab, fake = agents
    fake.script = evaluator_script([], [(True, "Looks right.")])
    [record] = run_workflow(lab, "evaluator", "water-needed", fault=True)
    [only] = record["workflow"]["rounds"]
    assert only["approved"] is True and only["code_passed"] is False and only["agree"] is False
    assert stages(record)["draft-1"]["calls"] == [] and "no model call" in stages(record)["draft-1"]["altered"]
    assert not record["check"]["passed"]
    assert lab.client.get("/api/agents").json()["runs"][0]["false_approvals"] == 1


def test_evaluator_stops_after_its_rounds(agents):
    lab, fake = agents
    fake.script = evaluator_script(["Answer: 40", "Answer: 41"], [(False, "No."), (False, "Still no.")])
    [record] = run_workflow(lab, "evaluator", "water-needed", rounds=2)
    assert record["ended"] == "rounds" and record["answer"] == "Answer: 41" and len(record["calls"]) == 4


def test_approval_waits_survives_a_reread_and_writes_only_after_approval(agents):
    lab, fake = agents
    fake.script = lambda body: reply(json.dumps({"line": "Greenhouses A and B need 42 litres of water a day."}))
    [record] = run_workflow(lab, "approval", "record-water")
    assert record["state"] == "waiting" and record["approval"]["state"] == "waiting"
    assert record["approval"]["arguments"] == {"line": "Greenhouses A and B need 42 litres of water a day."}
    assert stages(record)["approve"]["state"] == "running"
    assert lab.client.get(f"/api/agents/runs/{record['id']}/note").json() == {"text": None}
    # A later read (a reload) finds the same waiting state; the summary says so.
    assert lab.client.get("/api/agents").json()["runs"][0]["approval"] == "waiting"
    decided = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": True}).json()
    assert decided["state"] == "complete" and decided["check"]["passed"] and decided["approval"]["state"] == "approved"
    assert lab.client.get(f"/api/agents/runs/{record['id']}/note").json() == {
        "text": "Greenhouses A and B need 42 litres of water a day.\n"}
    # Replay never runs the tool again.
    again = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": True})
    assert again.status_code == 409
    assert len(fake.chats) == 1


def test_rejecting_writes_nothing(agents):
    lab, fake = agents
    fake.script = lambda body: reply(json.dumps({"line": "42 litres a day."}))
    [record] = run_workflow(lab, "approval", "record-water")
    decided = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": False}).json()
    assert decided["ended"] == "rejected" and not decided["check"]["passed"]
    assert lab.client.get(f"/api/agents/runs/{record['id']}/note").json() == {"text": None}
    assert not any(s.get("tool") == "write_run_note" for s in decided["steps"])


def test_approval_gate_refuses_a_line_that_is_not_one_short_line(agents):
    lab, fake = agents
    fake.script = lambda body: reply(json.dumps({"line": "x" * 300}))
    [record] = run_workflow(lab, "approval", "record-water")
    assert record["ended"] == "gate" and "approval" not in record
    assert lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": True}).status_code == 409


def test_workflow_settings_and_tasks_are_checked(agents):
    lab, fake = agents
    def post(**over):
        body = {"kind": "workflow", "task_id": "water-needed", "pattern": "chain", "model": "qwen3:0.6b", "digest": DIGEST,
                "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse", **over}
        return lab.client.post("/api/agents/runs", json=body).status_code
    assert post(task_id="three-questions") == 422
    assert post(pattern="approval", task_id="record-water", repeats=2) == 422
    assert post(rounds=9) == 422
    assert post(pattern=None) == 422
    assert fake.chats == []


def test_a_budget_stop_marks_the_running_stage(agents):
    lab, fake = agents
    fake.script = evaluator_script(["Answer: 40"] * 5, [(False, "No.")] * 5)
    [record] = run_workflow(lab, "evaluator", "water-needed", rounds=4, budget=2)
    assert record["ended"] == "call_budget"
    assert stages(record)["draft-3"]["state"] == "failed"


def test_the_context_view_reads_a_workflow_call(agents):
    lab, fake = agents
    fake.script = chain_script()
    [record] = run_workflow(lab, "chain", "water-needed")
    view = lab.client.get(f"/api/agents/runs/{record['id']}/calls/1/context").json()
    assert view["call"]["role"] == "extract" and any(p["kind"] == "system" for p in view["parts"])


def test_right_reads_the_final_number_not_any_number():
    task = {"check": {"number": 84}}
    assert not workflows.right(task, "84 / 2 = 44. Answer: 44")
    assert workflows.right(task, "48 + 36 = 84\nAnswer: 84")
    assert workflows.last_number("no number") is None


@needs_local_ollama_qwen3
@pytest.mark.parametrize("pattern, task_id", [("single", "water-needed"), ("chain", "water-needed"), ("routing", "rota-trap"),
                                              ("sections", "three-questions"), ("votes", "seed-cost"),
                                              ("evaluator", "water-needed"), ("approval", "record-water")])
def test_real_ollama_workflows(lab, monkeypatch, pattern, task_id):
    """Opt-in: each workflow once on the real local Ollama. Asserts only the shape of what happened."""
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    model = next(m for m in lab.client.post("/api/agents/connect").json()["models"] if m["name"] == "qwen3:0.6b")
    [record] = run_workflow(lab, pattern, task_id, model="qwen3:0.6b", digest=model["digest"])
    assert record["calls"] and record["workflow"]["stages"]
    assert record["state"] == ("waiting" if pattern == "approval" and record["ended"] is None else "complete")
