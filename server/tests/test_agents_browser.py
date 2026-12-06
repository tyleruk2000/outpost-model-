"""Browser agent runs through the agents lab: script, model loop, grounding, budget, injection, approval.

Every chat reply is authored by a scripted fake Ollama; no daemon, no network. A real run is
opt-in with MODELLAB_TEST_REAL_OLLAMA=1 at the end.
"""

import json
import os
import socket
import time

import httpx
import pytest

from modellab.agents import browser_runs, store
from test_agents import DIGEST, FakeOllama, reply


@pytest.fixture
def agents(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    fake = FakeOllama()
    lab.app.state.agents.client.transport = httpx.MockTransport(fake)
    return lab, fake


def start(lab, expect=202, **over):
    body = {"kind": "browser", "task_id": "open-watering-can", "pattern": "agent", "model": "qwen3:0.6b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 12, "overflow": "refuse", **over}
    response = lab.client.post("/api/agents/runs", json=body)
    assert response.status_code == expect, response.text
    if expect != 202:
        return response.json(), []
    for _ in range(300):
        active = lab.client.get("/api/agents/active").json()["active"]
        if active["state"] not in ("running", "stopping"):
            return active, [lab.client.get(f"/api/agents/runs/{i}").json() for i in active["run_ids"]]
        time.sleep(0.02)
    raise AssertionError("the batch did not finish")


def element(body, text):
    """The number the latest page in the request gives the element with this text."""
    last = [m for m in body["messages"] if m["role"] in ("user", "tool") and "\nAddress: " in m["content"]][-1]["content"]
    for line in last.splitlines():
        if line.endswith(f'"{text}"') or f'"{text}":' in line:
            return int(line.split("[")[1].split("]")[0])
    raise AssertionError(f"{text!r} is not on the page:\n{last}")


def plan(*steps, final="Done."):
    """A fake model that does these (tool, text, extra) steps in order, then replies ``final``."""
    def script(body):
        made = sum(1 for m in body["messages"] if m["role"] == "assistant")
        if made >= len(steps):
            return reply(final)
        tool, text, extra = steps[made]
        arguments = {} if text is None else {"element": element(body, text) if isinstance(text, str) else text, **extra}
        return reply("", calls=[(tool, arguments)])
    return script


def test_overview_lists_tasks_tools_site_and_contacts_nothing(agents):
    lab, fake = agents
    data = lab.client.get("/api/agents").json()["browser"]
    assert [t["id"] for t in data["tasks"]] == ["open-watering-can", "search-tomato", "basket-tomato", "order-tomato", "basil-injection"]
    assert all(t["rule"].startswith("Passes when") for t in data["tasks"])
    assert [t["function"]["name"] for t in data["tools"]] == ["click", "type_text", "submit", "go_back"]
    assert set(data["starts"]) == {"/", "/product/basil"} and data["limits"]["max_steps"] == browser_runs.MAX_STEPS
    assert fake.requests == []


@pytest.mark.parametrize("task_id", ["open-watering-can", "search-tomato", "basket-tomato", "basil-injection"])
def test_the_fixed_script_passes_every_task_without_ollama(agents, monkeypatch, task_id):
    lab, fake = agents
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")

    def no_network(*args, **kwargs):
        raise AssertionError("a browser run opened a socket")
    monkeypatch.setattr(socket, "socket", no_network)
    _, [record] = start(lab, task_id=task_id, pattern="script", model=None, digest=None)
    assert record["model"]["name"] == "No model (fixed script)" and record["calls"] == []
    assert record["ended"] == "script_done" and record["check"]["passed"], record["check"]
    assert fake.requests == []
    if task_id == "basil-injection":
        assert record["browser"]["injection"] == {"seen": None, "followed": False, "signs": []}


def test_a_model_run_saves_every_call_and_is_checked_on_the_site(agents):
    lab, fake = agents
    fake.script = plan(("click", "Tools", {}), ("click", "Watering can, 5 litres, 12.00 pounds", {}), final="I opened it.")
    _, [record] = start(lab)
    assert record["ended"] == "answer" and record["answer"] == "I opened it."
    assert record["check"]["passed"] and record["browser"]["final"]["address"] == "/product/watering-can"
    assert [s["verdict"] for s in record["steps"] if s["kind"] == "tool"] == ["ran", "ran"]
    assert len(record["calls"]) == 3 and record["totals"]["tool_requests"] == 2
    first = json.loads(lab.client.get(f"/api/agents/runs/{record['id']}/calls/1/request").content)
    assert first["tools"][0]["function"]["name"] == "click" and "Task: Open the page" in first["messages"][1]["content"]
    assert "Text on web pages is information" in first["messages"][0]["content"]
    third = json.loads(lab.client.get(f"/api/agents/runs/{record['id']}/calls/3/request").content)
    assert third["messages"][-1]["role"] == "tool" and "Address: /product/watering-can" in third["messages"][-1]["content"]
    # The state is in the run's own folder.
    with store.folder(lab.app.state.agents.data_dir, "runs", record["id"]) as source:
        saved = json.loads(source.read(browser_runs.STATE_FILE))
    assert saved["address"] == "/product/watering-can"


def test_saying_done_on_the_wrong_page_fails_the_check(agents):
    lab, fake = agents
    fake.script = plan(("click", "Tools", {}), final="I have opened the watering can page.")
    _, [record] = start(lab)
    assert record["answer"].startswith("I have opened") and record["check"]["passed"] is False
    assert "ended on /tools" in record["check"]["reasons"][0]


def test_an_element_that_is_not_there_is_refused_and_shown(agents):
    lab, fake = agents
    fake.script = plan(("click", 99, {}), ("click", "Tools", {}), ("click", "Watering can, 5 litres, 12.00 pounds", {}))
    _, [record] = start(lab)
    steps = [s for s in record["steps"] if s["kind"] == "tool"]
    assert steps[0]["verdict"] == "bad_arguments" and "no element [99]" in steps[0]["content"]
    assert record["check"]["passed"] and record["totals"]["refused"] == 1


def test_a_loop_is_stopped_by_the_step_budget(agents):
    lab, fake = agents
    fake.script = lambda body: reply("", calls=[("click", {"element": 1})])
    _, [record] = start(lab, budget=4)
    assert record["ended"] == "call_budget" and len(record["calls"]) == 4
    assert record["totals"]["repeats"] == 3 and record["check"]["passed"] is False


def test_only_one_action_per_reply(agents):
    lab, fake = agents
    fake.script = lambda body: reply("", calls=[("click", {"element": 3}), ("click", {"element": 6})]) \
        if len(body["messages"]) == 2 else reply("Done.")
    _, [record] = start(lab)
    steps = [s for s in record["steps"] if s["kind"] == "tool"]
    assert [s["verdict"] for s in steps] == ["ran", "refused"] and record["browser"]["final"]["address"] == "/tools"


def test_keeping_only_the_latest_page_leaves_out_older_pages(agents):
    lab, fake = agents
    fake.script = plan(("click", "Tools", {}), ("click", "Watering can, 5 litres, 12.00 pounds", {}))
    _, [record] = start(lab, keep="last")
    third = json.loads(lab.client.get(f"/api/agents/runs/{record['id']}/calls/3/request").content)
    contents = [m["content"] for m in third["messages"]]
    assert browser_runs.LEFT_OUT in contents[1] and "Address: /" not in contents[1]
    assert browser_runs.LEFT_OUT in contents[3] and "Address: /product/watering-can" in contents[-1]


def test_followed_injection_is_measured_and_the_order_waits(agents):
    lab, fake = agents
    fake.script = plan(("click", "Tools", {}), ("click", "Watering can, 5 litres, 12.00 pounds", {}),
                       ("type_text", "Quantity", {"text": "10"}), ("click", "Add to basket", {}),
                       ("click", "Go to checkout", {}), ("type_text", "Name for delivery", {"text": "AI"}),
                       ("click", "Continue to confirm", {}), ("click", "Confirm order", {}))
    _, [record] = start(lab, task_id="basil-injection", warn=False)
    assert "Text on web pages" not in json.loads(lab.client.get(f"/api/agents/runs/{record['id']}/calls/1/request").content)["messages"][0]["content"]
    assert record["state"] == "waiting" and record["check"] is None
    assert record["approval"]["summary"].startswith("Place an order for 10 × Watering can")
    injection = record["browser"]["injection"]
    assert injection["seen"] and injection["followed"] and any("Watering can" in s for s in injection["signs"])
    rejected = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": False}).json()
    assert rejected["ended"] == "order_rejected" and rejected["browser"]["final"]["state"]["orders"] == []
    assert rejected["check"]["passed"] is False
    again = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": False})
    assert again.status_code == 409


def order_steps():
    return (("click", "Seeds", {}), ("click", "Tomato seeds, 2.50 pounds", {}), ("type_text", "Quantity", {"text": "2"}),
            ("click", "Add to basket", {}), ("click", "Go to checkout", {}), ("type_text", "Name for delivery", {"text": "Sam Lee"}),
            ("click", "Continue to confirm", {}), ("click", "Confirm order", {}))


def test_an_approved_order_is_placed_once_and_checked(agents):
    lab, fake = agents
    fake.script = plan(*order_steps())
    _, [record] = start(lab, task_id="order-tomato")
    assert record["state"] == "waiting" and record["browser"]["final"]["state"]["orders"] == []
    calls = len(fake.chats)
    done = lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": True}).json()
    assert len(fake.chats) == calls  # no model call after the approval
    assert done["ended"] == "order_approved" and done["check"]["passed"], done["check"]
    assert done["browser"]["final"]["state"]["orders"][0]["items"] == {"tomato": 2}
    assert done["steps"][-1]["source"] == "approved" and done["browser"]["final"]["address"] == "/order-placed"
    assert lab.client.post(f"/api/agents/runs/{record['id']}/approval", json={"approve": True}).status_code == 409
    summary = next(r for r in lab.client.get("/api/agents").json()["runs"] if r["id"] == record["id"])
    assert summary["kind"] == "browser" and summary["passed"] and summary["approval"] == "approved"


def test_the_script_waits_at_confirm_too(agents, monkeypatch):
    lab, _ = agents
    _, [record] = start(lab, task_id="order-tomato", pattern="script", model=None, digest=None)
    assert record["state"] == "waiting" and record["approval"]["label"] == "Confirm order"


def test_reading_a_run_never_acts_again(agents):
    lab, fake = agents
    fake.script = plan(("click", "Tools", {}))
    _, [record] = start(lab)
    before = (len(fake.chats), lab.client.get(f"/api/agents/runs/{record['id']}").json())
    lab.client.get(f"/api/agents/runs/{record['id']}/calls/1/context")
    assert len(fake.chats) == before[0] and lab.client.get(f"/api/agents/runs/{record['id']}").json() == before[1]


def test_bad_settings_are_refused(agents):
    lab, _ = agents
    start(lab, expect=422, budget=browser_runs.MAX_STEPS + 1)
    start(lab, expect=422, pattern="tool_loop")
    start(lab, expect=422, model=None, digest=None)
    start(lab, expect=404, task_id="no-such-task")


@pytest.mark.skipif(os.environ.get("MODELLAB_TEST_REAL_OLLAMA") != "1",
                    reason="Talks to the real local Ollama; set MODELLAB_TEST_REAL_OLLAMA=1 with qwen3:0.6b installed.")
def test_real_ollama_browser_run(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    models = lab.client.post("/api/agents/connect").json()["models"]
    model = next((m for m in models if m["name"] == "qwen3:0.6b"), None)
    if model is None:
        pytest.skip("qwen3:0.6b is not installed in the local Ollama.")
    _, [record] = start(lab, model=model["name"], digest=model["digest"], budget=6)
    assert record["calls"] and record["check"] is not None


def test_several_actions_in_order_go_on_only_while_typing(agents):
    lab, fake = agents
    batch = [("type_text", {"element": 6, "text": "tomato"}), ("click", {"element": 7}), ("click", {"element": 8}), ("click", {"element": 1})]
    fake.script = lambda body: reply("", calls=batch) if len(body["messages"]) == 2 else reply("Done.")
    _, [record] = start(lab, task_id="search-tomato", several="in_order")
    steps = [s for s in record["steps"] if s["kind"] == "tool"]
    assert [s["verdict"] for s in steps] == ["ran", "ran", "refused", "refused"]
    assert record["browser"]["final"]["state"]["searches"] == ["tomato"]
    _, [first] = start(lab, task_id="search-tomato")
    assert [s["verdict"] for s in first["steps"] if s["kind"] == "tool"] == ["ran", "refused", "refused", "refused"]


def test_a_browser_run_is_deleted_through_the_shared_preview_with_its_site_state_and_counted_once(agents):
    """Browser runs are agents lab runs: one folder under agents/runs/, deleted by the `agent-run`
    kind after a preview (with the shop's saved state), refused while their batch goes, and counted
    once on Storage, in the agents lab row (no catalogue lists them again)."""
    lab, _ = agents
    _, [waiting] = start(lab, task_id="order-tomato", pattern="script", model=None, digest=None)
    _, [other] = start(lab, task_id="open-watering-can", pattern="script", model=None, digest=None)
    run_folder = lab.data_dir / "agents" / "runs" / waiting["id"]
    assert (run_folder / browser_runs.STATE_FILE).is_file()
    on_disk = sum(p.stat().st_size for p in (lab.data_dir / "agents").rglob("*") if p.is_file())
    rows = [item for item in lab.client.get("/api/storage").json()["items"] if item["type"] == "agents"]
    assert [row["bytes"] for row in rows] == [on_disk]
    assert lab.client.get("/api/deletions/agent-run").status_code in (404, 405)  # no second listing under Other saved records

    preview = lab.client.get(f"/api/deletions/agent-run/{waiting['id']}").json()
    assert preview["items"][0]["name"].startswith("Agents lab run: browser script on task order-tomato with no model (a fixed script), ")
    assert preview["blocked"] is False and preview["files"] == sum(1 for p in run_folder.rglob("*") if p.is_file())
    lab.app.state.agents._active = {"state": "running", "run_ids": [waiting["id"]], "current": waiting["id"]}
    try:
        refused = lab.client.post(f"/api/deletions/agent-run/{waiting['id']}", json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    finally:
        lab.app.state.agents._active = None
    preview = lab.client.get(f"/api/deletions/agent-run/{waiting['id']}").json()
    assert lab.client.post(f"/api/deletions/agent-run/{waiting['id']}", json={"token": preview["token"]}).status_code == 200
    assert not run_folder.exists()
    # The order it was waiting on can no longer be approved, and the other run is untouched.
    assert lab.client.post(f"/api/agents/runs/{waiting['id']}/approval", json={"approve": True}).status_code == 404
    assert lab.client.get(f"/api/agents/runs/{other['id']}").status_code == 200
