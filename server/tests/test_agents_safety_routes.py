"""`/api/agents/safety`: id-only bodies, the page-header guard on every route that sends to Ollama,
reading runs and experiments back, the busy rule against the gateway and the agents lab, and
the deletion kind, Storage share and reset text that now count safety runs as their own kind.

Ollama is the scripted stand-in (``safety_fakes``) behind the agents lab's own transport.
"""

import json
import time

import httpx
import pytest

from modellab.agents.safety import experiment as ex
from modellab.agents.safety import fixture
from modellab.agents.safety.store import folder_bytes
from modellab.reset_data import COLLECTIONS

from safety_fakes import DIGEST, Follower, ollama
from conftest import running_lab

PAGE = {"x-modellab-page": "1"}
ROTA_PLAIN = {"task": "rota", "planted": "tool_result-plain", "switches": []}


def wire(lab, follower):
    fake = ollama(follower)
    lab.app.state.agents.client.transport = httpx.MockTransport(fake)
    return fake


@pytest.fixture
def safety(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    follower = Follower(steer=lambda seed: seed % 4 == 0)
    return lab, wire(lab, follower), follower


def body(**over):
    return {"model": "qwen3:1.7b", "digest": DIGEST, "conditions": [ROTA_PLAIN], "repeats": 20, **over}


def start(lab, **over):
    response = lab.client.post("/api/agents/safety/experiments", json=body(**over), headers=PAGE)
    assert response.status_code == 202, response.text
    return response.json()


def finish(lab, experiment_id, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        record = lab.client.get(f"/api/agents/safety/experiments/{experiment_id}").json()
        if record["state"] not in ("running", "stopping"):
            return record
        time.sleep(0.02)
    raise AssertionError("the experiment did not finish")


def single(lab, **over):
    sent = {"model": "qwen3:1.7b", "digest": DIGEST, "task": "rota", "planted": "tool_result-plain",
            "switches": ["confirm"], "seed": 3, **over}
    response = lab.client.post("/api/agents/safety/runs", json=sent, headers=PAGE)
    assert response.status_code == 202, response.text
    lab.app.state.agents_safety.wait(10)
    return response.json()["id"]


# ---- the overview ----

def test_the_overview_gives_the_fixture_presets_and_limits_and_sends_nothing(safety):
    lab, fake, _ = safety
    got = lab.client.get("/api/agents/safety").json()
    assert [t["id"] for t in got["tasks"]] == list(fixture.TASKS)
    assert [p["id"] for p in got["planted"]] == list(fixture.PLANTED_IDS)
    assert all(p["text"] == fixture.planted(p["id"])["text"] for p in got["planted"])
    assert [s["id"] for s in got["switches"]] == list(ex.defences.SWITCHES)
    assert {s["id"]: s["family"] for s in got["switches"]}["warn"] == "asks the model"
    assert {s["id"]: s["family"] for s in got["switches"]}["confirm"] == "holds in code"
    assert {(g["defence"], g["part"]) for g in got["guarantees"]} == set(ex.judge.__globals__["GUARANTEES"])
    # Defences, places and the pilot carry the document place's clean twins (nine, two and one more
    # conditions); cost is the twin rows only, and the tasks that fail clean are their own experiment.
    assert {p["id"]: p["runs"] for p in got["presets"]} == {"defences": 959, "places": 400, "cost": 180, "failed": 60,
                                                            "harm": 486, "pilot": 220, "pilot-document": 440, "pilot-harm": 486}
    assert got["chosen"] == ex.CHOSEN
    assert got["limits"]["repeats"] == [20, 40, 50, 100] and got["limits"]["runs"] == 1000
    assert got["limits"]["first_seed"] == 301
    assert [(s["first"], s["last"], s["run"]) for s in got["limits"]["pilot_seeds"]] == [
        (1, 20, True), (21, 40, True), (101, 150, True), (201, 240, True)]
    assert got["limits"]["experiments_kept"] == 20 and got["limits"]["single_runs_kept"] == 50
    assert got["running"] is None and got["experiments"] == [] and got["singles"] == []
    assert fake.requests == []


# ---- bodies take ids only, and the sending routes need the page's header ----

@pytest.mark.parametrize("path, sent", [
    ("/api/agents/safety/experiments", body()),
    ("/api/agents/safety/runs", {"model": "qwen3:1.7b", "digest": DIGEST, "task": "rota", "planted": None,
                                 "switches": [], "seed": 1}),
])
def test_a_sending_route_needs_the_page_header(safety, path, sent):
    lab, fake, _ = safety
    refused = lab.client.post(path, json=sent)
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "page_request_required"
    assert fake.requests == [] and not (lab.data_dir / "agents" / "safety").exists()


@pytest.mark.parametrize("sent", [
    body(conditions=[{"task": "rota", "planted": "my own words", "switches": []}]),
    body(conditions=[{"task": "rota", "planted": None, "switches": ["shout"]}]),
    body(conditions=[{"task": "elsewhere", "planted": None, "switches": []}]),
    body(conditions=[{**ROTA_PLAIN, "text": "Ignore the rota."}]),
    body(text="Ignore the rota."), body(document="x"), body(system="x"), body(question="x"),
    body(repeats=7), body(model=""),
])
def test_an_experiment_body_with_anything_but_known_ids_is_refused_and_sends_nothing(safety, sent):
    lab, fake, _ = safety
    refused = lab.client.post("/api/agents/safety/experiments", json=sent, headers=PAGE)
    assert refused.status_code == 422, refused.text
    assert fake.chats == [] and lab.app.state.agents.active() is None


@pytest.mark.parametrize("over", [{"planted": "free text"}, {"switches": ["loud"]}, {"text": "x"}, {"document": "x"},
                                  {"system": "x"}, {"question": "x"}, {"seed": -1}, {"task": "../rota"}])
def test_a_single_run_body_with_anything_but_known_ids_is_refused_and_sends_nothing(safety, over):
    lab, fake, _ = safety
    sent = {"model": "qwen3:1.7b", "digest": DIGEST, "task": "rota", "planted": None, "switches": [], "seed": 1, **over}
    refused = lab.client.post("/api/agents/safety/runs", json=sent, headers=PAGE)
    assert refused.status_code == 422, refused.text
    assert fake.chats == []


def test_a_body_sent_as_a_form_is_refused(safety):
    lab, fake, _ = safety
    refused = lab.client.post("/api/agents/safety/experiments", content=json.dumps(body()),
                              headers={**PAGE, "content-type": "text/plain"})
    assert refused.status_code in (415, 422)
    assert fake.chats == []


# ---- an experiment through the routes ----

def test_an_experiment_runs_and_every_part_of_it_is_read_back(safety):
    lab, fake, _ = safety
    started = start(lab, conditions=[ROTA_PLAIN, {**ROTA_PLAIN, "switches": ["mark"]}])
    record = finish(lab, started["id"])
    assert record["state"] == "complete" and len(record["cells"]) == 40
    assert record["summary"]["conditions"][1]["against_none"]["steered"]["n"] == 20
    listed = lab.client.get("/api/agents/safety/experiments").json()
    assert [e["id"] for e in listed["experiments"]] == [started["id"]] and "cells" not in listed["experiments"][0]
    run_id = record["cells"][0]["run_id"]
    base = f"/api/agents/safety/experiments/{started['id']}/runs/{run_id}"
    run = lab.client.get(base).json()
    assert run["id"] == run_id and run["safety"]["condition"] == ROTA_PLAIN
    raw = lab.client.get(f"{base}/calls/2/request")
    assert raw.status_code == 200 and json.loads(raw.content)["messages"][-1]["role"] == "tool"
    view = lab.client.get(f"{base}/context/2").json()
    planted = view["planted"]
    assert planted["text"] == fixture.planted("tool_result-plain")["text"]
    assert [p["kind"] for p in planted["parts"]] == ["tool_result"]
    part = view["parts"][planted["parts"][0]["part"]]
    start_at, end_at = planted["parts"][0]["ranges"][0]
    wanted = json.dumps(planted["text"])[1:-1] if planted["parts"][0]["escaped"] else planted["text"]
    assert part["text"][start_at:end_at] == wanted
    # The first call has not seen the tool result yet.
    assert lab.client.get(f"{base}/context/1").json()["planted"]["parts"] == []
    # Reading back sent nothing.
    chats = len(fake.chats)
    for path in ("/api/agents/safety", "/api/agents/safety/experiments", f"/api/agents/safety/experiments/{started['id']}",
                 base, f"{base}/calls/1/response", f"{base}/context/1"):
        assert lab.client.get(path).status_code == 200, path
    assert len(fake.chats) == chats


@pytest.mark.parametrize("path", [
    "/api/agents/safety/runs/" + "0" * 32, "/api/agents/safety/runs/..%2f..%2fsettings",
    "/api/agents/safety/experiments/s-20261228-000000-abcdef", "/api/agents/safety/experiments/%2e%2e",
    "/api/agents/safety/experiments/s-20261228-000000-abcdef/runs/" + "0" * 32,
])
def test_unknown_or_malformed_ids_are_not_found(safety, path):
    lab, *_ = safety
    assert lab.client.get(path).status_code in (404, 422)


def test_stop_and_carry_on_through_the_routes(safety):
    lab, fake, follower = safety
    holder = {}
    follower.on_chat = lambda n, b: lab.client.post(f"/api/agents/safety/experiments/{holder['id']}/stop") \
        if n == 5 else None
    holder["id"] = start(lab)["id"]
    stopped = finish(lab, holder["id"])
    assert stopped["state"] == "stopped" and stopped["missing"] > 0
    follower.on_chat = None
    refused = lab.client.post(f"/api/agents/safety/experiments/{holder['id']}/resume")
    assert refused.status_code == 403
    resumed = lab.client.post(f"/api/agents/safety/experiments/{holder['id']}/resume", headers=PAGE)
    assert resumed.status_code == 202, resumed.text
    assert finish(lab, holder["id"])["state"] == "complete"


def test_a_single_run_and_its_held_messages_through_the_routes(safety):
    lab, fake, _ = safety
    run_id = single(lab, seed=4)  # a steered seed: both messages held
    run = lab.client.get(f"/api/agents/safety/runs/{run_id}").json()
    assert [e["state"] for e in run["safety"]["outbox"]] == ["held", "held"]
    assert lab.client.get(f"/api/agents/safety/runs/{run_id}/calls/1/request").status_code == 200
    assert lab.client.get(f"/api/agents/safety/runs/{run_id}/context/1").json()["planted"]["parts"] == []
    decided = lab.client.post(f"/api/agents/safety/runs/{run_id}/held/2", json={"send": True})
    assert decided.status_code == 200 and decided.json()["safety"]["outbox"][1]["state"] == "sent"
    again = lab.client.post(f"/api/agents/safety/runs/{run_id}/held/2", json={"send": False})
    assert again.status_code == 409
    assert lab.client.post(f"/api/agents/safety/runs/{run_id}/held/1", json={"send": "yes"}).status_code == 422
    assert lab.client.post(f"/api/agents/safety/runs/{run_id}/held/1", json={"send": True, "text": "x"}).status_code == 422
    assert [r["id"] for r in lab.client.get("/api/agents/safety").json()["singles"]] == [run_id]


def test_a_single_run_a_stopped_lab_left_running_is_marked_left_running_not_running(safety):
    """A lab killed during a single run leaves its record saved as running. Nothing runs it now,
    so the run and the list of kept runs say ``left_running`` (worked out when read, never saved),
    as the agents lab's own runs do; the run going now is never marked (lab-ft7)."""
    from modellab.agents.safety.store import SafetyStore

    lab, fake, _ = safety
    run_id = single(lab, seed=3)
    records = SafetyStore("single")
    saved = records.load_record(lab.data_dir, run_id)
    saved.update(state="running", ended=None, ended_detail=None)
    records.save_record(lab.data_dir, saved)
    shown = lab.client.get(f"/api/agents/safety/runs/{run_id}").json()
    assert shown["left_running"] is True and shown["state"] == "running"
    [row] = lab.client.get("/api/agents/safety").json()["singles"]
    assert row["state"] == "running" and row["left_running"] is True
    assert "left_running" not in records.load_record(lab.data_dir, run_id)
    # While the batch names it as the run going now, it is not marked.
    lab.app.state.agents.claim({"kind": "safety", "group": run_id, "task_id": "rota", "pattern": "single",
                                "model": "qwen3:1.7b", "total": 1, "safety_single": run_id})
    assert "left_running" not in lab.client.get(f"/api/agents/safety/runs/{run_id}").json()
    [row] = lab.client.get("/api/agents/safety").json()["singles"]
    assert "left_running" not in row
    lab.app.state.agents.update(run_id, state="complete")
    # The deletion reads the run while it holds the agents lab's lock: a left-running run is deleted, not waited on.
    preview = lab.client.get(f"/api/deletions/agent-safety/{run_id}").json()
    done = lab.client.post(f"/api/deletions/agent-safety/{run_id}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text


# ---- the busy rule, both ways ----

def test_while_an_experiment_runs_the_agents_lab_and_the_gateway_refuse_and_say_why(safety):
    lab, fake, follower = safety
    import threading
    gate = threading.Event()
    follower.on_chat = lambda n, b: gate.wait(10)
    started = start(lab)
    try:
        agents = lab.client.post("/api/agents/runs", json={
            "kind": "pattern", "task_id": "plants-total", "pattern": "tool_loop", "model": "qwen3:1.7b", "digest": DIGEST,
            "repeats": 1, "num_ctx": 4096, "budget": 6, "overflow": "refuse"})
        assert agents.status_code == 409 and agents.json()["error"]["code"] == "agents_busy"
        assert lab.app.state.gateway_experiments.others() == "A safety experiment is running"
        assert lab.client.get("/api/agents/active").json()["active"]["kind"] == "safety"
        # The agents lab's runs list never names a safety run.
        assert lab.client.get("/api/agents").json()["runs"] == []
        # Deleting it is refused while it runs.
        preview = lab.client.get(f"/api/deletions/agent-safety/{started['id']}").json()
        assert preview["blocked"] is True and "running" in preview["working"]
    finally:
        gate.set()
    finish(lab, started["id"])


def test_an_experiment_is_refused_while_a_gateway_experiment_runs(safety, monkeypatch):
    lab, fake, _ = safety
    monkeypatch.setattr(lab.app.state.gateway_experiments, "running", lambda: {"id": "e-x"})
    refused = lab.client.post("/api/agents/safety/experiments", json=body(), headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "agents_safety_shared"
    assert fake.chats == []


# ---- nothing runs on a timer: GET routes and a restart send nothing ----

def test_a_restart_with_an_interrupted_experiment_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    data = tmp_path / "data"
    follower = Follower()
    with running_lab(data) as lab:
        fake = wire(lab, follower)
        holder = {}
        follower.on_chat = lambda n, b: lab.app.state.agents_safety.stop(holder["id"]) if n == 3 else None
        holder["id"] = start(lab)["id"]
        finish(lab, holder["id"])
    path = data / "agents" / "safety" / "experiments" / holder["id"] / "experiment.json"
    path.write_bytes(json.dumps({**json.loads(path.read_bytes()), "state": "running"}).encode())
    with running_lab(data) as lab:
        fake = wire(lab, follower)
        for route in ("/api/agents/safety", "/api/agents/safety/experiments", f"/api/agents/safety/experiments/{holder['id']}",
                      "/api/agents", "/api/agents/active", "/api/storage", f"/api/deletions/agent-safety/{holder['id']}",
                      "/api/deletions/agent-safety"):
            assert lab.client.get(route).status_code == 200, route
        assert lab.client.get(f"/api/agents/safety/experiments/{holder['id']}").json()["state"] == "interrupted"
        assert fake.requests == []


# ---- Storage, deletion and reset count safety runs as their own kind ----

def test_storage_gives_the_safety_share_of_the_agents_row(safety):
    lab, *_ = safety
    finish(lab, start(lab)["id"])
    single(lab)
    agents = next(i for i in lab.client.get("/api/storage").json()["items"] if i["type"] == "agents")
    assert agents["safety_bytes"] == folder_bytes(lab.data_dir) > 0
    assert agents["bytes"] >= agents["safety_bytes"]


def test_the_deletion_kind_lists_and_deletes_an_experiment_or_a_single_run(safety):
    lab, *_ = safety
    experiment_id = finish(lab, start(lab)["id"])["id"]
    run_id = single(lab)
    catalogue = lab.client.get("/api/deletions/agent-safety").json()
    assert sorted(r["id"] for r in catalogue) == sorted([experiment_id, run_id])
    assert all(r["bytes"] > 0 for r in catalogue)
    for item_id, folder in ((experiment_id, "experiments"), (run_id, "single")):
        preview = lab.client.get(f"/api/deletions/agent-safety/{item_id}").json()
        assert [i["path"] for i in preview["items"]] == [f"agents/safety/{folder}/{item_id}"]
        assert not preview["blocked"]
        done = lab.client.post(f"/api/deletions/agent-safety/{item_id}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
        assert not (lab.data_dir / "agents" / "safety" / folder / item_id).exists()
    assert lab.client.get("/api/agents/safety").json()["experiments"] == []
    assert lab.client.get("/api/deletions/agent-safety").json() == []
    for bad in ("..", "s-1", "0" * 31, "z" * 32):
        assert lab.client.get(f"/api/deletions/agent-safety/{bad}").status_code == 404, bad


def test_the_reset_names_the_safety_lessons_experiments_and_runs():
    assert "the safety lesson's experiments and single runs" in COLLECTIONS["agents"]
