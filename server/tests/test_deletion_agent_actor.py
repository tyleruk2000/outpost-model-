"""Deleting an agent that sleeps: its state folder and its turns' runs, together, through the shared helper.

The actor's turns are made in the lab's own process with the scripted fake (no child
process is needed to make files to delete); the deletion is the lab's real route.
"""

import os

import httpx
import pytest

from modellab import reset_data
from modellab.agents import actor_state, actor_turn, store
from modellab.agents.ollama_tools import AgentOllama
from test_agents import FakeOllama, reply
from test_agents_actor import T0, WAKE_2, queue
from test_deletion_agent_runs import _save

NAME = "greenhouse-keeper"
OTHER = "seed-keeper"
MODEL = {"name": "qwen3:1.7b", "digest": "d" * 64}


@pytest.fixture
def actors(lab, monkeypatch):
    """Two actors, each with turns saved as agents runs, and one ordinary pattern run."""
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    data = lab.app.state.agents.data_dir
    fake = FakeOllama()
    client = AgentOllama(transport=httpx.MockTransport(fake))
    for name in (NAME, OTHER):
        actor_state.create(data, name, MODEL, T0.isoformat())
        actor_state.post(data, name, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
        actor_state.post(data, name, {"kind": "message", "text": "Post it.", "at": T0.isoformat()})
        fake.script = queue(reply("Hello to you."), *WAKE_2)
        actor_turn.handle_wake(data, name, client, crash_at=None, now=lambda: T0)
    _save(lab, "a" * 32)
    return lab, data


def runs_of(data, name):
    return [t["run_id"] for t in actor_state.read(data, name, "turns.json")]


def every_file(root):
    out = {}
    for folder, _dirs, files in os.walk(root):
        for file in files:
            path = os.path.join(folder, file)
            out[os.path.relpath(path, root)] = os.path.getsize(path)
    return out


def test_an_actor_is_previewed_with_its_turn_runs_and_deleted_with_nothing_else_touched(actors):
    lab, data = actors
    mine = runs_of(data, NAME)
    assert len(mine) == 2
    preview = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
    assert [item["path"] for item in preview["items"]] == [f"agents/actors/{NAME}", *sorted(f"agents/runs/{r}" for r in mine)]
    assert preview["blocked"] is False and preview["used_by"] == []
    before = every_file(data)
    removed = {p: b for p, b in before.items()
               if p.startswith(f"agents/actors/{NAME}/") or any(p.startswith(f"agents/runs/{r}/") for r in mine)}
    assert preview["files"] == len(removed) and preview["bytes"] == sum(removed.values())
    assert preview["items"][0]["name"] == f"Agent that sleeps “{NAME}”: its state folder"
    assert all("turn" in item["name"] for item in preview["items"][1:])
    done = lab.client.post(f"/api/deletions/agent-actor/{NAME}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    after = every_file(data)
    assert after == {p: b for p, b in before.items() if p not in removed}
    assert actor_state.names(data) == [OTHER]
    assert sorted(store.names(data)) == sorted([*runs_of(data, OTHER), "a" * 32])


def test_a_turn_run_alone_is_kept_while_its_actor_names_it(actors):
    lab, data = actors
    run_id = runs_of(data, NAME)[0]
    preview = lab.client.get(f"/api/deletions/agent-run/{run_id}").json()
    assert preview["blocked"] is True
    assert preview["used_by"] == [f"agent that sleeps “{NAME}” (its turn 1); delete the agent to delete its turns"]
    refused = lab.client.post(f"/api/deletions/agent-run/{run_id}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    # An ordinary run is not held by any actor.
    assert lab.client.get(f"/api/deletions/agent-run/{'a' * 32}").json()["blocked"] is False


def test_the_actor_takes_only_runs_whose_own_record_names_it(actors):
    # turns.json changed by hand to name another actor's run and an ordinary run: neither is
    # taken. A run whose record names this actor but turns.json does not is taken.
    lab, data = actors
    mine, theirs = runs_of(data, NAME), runs_of(data, OTHER)
    turns = actor_state.read(data, NAME, "turns.json")
    forged = [{**turns[0], "run_id": theirs[0], "message": "000009"}, {**turns[0], "run_id": "a" * 32, "message": "000010"}]
    actor_state.write(data, NAME, "turns.json", [turns[1], *forged])
    preview = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
    paths = [item["path"] for item in preview["items"]]
    assert paths == [f"agents/actors/{NAME}", *sorted(f"agents/runs/{r}" for r in mine)]
    assert lab.client.post(f"/api/deletions/agent-actor/{NAME}", json={"token": preview["token"]}).status_code == 200
    assert all(r in store.names(data) for r in [*theirs, "a" * 32])


def test_an_actor_with_a_damaged_file_can_still_be_deleted(actors):
    lab, data = actors
    (data / "agents" / "actors" / NAME / "memory.json").write_text("not json")
    (data / "agents" / "actors" / NAME / "turns.json").write_text("[{")
    preview = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
    assert len(preview["items"]) == 3 and preview["blocked"] is False
    # Its turns cannot be read, so its runs are held from the agents lab run kind by their own records.
    run_id = preview["items"][1]["id"]
    assert lab.client.get(f"/api/deletions/agent-run/{run_id}").json()["used_by"] == [
        f"agent that sleeps “{NAME}” (its turns.json could not be read)"]
    assert lab.client.post(f"/api/deletions/agent-actor/{NAME}", json={"token": preview["token"]}).status_code == 200
    assert not (data / "agents" / "actors" / NAME).exists()


def test_no_actor_is_deleted_while_it_is_awake_or_another_process_holds_it(actors):
    lab, data = actors
    preview = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
    host = lab.app.state.actors
    host._held = {"name": NAME, "pid": 1, "started_at": T0.isoformat(), "wake": 1}
    try:
        shown = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
        assert shown["blocked"] is True and shown["working"] == "This agent is awake (its wake's process is running)"
        refused = lab.client.post(f"/api/deletions/agent-actor/{NAME}", json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
        assert lab.client.get(f"/api/deletions/agent-actor/{OTHER}").json()["blocked"] is False
    finally:
        host._held = None
    held = actor_state.take_lock(data, NAME)
    try:
        shown = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
        assert shown["blocked"] is True and shown["working"] == "An earlier process still holds this agent"
    finally:
        held.close()
    assert (data / "agents" / "actors" / NAME / "actor.json").is_file()


@pytest.mark.parametrize("bad", ["..", "Greenhouse", "a", "x" * 33, "no-such-agent", "%2e%2e"])
def test_a_name_that_is_not_an_actor_is_not_found(lab, bad):
    assert lab.client.get(f"/api/deletions/agent-actor/{bad}").status_code == 404


def test_reset_names_the_state_folders_of_agents_that_sleep():
    assert "state folders of agents that sleep" in reset_data.COLLECTIONS["agents"]
