"""Durable steps: the prompt chain with a step journal, an interruption at a chosen point, and a resume.

A scripted fake Ollama answers every call, so nothing here needs a daemon or the network.
"""

import json
import time

import pytest

from modellab.agents import durable, workflows
from test_agents import DIGEST, agents, reply  # noqa: F401 (agents is a fixture)
from test_agents_workflows import chain_script, run_workflow, stages

SENTENCE = "Greenhouses A and B need 42 litres of water a day."


def wait(lab):
    for _ in range(400):
        active = lab.client.get("/api/agents/active").json()["active"]
        if active["state"] not in ("running", "stopping"):
            return [lab.client.get(f"/api/agents/runs/{i}").json() for i in active["run_ids"]]
        time.sleep(0.02)
    raise AssertionError("the run did not finish")


def resume(lab, run_id, journal=True):
    response = lab.client.post(f"/api/agents/runs/{run_id}/resume", json={"journal": journal})
    assert response.status_code == 202, response.text
    [record] = wait(lab)
    return record


def folder(lab, run_id):
    return lab.data_dir / "agents" / "runs" / run_id


def notes(lab, run_id):
    return lab.client.get(f"/api/agents/runs/{run_id}/notes").json()


def interrupted(lab, fake, point):
    fake.script = chain_script(sentence=SENTENCE)
    [record] = run_workflow(lab, "durable", "water-needed", interrupt_at=point)
    assert record["state"] == "interrupted" and record["ended"] == "interrupted", record
    assert record["check"] is None
    return record


def test_an_uninterrupted_durable_run_journals_every_call_and_writes_once(agents):
    lab, fake = agents
    fake.script = chain_script(sentence=SENTENCE)
    [record] = run_workflow(lab, "durable", "water-needed")
    assert record["state"] == "complete" and record["check"]["passed"] and len(fake.chats) == 3
    saved = json.loads((folder(lab, record["id"]) / "journal.json").read_text())
    assert [e["step"] for e in saved["entries"]] == ["extract", "formula", "write", "note"]
    assert saved["entries"][-1]["state"] == "done" and saved["entries"][-1]["key"] == f"{record['id']}/note"
    assert notes(lab, record["id"])["notes.txt"] == [f"{SENTENCE}  [key {record['id']}/note]"]
    assert [s.get("source") for s in record["workflow"]["stages"] if s["id"] in ("extract", "formula", "write", "note")] == ["ran"] * 4


@pytest.mark.parametrize("point, sent_before", [("extract", 1), ("formula", 2), ("write", 3), ("key", 3), ("effect", 3)])
def test_interrupted_at_each_boundary_then_resumed_gives_the_same_result_with_no_repeated_call_and_one_write(agents, point, sent_before):
    lab, fake = agents
    record = interrupted(lab, fake, point)
    assert len(fake.chats) == sent_before
    # The written line is there only if the interruption came after the write.
    assert len(notes(lab, record["id"])["notes.txt"]) == (1 if point == "effect" else 0)
    done = resume(lab, record["id"])
    assert done["state"] == "complete" and done["check"]["passed"] and done["answer"] == SENTENCE
    # Every model call was sent exactly once across both attempts.
    assert len(fake.chats) == 3 and len(done["calls"]) == 3
    assert notes(lab, record["id"])["notes.txt"] == [f"{SENTENCE}  [key {record['id']}/note]"]
    second = done["durable"]["attempts"][-1]
    replayed = [s for s in ("extract", "formula", "write") if CALLS_BEFORE[point] > ("extract", "formula", "write").index(s)]
    assert second["replayed"][:len(replayed)] == replayed
    assert second["saved"]["model_calls"] == len(replayed) and second["saved"]["prompt_tokens"] == 100 * len(replayed)
    note = stages(done)["note"]
    if point == "effect":
        # The write happened before the interruption; the key found it, so nothing was written again.
        assert note["written"] is False and "already held the line" in note["output"]
    else:
        assert note["written"] is True
    assert [a["state"] for a in done["durable"]["attempts"]] == ["interrupted", "complete"]


CALLS_BEFORE = {"extract": 1, "formula": 2, "write": 3, "key": 3, "effect": 3}


def test_resuming_without_the_journal_repeats_the_calls_and_the_write_on_a_copy(agents):
    lab, fake = agents
    record = interrupted(lab, fake, "effect")
    copy = resume(lab, record["id"], journal=False)
    assert copy["id"] != record["id"] and copy["durable"]["copy_of"] == record["id"]
    assert len(fake.chats) == 6 and len(copy["calls"]) == 3
    # The repeated write goes to the copy's scratch file, never to the real run's notes.
    assert len(notes(lab, copy["id"])["scratch-notes.txt"]) == 2
    assert notes(lab, copy["id"])["notes.txt"] == []
    assert notes(lab, record["id"])["notes.txt"] == [f"{SENTENCE}  [key {record['id']}/note]"]
    assert not (folder(lab, copy["id"]) / "journal.json").exists()
    # The original stays interrupted and can still be resumed from its own journal.
    assert lab.client.get(f"/api/agents/runs/{record['id']}").json()["state"] == "interrupted"


def test_a_step_whose_inputs_changed_is_not_replayed_and_the_resume_is_refused_there(agents, monkeypatch):
    lab, fake = agents
    record = interrupted(lab, fake, "formula")
    real = workflows.facts
    monkeypatch.setattr(workflows, "facts", lambda run, steps, role="code": real(run, steps, role).replace("48", "49"))
    done = resume(lab, record["id"])
    assert done["ended"] == "journal_changed" and "extract for different inputs" in done["ended_detail"]
    assert stages(done)["extract"]["source"] == "refused" and len(fake.chats) == 2
    assert notes(lab, record["id"])["notes.txt"] == []


@pytest.mark.parametrize("damage", [
    lambda raw: raw[: len(raw) // 2],                                       # cut short
    lambda raw: raw.replace(b"(48 + 36) * 0.5", b"(48 + 36) * 5.0"),        # an output changed
    lambda raw: b"not json",
    lambda raw: json.dumps({"version": 1, "run": "0" * 32, "entries": []}).encode(),  # another run's
])
def test_a_corrupt_or_truncated_journal_is_refused_before_anything_runs(agents, damage):
    lab, fake = agents
    record = interrupted(lab, fake, "write")
    path = folder(lab, record["id"]) / "journal.json"
    path.write_bytes(damage(path.read_bytes()))
    response = lab.client.post(f"/api/agents/runs/{record['id']}/resume", json={"journal": True})
    assert response.status_code == 409 and response.json()["error"]["code"] == "agents_journal_damaged"
    assert len(fake.chats) == 3
    assert lab.client.get(f"/api/agents/runs/{record['id']}").json()["state"] == "interrupted"


def test_the_journal_is_bounded_and_stays_in_the_run_folder(agents):
    lab, fake = agents
    record = interrupted(lab, fake, "write")
    path = folder(lab, record["id"]) / "journal.json"
    assert path.parent == lab.data_dir / "agents" / "runs" / record["id"]
    assert sorted(p.name for p in path.parent.iterdir()) == ["calls", "journal.json", "record.json"]
    path.write_bytes(b" " * (durable.MAX_JOURNAL_BYTES + 1))
    response = lab.client.post(f"/api/agents/runs/{record['id']}/resume", json={"journal": True})
    assert response.status_code == 409
    journal = durable.Journal(lab.data_dir, record["id"], [])
    for i in range(durable.MAX_ENTRIES):
        journal.entries.append(durable._sealed({"step": f"s{i}"}))
    with pytest.raises(Exception, match="longer than the lab keeps"):
        journal.put({"step": "extract"})


def test_only_an_interrupted_durable_run_can_be_resumed_and_other_workflows_cannot_be_interrupted(agents):
    lab, fake = agents
    fake.script = chain_script(sentence=SENTENCE)
    [record] = run_workflow(lab, "durable", "water-needed")
    assert lab.client.post(f"/api/agents/runs/{record['id']}/resume", json={"journal": True}).status_code == 409
    body = {"kind": "workflow", "task_id": "water-needed", "model": "qwen3:0.6b", "digest": DIGEST, "repeats": 1,
            "num_ctx": 4096, "budget": 6, "overflow": "refuse"}
    assert lab.client.post("/api/agents/runs", json={**body, "pattern": "chain", "interrupt_at": "write"}).status_code == 422
    assert lab.client.post("/api/agents/runs", json={**body, "pattern": "durable", "repeats": 2}).status_code == 422
    assert lab.client.post("/api/agents/runs", json={**body, "pattern": "durable", "interrupt_at": "nowhere"}).status_code == 422


def test_a_data_reset_removes_journals_and_notes_and_storage_counts_them(agents):
    lab, fake = agents
    record = interrupted(lab, fake, "effect")
    items = lab.client.get("/api/storage").json()["items"]
    [agents_item] = [i for i in items if i["type"] == "agents"]
    run_folder = folder(lab, record["id"])
    on_disk = sum(p.stat().st_size for p in run_folder.rglob("*") if p.is_file())
    assert agents_item["bytes"] >= on_disk > 0
    preview = lab.client.get("/api/settings/reset-preview").json()
    assert any(e.get("path") == "agents" and "journals" in e["label"] for e in preview["entries"]), preview["entries"]
    done = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": preview["token"]})
    assert done.status_code == 200, done.text
    assert not run_folder.exists()
    assert not [i for i in lab.client.get("/api/storage").json()["items"] if i["type"] == "agents"]
