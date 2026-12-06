"""Deleting one saved agents lab run (any kind the agents store holds) through the shared helper."""
from modellab.agents import store


def _record(run_id: str, kind: str = "pattern", **extra) -> dict:
    return {"id": run_id, "group": "g" * 32, "repeat": 1, "of": 1, "kind": kind, "pattern": "tool_loop",
            "created_at": "2026-12-06T10:00:00.000+00:00", "state": "complete", "ended": "answer", "settings": {},
            "totals": None, "task": {"id": "plants-total"}, "model": {"name": "qwen3:0.6b", "digest": "sha256:" + "0" * 64},
            "calls": [], "steps": [], **extra}


def _save(lab, run_id: str, kind: str = "pattern", **extra) -> None:
    store.save_record(lab.data_dir, _record(run_id, kind, **extra))
    store.save_call(lab.data_dir, run_id, 1, b'{"request":1}', b'{"response":1}')


def test_a_saved_run_of_each_kind_is_previewed_and_deleted_and_the_others_stay(lab):
    ids = {"pattern": "a" * 32, "team": "b" * 32, "workflow": "c" * 32}
    for kind, run_id in ids.items():
        _save(lab, run_id, kind)
    for kind, run_id in ids.items():
        preview = lab.client.get(f"/api/deletions/agent-run/{run_id}").json()
        assert [item["path"] for item in preview["items"]] == [f"agents/runs/{run_id}"]
        assert preview["files"] == 3 and preview["blocked"] is False and preview["used_by"] == []
        assert preview["items"][0]["name"].startswith("Agents lab run")
        done = lab.client.post(f"/api/deletions/agent-run/{run_id}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
        assert not (lab.data_dir / "agents" / "runs" / run_id).exists()
        remaining = {run["id"] for run in lab.client.get("/api/agents").json()["runs"]}
        assert run_id not in remaining
    assert lab.client.get("/api/agents").json()["runs_total"] == 0


def test_a_run_whose_record_cannot_be_read_can_still_be_deleted(lab):
    run_id = "d" * 32
    folder = lab.data_dir / "agents" / "runs" / run_id
    folder.mkdir(parents=True)
    (folder / "record.json").write_text("not json")
    preview = lab.client.get(f"/api/deletions/agent-run/{run_id}").json()
    assert preview["items"][0]["name"] == "Agents lab run (its record could not be read)"
    assert lab.client.post(f"/api/deletions/agent-run/{run_id}", json={"token": preview["token"]}).status_code == 200
    assert not folder.exists()


def test_no_run_is_deleted_while_its_batch_is_working(lab):
    run_id = "e" * 32
    _save(lab, run_id)
    preview = lab.client.get(f"/api/deletions/agent-run/{run_id}").json()
    lab.app.state.agents._active = {"state": "running", "run_ids": [run_id], "current": run_id}
    try:
        shown = lab.client.get(f"/api/deletions/agent-run/{run_id}").json()
        assert shown["blocked"] is True and shown["working"] == "The batch this run belongs to is still going"
        refused = lab.client.post(f"/api/deletions/agent-run/{run_id}", json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
        # Another saved run, not in the going batch, can be deleted meanwhile.
        _save(lab, "f" * 32)
        other = lab.client.get(f"/api/deletions/agent-run/{'f' * 32}").json()
        assert other["blocked"] is False
    finally:
        lab.app.state.agents._active = None
    assert (lab.data_dir / "agents" / "runs" / run_id / "record.json").is_file()


def test_a_run_a_durable_copy_was_started_from_is_kept_while_the_copy_names_it(lab):
    original, copy = "1" * 32, "2" * 32
    _save(lab, original, "workflow")
    _save(lab, copy, "workflow", durable={"attempt": 0, "attempts": [], "mode": "no_journal", "copy_of": original})
    preview = lab.client.get(f"/api/deletions/agent-run/{original}").json()
    assert preview["blocked"] is True and preview["used_by"] == [f"agents lab run {copy} (started again from it)"]
    refused = lab.client.post(f"/api/deletions/agent-run/{original}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert (lab.data_dir / "agents" / "runs" / original / "record.json").is_file()


def test_an_id_that_is_not_a_saved_run_or_is_a_link_is_refused(lab, tmp_path):
    for bad in ("..", "A" * 32, "f" * 31, "f" * 32):
        assert lab.client.get(f"/api/deletions/agent-run/{bad}").status_code == 404, bad
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "record.json").write_text("{}")
    (lab.data_dir / "agents" / "runs").mkdir(parents=True, exist_ok=True)
    (lab.data_dir / "agents" / "runs" / ("9" * 32)).symlink_to(outside, target_is_directory=True)
    refused = lab.client.get(f"/api/deletions/agent-run/{'9' * 32}")
    assert refused.status_code in (404, 409)
    assert (outside / "record.json").is_file()


def test_the_kind_names_the_folder_it_removes_from():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["agent-run"].staging == (("agents", "runs"),)
