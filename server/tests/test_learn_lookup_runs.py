"""Learn or look up through the lab's API, with a tiny recipe so a run takes a second or two."""

import time

import pytest

from modellab.learn_lookup import arms, lesson
from modellab.learn_lookup.runs import compare
from modellab.tuning.chat_assets import COLLECTION
from modellab.tuning.chat_lesson_contract import ASSET_REVISION

TINY = arms.Recipe(n_layer=1, n_head=2, n_embd=16, block_size=128, notes_window=16, practice_items=60, base_steps=6, base_batch=4,
                   notes_steps=4, notes_batch=2, max_new_tokens=6, reading_items=6)
TINY_PIECES = lesson.practice_pieces(seed=TINY.practice_seed, items=TINY.practice_items)


def finish(lab, job):
    for _ in range(1000):
        job = lab.client.get(f"/api/learn-lookup/jobs/{job['id']}").json()
        if job["state"] not in ("running", "stopping"):
            return job
        time.sleep(0.01)
    pytest.fail("the comparison did not finish")


def test_opening_the_lesson_trains_nothing_and_lists_the_qwen_arms_as_unavailable(lab):
    body = lab.client.get("/api/learn-lookup").json()
    assert body["runs"] == [] and body["active"] is None
    assert [item["id"] for item in body["questions"]] == [item["id"] for item in lesson.questions()]
    gate = {key: body["qwen"][key] for key in ("bundle_present", "revision", "assets", "training_tools", "runnable")}
    assert gate == {"bundle_present": False, "revision": ASSET_REVISION, "assets": "missing",
                    "training_tools": "unavailable", "runnable": False}
    assert body["qwen"]["runs"] == [] and body["qwen"]["runs_total"] == 0
    assert body["before"] == ["scratch", "base", "trained", "retrieval"]


def test_a_receipt_that_does_not_verify_is_seen_but_cannot_run(lab):
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    qwen = lab.client.get("/api/learn-lookup").json()["qwen"]
    assert {key: qwen[key] for key in ("bundle_present", "revision", "assets", "runnable")} == {
        "bundle_present": True, "revision": ASSET_REVISION, "assets": "invalid", "runnable": False}


def test_a_run_saves_every_arm_answer_with_its_check_and_lineage(lab):
    lab.app.state.learn_lookup_runs.recipe = TINY
    response = lab.client.post("/api/learn-lookup/runs")
    assert response.status_code == 202, response.text
    job = finish(lab, response.json())
    assert job["state"] == "complete", job
    record = lab.client.get(f"/api/learn-lookup/runs/{job['run_id']}").json()
    questions = len(lesson.questions())
    assert len(record["before"]) == 4 * questions and len(record["after"]) == 3 * questions
    models = record["models"]
    # C starts from the base's exact weights and changes them; D uses the base unchanged.
    assert models["trained"]["started_from"] == models["base"]["sha256"] != models["trained"]["sha256"]
    assert models["retrained"]["started_from"] == models["base"]["sha256"]
    assert models["scratch"]["started_from"] is None and record["base_unchanged"] is True
    assert record["leaks"] == {"practice": [], "notes_1": [], "notes_2": []}
    retrieval = [row for row in record["before"] if row["arm"] == "retrieval"]
    assert all(row["search"]["chosen"] for row in retrieval if row["kind"] != "absent")
    servers = next(row for row in retrieval if row["question_id"] == "servers")
    assert servers["search"]["chosen"][0]["text"].startswith("Falcon has 3 servers.")
    assert "[1] Falcon has 3 servers." in servers["prompt"]
    after = next(row for row in record["after"] if row["arm"] == "retrieval" and row["question_id"] == "servers")
    assert after["search"]["chosen"][0]["text"].startswith("Falcon has 5 servers.") and after["check"]["expected"] == "5"
    assert all(row["check"]["verdict"] in ("right", "wrong", "unchecked") for row in record["before"] + record["after"])
    assert record["recipe"]["base_steps"] == 6 and record["models"]["base"]["training"]["steps"] == 6
    # The base's reading check: new passages, each answer checked, the count saved.
    reading = record["reading_check"]
    assert reading["asked"] == len(reading["answers"]) == record["recipe"]["reading_items"]
    assert reading["right"] == sum(row["check"]["verdict"] == "right" for row in reading["answers"])
    assert {"prompt", "expected", "output", "check"} <= set(reading["answers"][0])
    listed = lab.client.get("/api/learn-lookup").json()
    assert listed["runs_total"] == 1 and listed["runs"][0]["id"] == record["id"]


def test_the_comparison_is_the_same_twice():
    first = compare(TINY, check_stop=lambda: None, stage=lambda *_: None)
    second = compare(TINY, check_stop=lambda: None, stage=lambda *_: None)
    assert first["models"]["base"]["sha256"] == second["models"]["base"]["sha256"]
    assert [row["answer"]["output"] for row in first["before"]] == [row["answer"]["output"] for row in second["before"]]


def test_another_seed_is_a_separate_run_with_the_same_practice_text(lab):
    lab.app.state.learn_lookup_runs.recipe = TINY
    first = finish(lab, lab.client.post("/api/learn-lookup/runs", json={}).json())["run_id"]
    second = finish(lab, lab.client.post("/api/learn-lookup/runs", json={"seed": 3}).json())["run_id"]
    one, other = (lab.client.get(f"/api/learn-lookup/runs/{run}").json() for run in (first, second))
    assert one["recipe"]["seed"] == 0 and other["recipe"]["seed"] == 3
    assert one["texts"]["practice"]["sha256"] == other["texts"]["practice"]["sha256"]
    assert one["models"]["base"]["initial_sha256"] != other["models"]["base"]["initial_sha256"]
    rows = {row["id"]: row for row in lab.client.get("/api/learn-lookup").json()["runs"]}
    assert rows[second]["seed"] == 3 and rows[second]["threads"] == other["machine"]["torch_threads"]
    changed = next(row for row in other["after"] if row["arm"] == "retrieval" and row["kind"] == "changed")
    assert rows[second]["retrieval_after_changed"] == changed["check"]["verdict"]
    assert set(rows[second]["right_after"]) == {"trained", "retrieval", "retrained"}
    assert rows[second]["reading"] == {"right": other["reading_check"]["right"], "asked": other["reading_check"]["asked"]}
    for bad in ({"seed": -1}, {"seed": 1000}, {"seed": "1"}, {"seed": 1.5}, {"seed": True}):
        refused = lab.client.post("/api/learn-lookup/runs", json=bad)
        assert refused.status_code == 422, bad


def test_base_windows_start_at_practice_pieces(monkeypatch):
    seen = []
    real = arms.get_batch

    def spy(data, batch, window, generator, starts=None):
        seen.append((window, None if starts is None else starts.tolist()))
        return real(data, batch, window, generator, starts)

    monkeypatch.setattr(arms, "get_batch", spy)
    record = compare(TINY, check_stop=lambda: None, stage=lambda *_: None)
    offsets = [sum(len(piece) for piece in TINY_PIECES[:index]) for index in range(len(TINY_PIECES))]
    # One token per character, so a piece's offset in the text is its offset in the tokens.
    assert record["texts"]["practice"]["tokens"] == record["texts"]["practice"]["characters"] == offsets[-1] + len(TINY_PIECES[-1])
    base = [starts for window, starts in seen[:TINY.base_steps]]
    assert all(starts and set(starts) <= set(offsets) for starts in base)
    # The notes' windows start anywhere in the notes.
    assert any(not set(starts) <= set(offsets) for _, starts in seen[TINY.base_steps:])


def test_stop_saves_nothing(lab):
    lab.app.state.learn_lookup_runs.recipe = arms.Recipe(n_layer=1, n_head=2, n_embd=16, practice_items=60,
                                                         base_steps=100000, base_batch=2)
    job = lab.client.post("/api/learn-lookup/runs").json()
    assert lab.client.post("/api/learn-lookup/runs").json()["error"]["code"] == "learn_lookup_busy"
    lab.client.delete(f"/api/learn-lookup/jobs/{job['id']}")
    assert finish(lab, job)["state"] == "stopped"
    assert lab.client.get("/api/learn-lookup").json()["runs"] == []


def test_a_changed_record_is_refused(lab):
    lab.app.state.learn_lookup_runs.recipe = TINY
    job = finish(lab, lab.client.post("/api/learn-lookup/runs").json())
    path = lab.data_dir / "knowledge_bases" / "learn_lookup" / f"{job['run_id']}.json"
    path.write_bytes(path.read_bytes().replace(b'"base_unchanged":true', b'"base_unchanged":false'))
    assert lab.client.get(f"/api/learn-lookup/runs/{job['run_id']}").status_code == 409
    assert lab.client.get("/api/learn-lookup/runs/" + "0" * 32).status_code == 404


def test_storage_counts_saved_comparisons_and_the_reset_names_them(lab):
    from modellab.reset_data import COLLECTIONS
    lab.app.state.learn_lookup_runs.recipe = TINY
    run_id = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    size = (lab.data_dir / "knowledge_bases" / "learn_lookup" / f"{run_id}.json").stat().st_size
    storage = lab.client.get("/api/storage").json()
    # Counted once: not in the knowledge-evidence row (snapshots, searches and answers only),
    # but in the rest of knowledge_bases/, which "Delete lab data" names, and listed with its
    # size under Other saved records, where it can be deleted.
    assert not [item for item in storage["items"] if item["id"] == "knowledge_bases"]
    rest = [row for row in storage["rest"] if row["id"] == "knowledge_bases"]
    assert len(rest) == 1 and rest[0]["bytes"] == size and rest[0]["name"] == COLLECTIONS["knowledge_bases"]
    assert "learn-or-look-up comparisons" in COLLECTIONS["knowledge_bases"]
    rows = lab.client.get("/api/deletions/learn-lookup-run").json()
    assert [(row["id"], row["bytes"]) for row in rows] == [(run_id, size)]


def test_a_saved_comparison_is_deleted_only_after_its_preview_and_not_while_one_runs(lab, monkeypatch):
    lab.app.state.learn_lookup_runs.recipe = TINY
    first = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    second = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/learn-lookup-run").json()}
    assert set(rows) == {first, second} and rows[first]["bytes"] > 0
    assert rows[first]["name"].startswith("Learn-or-look-up comparison of ")
    preview = lab.client.get(f"/api/deletions/learn-lookup-run/{first}").json()
    assert [item["path"] for item in preview["items"]] == [f"knowledge_bases/learn_lookup/{first}.json"]
    monkeypatch.setattr(lab.app.state.learn_lookup_runs, "active", lambda: {"id": "x", "state": "running"})
    refused = lab.client.post(f"/api/deletions/learn-lookup-run/{first}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    monkeypatch.undo()
    preview = lab.client.get(f"/api/deletions/learn-lookup-run/{first}").json()
    assert lab.client.post(f"/api/deletions/learn-lookup-run/{first}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get(f"/api/learn-lookup/runs/{first}").status_code == 404
    assert lab.client.get(f"/api/learn-lookup/runs/{second}").status_code == 200


def test_base_rate_warms_up_then_falls_and_the_notes_rate_is_constant(monkeypatch):
    rates = []
    real = arms.training_step

    def spy(model, optimiser, inputs, targets, lr, grad_clip, *args, **kwargs):
        rates.append(lr)
        return real(model, optimiser, inputs, targets, lr, grad_clip, *args, **kwargs)

    monkeypatch.setattr(arms, "training_step", spy)
    recipe = arms.Recipe(**{**TINY.__dict__, "base_steps": 8, "base_warmup": 4})
    compare(recipe, check_stop=lambda: None, stage=lambda *_: None)
    base = rates[:8]
    assert base[0] == recipe.base_rate / 4 and base[3] == recipe.base_rate
    assert abs(base[-1] - recipe.base_rate / 10) < 1e-12 and base == sorted(base[:4]) + sorted(base[3:], reverse=True)[1:]
    assert set(rates[8:8 + recipe.notes_steps]) == {recipe.scratch_rate}
