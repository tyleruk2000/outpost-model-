"""Deleting an Outpost chat case set (with its comparisons) or one comparison through the
shared helper (kinds `outpost-chat-set` and `outpost-chat-comparison`,
modellab/deletion_evidence_kinds.py). The feature's own preview and delete routes
(`/api/outpost-chat/sets/<id>/delete-preview`, `/delete`, and the same for runs) were removed
on 18 December 2026; every guarantee they gave is tested here through the shared path."""
import threading
import time

from shared_deletion import delete_item
from test_outpost_chat_api import chat, make_set, wait  # noqa: F401  (the chat fixture)

from modellab import deletion
from modellab.outpost_chat import store

SETS, RUNS = "/api/deletions/outpost-chat-set", "/api/deletions/outpost-chat-comparison"


def compared(lab, set_id, models=("qwen3:0.6b",)):
    return wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": list(models)}).json()["id"])["id"]


def confirm(lab, url, preview):
    return lab.client.post(url, json={"token": preview["token"]})


def test_a_case_set_is_previewed_with_its_comparisons_and_deleted_with_them(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    # What depends on the set goes first, so a removal cut short never leaves comparisons of a missing set.
    assert [(item["kind"], item["id"], item["path"]) for item in preview["items"]] == [
        ("comparison", run_id, f"outpost_chat/runs/{run_id}"), ("case set", set_id, f"outpost_chat/sets/{set_id}.json")]
    assert preview["items"][0]["name"].startswith("Comparison of qwen3:0.6b from ") and preview["items"][0]["name"].endswith("(1 reply)")
    assert preview["items"][1]["name"] == "Case set “Desk” (1 case)"
    assert preview["blocked"] is False and preview["used_by"] == [] and all(item["bytes"] > 0 for item in preview["items"])
    assert preview["bytes"] == store.total_bytes(lab.data_dir)
    # The preview changed nothing.
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200
    done = confirm(lab, f"{SETS}/{set_id}", preview)
    assert done.status_code == 200, done.text
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 404
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 404
    overview = lab.client.get("/api/outpost-chat").json()
    assert overview["sets"] == [] and overview["runs"] == []


def test_a_comparison_started_after_the_preview_makes_it_stale(chat):  # noqa: F811
    """The old route asked the page to name the comparisons it confirmed; the token now binds them."""
    lab, _ = chat
    set_id = make_set(lab)
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    run_id = compared(lab, set_id)
    stale = confirm(lab, f"{SETS}/{set_id}", preview)
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale"
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 200
    assert delete_item(lab.client, "outpost-chat-set", set_id).status_code == 200
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 404


def test_one_comparison_is_deleted_after_its_preview_and_its_case_set_stays(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    other = compared(lab, set_id, ("qwen3:1.7b",))
    preview = lab.client.get(f"{RUNS}/{run_id}").json()
    [item] = preview["items"]
    assert item["id"] == run_id and item["name"].endswith("(1 reply)") and item["bytes"] > 0
    assert lab.client.post(f"{RUNS}/{run_id}", json={}).status_code == 422
    assert confirm(lab, f"{RUNS}/{run_id}", preview).status_code == 200
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 404
    assert lab.client.get(f"/api/outpost-chat/runs/{other}").status_code == 200
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200


def test_a_token_deletes_only_the_kind_and_record_it_was_issued_for(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    other_set = make_set(lab)
    set_preview = lab.client.get(f"{SETS}/{set_id}").json()
    run_preview = lab.client.get(f"{RUNS}/{run_id}").json()
    for url, preview in ((f"{SETS}/{other_set}", set_preview), (f"{RUNS}/{run_id}", set_preview), (f"{SETS}/{set_id}", run_preview)):
        refused = confirm(lab, url, preview)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_preview_stale", url
    assert all(lab.client.get(path).status_code == 200 for path in (
        f"/api/outpost-chat/sets/{set_id}", f"/api/outpost-chat/sets/{other_set}", f"/api/outpost-chat/runs/{run_id}"))


def test_a_running_comparison_is_shown_as_working_and_refused(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    service = lab.app.state.outpost_chat
    with service._lock:
        service._active = {"id": run_id, "state": "running", "done": 0, "total": 2, "set_id": set_id}
    try:
        set_preview = lab.client.get(f"{SETS}/{set_id}").json()
        run_preview = lab.client.get(f"{RUNS}/{run_id}").json()
        assert set_preview["working"] == "A comparison of this case set is running" and set_preview["blocked"] is True
        assert run_preview["working"] == "This comparison is running" and run_preview["blocked"] is True
        for url, preview in ((f"{SETS}/{set_id}", set_preview), (f"{RUNS}/{run_id}", run_preview)):
            busy = confirm(lab, url, preview)
            assert busy.status_code == 409 and busy.json()["error"]["code"] == "deletion_busy", url
        with service._lock:
            service._active["state"] = "stopping"
        assert confirm(lab, f"{RUNS}/{run_id}", run_preview).json()["error"]["code"] == "deletion_busy"
    finally:
        with service._lock:
            service._active = None
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 200


def test_a_preview_taken_while_a_comparison_runs_cannot_be_confirmed_after_it_grows(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    service = lab.app.state.outpost_chat
    with service._lock:
        service._active = {"id": run_id, "state": "running", "done": 0, "total": 2, "set_id": set_id}
    set_preview = lab.client.get(f"{SETS}/{set_id}").json()
    run_preview = lab.client.get(f"{RUNS}/{run_id}").json()
    # The comparison grows by one reply and finishes; the earlier previews no longer describe it.
    record = store.load_run(lab.data_dir, run_id)
    record["results"].append({**record["results"][0], "index": 2})
    store.save_run(lab.data_dir, {k: v for k, v in record.items() if k != "person_grades"})
    with service._lock:
        service._active = None
    for url, preview in ((f"{SETS}/{set_id}", set_preview), (f"{RUNS}/{run_id}", run_preview)):
        stale = confirm(lab, url, preview)
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale", url
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 200
    fresh = lab.client.get(f"{RUNS}/{run_id}").json()
    assert fresh["working"] is None and fresh["items"][0]["name"].endswith("(2 replies)")
    assert confirm(lab, f"{RUNS}/{run_id}", fresh).status_code == 200


def test_a_grade_saved_after_the_preview_makes_it_stale(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    preview = lab.client.get(f"{RUNS}/{run_id}").json()
    record = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()
    result = record["results"][0]
    assert lab.client.put(f"/api/outpost-chat/runs/{run_id}/grades", json={
        "case_id": result["case_id"], "model": result["model"], "grade": "right"}).status_code == 200
    assert confirm(lab, f"{RUNS}/{run_id}", preview).json()["error"]["code"] == "deletion_preview_stale"


def test_a_grade_waits_for_a_deletion_and_cannot_bring_the_comparison_back(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    result = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()["results"][0]
    service = lab.app.state.outpost_chat
    answers = {}
    # The custody lock is what a confirmation holds while it removes the comparison.
    with service._custody:
        grading = threading.Thread(target=lambda: answers.update(grade=lab.client.put(
            f"/api/outpost-chat/runs/{run_id}/grades", json={"case_id": result["case_id"], "model": result["model"], "grade": "wrong"})))
        grading.start()
        time.sleep(0.2)
        assert grading.is_alive()  # waiting for the custody lock
        deletion.remove(lab.data_dir, [deletion.Item("comparison", run_id, "", ("outpost_chat", "runs", run_id))])
    grading.join(5)
    # The grade found the comparison gone rather than writing its folder back.
    assert answers["grade"].status_code == 404
    assert not (lab.data_dir / store.ROOT / "runs" / run_id).exists()


def test_starting_a_comparison_and_deleting_its_case_set_take_one_lock(chat):  # noqa: F811
    lab, fake = chat
    set_id = make_set(lab)
    service = lab.app.state.outpost_chat
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    answers = {}
    with service._custody:
        starting = threading.Thread(target=lambda: answers.update(start=lab.client.post(
            f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})))
        starting.start()
        time.sleep(0.2)
        assert starting.is_alive() and fake.chats == []  # waiting for the lock, nothing sent
        deleting = threading.Thread(target=lambda: answers.update(delete=confirm(lab, f"{SETS}/{set_id}", preview)))
        deleting.start()
        time.sleep(0.2)
        assert deleting.is_alive()
        assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200
    starting.join(5)
    deleting.join(5)
    # Whichever went first, the other was refused: never a comparison of a deleted set.
    if answers["start"].status_code == 202:
        assert answers["delete"].status_code == 409
        assert answers["delete"].json()["error"]["code"] in ("deletion_busy", "deletion_preview_stale")
        assert wait(lab, answers["start"].json()["id"])["state"] == "complete"
    else:
        assert answers["start"].status_code == 404 and answers["delete"].status_code == 200
        assert fake.chats == []


def test_a_comparison_cannot_start_on_a_case_set_deleted_after_its_models_were_checked(chat):  # noqa: F811
    lab, fake = chat
    set_id = make_set(lab)
    service = lab.app.state.outpost_chat
    installed = service.installed

    def installed_then_deleted():
        found = installed()
        preview = deletion.preview(lab.app.state, "outpost-chat-set", set_id)
        deletion.confirm(lab.app.state, "outpost-chat-set", set_id, preview["token"])
        return found
    service.installed = installed_then_deleted
    started = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})
    assert started.status_code == 404 and fake.chats == []
    assert lab.client.get("/api/outpost-chat").json()["runs"] == []


def test_a_file_renamed_away_while_a_comparison_is_measured_is_not_a_missing_comparison(chat, monkeypatch):  # noqa: F811
    """A running comparison saves each file under a temporary name, then renames it. A
    preview that measures the comparison in between lists the temporary name and finds it
    gone: that is a file no longer there, not a missing comparison (seen under load as a
    404 where a busy answer was due)."""
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    folder = lab.data_dir / store.ROOT / "runs" / run_id
    whole = lab.client.get(f"{RUNS}/{run_id}").json()["bytes"]
    real_scan = deletion.Folder.scan

    def scan_then_renamed(self):
        entries = list(real_scan(self))
        (folder / ".record.json.tmp").unlink(missing_ok=True)  # renamed into place meanwhile
        return iter(entries)

    (folder / ".record.json.tmp").write_bytes(b"{}")
    monkeypatch.setattr(deletion.Folder, "scan", scan_then_renamed)
    preview = lab.client.get(f"{RUNS}/{run_id}")
    assert preview.status_code == 200 and preview.json()["bytes"] == whole
    (folder / ".record.json.tmp").write_bytes(b"{}")
    set_preview = lab.client.get(f"{SETS}/{set_id}")
    assert set_preview.status_code == 200 and set_preview.json()["items"][0]["bytes"] == whole


def test_a_preview_expires_after_the_shared_time_limit(chat, monkeypatch):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    later = deletion.time.time() + deletion.TOKEN_SECONDS + 5
    monkeypatch.setattr(deletion.time, "time", lambda: later)
    stale = confirm(lab, f"{SETS}/{set_id}", preview)
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale"
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200


def test_a_damaged_comparison_is_listed_and_can_be_deleted(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    (lab.data_dir / store.ROOT / "runs" / run_id / "record.json").write_text("{")
    rows = lab.client.get(RUNS).json()
    assert [(row["id"], row["name"]) for row in rows] == [(run_id, f"Comparison {run_id[:8]} (its record could not be read)")]
    assert delete_item(lab.client, "outpost-chat-comparison", run_id).status_code == 200
    assert not (lab.data_dir / store.ROOT / "runs" / run_id).exists()


def test_a_damaged_case_set_can_be_deleted(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    (lab.data_dir / store.ROOT / "sets" / f"{set_id}.json").write_text("{")
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    assert [item["name"] for item in preview["items"]] == [f"Case set {set_id[:8]} (its record could not be read)"]
    assert confirm(lab, f"{SETS}/{set_id}", preview).status_code == 200
    assert not (lab.data_dir / store.ROOT / "sets" / f"{set_id}.json").exists()


def test_a_record_that_is_json_but_not_an_object_is_damaged_not_a_crash(chat):  # noqa: F811
    """Valid JSON of the wrong shape (a list) is a damaged record: listed, deletable on its
    own, and it does not stop the other case sets and comparisons being listed or deleted."""
    lab, _ = chat
    set_id = make_set(lab)
    broken_set = make_set(lab)
    run_id = compared(lab, set_id)
    kept = compared(lab, set_id)
    (lab.data_dir / store.ROOT / "runs" / run_id / "record.json").write_text("[]")
    (lab.data_dir / store.ROOT / "sets" / f"{broken_set}.json").write_text("[]")
    assert lab.client.get("/api/outpost-chat").status_code == 200
    assert sorted(row["id"] for row in lab.client.get(SETS).json()) == sorted([set_id, broken_set])
    assert sorted(row["id"] for row in lab.client.get(RUNS).json()) == sorted([run_id, kept])
    preview = lab.client.get(f"{SETS}/{set_id}").json()
    assert [item["id"] for item in preview["items"]] == [kept, set_id]
    assert confirm(lab, f"{SETS}/{set_id}", preview).status_code == 200
    assert delete_item(lab.client, "outpost-chat-set", broken_set).status_code == 200
    assert delete_item(lab.client, "outpost-chat-comparison", run_id).status_code == 200
    assert not any(list((lab.data_dir / store.ROOT / part).iterdir()) for part in ("sets", "runs"))


def test_storage_lists_each_case_set_and_comparison_once(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    sets, runs = lab.client.get(SETS).json(), lab.client.get(RUNS).json()
    assert [row["id"] for row in sets] == [set_id] and [row["id"] for row in runs] == [run_id]
    assert sets[0]["note"] == "Deleting it also deletes its 1 comparison."
    row = next(item for item in lab.client.get("/api/storage").json()["items"] if item["type"] == "outpost_chat")
    assert sets[0]["bytes"] + runs[0]["bytes"] == row["bytes"]


def test_the_case_set_list_reads_each_comparison_once(chat, monkeypatch):  # noqa: F811
    """Not once for every case set, nor twice for each (lab-cr4)."""
    lab, _ = chat
    first, second = make_set(lab), make_set(lab)
    runs = [compared(lab, first), compared(lab, second), compared(lab, second)]
    reads = []
    real = store.load_run
    monkeypatch.setattr(store, "load_run", lambda data_dir, run_id: reads.append(run_id) or real(data_dir, run_id))
    rows = {row["id"]: row for row in lab.client.get(SETS).json()}
    assert sorted(reads) == sorted(runs)
    assert rows[first]["note"] == "Deleting it also deletes its 1 comparison."
    assert rows[second]["note"] == "Deleting it also deletes its 2 comparisons."


def test_unknown_or_invalid_ids_are_not_found(chat):  # noqa: F811
    lab, _ = chat
    for url in (f"{SETS}/{'0' * 32}", f"{SETS}/a.json", f"{SETS}/ABC", f"{RUNS}/{'0' * 32}", f"{RUNS}/x"):
        response = lab.client.get(url)
        assert response.status_code == 404 and response.json()["error"]["code"] == "deletion_not_found", url


def test_the_features_own_deletion_routes_are_gone(chat):  # noqa: F811
    lab, _ = chat
    set_id = make_set(lab)
    run_id = compared(lab, set_id)
    for method, path in (("get", f"/api/outpost-chat/sets/{set_id}/delete-preview"), ("post", f"/api/outpost-chat/sets/{set_id}/delete"),
                         ("get", f"/api/outpost-chat/runs/{run_id}/delete-preview"), ("post", f"/api/outpost-chat/runs/{run_id}/delete")):
        response = getattr(lab.client, method)(path, **({"json": {"runs": [run_id], "confirm": True, "token": "0"}} if method == "post" else {}))
        assert response.status_code in (404, 405), path
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200


def test_a_removal_cut_short_is_finished_in_the_case_set_and_comparison_folders():
    from modellab import deletion_kinds  # noqa: F401  (registers the kinds)

    kinds = {name: deletion.KINDS[name] for name in ("outpost-chat-set", "outpost-chat-comparison")}
    for kind in kinds.values():
        assert set(kind.staging) == {("outpost_chat", "sets"), ("outpost_chat", "runs")}
