"""Deleting a saved recorder capture through the shared helper (kind `recorder-session`).
The older direct DELETE /api/recorder/sessions/<id>, which skipped the preview, was removed
on 18 December 2026; its refusals are tested in test_recorder_service.py through this path."""
from test_recorder_service import BASE, act, ask, recorder, settled, start  # noqa: F401  (the recorder fixture)


def stopped_capture(lab):
    sid = start(lab)
    ask(lab, sid)
    settled(lab)
    act(lab, "/stop", {"session_id": sid})
    settled(lab)
    return sid


def test_a_stopped_capture_is_previewed_listed_and_deleted(recorder):  # noqa: F811
    lab, rt = recorder
    sid = stopped_capture(lab)
    folder = rt.capture_root / sid
    rows = lab.client.get("/api/deletions/recorder-session").json()
    assert [row["id"] for row in rows] == [sid]
    preview = lab.client.get(f"/api/deletions/recorder-session/{sid}").json()
    [item] = preview["items"]
    assert item["path"] == f"captures/{sid}" and item["name"].startswith(f"Saved capture {sid} with fixture:local, ")
    assert preview["blocked"] is False and preview["bytes"] == rows[0]["bytes"]
    assert preview["bytes"] == sum(path.stat().st_size for path in folder.iterdir())
    done = lab.client.post(f"/api/deletions/recorder-session/{sid}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert done.json()["cleanup_pending"] is False
    assert not folder.exists() and lab.client.get(f"{BASE}/sessions/{sid}").status_code == 404
    assert lab.client.get("/api/deletions/recorder-session").json() == []


def test_the_running_session_is_shown_as_busy_and_refused(recorder):  # noqa: F811
    lab, rt = recorder
    sid = start(lab)
    ask(lab, sid)
    settled(lab)
    preview = lab.client.get(f"/api/deletions/recorder-session/{sid}").json()
    assert preview["blocked"] is True and preview["working"].startswith("This session is the running Outpost instance")
    refused = lab.client.post(f"/api/deletions/recorder-session/{sid}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert (rt.capture_root / sid).is_dir()


def test_the_direct_delete_route_is_gone(recorder):  # noqa: F811
    lab, rt = recorder
    sid = stopped_capture(lab)
    response = lab.client.delete(f"{BASE}/sessions/{sid}")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "not_found")
    assert (rt.capture_root / sid).is_dir()


def test_an_unknown_or_invalid_capture_is_not_found(recorder):  # noqa: F811
    lab, _ = recorder
    for sid in ("missing", ".hidden", "a" * 97):
        response = lab.client.get(f"/api/deletions/recorder-session/{sid}")
        assert response.status_code == 404, sid
