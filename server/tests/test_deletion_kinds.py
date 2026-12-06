"""The record kinds deleted through the shared helper (modellab/deletion_kinds.py)."""
from modellab.datasets import builds


def upload(lab, name: str, data: bytes) -> dict:
    sent = lab.client.post("/api/uploads", files={"file": (name, data, "application/octet-stream")})
    assert sent.status_code == 200, sent.text
    return sent.json()


def test_temporary_uploads_are_listed_with_their_sizes_and_deleted_after_a_preview(lab):
    kept = upload(lab, "keep.txt", b"keep me")
    gone = upload(lab, "gone.txt", b"0123456789")
    listed = lab.client.get("/api/deletions/upload").json()
    assert {row["id"]: row["name"] for row in listed} == {kept["id"]: "keep.txt", gone["id"]: "gone.txt"}
    row = next(row for row in listed if row["id"] == gone["id"])
    assert row["bytes"] > 10 and row["keep_hours"] == 24 and row["in_use"] is None  # the file and its description
    preview = lab.client.get(f"/api/deletions/upload/{gone['id']}").json()
    assert [item["path"] for item in preview["items"]] == [f"uploads/{gone['id']}"]
    assert preview["bytes"] == row["bytes"] and preview["files"] == 2
    done = lab.client.post(f"/api/deletions/upload/{gone['id']}", json={"token": preview["token"]})
    assert done.status_code == 200
    assert not (lab.data_dir / "uploads" / gone["id"]).exists()
    assert (lab.data_dir / "uploads" / kept["id"]).is_dir()
    assert [row["id"] for row in lab.client.get("/api/deletions/upload").json()] == [kept["id"]]


def test_an_upload_a_dataset_is_being_made_from_is_not_deleted(lab):
    held = upload(lab, "held.txt", b"in use")
    preview = lab.client.get(f"/api/deletions/upload/{held['id']}").json()
    key = (lab.data_dir, "test-request")
    with builds._builds_lock:
        builds._request_uploads[key] = {held["id"]}
    try:
        shown = lab.client.get(f"/api/deletions/upload/{held['id']}").json()
        assert shown["blocked"] is True and shown["working"] == "A dataset is being made from this upload"
        refused = lab.client.post(f"/api/deletions/upload/{held['id']}", json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] in {"upload_in_use", "deletion_busy"}
    finally:
        with builds._builds_lock:
            del builds._request_uploads[key]
    assert (lab.data_dir / "uploads" / held["id"]).is_dir()


def test_an_unknown_upload_is_not_found(lab):
    assert lab.client.get("/api/deletions/upload/000000000000").status_code == 404
    assert lab.client.get("/api/deletions/upload/not-an-id").status_code == 404
