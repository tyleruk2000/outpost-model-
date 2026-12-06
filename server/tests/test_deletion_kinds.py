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


def _write_run(lab, run_id: str, config: dict) -> None:
    import json

    folder = lab.data_dir / "runs" / run_id
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"id": run_id, "kind": "embedding", "config": config}))


def test_an_embedding_corpus_and_its_draft_are_deleted_together_after_a_preview(lab):
    saved = lab.client.post("/api/embeddings/bundles/authored").json()
    bundle_id = saved["bundle_id"]
    drafts = lab.data_dir / "embedding_corpora" / "drafts"
    drafts.mkdir(parents=True)
    (drafts / f"{bundle_id}.json").write_text("{}")
    listed = lab.client.get("/api/deletions/embedding-corpus").json()
    assert [row["id"] for row in listed] == [bundle_id] and listed[0]["draft"] is True and listed[0]["used_by"] == []
    preview = lab.client.get(f"/api/deletions/embedding-corpus/{bundle_id}").json()
    assert [item["kind"] for item in preview["items"]] == ["grading draft", "embedding corpus"]
    assert preview["items"][1]["name"] == f"Embedding corpus “{saved['label']}”"
    assert preview["bytes"] == listed[0]["bytes"]
    done = lab.client.post(f"/api/deletions/embedding-corpus/{bundle_id}", json={"token": preview["token"]})
    assert done.status_code == 200
    assert lab.client.get(f"/api/embeddings/bundles/{bundle_id}").status_code == 404
    assert not (drafts / f"{bundle_id}.json").exists()


def test_a_corpus_a_run_trained_on_is_refused_with_the_run_named(lab):
    bundle_id = lab.client.post("/api/embeddings/bundles/authored").json()["bundle_id"]
    _write_run(lab, "0123456789ab", {"pair_bundle_id": bundle_id})
    _write_run(lab, "ba9876543210", {"pair_bundle_id": "pair_" + "0" * 64})
    preview = lab.client.get(f"/api/deletions/embedding-corpus/{bundle_id}").json()
    assert preview["blocked"] is True and preview["used_by"] == ["run 0123456789ab"]
    refused = lab.client.post(f"/api/deletions/embedding-corpus/{bundle_id}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert "run 0123456789ab" in refused.json()["error"]["message"]
    assert lab.client.get(f"/api/embeddings/bundles/{bundle_id}").status_code == 200


def test_a_run_record_that_cannot_be_read_holds_the_corpus(lab):
    bundle_id = lab.client.post("/api/embeddings/bundles/authored").json()["bundle_id"]
    (lab.data_dir / "runs" / "0123456789ab").mkdir(parents=True)
    (lab.data_dir / "runs" / "0123456789ab" / "config.json").write_text("not json")
    preview = lab.client.get(f"/api/deletions/embedding-corpus/{bundle_id}").json()
    assert preview["used_by"] == ["run 0123456789ab (its record could not be read)"]


def test_minilm_exports_comparisons_and_older_reports_are_listed_and_deleted(lab):
    import json

    exports = lab.data_dir / "minilm-exports"
    export_id = "all-minilm-l6-v2-tuned-" + "a" * 64
    onnx_id = f"onnx-0123456789ab-8-{'b' * 64}-channel"
    for name in (export_id, onnx_id):
        (exports / name).mkdir(parents=True)
        (exports / name / "model.bin").write_bytes(b"x" * 100)
    reports = exports / "retrieval-development"
    for digest in ("c" * 64, "d" * 64):
        (reports / digest).mkdir(parents=True)
        (reports / digest / "development-report.json").write_text("{}")
    (reports / "latest.json").write_text(json.dumps("d" * 64))
    (exports / "something-else").mkdir()
    listed = {row["id"]: row for row in lab.client.get("/api/deletions/minilm-file").json()}
    assert set(listed) == {export_id, onnx_id, "older-development-reports"}
    assert listed[onnx_id]["name"] == "ONNX comparison of run 0123456789ab at update 8 (one scale per output channel)"
    assert listed[export_id]["bytes"] == 100
    older = lab.client.get("/api/deletions/minilm-file/older-development-reports").json()
    assert [item["path"] for item in older["items"]] == [f"minilm-exports/retrieval-development/{'c' * 64}"]
    assert lab.client.post("/api/deletions/minilm-file/older-development-reports", json={"token": older["token"]}).status_code == 200
    assert (reports / ("d" * 64)).is_dir() and not (reports / ("c" * 64)).exists()
    for item_id in (export_id, onnx_id):
        preview = lab.client.get(f"/api/deletions/minilm-file/{item_id}").json()
        assert lab.client.post(f"/api/deletions/minilm-file/{item_id}", json={"token": preview["token"]}).status_code == 200
        assert not (exports / item_id).exists()
    assert (exports / "something-else").is_dir()
    assert lab.client.get("/api/deletions/minilm-file/something-else").status_code == 404
    assert lab.client.get("/api/deletions/minilm-file").json() == []


def test_practice_attempts_have_a_catalogue_for_storage(lab):
    saved = lab.client.post("/api/knowledge/practice/search", json={"case_id": "follow-up"}).json()
    rows = lab.client.get("/api/deletions/practice-attempt").json()
    assert [row["id"] for row in rows] == [saved["id"]] and rows[0]["bytes"] > 0
    assert rows[0]["name"].startswith("Practice search for “")


def test_no_report_is_offered_as_older_while_the_latest_receipt_cannot_be_read(lab):
    reports = lab.data_dir / "minilm-exports" / "retrieval-development"
    for digest in ("c" * 64, "d" * 64):
        (reports / digest).mkdir(parents=True)
        (reports / digest / "development-report.json").write_text("{}")
    for receipt in ("not json", '"' + "e" * 64 + '"', "{}"):
        (reports / "latest.json").write_text(receipt)
        assert lab.client.get("/api/deletions/minilm-file/older-development-reports").status_code == 404
        assert lab.client.get("/api/deletions/minilm-file").json() == []
    (reports / "latest.json").unlink()
    assert lab.client.get("/api/deletions/minilm-file/older-development-reports").status_code == 404


def _write_tree(lab, tree_id: str, run_id: str = "0123456789ab", extra: dict | None = None) -> None:
    import json

    folder = lab.data_dir / "model_tree" / tree_id
    folder.mkdir(parents=True)
    (folder / "tree.json").write_text(json.dumps({"id": tree_id, "made_at": "2026-12-06T10:00:00", "fine_tune_run": run_id,
                                                  "private": False, "dataset": None, "recipe": {"rank": 4}, **(extra or {})}))
    (folder / "base.safetensors").write_bytes(b"0" * 100)


def test_a_model_tree_is_listed_and_deleted_after_a_preview_and_its_fine_tune_stays(lab):
    tree_id, kept = "a" * 32, "b" * 32
    _write_tree(lab, tree_id)
    _write_tree(lab, kept)
    _write_run(lab, "0123456789ab", {"native_fine_tuning": {"version": 1}})
    listed = {row["id"]: row for row in lab.client.get("/api/deletions/model-tree").json()}
    assert set(listed) == {tree_id, kept}
    assert listed[tree_id]["name"] == "Model tree grown from fine-tune 0123456789ab (adapter rank 4)"
    assert listed[tree_id]["used_by"] == [] and listed[tree_id]["bytes"] > 100
    preview = lab.client.get(f"/api/deletions/model-tree/{tree_id}").json()
    assert [item["path"] for item in preview["items"]] == [f"model_tree/{tree_id}"] and preview["files"] == 2
    assert preview["blocked"] is False
    done = lab.client.post(f"/api/deletions/model-tree/{tree_id}", json={"token": preview["token"]})
    assert done.status_code == 200
    assert not (lab.data_dir / "model_tree" / tree_id).exists()
    assert (lab.data_dir / "model_tree" / kept / "tree.json").is_file()
    assert (lab.data_dir / "runs" / "0123456789ab" / "config.json").is_file()
    assert [tree["id"] for tree in lab.client.get("/api/model-tree/trees").json()] == [kept]


def test_a_model_tree_another_tree_or_a_run_names_is_refused_with_the_reason(lab):
    tree_id = "c" * 32
    _write_tree(lab, tree_id)
    _write_tree(lab, "d" * 32, extra={"grown_from_tree": tree_id})
    _write_run(lab, "0123456789ab", {"model_tree_id": tree_id})
    preview = lab.client.get(f"/api/deletions/model-tree/{tree_id}").json()
    assert preview["blocked"] is True and preview["used_by"] == [f"model tree {'d' * 32}", "run 0123456789ab"]
    refused = lab.client.post(f"/api/deletions/model-tree/{tree_id}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert "model tree " + "d" * 32 in refused.json()["error"]["message"]
    assert (lab.data_dir / "model_tree" / tree_id / "tree.json").is_file()


def test_no_model_tree_is_deleted_while_a_tree_is_growing(lab, monkeypatch):
    tree_id = "e" * 32
    _write_tree(lab, tree_id)
    preview = lab.client.get(f"/api/deletions/model-tree/{tree_id}").json()
    monkeypatch.setattr(lab.app.state.model_tree, "busy", lambda: True)
    shown = lab.client.get(f"/api/deletions/model-tree/{tree_id}").json()
    assert shown["blocked"] is True and shown["working"] == "A tree is growing in this lab"
    refused = lab.client.post(f"/api/deletions/model-tree/{tree_id}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert (lab.data_dir / "model_tree" / tree_id).is_dir()


def test_a_model_tree_id_that_is_not_a_tree_or_is_a_link_is_refused(lab, tmp_path):
    for bad in ("..", "%2e%2e", "A" * 32, "f" * 31, "f" * 32):
        assert lab.client.get(f"/api/deletions/model-tree/{bad}").status_code == 404, bad
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "tree.json").write_text("{}")
    (lab.data_dir / "model_tree").mkdir(exist_ok=True)
    (lab.data_dir / "model_tree" / ("9" * 32)).symlink_to(outside, target_is_directory=True)
    refused = lab.client.get(f"/api/deletions/model-tree/{'9' * 32}")
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_not_ours"
    assert (outside / "tree.json").is_file()


def test_every_kind_names_the_folders_it_removes_from_so_a_cut_short_removal_is_finished():
    """`deletion.sweep` empties `.deleting-confirmed-*` only in the folders kinds declare."""
    from modellab import deletion, deletion_kinds  # noqa: F401

    for name in ("practice-attempt", "upload", "embedding-corpus", "minilm-file", "thinking-run", "model-tree"):
        staging = deletion.KINDS[name].staging
        assert staging, name
        assert all(place and all(part and "/" not in part and part not in (".", "..") for part in place) for place in staging), name
