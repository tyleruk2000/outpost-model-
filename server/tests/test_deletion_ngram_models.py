"""Deleting a saved n-gram model through the shared helper (kind `ngram-model`)."""
from test_ngram_service import BASE, fit, finished, inputs
from shared_deletion import delete_item


def test_a_saved_model_is_previewed_and_deleted_and_leaves_the_catalogue(lab):
    _, model_id = fit(lab, inputs(lab))
    preview = lab.client.get(f"/api/deletions/ngram-model/{model_id}").json()
    assert [item["path"] for item in preview["items"]] == [f"ngram/{model_id}.json"]
    assert preview["items"][0]["name"] == "Saved n-gram model of “Local writing” (trigram)"
    assert preview["blocked"] is False and preview["files"] == 1
    assert preview["bytes"] == (lab.data_dir / "ngram" / f"{model_id}.json").stat().st_size
    done = lab.client.post(f"/api/deletions/ngram-model/{model_id}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert lab.client.get(BASE + "/models").json()["models"] == []
    assert lab.client.get(f"{BASE}/models/{model_id}").status_code == 404


def test_a_damaged_model_can_be_deleted_through_the_helper(lab):
    bad = "aaaaaaaaaaaa4aaabaaaaaaaaaaaaaaa"
    (lab.data_dir / "ngram").mkdir()
    (lab.data_dir / "ngram" / (bad + ".json")).write_text('{"version":99}')
    preview = lab.client.get(f"/api/deletions/ngram-model/{bad}").json()
    assert preview["items"][0]["name"] == "Saved n-gram model (its header could not be read)"
    assert lab.client.post(f"/api/deletions/ngram-model/{bad}", json={"token": preview["token"]}).status_code == 200
    assert not (lab.data_dir / "ngram" / (bad + ".json")).exists()


def test_a_model_in_use_is_not_deleted(lab):
    from threading import Event

    _, mid = fit(lab, inputs(lab))
    preview = lab.client.get(f"/api/deletions/ngram-model/{mid}").json()
    reached, release = Event(), Event()

    def score(job):
        reached.set()
        assert release.wait(10)
        job.complete({"model_id": mid})
    job_id = lab.app.state.ngram.start("scoring", score, model_id=mid)
    try:
        assert reached.wait(5)
        shown = lab.client.get(f"/api/deletions/ngram-model/{mid}").json()
        assert shown["blocked"] is True and shown["working"] == "Work is running on this saved model"
        refused = lab.client.post(f"/api/deletions/ngram-model/{mid}", json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    finally:
        release.set()
    assert finished(lab, job_id)["state"] == "completed"
    assert (lab.data_dir / "ngram" / f"{mid}.json").is_file()


def test_an_id_that_is_not_a_model_or_a_linked_collection_is_refused(lab, tmp_path):
    for bad in ("..", "0" * 32, "aaaaaaaaaaaa4aaabaaaaaaaaaaaaaab"):
        assert lab.client.get(f"/api/deletions/ngram-model/{bad}").status_code == 404, bad
    outside = tmp_path / "outside"
    outside.mkdir()
    model_id = "aaaaaaaaaaaa4aaabaaaaaaaaaaaaaaa"
    (outside / (model_id + ".json")).write_bytes(b"keep")
    (lab.data_dir / "ngram").symlink_to(outside)
    assert lab.client.get(f"/api/deletions/ngram-model/{model_id}").status_code == 409
    assert (outside / (model_id + ".json")).read_bytes() == b"keep"


def test_the_confirmed_deletion_removes_through_the_helper(lab, monkeypatch):
    from modellab import deletion

    _, mid = fit(lab, inputs(lab))
    removed = []
    real = deletion.remove
    monkeypatch.setattr(deletion, "remove", lambda data_dir, items: (removed.extend(items), real(data_dir, items)))
    assert delete_item(lab.client, "ngram-model", mid).status_code == 200
    assert [item.path for item in removed] == [("ngram", f"{mid}.json")]
    assert not (lab.data_dir / "ngram" / f"{mid}.json").exists()


def test_the_kind_names_the_folder_it_removes_from():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["ngram-model"].staging == (("ngram",),)
