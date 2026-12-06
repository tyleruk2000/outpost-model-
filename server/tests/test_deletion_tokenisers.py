"""Deleting a tokeniser through the shared helper (kind `tokeniser`): the same refusals as its
older route, and the same receipted removal (`staged_delete`)."""
import threading

from conftest import wait_for_tokeniser
from modellab.training.runs import RunStore


def _tokeniser(lab) -> tuple[dict, dict]:
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    made = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"})
    assert made.status_code == 200, made.text
    wait_for_tokeniser(lab, made.json()["id"])
    return dataset, made.json()


def test_a_tokeniser_is_previewed_and_deleted_and_its_dataset_stays(lab, monkeypatch):
    from modellab import staged_delete

    dataset, tokeniser = _tokeniser(lab)
    url = f"/api/deletions/tokeniser/{tokeniser['id']}"
    preview = lab.client.get(url).json()
    assert [item["path"] for item in preview["items"]] == [f"tokenisers/{tokeniser['id']}"]
    assert preview["items"][0]["name"] == f"Character tokeniser {tokeniser['id']}, fitted on “Sample”"
    assert preview["blocked"] is False and preview["files"] >= 1
    staged = []
    real = staged_delete.stage_delete
    monkeypatch.setattr(staged_delete, "stage_delete", lambda directory, **kw: staged.append(directory.name) or real(directory, **kw))
    done = lab.client.post(url, json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert staged == [tokeniser["id"]]  # the tokenisers' own receipted removal
    assert not (lab.data_dir / "tokenisers" / tokeniser["id"]).exists()
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 200


def test_a_tokeniser_a_run_uses_is_refused_with_the_run_named(lab):
    dataset, tokeniser = _tokeniser(lab)
    runs = RunStore(lab.data_dir)
    run = runs.create("gpt", {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]})
    runs.set_status(run.id, "finished")
    url = f"/api/deletions/tokeniser/{tokeniser['id']}"
    preview = lab.client.get(url).json()
    assert preview["blocked"] is True and preview["used_by"] == [f"run {run.id}"]
    refused = lab.client.post(url, json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert (lab.data_dir / "tokenisers" / tokeniser["id"] / "info.json").is_file()


def test_a_tokeniser_still_training_is_not_deleted(lab, monkeypatch):
    from modellab.tokenisers import fitting_input
    from modellab.tokenisers import store as tokenisers

    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    entered, release = threading.Event(), threading.Event()
    capture = fitting_input.capture

    def held_read(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return capture(*args, **kwargs)

    monkeypatch.setattr(tokenisers, "CHAR_IN_REQUEST_CHARS", 0)
    monkeypatch.setattr(fitting_input, "capture", held_read)
    try:
        tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
        assert entered.wait(10)
        shown = lab.client.get(f"/api/deletions/tokeniser/{tokeniser['id']}").json()
        assert shown["blocked"] is True and shown["working"] == "This tokeniser is still training"
        refused = lab.client.post(f"/api/deletions/tokeniser/{tokeniser['id']}", json={"token": shown["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    finally:
        release.set()
    wait_for_tokeniser(lab, tokeniser["id"])
    assert (lab.data_dir / "tokenisers" / tokeniser["id"]).is_dir()


def test_an_id_that_is_not_a_tokeniser_is_not_found(lab):
    for bad in ("..", "0" * 12, "not-an-id"):
        assert lab.client.get(f"/api/deletions/tokeniser/{bad}").status_code == 404, bad


def test_the_kind_names_the_folder_it_removes_from():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["tokeniser"].staging == (("tokenisers",),)
