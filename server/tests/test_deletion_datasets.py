"""Deleting a dataset through the shared helper (kind `dataset`): kept while a tokeniser
fitted on it or a run training on it exists, refused while work is on it, and removed by
the datasets' own `delete_dataset` (its token files and downloads go with it)."""
from conftest import wait_for_tokeniser
from modellab.datasets import store
from test_datasets import post_sources, wait_built


def _dataset(lab, name="Sample") -> dict:
    made = post_sources(lab, [{"type": "text", "title": "notes", "text": "Some words to keep. " * 40}], name=name)
    assert made.status_code in (200, 201, 202), made.text
    info = wait_built(lab, made.json()["id"])
    assert info.status == "ready", info.error
    return made.json()


def test_a_dataset_is_previewed_and_deleted_by_the_datasets_own_removal(lab, monkeypatch):
    dataset = _dataset(lab)
    kept = _dataset(lab, "Kept")
    url = f"/api/deletions/dataset/{dataset['id']}"
    preview = lab.client.get(url).json()
    assert [item["path"] for item in preview["items"]] == [f"datasets/{dataset['id']}"]
    assert preview["items"][0]["name"] == "Dataset “Sample”" and preview["blocked"] is False
    called = []
    real = store.delete_dataset
    monkeypatch.setattr(store, "delete_dataset", lambda data_dir, dataset_id: called.append(dataset_id) or real(data_dir, dataset_id))
    done = lab.client.post(url, json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert called == [dataset["id"]]
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 404
    assert lab.client.get(f"/api/datasets/{kept['id']}").status_code == 200


def test_a_dataset_is_kept_while_a_tokeniser_fitted_on_it_exists(lab):
    dataset = _dataset(lab)
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for_tokeniser(lab, tokeniser["id"])
    url = f"/api/deletions/dataset/{dataset['id']}"
    preview = lab.client.get(url).json()
    assert preview["blocked"] is True and preview["used_by"] == [f"tokeniser {tokeniser['id']}"]
    refused = lab.client.post(url, json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 200


def test_a_dataset_a_task_is_reading_is_not_deleted(lab):
    dataset = _dataset(lab)
    url = f"/api/deletions/dataset/{dataset['id']}"
    preview = lab.client.get(url).json()
    key = (lab.data_dir.resolve(), dataset["id"])
    store._readers[key] += 1
    try:
        shown = lab.client.get(url).json()
        assert shown["blocked"] is True and shown["working"] == "A task is using this dataset"
        refused = lab.client.post(url, json={"token": preview["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    finally:
        store._readers[key] -= 1
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 200


def test_an_id_that_is_not_a_dataset_is_not_found(lab):
    for bad in ("..", "0" * 12, "not-an-id"):
        assert lab.client.get(f"/api/deletions/dataset/{bad}").status_code == 404, bad


def test_the_kind_names_the_folder_it_removes_from():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["dataset"].staging == (("datasets",),)
