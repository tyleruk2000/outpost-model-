"""Every failure reaches the browser in the lab's error shape, and damaged files are
errors that name what is damaged."""

import pytest
from fastapi.testclient import TestClient

from conftest import TINY_RUN_CONFIG
from modellab.training.runs import RunStore


def test_an_unexpected_error_has_the_lab_error_shape_and_no_exception_text(lab, monkeypatch, caplog):
    import modellab.app

    def broken() -> list[str]:
        raise RuntimeError("the contents of /home/someone/diary.md")

    monkeypatch.setattr(modellab.app, "available_devices", broken)
    with TestClient(lab.app, raise_server_exceptions=False) as client:
        response = client.get("/api/system")
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert "RuntimeError" in error["message"] and error["hint"]
    assert "diary" not in response.text
    # The details are in the server's log instead.
    assert "diary" in caplog.text


@pytest.fixture
def stored_run(lab):
    """A run with a ready character tokeniser and one checkpoint file, not trained."""
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    run = RunStore(lab.data_dir).create(
        "gpt", {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}
    )
    RunStore(lab.data_dir).set_status(run.id, "stopped")
    return run, tokeniser


@pytest.mark.filterwarnings("ignore::UserWarning")  # the last is a pickle of a bare number
@pytest.mark.parametrize("contents", [b"", b"PK\x03\x04 not really a checkpoint", b"\x80\x04K\x05."])
def test_a_damaged_checkpoint_is_checkpoint_unreadable(lab, stored_run, contents):
    run, _ = stored_run
    RunStore(lab.data_dir).checkpoint_path(run.id, 5).write_bytes(contents)
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "step": 5, "text": "the"})
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "checkpoint_unreadable"
    assert "step_5.pt" in error["message"] and error["hint"] == "Open another checkpoint"


def test_a_damaged_run_is_an_error_on_its_own_route_and_left_out_of_the_list(lab, stored_run):
    run, _ = stored_run
    (lab.data_dir / "runs" / run.id / "status.json").write_text("{", encoding="utf-8")
    response = lab.client.get(f"/api/runs/{run.id}")
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "run_unreadable" and run.id in error["message"]
    assert "data folder" in error["hint"]
    assert lab.client.get("/api/runs").status_code == 200


def test_a_damaged_tokeniser_is_an_error_naming_it(lab, stored_run):
    _, tokeniser = stored_run
    (lab.data_dir / "tokenisers" / tokeniser["id"] / "info.json").write_text('{"id": 3}', encoding="utf-8")
    response = lab.client.get(f"/api/tokenisers/{tokeniser['id']}")
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "tokeniser_unreadable" and tokeniser["id"] in error["message"]
    assert "Delete" in error["hint"]
    assert lab.client.get("/api/tokenisers").json() == []


def test_a_damaged_dataset_is_an_error_naming_it(lab):
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    (lab.data_dir / "datasets" / dataset["id"] / "info.json").write_text("[]", encoding="utf-8")
    response = lab.client.get(f"/api/datasets/{dataset['id']}")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "dataset_unreadable"

@pytest.mark.parametrize(("failure", "code"), [
    (PermissionError("private/path"), "checkpoint_access_denied"),
    (MemoryError("private/path"), "out_of_memory"),
    (OSError("private/path"), "checkpoint_read_failed"),
])
def test_checkpoint_resource_errors_do_not_blame_the_file(lab, stored_run, monkeypatch, failure, code):
    import torch

    run, _ = stored_run
    RunStore(lab.data_dir).checkpoint_path(run.id, 5).touch()
    def unavailable(*args, **kwargs):
        raise failure
    monkeypatch.setattr(torch, "load", unavailable)
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "step": 5, "text": "the"})
    error = response.json()["error"]
    assert error["code"] == code and error["hint"]
    assert "damaged" not in response.text and "private/path" not in response.text


def test_truncated_legacy_checkpoint_gets_a_recoverable_error(lab, stored_run):
    import io
    import torch

    run, _ = stored_run
    saved = io.BytesIO()
    torch.save({"model": {}, "config": {}}, saved, _use_new_zipfile_serialization=False)
    RunStore(lab.data_dir).checkpoint_path(run.id, 5).write_bytes(saved.getvalue()[:30])
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "step": 5, "text": "the"})
    error = response.json()["error"]
    assert error["code"] == "checkpoint_unreadable" and error["hint"] == "Open another checkpoint"
