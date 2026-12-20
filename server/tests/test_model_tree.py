"""Grow a real model tree from a real native fine-tune on disposable authored notes."""

import time

import numpy as np

from modellab.model_tree import files
from test_native_fine_tuning import admit, authored_inputs, inventory, prepared, selection
from test_runs_api import wait_for_status

GROW = "/api/model-tree/grow"


def fine_tune(lab, tmp_path, **changes):
    parent, _, new_data = authored_inputs(lab, tmp_path, **changes)
    request = selection(lab, parent, new_data, confirm_private=changes.get("private_parent", False)
                        or changes.get("private_data", False))
    child_id = admit(lab, request, prepared(lab, request))
    child = wait_for_status(lab.client, child_id, "finished", "failed")
    assert child["status"] == "finished", child["error"]
    return parent, child


def wait(lab, job_id, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = lab.client.get(f"/api/model-tree/jobs/{job_id}").json()
        if status["state"] != "running":
            return status
        time.sleep(0.05)
    raise AssertionError("The tree did not finish growing.")


def test_a_grown_tree_measures_every_branch_and_changes_nothing_it_read(lab, tmp_path):
    parent, child = fine_tune(lab, tmp_path)
    before = {run: inventory(lab.data_dir / "runs" / run) for run in (parent["id"], child["id"])}
    response = lab.client.post(GROW, json={"run_id": child["id"], "rank": 2})
    assert response.status_code == 200, response.json()
    status = wait(lab, response.json()["job_id"])
    assert status["state"] == "completed", status
    tree = lab.client.get(f"/api/model-tree/trees/{status['tree_id']}").json()

    nodes = {node["id"]: node for node in tree["nodes"]}
    assert list(nodes) == ["base", "fine_tune", "adapter", "merged", "average", "int8", "int4"]
    assert nodes["merged"]["parents"] == ["base", "adapter"]
    assert tree["native_fine_tuning"]["source"]["run_id"] == parent["id"]
    # The full fine-tune's held-back loss is the run's own last validation loss: same windows.
    assert abs(nodes["fine_tune"]["held_back_loss"] - child["last_val_loss"]) < 1e-6
    # The adapter learns R * (I + O) numbers per adapted layer: qkv (48, 16) and proj (16, 16).
    assert nodes["adapter"]["learned"] == 2 * (16 + 48) + 2 * (16 + 16)
    assert nodes["adapter"]["changed"] == 0 and nodes["fine_tune"]["changed"] > 0
    assert nodes["merged"]["changed"] > 0
    assert tree["merge_check"]["within"] and tree["merge_check"]["max_logit_difference"] <= 1e-4
    assert abs(nodes["merged"]["held_back_loss"] - nodes["adapter"]["held_back_loss"]) < 1e-4
    sizes = {name: node["file_bytes"] for name, node in nodes.items()}
    assert sizes["adapter"] < sizes["int4"] < sizes["int8"] < sizes["base"] == sizes["fine_tune"] == sizes["merged"]
    assert nodes["adapter"]["files"] == ["base.safetensors", "adapter.safetensors"]
    # The full change is full rank; the adapter's change has at most `rank` directions.
    adapter_values = tree["layer"]["adapter_singular_values"]
    assert sum(value > 1e-6 * max(adapter_values[0], 1e-30) for value in adapter_values) <= 2
    assert tree["layer"]["a_shape"] == [2, 16] and tree["layer"]["b_shape"] == [16, 2]
    row = tree["row"]
    assert max(abs(a - b) for a, b in zip(row["original"], row["int4"]["values"])) <= row["int4"]["scale"]

    folder = lab.data_dir / "model_tree" / tree["id"]
    for node in nodes.values():
        for name in node["files"]:
            assert (folder / name).is_file()
        assert (folder / node["files"][-1]).stat().st_size == node["file_bytes"]
    adapter, metadata = files.read((folder / "adapter.safetensors").read_bytes())
    assert metadata["kind"] == "adapter" and metadata["rank"] == "2"
    assert adapter["blocks.0.attn.qkv.lora_B.weight"].shape == (48, 2)
    base, _ = files.read((folder / "base.safetensors").read_bytes())
    assert base["blocks.0.attn.qkv.weight"].dtype == np.float32
    assert {run: inventory(lab.data_dir / "runs" / run) for run in before} == before

    listed = lab.client.get("/api/model-tree/trees").json()
    assert [entry["id"] for entry in listed] == [tree["id"]]


def test_private_data_needs_confirmation_to_grow_and_to_open(lab, tmp_path):
    _, child = fine_tune(lab, tmp_path, private_data=True)
    refused = lab.client.post(GROW, json={"run_id": child["id"]})
    status = wait(lab, refused.json()["job_id"])
    assert status["state"] == "failed" and status["error"]["code"] == "private_training_data"
    assert not (lab.data_dir / "model_tree").exists() or not any((lab.data_dir / "model_tree").iterdir())
    status = wait(lab, lab.client.post(GROW, json={"run_id": child["id"], "confirm_private": True}).json()["job_id"])
    assert status["state"] == "completed", status
    closed = lab.client.get(f"/api/model-tree/trees/{status['tree_id']}")
    assert closed.status_code == 403 and closed.json()["error"]["code"] == "private_training_data"
    assert lab.client.get(f"/api/model-tree/trees/{status['tree_id']}?confirm_private=true").status_code == 200


def test_the_adapter_says_its_learning_rate_as_a_plain_decimal(lab, tmp_path):
    """0.00005, not 5e-05: the learner reads it beside the tree (lab-1tt)."""
    _, child = fine_tune(lab, tmp_path)
    status = wait(lab, lab.client.post(GROW, json={"run_id": child["id"], "rank": 1, "learning_rate": 0.00005}).json()["job_id"])
    assert status["state"] == "completed", status
    tree = lab.client.get(f"/api/model-tree/trees/{status['tree_id']}").json()
    adapter = next(node for node in tree["nodes"] if node["id"] == "adapter")
    assert adapter["how"].endswith("batches, learning rate 0.00005.")


def test_only_finished_native_fine_tunes_grow_and_bad_requests_are_refused(lab, tmp_path):
    parent, _ = fine_tune(lab, tmp_path)
    status = wait(lab, lab.client.post(GROW, json={"run_id": parent["id"]}).json()["job_id"])
    assert status["error"]["code"] == "model_tree_not_fine_tune"
    assert lab.client.post(GROW, json={"run_id": parent["id"], "rank": 3}).status_code == 422
    assert lab.client.post(GROW, json={"run_id": "../x"}).status_code == 422
    assert lab.client.get("/api/model-tree/trees/..%2Fruns").status_code in (404, 422)
    assert lab.client.get("/api/model-tree/trees/" + "a" * 32).status_code == 404


def test_a_stopped_job_keeps_nothing(lab, tmp_path, monkeypatch):
    from modellab.model_tree import build

    _, child = fine_tune(lab, tmp_path)
    original = build.estimate_loss
    gate = {"calls": 0}

    def slow(*args):
        gate["calls"] += 1
        time.sleep(0.3)
        return original(*args)

    monkeypatch.setattr(build, "estimate_loss", slow)
    job = lab.client.post(GROW, json={"run_id": child["id"]}).json()["job_id"]
    while gate["calls"] == 0:
        time.sleep(0.01)
    lab.client.post(f"/api/model-tree/jobs/{job}/cancel")
    assert wait(lab, job)["state"] == "cancelled"
    folder = lab.data_dir / "model_tree"
    assert not folder.exists() or list(folder.iterdir()) == []
