"""Real native parent and descendant runs on disposable authored notes."""

from shared_deletion import delete_item
import asyncio
import errno
import hashlib
import json
import threading

import pytest
import torch
from conftest import TINY_RUN_CONFIG, running_lab

from modellab.datasets.store import load_split
from modellab.downloads.safefs import Folder
from modellab.fine_tuning import native
from modellab.inspect import checkpoint
from modellab.tokenisers.store import read_ready_tokeniser
from modellab.training import loop
from modellab.training.runs import RunStore
from test_runs_api import get_run, start, wait_for_status
from test_training_lesson import assert_tensors_equal

PREVIEW = "/api/fine-tuning/native/preview"
RUNS = "/api/fine-tuning/native/runs"
RECIPE = {"steps": 4, "learning_rate": 0.001, "seed": 73}


def dataset(lab, tmp_path, key, train_text, val_text, *, private=False):
    source = tmp_path / key
    source.mkdir()
    train_chars = 9 * len(val_text)
    prefix = (train_text * (train_chars // len(train_text) + 1))[:train_chars]
    (source / "notes.txt").write_text(prefix + val_text, encoding="utf-8")
    response = lab.client.post("/api/datasets", json={
        "name": key, "source_dir": str(source), "private": private,
    })
    assert response.status_code == 200, response.json()
    assert response.json()["status"] == "ready", response.json()
    return response.json()["id"]


def authored_inputs(lab, tmp_path, *, private_parent=False, private_data=False,
                    val_text="def abc " * 3 + "d", train_text="fed cba ☀ " * 25, **changes):
    parent_data = dataset(lab, tmp_path, "parent", "abcdef " * 40, "fedcba " * 20, private=private_parent)
    dictionary = lab.client.post("/api/tokenisers", json={"dataset_id": parent_data, "type": "char"})
    assert dictionary.status_code == 200, dictionary.json()
    config = {
        **TINY_RUN_CONFIG, "dataset_id": parent_data, "tokeniser_id": dictionary.json()["id"],
        "steps": 2, "warmup_steps": 0, "n_layer": 1, "n_embd": 16, "block_size": 8,
        "batch_size": 2, "dropout": 0.35, "checkpoint_interval": 2, "snapshot_interval": 1,
        **changes,
    }
    run = start(lab, config)
    parent = wait_for_status(lab.client, run["id"], "finished", "failed")
    assert parent["status"] == "finished", parent["error"]
    new_data = dataset(lab, tmp_path, "new", train_text, val_text, private=private_data)
    return parent, config, new_data


def selection(lab, parent, new_data, *, step=1, format="snapshot", confirm_private=False):
    request = {"step": step, "format": format, "confirm_private": confirm_private}
    response = lab.client.post(f"/api/runs/{parent['id']}/model-state", json=request)
    assert response.status_code == 200, response.json()
    return {"run_id": parent["id"], "dataset_id": new_data, **request,
            "expected_revision": response.json()["revision"]}


def prepared(lab, request):
    response = lab.client.post(PREVIEW, json=request)
    assert response.status_code == 200, response.json()
    result = response.json()
    assert result["available"], result
    return result


def admit(lab, request, preview, **changes):
    response = lab.client.post(RUNS, json={
        **request, **RECIPE, "preparation_id": preview["preparation_id"], **changes,
    })
    assert response.status_code == 200, response.json()
    return response.json()["id"]


def saved(lab, run_id, step, *, snapshot=False):
    store = RunStore(lab.data_dir)
    path = store.snapshot_path(run_id, step) if snapshot else store.checkpoint_path(run_id, step)
    return loop.read_checkpoint(path)


def inventory(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_snapshot_starts_at_exact_parent_weights_and_encodes_new_targets(lab, tmp_path, monkeypatch):
    parent, parent_config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    run_folder = lab.data_dir / "runs" / parent["id"]
    before = inventory(run_folder)
    original = read_ready_tokeniser(lab.data_dir, parent_config["tokeniser_id"])
    dictionary_folder = lab.data_dir / "tokenisers" / original.id
    dictionary_before = inventory(dictionary_folder)
    dataset_before = inventory(lab.data_dir / "datasets" / parent_config["dataset_id"])
    preview = prepared(lab, request)

    assert preview["source"]["revision"] == request["expected_revision"]
    assert preview["source"]["architecture"]["block_size"] == 8
    assert preview["source"]["tokeniser"]["sha256"] == original.sha256
    train = preview["split_preview"]["train"]
    assert train["unknown_tokens"] == 22
    assert preview["split_preview"]["val"]["unknown_tokens"] == 0
    ids = original.tokeniser.encode("fed cba ☀ ")
    assert [(pair["input"]["id"], pair["target"]["id"]) for pair in train["first_pairs"][:8]] == list(
        zip(ids[:8], ids[1:9])
    )
    assert train["first_pairs"][7]["target"]["unknown"]
    assert len(lab.client.get("/api/runs").json()) == 1

    first = []
    train_step = loop.training_step

    def record_first(model, optimiser, batch, targets, *args):
        if not first:
            first.append((batch.clone(), targets.clone()))
        return train_step(model, optimiser, batch, targets, *args)

    monkeypatch.setattr(loop, "training_step", record_first)
    child_id = admit(lab, request, preview)
    child = wait_for_status(lab.client, child_id, "finished", "failed")
    assert child["status"] == "finished", child["error"]
    assert child["kind"] == "gpt"
    assert child["config"]["input_evidence"] == preview["input_evidence"]
    assert child["config"]["dataset_id"] == new_data
    assert child["config"]["native_fine_tuning"]["source"] == preview["source"]
    stream = original.tokeniser.encode(load_split(lab.data_dir, new_data, "train"))
    starts = torch.randint(len(stream) - 8, (2,), generator=torch.Generator().manual_seed(RECIPE["seed"])).tolist()
    input_ids, target_ids = first[0]
    assert input_ids.tolist() == [stream[offset:offset + 8] for offset in starts]
    assert target_ids.tolist() == [stream[offset + 1:offset + 9] for offset in starts]
    zero = saved(lab, child_id, 0)
    assert_tensors_equal(zero["model"], saved(lab, parent["id"], 1, snapshot=True)["model"])
    assert zero["model"]["tok_emb.weight"].data_ptr() == zero["model"]["head.weight"].data_ptr()
    assert zero["optimiser"]["state"] == {}
    assert torch.equal(zero["batch_rng"], torch.Generator().manual_seed(RECIPE["seed"]).get_state())
    assert zero["tokeniser_bytes"] == original.raw
    assert not torch.equal(zero["model"]["tok_emb.weight"], saved(lab, child_id, 4)["model"]["tok_emb.weight"])
    assert inventory(run_folder) == before
    assert inventory(dictionary_folder) == dictionary_before
    assert inventory(lab.data_dir / "datasets" / parent_config["dataset_id"]) == dataset_before


@pytest.mark.parametrize("private_parent,private_data", [(True, False), (False, True)])
def test_each_private_input_needs_consent_and_child_inspection_stays_private(lab, tmp_path, private_parent, private_data):
    parent, _, new_data = authored_inputs(lab, tmp_path, private_parent=private_parent, private_data=private_data)
    request = selection(lab, parent, new_data, confirm_private=True)
    unconfirmed = {**request, "confirm_private": False}
    refused = lab.client.post(PREVIEW, json=unconfirmed)
    assert refused.status_code == 403
    assert refused.headers["cache-control"] == "no-store"
    preview = prepared(lab, request)
    assert preview["privacy"] == {"parent_private": private_parent, "dataset_private": private_data, "private": True}
    refused = lab.client.post(RUNS, json={**unconfirmed, **RECIPE, "preparation_id": preview["preparation_id"]})
    assert refused.status_code == 403
    child_id = admit(lab, request, preview)
    child = wait_for_status(lab.client, child_id, "finished", "failed")
    assert child["status"] == "finished", child["error"]
    assert child["config"]["trained_on"]["dataset_private"] is True
    assert lab.client.post(f"/api/runs/{child_id}/model-state", json={"step": 0}).status_code == 403
    assert lab.client.post(f"/api/runs/{child_id}/model-state", json={"step": 0, "confirm_private": True}).status_code == 200


def test_stale_saved_parent_refuses_before_publishing_child(lab, tmp_path):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    path = RunStore(lab.data_dir).snapshot_path(parent["id"], 1)
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": preview["preparation_id"]})
    assert response.status_code == 409 and response.json()["error"]["code"] == "checkpoint_changed"
    assert {path.name for path in (lab.data_dir / "runs").iterdir()} == {parent["id"]}


@pytest.mark.parametrize("alter", ["dictionary", "status"])
def test_catalogue_tokeniser_must_match_the_frozen_dictionary(lab, tmp_path, alter):
    parent, config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    folder = lab.data_dir / "tokenisers" / config["tokeniser_id"]
    if alter == "dictionary":
        path = folder / "tokeniser.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        path = folder / "info.json"
        record = json.loads(path.read_text())
        record["status"] = "failed"
        path.write_text(json.dumps(record))
    response = lab.client.post(PREVIEW, json=request)
    assert response.status_code == 409 and response.json()["error"]["code"] == "native_tokeniser_unavailable"


@pytest.mark.parametrize(("split", "text"), [("train", "☀" * 50), ("val", "de")])
def test_unusable_text_reports_real_coverage_without_allowing_start(lab, tmp_path, split, text):
    parent, _, new_data = authored_inputs(lab, tmp_path, **{f"{split}_text": text})
    request = selection(lab, parent, new_data)
    response = lab.client.post(PREVIEW, json=request)
    assert response.status_code == 200, response.json()
    preview = response.json()
    assert not preview["available"] and preview["preparation_id"] is None
    assert preview["unavailable"][0]["code"] == "native_too_few_usable_tokens"
    if split == "train":
        assert preview["split_preview"][split]["known_target_tokens"] == 0
    else:
        assert preview["split_preview"][split]["tokens"] < 9
    response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": "0" * 64})
    assert response.status_code == 409 and len(lab.client.get("/api/runs").json()) == 1


def test_generic_run_cannot_forge_a_native_marker(lab, tmp_path):
    parent, config, _ = authored_inputs(lab, tmp_path)
    response = lab.client.post("/api/runs", json={
        "kind": "gpt", "config": {**config, "native_fine_tuning": {"source": {"run_id": parent["id"]}}},
    })
    assert response.status_code == 422, response.json()
    assert len(lab.client.get("/api/runs").json()) == 1


def test_non_native_sources_and_invalid_selections_are_refused(lab, tmp_path):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    foreign = RunStore(lab.data_dir).create("embedding", {}, run_id="0123456789ab")
    response = lab.client.post(PREVIEW, json={**request, "run_id": foreign.id})
    assert response.status_code == 409 and response.json()["error"]["code"] == "model_state_unsupported"
    for field, value in [("step", True), ("step", -1), ("step", 10**18), ("run_id", "../bad"),
                         ("dataset_id", "invalid"), ("confirm_private", 1), ("config", {})]:
        response = lab.client.post(PREVIEW, json={**request, field: value})
        assert response.status_code == 422, response.json()
    for field, value in [("steps", True), ("steps", 0), ("steps", 1001), ("learning_rate", "0.001"),
                         ("seed", -1), ("tokeniser_id", "0123456789ab")]:
        response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": "0" * 64, field: value})
        assert response.status_code == 422, response.json()


def test_publication_failure_leaves_no_ready_record_or_staging_folder(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    rename = Folder.rename_exclusive

    def fail(source, name, destination, target):
        if destination.path == lab.data_dir / "runs":
            raise OSError(errno.ENOSPC, "disposable publication fault")
        return rename(source, name, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", fail)
    response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": preview["preparation_id"]})
    assert response.status_code == 507, response.json()
    assert {path.name for path in (lab.data_dir / "runs").iterdir()} == {parent["id"]}


def block_at(lab, monkeypatch, event_type, step):
    at_boundary, release = threading.Event(), threading.Event()
    worker = lab.app.state.worker
    report = worker._report
    held = False

    def hold(run_id, row):
        nonlocal held
        report(run_id, row)
        if not held and (row["type"], row["step"]) == (event_type, step):
            held = True
            at_boundary.set()
            assert release.wait(10)

    monkeypatch.setattr(worker, "_report", hold)
    return at_boundary, release


def test_real_interrupted_child_matches_uninterrupted_cpu_dropout(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    with running_lab(data_dir) as lab:
        parent, _, new_data = authored_inputs(lab, tmp_path)
        request = selection(lab, parent, new_data, step=2, format="checkpoint")
        preview = prepared(lab, request)
        control_id = admit(lab, request, preview)
        assert wait_for_status(lab.client, control_id, "finished", "failed")["status"] == "finished"
        at_step, release = block_at(lab, monkeypatch, "run.step", 2)
        child_id = admit(lab, request, preview)
        try:
            assert at_step.wait(10)
            assert lab.client.post(f"/api/runs/{child_id}/stop").status_code == 200
        finally:
            release.set()
        stopped = wait_for_status(lab.client, child_id, "stopped", "failed")
        assert stopped["status"] == "stopped" and stopped["checkpoints"] == [0, 2], stopped
        parent_delete = delete_item(lab.client, "run", parent['id'])
        assert parent_delete.status_code == 200, parent_delete.json()

    # The fresh app must only need the child's full checkpoint, including its own RNG.
    with running_lab(data_dir) as restarted:
        response = restarted.client.post(f"/api/runs/{child_id}/continue", json={"step": 2})
        assert response.status_code == 200, response.json()
        finished = wait_for_status(restarted.client, child_id, "finished", "failed")
        assert finished["status"] == "finished", finished["error"]
        control, resumed = (saved(restarted, run_id, 4) for run_id in (control_id, child_id))
        assert_tensors_equal(control["model"], resumed["model"])
        assert control["training_rng"] == resumed["training_rng"]
        for key in ("cpu_rng", "batch_rng"):
            assert torch.equal(control[key], resumed[key])
        assert control["optimiser"]["param_groups"] == resumed["optimiser"]["param_groups"]
        for param, state in control["optimiser"]["state"].items():
            assert_tensors_equal(state, resumed["optimiser"]["state"][param])
        assert resumed["input_evidence"] == preview["input_evidence"]


def test_queued_changed_starting_weights_fail_without_first_update(lab, tmp_path, monkeypatch):
    parent, config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    at_step, release = block_at(lab, monkeypatch, "run.step", 1)
    blocker = start(lab, config)
    try:
        assert at_step.wait(10)
        child_id = admit(lab, request, preview)
        assert get_run(lab.client, child_id)["status"] == "queued"
        folder = lab.data_dir / "runs" / child_id
        seed = folder / "native-initial.f32"
        raw = bytearray(seed.read_bytes())
        raw[len(raw) // 2] ^= 1
        seed.write_bytes(raw)
        assert delete_item(lab.client, "run", child_id).status_code == 409
        reset = lab.client.get("/api/settings/reset-preview").json()
        assert lab.client.post("/api/settings/reset", json={
            "token": reset["token"], "confirmation": reset["confirmation"],
        }).status_code == 409
    finally:
        release.set()
    assert wait_for_status(lab.client, blocker["id"], "finished", "failed")["status"] == "finished"
    failed = wait_for_status(lab.client, child_id, "failed")
    assert failed["error"]["code"] == "native_seed_changed"
    assert failed["step"] == 0 and failed["checkpoints"] == []
    assert lab.client.get(f"/api/runs/{child_id}/metrics").json() == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}


def test_stop_at_zero_preserves_true_start_after_parent_disappears(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path, private_parent=True)
    request = selection(lab, parent, new_data, confirm_private=True)
    preview = prepared(lab, request)
    source = saved(lab, parent["id"], 1, snapshot=True)
    at_zero, release = block_at(lab, monkeypatch, "run.checkpoint", 0)
    child_id = admit(lab, request, preview)
    try:
        assert at_zero.wait(10)
        assert lab.client.post(f"/api/runs/{child_id}/stop").status_code == 200
    finally:
        release.set()
    stopped = wait_for_status(lab.client, child_id, "stopped", "failed")
    assert stopped["status"] == "stopped" and stopped["checkpoints"] == [0], stopped
    zero = saved(lab, child_id, 0)
    assert_tensors_equal(zero["model"], source["model"])
    assert zero["optimiser"]["state"] == {}
    assert lab.client.get(f"/api/runs/{child_id}/metrics").json() == {"steps": [], "evals": [], "saved": {"checkpoints": [0], "snapshots": []}}
    assert delete_item(lab.client, "run", parent['id']).status_code == 200
    assert lab.client.post(f"/api/runs/{child_id}/continue", json={"step": 0}).status_code == 403
    response = lab.client.post(f"/api/runs/{child_id}/continue", json={"step": 0, "confirm_private": True})
    assert response.status_code == 200, response.json()
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"


def test_existing_parent_bytes_are_never_opened_without_private_consent(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path, private_parent=True)
    request = selection(lab, parent, new_data, confirm_private=True)
    preview = prepared(lab, request)
    request["confirm_private"] = False

    def forbidden_read(*args):
        pytest.fail("A private parent's checkpoint bytes were opened before consent.")

    monkeypatch.setattr(checkpoint, "_bytes", forbidden_read)
    assert lab.client.post(PREVIEW, json=request).status_code == 403
    assert lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": preview["preparation_id"]}).status_code == 403


def test_parent_training_text_need_not_remain_available(lab, tmp_path):
    parent, config, new_data = authored_inputs(lab, tmp_path, tie_weights=False)
    request = selection(lab, parent, new_data)
    (lab.data_dir / "datasets" / config["dataset_id"] / "info.json").unlink()
    preview = prepared(lab, request)
    child_id = admit(lab, request, preview)
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"
    zero = saved(lab, child_id, 0)
    assert_tensors_equal(zero["model"], saved(lab, parent["id"], 1, snapshot=True)["model"])
    assert zero["model"]["tok_emb.weight"].data_ptr() != zero["model"]["head.weight"].data_ptr()


def test_parent_changes_after_copy_are_rechecked_at_publication(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    path = RunStore(lab.data_dir).snapshot_path(parent["id"], 1)
    prepare = native._prepare

    def replace_after_copy(*args):
        result = prepare(*args)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return result

    monkeypatch.setattr(native, "_prepare", replace_after_copy)
    response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": preview["preparation_id"]})
    assert response.status_code == 409 and response.json()["error"]["code"] == "checkpoint_changed"
    assert {path.name for path in (lab.data_dir / "runs").iterdir()} == {parent["id"]}


def test_disconnection_before_publication_removes_staged_evidence(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    payload = json.dumps({**request, **RECIPE, "preparation_id": preview["preparation_id"]}).encode()
    copied, release = threading.Event(), threading.Event()
    prepare = native._prepare

    def wait_after_copy(*args):
        result = prepare(*args)
        copied.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(native, "_prepare", wait_after_copy)

    async def exercise():
        sent, received = [], False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": payload}
            assert await asyncio.to_thread(copied.wait, 10)
            # The watcher receives the disconnect and sets its event before the held
            # preparation is released by this next event-loop callback.
            asyncio.get_running_loop().call_soon(release.set)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": RUNS, "root_path": "", "scheme": "http",
                 "http_version": "1.1", "query_string": b"", "headers": [(b"host", b"testserver"),
                  (b"content-type", b"application/json")], "client": ("127.0.0.1", 1234), "server": ("testserver", 80)}
        await asyncio.wait_for(lab.app(scope, receive, send), timeout=15)
        assert sent[0]["status"] == 409
        assert json.loads(sent[1]["body"])["error"]["code"] == "native_preparation_cancelled"

    asyncio.run(exercise())
    assert {path.name for path in (lab.data_dir / "runs").iterdir()} == {parent["id"]}


def test_private_derived_metrics_never_contain_an_unconfirmed_sample(lab, tmp_path):
    parent, _, new_data = authored_inputs(lab, tmp_path, private_parent=True)
    request = selection(lab, parent, new_data, confirm_private=True)
    child_id = admit(lab, request, prepared(lab, request))
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"
    for suffix in ("metrics", "losses"):
        saved_evals = lab.client.get(f"/api/runs/{child_id}/{suffix}").json()["evals"]
        assert len(saved_evals) == 1 and not saved_evals[0]["sample"]


def test_changed_child_lineage_cannot_be_used_to_label_saved_weights(lab, tmp_path):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    child_id = admit(lab, request, prepared(lab, request))
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"
    path = lab.data_dir / "runs" / child_id / "config.json"
    record = json.loads(path.read_bytes())
    record["config"]["native_fine_tuning"]["source"]["step"] = 2
    path.write_text(json.dumps(record))
    response = lab.client.post(f"/api/runs/{child_id}/model-state", json={"step": 0})
    assert response.status_code == 409 and response.json()["error"]["code"] == "input_evidence_mismatch"


def test_stopped_queued_child_can_begin_from_its_seed_after_parent_deletion(lab, tmp_path, monkeypatch):
    parent, config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    exact_parent = saved(lab, parent["id"], 1, snapshot=True)["model"]
    at_step, release = block_at(lab, monkeypatch, "run.step", 1)
    blocker = start(lab, config)
    try:
        assert at_step.wait(10)
        child_id = admit(lab, request, preview)
        stopped = lab.client.post(f"/api/runs/{child_id}/stop").json()
        assert stopped["status"] == "stopped" and stopped["checkpoints"] == []
        assert delete_item(lab.client, "run", parent['id']).status_code == 200
    finally:
        release.set()
    assert wait_for_status(lab.client, blocker["id"], "finished", "failed")["status"] == "finished"
    response = lab.client.post(f"/api/runs/{child_id}/continue")
    assert response.status_code == 200, response.json()
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"
    assert_tensors_equal(saved(lab, child_id, 0)["model"], exact_parent)


def test_queued_claim_rejects_removed_lineage_before_launch(lab, tmp_path, monkeypatch):
    parent, config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    at_step, release = block_at(lab, monkeypatch, "run.step", 1)
    blocker = start(lab, config)
    worker = lab.app.state.worker
    prepare = worker._prepare_continuation
    try:
        assert at_step.wait(10)
        child_id = admit(lab, request, preview)

        def remove_lineage_after_claim(run, *args):
            prepared_state = prepare(run, *args)
            if run.id == child_id:
                path = lab.data_dir / "runs" / child_id / "config.json"
                record = json.loads(path.read_bytes())
                record["config"].pop("native_fine_tuning")
                # Replace the file whole, as the lab writes it: the test polls this run
                # meanwhile, and a half-written config.json is unreadable (a 500).
                edited = path.with_name(".config.json.edited")
                edited.write_text(json.dumps(record))
                edited.replace(path)
            return prepared_state

        monkeypatch.setattr(worker, "_prepare_continuation", remove_lineage_after_claim)
    finally:
        release.set()
    failed = wait_for_status(lab.client, child_id, "finished", "failed")
    assert failed["status"] == "failed" and failed["error"]["code"] == "input_evidence_mismatch", failed
    assert failed["checkpoints"] == []


def test_staged_weights_replaced_before_ready_rename_leave_no_run(lab, tmp_path, monkeypatch):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    publish = native.NativeAdmission.publish

    def replace_before_publish(admission, store, config):
        path = admission.stage / "native-initial.f32"
        path.write_bytes(b"\0" * path.stat().st_size)
        return publish(admission, store, config)

    monkeypatch.setattr(native.NativeAdmission, "publish", replace_before_publish)
    response = lab.client.post(RUNS, json={**request, **RECIPE, "preparation_id": preview["preparation_id"]})
    assert response.status_code == 409 and response.json()["error"]["code"] == "native_seed_changed"
    assert {path.name for path in (lab.data_dir / "runs").iterdir()} == {parent["id"]}


def test_unlabelled_owned_seed_cannot_turn_into_random_training(lab, tmp_path, monkeypatch):
    parent, config, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    preview = prepared(lab, request)
    at_step, release = block_at(lab, monkeypatch, "run.step", 1)
    start(lab, config)
    try:
        assert at_step.wait(10)
        child_id = admit(lab, request, preview)
        path = lab.data_dir / "runs" / child_id / "config.json"
        record = json.loads(path.read_bytes())
        record["config"].pop("native_fine_tuning")
        path.write_text(json.dumps(record))
    finally:
        release.set()
    failed = wait_for_status(lab.client, child_id, "finished", "failed")
    assert failed["status"] == "failed" and failed["error"]["code"] == "native_seed_changed", failed
    assert failed["checkpoints"] == []


def test_continuing_a_private_native_run_is_reported_and_needs_confirmation(lab, tmp_path):
    """lab-zd9: the run says what Continue must confirm, and the server holds to it."""
    parent, _, new_data = authored_inputs(lab, tmp_path, private_data=True)
    assert get_run(lab.client, parent["id"])["continue_confirmation"] is None
    request = selection(lab, parent, new_data, confirm_private=True)
    child_id = admit(lab, request, prepared(lab, request))
    child = wait_for_status(lab.client, child_id, "finished", "failed")
    assert child["status"] == "finished", child["error"]
    RunStore(lab.data_dir).set_status(child_id, "stopped")
    needed = get_run(lab.client, child_id)["continue_confirmation"]
    assert needed["code"] == "private_training_data" and needed["message"]
    refused = lab.client.post(f"/api/runs/{child_id}/continue")
    assert refused.status_code == 403 and refused.json()["error"]["code"] == needed["code"]
    accepted = lab.client.post(f"/api/runs/{child_id}/continue", json={"confirm_private": True})
    assert accepted.status_code == 200, accepted.json()
    assert accepted.json()["continue_confirmation"] == needed
    assert wait_for_status(lab.client, child_id, "finished", "failed")["status"] == "finished"
