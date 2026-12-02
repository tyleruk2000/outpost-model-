"""A real worker, native checkpoints and durable lesson records on temporary data."""
import json
import time
import uuid

import pytest
import torch

from modellab.model.gpt import GPT
from modellab.training.loop import read_checkpoint
from modellab.tiny import service


def wait(worker, run_id):
    for _ in range(500):
        run = worker.store.get(run_id, measure=False)
        if run.status not in ("running", "queued", "paused"):
            return run
        time.sleep(.01)
    pytest.fail("Tiny laboratory did not settle")


def test_initialise_capture_reopen_and_continue(lab, monkeypatch):
    worker = lab.app.state.worker
    calls = []
    original = GPT.forward
    def forward(self, *args, **kwargs):
        calls.append(self.training)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(GPT, "forward", forward)
    key = uuid.uuid4().hex
    run_id = service.initialise(worker, key, 3, None, None, False)["id"]
    run = wait(worker, run_id)
    assert (run.status, run.checkpoints, calls) == ("stopped", [0], [])
    assert service.initialise(worker, key, 3, None, None, False)["id"] == run_id
    directory = worker.store.root / run_id
    zero = read_checkpoint(directory / "checkpoints/step_0.pt")
    assert zero["optimiser"]["state"] == {}
    from modellab.tokenisers.store import load_tokeniser
    tokeniser = load_tokeniser(worker.data_dir, run.config["tokeniser_id"])
    initial = service.evidence(worker, run_id, 0, False)
    assert initial["vocabulary"] == [tokeniser.token_text(i) for i in range(tokeniser.vocab_size)]
    assert "forward" not in initial and "inputs" not in initial
    state = service.detail(worker, run_id)
    request = uuid.uuid4().hex
    service.advance(worker, run_id, request, state["revision"], 1, True, False)
    run = wait(worker, run_id)
    assert (run.status, run.checkpoints, calls) == ("stopped", [0, 1], [True, False])
    result = read_checkpoint(directory / "checkpoints/step_1.pt")
    trace = service.evidence(worker, run_id, 1, False)
    assert trace["source_revision"] == state["revision"]
    for name, parameter in trace["parameters"].items():
        assert parameter["before"] == zero["model"][name].flatten().tolist()
        assert parameter["after"] == result["model"][name].flatten().tolist()
    assert trace["inputs"][1:] == trace["targets"][:-1]
    assert trace["decoded_input_and_final_target"] == tokeniser.decode(trace["inputs"] + [trace["targets"][-1]])
    assert len(trace["forward"]["attention"]["values"]) == 16 * 16
    assert trace["loss"] == pytest.approx(sum(trace["position_loss"]) / 16)
    assert service.advance(worker, run_id, request, state["revision"], 1, True, False)["id"] == run_id
    assert len(calls) == 2
    service.advance(worker, run_id, uuid.uuid4().hex, service.detail(worker, run_id)["revision"], 2, False, False)
    assert wait(worker, run_id).checkpoints == [0, 1, 2, 3]
    assert service.detail(worker, run_id)["status"] == "finished"


def test_missing_trace_reconciliation_never_repeats_update(lab, monkeypatch):
    from modellab.tiny import journal
    worker = lab.app.state.worker
    run_id = service.initialise(worker, uuid.uuid4().hex, 2, None, None, False)["id"]
    wait(worker, run_id)
    revision = service.detail(worker, run_id)["revision"]
    key = uuid.uuid4().hex
    original = journal.publish
    def fail_trace(directory, name, data):
        if name == "trace-1.json":
            raise OSError("test interrupted trace publication")
        original(directory, name, data)
    monkeypatch.setattr(journal, "publish", fail_trace)
    service.advance(worker, run_id, key, revision, 1, True, False)
    assert wait(worker, run_id).checkpoints == [0, 1]
    outcome = service.advance(worker, run_id, key, revision, 1, True, False)
    assert outcome["operation"]["status"] == "missing_trace"
    assert outcome["receipts"][-1]["status"] == "missing_trace"
    assert len([r for r in worker.store.read_metrics(run_id) if r["type"] == "run.step"]) == 1
    service.advance(worker, run_id, uuid.uuid4().hex, outcome["revision"], 1, False, False)
    assert wait(worker, run_id).status == "finished"


def test_refusals_and_exact_prediction(lab, monkeypatch):
    from modellab.tiny import journal
    from modellab.errors import LabError
    worker = lab.app.state.worker
    run_id = service.initialise(worker, uuid.uuid4().hex, 2, None, None, False)["id"]
    wait(worker, run_id)
    first = service.detail(worker, run_id)
    with pytest.raises(LabError, match="Tiny model laboratory"):
        worker.start(run_id, resume=True)
    with pytest.raises(LabError, match="must agree"):
        service.advance(worker, run_id, uuid.uuid4().hex, "a"*64, 1, True, False)
    with monkeypatch.context() as local:
        local.setattr(journal, "CAP", 2048)
        with pytest.raises(LabError, match="too little room"):
            service.advance(worker, run_id, uuid.uuid4().hex, first["revision"], 1, True, False)
    assert len(service.detail(worker, run_id)["operations"]) == 1
    service.advance(worker, run_id, uuid.uuid4().hex, first["revision"], 1, True, False)
    wait(worker, run_id)
    trace = service.evidence(worker, run_id, 1, False)
    one = service.predict(worker, run_id, 1, 1, trace["revision"], False)
    assert sum(one["probabilities"], []) == trace["after_probabilities"]["values"]
    zero = service.predict(worker, run_id, 1, 0, first["revision"], False)
    assert sum(zero["probabilities"], []) == trace["forward"]["probabilities"]["values"]


def test_restart_and_native_uninterrupted_training_are_identical(tmp_path):
    from conftest import running_lab
    from modellab.training.worker import admit_run
    data = tmp_path / "data"
    initial_key, update_key = uuid.uuid4().hex, uuid.uuid4().hex
    with running_lab(data) as first:
        worker = first.app.state.worker
        run_id = service.initialise(worker, initial_key, 3, None, None, False)["id"]
        wait(worker, run_id)
        source = service.detail(worker, run_id)["revision"]
        service.advance(worker, run_id, update_key, source, 1, True, False)
        wait(worker, run_id)
    with running_lab(data) as restarted:
        worker = restarted.app.state.worker
        assert service.initialise(worker, initial_key, 3, None, None, False)["id"] == run_id
        receipt = service.advance(worker, run_id, update_key, source, 1, True, False)
        assert receipt["operation"]["step"] == 1
        service.advance(worker, run_id, uuid.uuid4().hex, receipt["revision"], 2, False, False)
        tiny = wait(worker, run_id)
        ordinary_config = {k: v for k, v in tiny.config.items() if k not in ("tiny_laboratory", "input_evidence", "trained_on")}
        ordinary = admit_run(worker, "gpt", ordinary_config)
        assert wait(worker, ordinary.id).status == "finished"
        for step in (0, 1, 2, 3):
            paths = [worker.store.root / rid / "checkpoints" / f"step_{step}.pt" for rid in (run_id, ordinary.id)]
            actual, expected = (read_checkpoint(path) for path in paths)
            assert torch.equal(actual["batch_rng"], expected["batch_rng"])
            for name, p in actual["model"].items():
                assert torch.equal(p, expected["model"][name])
            for slot, entry in actual["optimiser"]["state"].items():
                for name, value in entry.items():
                    assert torch.equal(value, expected["optimiser"]["state"][slot][name])
        assert service.list_runs(worker)["total_bytes"] == worker.store.get(run_id).disk_bytes


def test_private_dataset_and_native_input_limits(lab):
    from modellab.datasets.sources import TextSource
    from modellab.datasets.store import create_dataset
    from modellab.tokenisers.store import create_tokeniser
    from modellab.errors import LabError
    worker = lab.app.state.worker
    def make(text, private):
        dataset = create_dataset(worker.data_dir, "Teaching test", sources=[TextSource(type="text", title="Test", text=text)], private=private)
        tokeniser = create_tokeniser(worker.data_dir, worker.bus, dataset.id, "char", None)
        return dataset.id, tokeniser.id
    data, tok = make(service.RECIPE * 8, True)
    with pytest.raises(LabError) as refused:
        service.initialise(worker, uuid.uuid4().hex, 1, data, tok, False)
    assert refused.value.code == "private_training_data"
    run_id = service.initialise(worker, uuid.uuid4().hex, 1, data, tok, True)["id"]
    wait(worker, run_id)
    with pytest.raises(LabError) as denied:
        service.evidence(worker, run_id, 0, False)
    assert denied.value.status == 403
    assert service.evidence(worker, run_id, 0, True)["step"] == 0
    other, wide = make("".join(chr(0x4e00 + n) for n in range(155)) * 4, False)
    with pytest.raises(LabError, match="fitted on the selected"):
        service.initialise(worker, uuid.uuid4().hex, 1, other, tok, True)
    with pytest.raises(LabError) as large:
        service.initialise(worker, uuid.uuid4().hex, 1, other, wide, False)
    assert large.value.code == "tiny_vocabulary_limit"
    small, narrow = make("abcd " * 10, False)
    with pytest.raises(LabError) as short:
        service.initialise(worker, uuid.uuid4().hex, 1, small, narrow, False)
    assert short.value.code == "dataset_too_small"


def test_tiny_routes_validate_and_return_the_recorded_operation(lab):
    client = lab.client
    body = {"request_id": uuid.uuid4().hex, "horizon": 1}
    path = "/api/tiny-laboratory/runs"
    assert client.post(path, json={**body, "horizon": 129}).status_code == 422
    first = client.post(path, json=body)
    assert first.status_code == 200 and first.headers["Cache-Control"] == "no-store"
    run_id = first.json()["id"]
    wait(lab.app.state.worker, run_id)
    duplicate = client.post(path, json=body)
    assert duplicate.json()["operation"]["status"] == "complete"
    assert client.post(path, json={**body, "horizon": 2}).status_code == 409
    state = client.get(f"{path}/{run_id}").json()
    capture = {"request_id": uuid.uuid4().hex, "revision": state["revision"], "capture": True, "count": 1}
    assert client.post(f"{path}/{run_id}/advance", json=capture).status_code == 200
    assert wait(lab.app.state.worker, run_id).status == "finished"
    assert client.post(f"{path}/{run_id}/steps/1", json={}).json()["source_revision"] == state["revision"]


def test_word_recipe_is_a_new_model_on_the_same_text_and_replays_real_updates(lab):
    from modellab.datasets.store import get_dataset, split_text_sha256
    from modellab.tokenisers.store import load_tokeniser

    client, worker = lab.client, lab.app.state.worker
    path = "/api/tiny-laboratory/runs"
    char_body = {"request_id": uuid.uuid4().hex, "horizon": 1}
    word_body = {"request_id": uuid.uuid4().hex, "horizon": 1, "recipe_tokeniser": "word"}
    char = client.post(path, json=char_body)
    assert char.status_code == 200, char.text
    char_id = char.json()["id"]
    assert wait(worker, char_id).checkpoints == [0]
    old_state = service.detail(worker, char_id)

    word = client.post(path, json=word_body)
    assert word.status_code == 200, word.text
    word_id = word.json()["id"]
    assert word_id != char_id and word.json()["tokeniser_type"] == "word"
    assert wait(worker, word_id).checkpoints == [0]
    char_data, word_data = (get_dataset(worker.data_dir, run.json()["dataset_id"]) for run in (char, word))
    for split in ("train", "val"):
        assert split_text_sha256(worker.data_dir, char_data, split) == split_text_sha256(worker.data_dir, word_data, split)
    assert client.post(path, json={**char_body, "recipe_tokeniser": "char"}).json()["id"] == char_id
    assert client.post(path, json=word_body).json()["id"] == word_id
    assert client.post(path, json={**word_body, "recipe_tokeniser": "char"}).status_code == 409
    assert client.post(path, json={**word_body, "request_id": uuid.uuid4().hex, "dataset_id": char.json()["dataset_id"],
                                  "tokeniser_id": char.json()["tokeniser_id"]}).status_code == 422
    tok = load_tokeniser(worker.data_dir, word.json()["tokeniser_id"])
    assert [tok.token_text(i) for i in tok.encode("the red hen sat on the mat.\n")] == [
        "the", " ", "red", " ", "hen", " ", "sat", " ", "on", " ", "the", " ", "mat", ".", "\n",
    ]

    word_path = f"{path}/{word_id}"
    revision = client.get(word_path).json()["revision"]
    advance = client.post(f"{word_path}/advance", json={"request_id": uuid.uuid4().hex, "revision": revision, "capture": True})
    assert advance.status_code == 200, advance.text
    assert wait(worker, word_id).checkpoints == [0, 1]
    trace = client.post(f"{word_path}/steps/1", json={}).json()
    assert trace["inputs"][1:] == trace["targets"][:-1]
    assert trace["decoded_input_and_final_target"] == tok.decode(trace["inputs"] + [trace["targets"][-1]])
    assert service.detail(worker, char_id) == old_state
    reopened = client.post(f"/api/runs/{word_id}/model-state", json={"step": 1})
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["tokeniser"]["type"] == "word"


def test_tiny_tokeniser_type_reports_recorded_identity_instead_of_current_catalogue(lab):
    client, worker = lab.client, lab.app.state.worker
    run_id = service.initialise(worker, uuid.uuid4().hex, 1, None, None, False)["id"]
    assert wait(worker, run_id).checkpoints == [0]
    endpoint = f"/api/tiny-laboratory/runs/{run_id}"
    recorded = client.get(endpoint).json()
    catalogue = worker.data_dir / "tokenisers" / recorded["tokeniser_id"] / "info.json"
    current = json.loads(catalogue.read_text(encoding="utf-8"))
    catalogue.write_text(json.dumps({**current, "type": "word"}), encoding="utf-8")
    assert client.get(endpoint).json()["tokeniser_type"] == "char"

    # Older Tiny runs have no recorded type field. A catalogue replacement must
    # not mislabel that run even when its original checkpoint is still readable.
    config = worker.store.root / run_id / "config.json"
    legacy = json.loads(config.read_text(encoding="utf-8"))
    del legacy["config"]["tiny_tokeniser_type"]
    config.write_text(json.dumps(legacy), encoding="utf-8")
    assert client.get(endpoint).json()["tokeniser_type"] is None


def test_continue_checkpoint_can_be_inspected_without_making_training_evidence(lab):
    worker = lab.app.state.worker
    run_id = service.initialise(worker, uuid.uuid4().hex, 1, None, None, False)["id"]
    wait(worker, run_id)
    revision = service.detail(worker, run_id)["revision"]
    service.advance(worker, run_id, uuid.uuid4().hex, revision, 1, False, False)
    wait(worker, run_id)
    r = service.detail(worker, run_id)["receipts"][-1]
    saved = service.saved_values(worker, run_id, 1, r["revision"], False)
    assert saved["observation"] == "checkpoint"
    assert "forward" not in saved and "inputs" not in saved
    native = read_checkpoint(worker.store.root / run_id / "checkpoints/step_1.pt")
    assert saved["parameters"]["tok_emb.weight"]["after"] == native["model"]["tok_emb.weight"].flatten().tolist()
    assert "m_after" in saved["parameters"]["tok_emb.weight"]


@pytest.mark.parametrize("interrupt_at", ["intent", "registration", "partial_registration"])
def test_retry_unregistered_initialisation_after_restart(tmp_path, monkeypatch, interrupt_at):
    from conftest import running_lab
    from modellab.tiny import journal
    key = uuid.uuid4().hex
    body = {"request_id": key, "horizon": 2}
    url = "/api/tiny-laboratory/runs"
    data = tmp_path / "data"
    with running_lab(data) as lab:
        worker = lab.app.state.worker
        publish = journal.publish
        def fail_intent(directory, name, raw):
            if name.endswith(".intent.json"):
                raise OSError("injected before intent rename")
            publish(directory, name, raw)
        def fail_registration(runs):
            if interrupt_at == "partial_registration":
                (worker.store.root / runs[0].run_id / "checkpoints").mkdir()
            runs[0].inputs.close()
            raise OSError("injected before registration")
        with monkeypatch.context() as broken:
            if interrupt_at == "intent":
                broken.setattr(journal, "publish", fail_intent)
            else:
                broken.setattr(worker, "create_runs", fail_registration)
            with pytest.raises(OSError):
                service.initialise(worker, key, 2, None, None, False)
        assert worker.store.list(read_only=True) == []
        original_datasets = set((data / "datasets").iterdir())
        original_tokenisers = set((data / "tokenisers").iterdir())
    with running_lab(data) as restarted:
        conflict = restarted.client.post(url, json={**body, "horizon": 3})
        assert conflict.status_code == 409
        first = restarted.client.post(url, json=body)
        assert first.status_code == 200, first.text
        rid = first.json()["id"]
        assert wait(restarted.app.state.worker, rid).checkpoints == [0]
        duplicate = restarted.client.post(url, json=body).json()
        assert duplicate["operation"]["status"] == "complete" and len(duplicate["operations"]) == 1
        assert set((data / "datasets").iterdir()) == original_datasets
        assert set((data / "tokenisers").iterdir()) == original_tokenisers
        assert not (data / "runs" / rid / "tiny" / "reservation").exists()


def test_uncertain_advance_keeps_previous_evidence_and_blocks_updates_across_restart(tmp_path, monkeypatch):
    from conftest import running_lab
    from modellab.tiny import journal
    data = tmp_path / "data"
    with running_lab(data) as lab:
        worker = lab.app.state.worker
        rid = service.initialise(worker, uuid.uuid4().hex, 3, None, None, False)["id"]
        wait(worker, rid)
        revision = service.detail(worker, rid)["revision"]
        service.advance(worker, rid, uuid.uuid4().hex, revision, 1, True, False)
        wait(worker, rid)
        source = service.detail(worker, rid)["revision"]
        key = uuid.uuid4().hex
        with monkeypatch.context() as broken:
            def interrupt(*args):
                raise OSError("injected before checkpoint publication")
            broken.setattr(journal, "release_step", interrupt)
            service.advance(worker, rid, key, source, 1, True, False)
            assert wait(worker, rid).status == "failed"
    with running_lab(data) as restarted:
        url = f"/api/tiny-laboratory/runs/{rid}"
        body = {"revision": source, "request_id": key, "capture": True}
        detail = restarted.client.get(url)
        assert detail.status_code == 200, detail.text
        assert [r["step"] for r in detail.json()["receipts"]] == [0, 1]
        uncertainty = detail.json()["operations"][-1]
        assert uncertainty["status"] == "uncertain" and uncertainty["reason"]
        assert restarted.client.post(url + "/steps/1", json={}).json()["revision"] == source
        assert restarted.client.post(url + "/advance", json=body).json()["operation"] == uncertainty
        denied = restarted.client.post(url + "/advance", json={**body, "request_id": uuid.uuid4().hex})
        assert denied.status_code == 409
        assert restarted.app.state.worker.store.get(rid).checkpoints == [0, 1]


def test_unregistered_retry_preserves_existing_native_checkpoint(lab, monkeypatch):
    from modellab.errors import LabError
    worker = lab.app.state.worker
    key = uuid.uuid4().hex
    def interrupt(runs):
        directory = worker.store.root / runs[0].run_id / "checkpoints"
        directory.mkdir()
        (directory / "step_0.pt").write_bytes(b"existing saved result")
        runs[0].inputs.close()
        raise OSError("injected before catalogue publication")
    with monkeypatch.context() as broken:
        broken.setattr(worker, "create_runs", interrupt)
        with pytest.raises(OSError):
            service.initialise(worker, key, 2, None, None, False)
    with pytest.raises(LabError, match="saved checkpoint files"):
        service.initialise(worker, key, 2, None, None, False)
    assert next(worker.store.root.glob("*/checkpoints/step_0.pt")).read_bytes() == b"existing saved result"
