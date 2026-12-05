"""continue_confirmation reports exactly the kinds whose Continue start() refuses unconfirmed."""
from types import SimpleNamespace

import pytest

from modellab.fine_tuning import gpt2_training
from modellab.training import minilm_input
from modellab.training.continue_confirmation import continue_confirmation


@pytest.mark.parametrize("private", [True, False])
def test_minilm_and_gpt2_follow_their_recorded_privacy(monkeypatch, private):
    monkeypatch.setattr(minilm_input, "recorded_evidence", lambda config: (None, SimpleNamespace(private=private)))
    monkeypatch.setattr(gpt2_training, "recorded_inputs", lambda config: SimpleNamespace(effective_private=private))
    minilm = continue_confirmation("minilm", {})
    gpt2 = continue_confirmation("gpt2_lora", {})
    assert (minilm is not None, gpt2 is not None) == (private, private)
    if private:
        assert minilm["code"] == "minilm_private"


def test_a_plain_run_and_an_unreadable_record_need_none():
    assert continue_confirmation("gpt", {"trained_on": {"dataset_private": True}}) is None
    assert continue_confirmation("minilm", {"not": "a record"}) is None


def test_the_worker_refuses_by_the_same_rule_the_run_page_is_told(lab, monkeypatch):
    """One source of truth: whatever continue_confirmation reports, start() demands.
    A plain run is made to need confirmation here; both the run page and the worker follow."""
    from conftest import TINY_RUN_CONFIG
    from modellab.training import runs, worker
    from modellab.training.runs import RunStore
    from test_runs_api import start, wait_for_status

    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    run = start(lab, {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"], "steps": 2,
                      "warmup_steps": 1, "eval_interval": 2, "checkpoint_interval": 2})
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    RunStore(lab.data_dir).set_status(run["id"], "interrupted")
    needed = {"code": "invented_private", "message": "Invented for this test."}
    monkeypatch.setattr(runs, "continue_confirmation", lambda kind, config: needed)
    monkeypatch.setattr(worker, "continue_confirmation", lambda kind, config: needed)
    assert lab.client.get(f"/api/runs/{run['id']}").json()["continue_confirmation"] == needed
    refused = lab.client.post(f"/api/runs/{run['id']}/continue")
    assert refused.status_code == 403, refused.text
    assert refused.json()["error"]["code"] == "invented_private"
    assert lab.client.post(f"/api/runs/{run['id']}/continue", json={"confirm_private": True}).status_code == 200
