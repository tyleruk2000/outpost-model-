"""The GPT setting changes the reader for both splits and preserves the actual data."""

import threading

import pytest
import torch
from test_data_locations import location
from test_runs_api import sample_config, start, wait_for_status

from modellab.datasets import encoded
from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTKind
from modellab.training.loop import get_batch
from modellab.training.worker import prepare_inputs, prepare_training_inputs


@pytest.mark.parametrize("external", [False, True], ids=["local", "registered-location"])
def test_each_reader_selects_its_mode_without_reencoding(lab, tmp_path, external):
    disk = tmp_path / "token-drive"
    location_id = location(lab, disk) if external else "local"
    config = sample_config(lab, token_location_id=location_id)
    before = encoded.encodes
    mapped_config = {**config, "token_read_mode": "mapped"}
    mapped = prepare_training_inputs(lab.data_dir, "gpt", mapped_config)
    try:
        auto = prepare_training_inputs(lab.data_dir, "gpt", config)  # existing config without the setting
        try:
            again = prepare_training_inputs(lab.data_dir, "gpt", mapped_config)
            try:
                for first, eager, reopened in [(mapped.train_ids, auto.train_ids, again.train_ids),
                                                (mapped.val_ids, auto.val_ids, again.val_ids)]:
                    assert first.mapped and reopened.mapped and not eager.mapped
                    assert first.identity == eager.identity == reopened.identity
                    assert torch.equal(first.tensor(), eager.tensor())
                    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
                    got = get_batch(reopened, 3, 16, g1)
                    expected = get_batch(eager, 3, 16, g2)
                    assert all(torch.equal(a, b) for a, b in zip(got, expected, strict=True))
                assert encoded.encodes == before + 2
            finally:
                again.close()
        finally:
            auto.close()
    finally:
        mapped.close()
    # The general reader used by One step keeps its own automatic policy.
    inspect = prepare_inputs(lab.data_dir, mapped_config)
    try:
        assert not inspect.train_ids.mapped and not inspect.val_ids.mapped
    finally:
        inspect.close()
    if external:
        disk.rename(tmp_path / "offline")
        with pytest.raises(LabError) as refused:
            prepare_training_inputs(lab.data_dir, "gpt", mapped_config)
        assert refused.value.code == "location_offline"


@pytest.mark.parametrize("invalid", ["disk", "", None, True, ["mapped"]])
def test_bad_mode_is_refused_before_any_encoding(lab, invalid):
    config = sample_config(lab, token_read_mode=invalid)
    before = encoded.encodes
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_config"
    assert "token_read_mode" in response.json()["error"]["message"]
    assert encoded.encodes == before


def test_mapped_run_and_continuation_match_automatic(lab, monkeypatch):
    original = GPTKind.train
    reached, release = threading.Event(), threading.Event()
    readers = []

    def observe(kind, ctx):
        mode = ctx.run.config["token_read_mode"]
        readers.append((mode, ctx.resume_step, ctx.train_ids.mapped, ctx.val_ids.mapped))
        if mode == "mapped" and ctx.resume_step is None:
            original_report = ctx.report

            def report(row):
                original_report(row)
                if row["type"] == "run.step" and row["step"] == 2:
                    reached.set()
                    assert release.wait(timeout=10)

            ctx.report = report
        original(kind, ctx)

    monkeypatch.setattr(GPTKind, "train", observe)
    config = sample_config(lab, steps=5, checkpoint_interval=2, sampling="epochs", measure_phases=True)
    whole = start(lab, {**config, "token_read_mode": "auto"})
    assert wait_for_status(lab.client, whole["id"], "finished", "failed")["status"] == "finished"
    cut = start(lab, {**config, "token_read_mode": "mapped"})
    try:
        assert reached.wait(timeout=5)
        assert lab.client.post(f"/api/runs/{cut['id']}/stop").status_code == 200
    finally:
        release.set()
    assert wait_for_status(lab.client, cut["id"], "stopped", "failed")["step"] == 2
    continued = lab.client.post(f"/api/runs/{cut['id']}/continue", json={"step": 2})
    assert continued.status_code == 200, continued.text
    finished = wait_for_status(lab.client, cut["id"], "finished", "failed")
    assert finished["status"] == "finished"
    assert finished["config"]["token_read_mode"] == "mapped"
    assert finished["config"]["input_evidence"] == whole["config"]["input_evidence"]

    def steps(run):
        result = lab.client.get(f"/api/runs/{run['id']}/metrics").json()
        return [(row["step"], row["loss"], row["epoch"]) for row in result["steps"]]

    assert [step for step, _, _ in steps(finished)] == list(range(1, 6))
    assert steps(finished) == steps(whole)
    assert readers == [("auto", None, False, False), ("mapped", None, True, True), ("mapped", 2, True, True)]
