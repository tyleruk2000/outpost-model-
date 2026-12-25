"""The Train screen's estimate of a run's peak memory while training (`POST
/api/kinds/gpt/estimate`, `training_peak`): the very figure a machine checks a sent run
against (`fleet.run_limits.training_peak`), for the device this lab would train it on."""

import pytest
from test_embedding_training import receive
from test_runs_api import sample_config

from modellab import config as lab_config
from modellab.fleet import run_limits
from modellab.kinds.memory import gpt_training_peak
from modellab.tokenisers.store import load_tokeniser
from modellab.training.loop import model_config

_LARGE = {"n_layer": 4, "n_embd": 256, "n_head": 4, "block_size": 64, "batch_size": 8}
"""Over a million parameters, so "auto" picks the machine's best device."""


def _estimate(lab, config):
    return receive(lab.client.post("/api/kinds/gpt/estimate", json={"config": config}))


@pytest.mark.parametrize("device, devices, trains_on", [
    ("auto", ["mps", "cpu"], "mps"),
    ("auto", ["cuda", "cpu"], "cuda"),
    ("auto", ["cpu"], "cpu"),
    ("cpu", ["mps", "cpu"], "cpu"),
    ("mps", ["mps", "cpu"], "mps"),
])
def test_the_estimate_gives_the_sent_run_check_figure_for_the_device_this_lab_trains_on(
        lab, monkeypatch, device, devices, trains_on):
    monkeypatch.setattr(lab_config, "available_devices", lambda: list(devices))
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 16 * 10**9)
    config = sample_config(lab, **_LARGE, device=device)
    response = _estimate(lab, config)
    vocab = load_tokeniser(lab.data_dir, config["tokeniser_id"]).vocab_size
    peak = response["training_peak"]
    assert response["device"] == peak["device"] == trains_on
    expected = gpt_training_peak(model_config(config, vocab), response["parameters"], config["batch_size"],
                                 mps=trains_on == "mps")
    assert {key: peak[key] for key in expected} == expected
    assert peak["mps_blocks"] == (2**30 if trains_on == "mps" else 0)
    assert peak["machine_memory_bytes"] == 16 * 10**9
    # The same function the machine's check calls, with the same devices, gives the same figure.
    assert run_limits.training_peak(config, vocab, response["parameters"], devices) == {
        key: value for key, value in peak.items() if key != "machine_memory_bytes"}


def test_a_small_model_left_to_choose_is_estimated_on_the_cpu(lab, monkeypatch):
    monkeypatch.setattr(lab_config, "available_devices", lambda: ["mps", "cpu"])
    response = _estimate(lab, sample_config(lab, device="auto"))
    assert response["parameters"] < 1_000_000
    assert response["training_peak"]["device"] == "cpu" and response["training_peak"]["mps_blocks"] == 0


def test_the_weight_update_measurement_is_counted_as_the_check_counts_it(lab):
    from modellab.training.weight_updates import SCRATCH_BYTES

    config = sample_config(lab, device="cpu", measure_weight_updates=True)
    response = _estimate(lab, config)
    assert response["training_peak"]["extra"] == 4 * response["parameters"] + SCRATCH_BYTES


def test_the_check_refuses_by_the_figure_the_estimate_gives(lab, monkeypatch):
    from modellab.errors import LabError

    monkeypatch.setattr(lab_config, "available_devices", lambda: ["cpu"])
    config = sample_config(lab, **_LARGE, device="auto")
    total = _estimate(lab, config)["training_peak"]["total"]
    vocab = load_tokeniser(lab.data_dir, config["tokeniser_id"]).vocab_size
    run_limits.check_size(config, vocab, 2 * total)
    with pytest.raises(LabError):
        run_limits.check_size(config, vocab, 2 * total - 1)


def test_no_peak_without_a_tokeniser(lab):
    config = sample_config(lab)
    response = _estimate(lab, {**config, "tokeniser_id": "missing00000"})
    assert response["memory"] is None and response["training_peak"] is None


def test_other_kinds_have_no_peak(lab):
    from test_embedding_training import authored

    response = _estimate_kind(lab, "embedding", {"pair_bundle_id": authored(lab)})
    assert response["training_peak"] is None


def _estimate_kind(lab, kind, config):
    return receive(lab.client.post(f"/api/kinds/{kind}/estimate", json={"config": config}))
