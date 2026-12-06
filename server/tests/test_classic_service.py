"""The Classic models routes on real lab inputs: a fitted count model, a trained GPT, saved runs."""
import math
import time

import numpy as np
import pytest

from conftest import TINY_RUN_CONFIG, train_to_completion
from test_ngram_service import fit as fit_ngram, inputs

BASE = "/api/classic"
TRAIN = "the cat sat on the mat. a dog ran to the cat and the hat. " * 12
VAL = "the dog sat on a hat. the cat ran. " * 6


def finished(lab, job_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        response = lab.client.get(f"{BASE}/jobs/{job_id}")
        assert response.status_code == 200, response.text
        value = response.json()
        if value["state"] != "running":
            return value
        time.sleep(.01)
    pytest.fail("The classic job did not finish.")


def run_fit(lab, body):
    response = lab.client.post(f"{BASE}/fit", json=body)
    assert response.status_code == 200, response.text
    job = finished(lab, response.json()["job_id"])
    assert job["state"] == "completed", job
    return job["result"]


def count_model(lab, kind="char", order=2):
    settings = inputs(lab, train=TRAIN, val=VAL, kind=kind)
    _, model_id = fit_ngram(lab, {**settings, "order": order})
    return settings, model_id


def test_fit_builds_the_table_from_the_verified_ids_and_scores_every_model(lab):
    from modellab.tokenisers.store import load_tokeniser

    settings, model_id = count_model(lab)
    result = run_fit(lab, {"model_id": model_id, "boost_rounds": 10, "boost_depth": 2})
    tok = load_tokeniser(lab.data_dir, settings["tokeniser_id"])
    val_ids = tok.encode(VAL)
    table = result["table"]
    assert table["train_rows"] == len(tok.encode(TRAIN)) - 1 and table["held_rows"] == 128
    # The held-back answers are the spaces among val positions 1..128, exactly.
    assert table["held_yes"] == VAL[1:129].count(" ")
    assert [r["next_piece"] for r in result["held_rows"][:4]] == list(VAL[1:5])
    assert result["held_rows"][0]["previous_piece"] == VAL[0]
    assert table["preview"][0]["previous_piece"] == TRAIN[0] and len(table["preview"]) == 20
    assert len(val_ids) > 129
    # Every model is scored on the same 128 rows: their confusion counts add up to it.
    for held in (result["logistic"]["held"], result["boosting"]["held"], result["trees"][2]["held"],
                 result["compare"]["ngram"]["held"], result["baseline"]):
        assert held["true_yes"] + held["false_yes"] + held["true_no"] + held["false_no"] == 128
        assert math.isfinite(held["log_loss"]) and 0 <= held["accuracy"] <= 1
    assert [t["depth"] for t in result["trees"]] == [1, 2, 3, 4, 5, 6]
    assert len(result["boosting"]["train_losses"]) == 11 and len(result["boosting"]["trees"]) == 10
    assert result["logistic"]["losses"][0] == pytest.approx(math.log(2))
    # The pattern is easy: the classic models beat the training-share floor.
    assert result["logistic"]["held"]["log_loss"] < result["baseline"]["log_loss"]
    assert result["boosting"]["held"]["log_loss"] < result["baseline"]["log_loss"]
    assert result["compare"]["gpt"] is None


def test_count_model_word_start_chance_is_the_sum_of_its_own_probabilities(lab):
    from modellab.classic import scoring, table
    from modellab.ngram import store

    settings, model_id = count_model(lab, order=3)
    saved = store.read_model(lab.data_dir, model_id)
    pieces = [saved.tokeniser.token_text(i) for i in range(saved.model.vocab_size)]
    facts = table.piece_facts(pieces)
    ids = saved.tokeniser.encode(VAL)[:20]
    yes, no = scoring.ngram_word_start(saved.model, ids, facts.starts, 19)
    for i in range(1, 20):
        history = ids[max(0, i - 2):i]
        by_hand = sum(saved.model.probability(history, t) for t in range(saved.model.vocab_size) if facts.starts[t])
        assert yes[i - 1] == pytest.approx(by_hand) and yes[i - 1] + no[i - 1] == pytest.approx(1)


def test_fit_with_a_gpt_scores_the_same_positions(lab):
    settings, model_id = count_model(lab)
    config = {**TINY_RUN_CONFIG, "dataset_id": settings["dataset_id"], "tokeniser_id": settings["tokeniser_id"],
              "steps": 2, "warmup_steps": 1, "block_size": 8, "batch_size": 2, "eval_interval": 2}
    run_id = train_to_completion(lab, config)
    result = run_fit(lab, {"model_id": model_id, "reference": {"run_id": run_id, "step": 2},
                           "boost_rounds": 2, "boost_depth": 1})
    gpt = result["compare"]["gpt"]
    assert gpt["history"] == 8 and len(gpt["held_yes"]) == 128
    held = gpt["held"]
    assert held["true_yes"] + held["false_yes"] + held["true_no"] + held["false_no"] == 128
    assert all(0 < p < 1 for p in gpt["held_yes"]) and gpt["stored_numbers"] > 1000


def test_fit_refuses_a_missing_model_and_bad_settings(lab):
    job = lab.client.post(f"{BASE}/fit", json={"model_id": "0" * 32}).json()["job_id"]
    failed = finished(lab, job)
    assert failed["state"] == "failed" and failed["error"]["hint"]
    for bad in ({"model_id": "x"}, {"model_id": "0" * 32, "boost_rounds": 0},
                {"model_id": "0" * 32, "boost_depth": 5}, {"model_id": "0" * 32, "extra": 1}):
        assert lab.client.post(f"{BASE}/fit", json=bad).status_code == 422


def test_a_changed_source_is_refused_before_any_table(lab):
    settings, model_id = count_model(lab)
    (lab.data_dir / "datasets" / settings["dataset_id"] / "val.txt").write_text(VAL.upper(), encoding="utf-8")
    job = lab.client.post(f"{BASE}/fit", json={"model_id": model_id}).json()["job_id"]
    failed = finished(lab, job)
    assert failed["state"] == "failed" and failed["error"]["code"] in {"input_evidence_mismatch", "ngram_limit"}


def test_cancel_stops_a_fit_and_a_second_job_waits(lab, monkeypatch):
    import threading

    from modellab.classic import service

    settings, model_id = count_model(lab)
    gate = threading.Event()
    original = service.logistic.fit_logistic

    def slow(*args, **kwargs):
        gate.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(service.logistic, "fit_logistic", slow)
    job = lab.client.post(f"{BASE}/fit", json={"model_id": model_id}).json()["job_id"]
    second = lab.client.post(f"{BASE}/fit", json={"model_id": model_id})
    assert second.status_code == 409 and second.json()["error"]["code"] == "classic_busy"
    assert lab.client.post(f"{BASE}/jobs/{job}/cancel").status_code == 200
    gate.set()
    assert finished(lab, job)["state"] == "cancelled"
    assert lab.client.get(f"{BASE}/jobs/{'0' * 32}").status_code == 404


def test_clusters_on_a_trained_step_and_its_step_0(lab):
    settings, _ = count_model(lab)
    config = {**TINY_RUN_CONFIG, "dataset_id": settings["dataset_id"], "tokeniser_id": settings["tokeniser_id"],
              "steps": 4, "warmup_steps": 1, "block_size": 8, "batch_size": 2, "eval_interval": 2}
    run_id = train_to_completion(lab, config)
    steps = lab.client.get(f"/api/runs/{run_id}").json()["steps_available"]
    response = lab.client.post(f"{BASE}/clusters", json={"run_id": run_id, "step": steps[-1], "k": 3})
    job = finished(lab, response.json()["job_id"])
    assert job["state"] == "completed", job
    result = job["result"]
    trained = result["trained"]
    assert sum(c["size"] for c in trained["clusters"]) == result["rows"] == len(trained["points"])
    assert [c["k"] for c in trained["curve"]][:3] == [2, 3, 4]
    assert trained["curve"][1]["inertia"] == pytest.approx(trained["inertia"])
    assert len(trained["centres"]) == 3 and 0 < trained["projection_share"] <= 1
    if 0 in steps:
        assert result["untrained"] is not None and result["untrained"]["k"] == 3
    else:
        assert result["untrained_missing"]
    assert lab.client.post(f"{BASE}/clusters", json={"run_id": run_id, "step": 0, "k": 13}).status_code == 422


def test_timings_say_when_there_are_too_few_runs(lab):
    result = lab.client.get(f"{BASE}/timings").json()
    assert result == {"runs": [], "skipped": [], "device": None, "min_runs": 8, "fit": None}


def test_timings_fit_and_hold_back_with_enough_runs(lab, monkeypatch):
    from types import SimpleNamespace

    from modellab.classic import service
    from modellab.kinds import registry

    runs = [SimpleNamespace(id=f"{i:012x}", kind="gpt", created_at=f"2026-12-0{1 + i // 5}T0{i % 5}",
                            config={**TINY_RUN_CONFIG, "tokeniser_id": "t", "batch_size": 4 + i, "block_size": 32,
                                    "n_layer": 1 + i % 3, "device": "cpu"},
                            hardware_summary=None) for i in range(9)]
    gpt = registry.get("gpt")
    # Milliseconds per step that follow 2 + 3 × millions of parameters + 0.5 × thousands of tokens exactly.
    times = {r.id: (2 + 3 * gpt.parameter_count(r.config, 30) / 1e6 + 0.5 * (r.config["batch_size"] * 32) / 1000) / 1000
             for r in runs}
    monkeypatch.setattr("modellab.lab.Lab.runs", lambda self: runs)
    monkeypatch.setattr("modellab.training.runs.RunStore.read_metrics",
                        lambda self, run_id: [{"type": "run.step", "step_duration_s": times[run_id]}] * 6)
    monkeypatch.setattr("modellab.tokenisers.store.get_tokeniser", lambda d, t: SimpleNamespace(vocab_size=30))
    result = service.timing_runs(lab.data_dir)
    assert result["device"] == "cpu" and len(result["runs"]) == 9
    fit = result["fit"]
    assert (fit["fit_runs"], fit["held_runs"]) == (7, 2)
    assert [r["held_back"] for r in result["runs"]] == [False, False, False, True] * 2 + [False]
    assert fit["bias"] == pytest.approx(2) and fit["weights"] == pytest.approx([3, 0.5])
    assert fit["held_mean_absolute_ms"] == pytest.approx(0, abs=1e-6)
    assert fit["held_mean_only_ms"] > 0.001
    assert all(r["predicted_ms"] == pytest.approx(r["ms_per_step"]) for r in result["runs"])


def test_timings_refuse_a_fit_when_the_sizes_never_vary(lab, monkeypatch):
    from types import SimpleNamespace

    from modellab.classic import service

    runs = [SimpleNamespace(id=f"{i:012x}", kind="gpt", created_at=f"2026-12-01T0{i}",
                            config={**TINY_RUN_CONFIG, "tokeniser_id": "t", "device": "cpu"},
                            hardware_summary=None) for i in range(8)]
    monkeypatch.setattr("modellab.lab.Lab.runs", lambda self: runs)
    monkeypatch.setattr("modellab.training.runs.RunStore.read_metrics",
                        lambda self, run_id: [{"type": "run.step", "step_duration_s": 0.01}] * 6)
    monkeypatch.setattr("modellab.tokenisers.store.get_tokeniser", lambda d, t: SimpleNamespace(vocab_size=30))
    result = service.timing_runs(lab.data_dir)
    assert result["fit"] is None and "same batch" in result["fit_refused"]
