"""Guided experiments (a baseline and a variant run) and the light losses for comparing runs."""

import json
import sys
import threading
from pathlib import Path

import pytest
from test_queue import gate, post  # noqa: F401 (gate is a fixture)
from test_runs_api import get_run, sample_config, wait_for_status

from modellab.datasets.store import create_dataset, load_split
from modellab.events import EventBus
from modellab.kinds.gpt_kind import GPTKind
from modellab.tokenisers.store import create_tokeniser, load_tokeniser
from modellab.training import experiments
from modellab.training.worker import QUEUE_LIMIT

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import calibrate_experiments as calibration  # noqa: E402

# Few steps, so an experiment's two runs finish in a second or two.
QUICK = {"steps": 3, "eval_interval": 3, "warmup_steps": 1}

SWITCHES = [field["name"] for field in GPTKind().settings()["fields"] if field.get("group") == "Break it"]

CLASSICS = [
    "learning_rate_too_high",
    "learning_rate_too_low",
    "one_head_or_four",
    "wide_or_deep",
    "tiny_context",
    "characters_or_byte_pairs",
    "overfitting",
]


def ids(lab) -> tuple[str, str]:
    config = sample_config(lab)
    return config["dataset_id"], config["tokeniser_id"]


def start_experiment(lab, catalogue_id: str, **body):
    dataset_id, tokeniser_id = ids(lab)
    payload = {"catalogue_id": catalogue_id, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id, **body}
    return lab.client.post("/api/experiments", json=payload)


# The catalogue

CHECK_OPS = {"ratio_above", "ratio_below", "diff_above", "diff_below", "variant_above", "baseline_above", "close"}


def assert_measured(entry) -> None:
    """Every entry records what real runs showed (see `scripts/calibrate_experiments.py`)."""
    measured = entry["measured"]
    assert set(measured) == {"summary", "settings", "numbers", "check"}, entry["id"]
    assert measured["summary"].strip() and measured["settings"].strip()
    assert measured["numbers"], entry["id"]
    for name, pair in measured["numbers"].items():
        for role in ("baseline", "variant"):
            mean, low, high = pair[role]
            assert low <= mean <= high, (entry["id"], name, role)
    checks = measured["check"] if isinstance(measured["check"], list) else [measured["check"]]
    for check in checks:
        if check is not None:
            assert check["op"] in CHECK_OPS and isinstance(check["value"], int | float), entry["id"]


def test_the_catalogue_covers_every_switch_and_the_classic_settings(lab):
    response = lab.client.get("/api/experiments/catalogue")
    assert response.status_code == 200
    entries = response.json()
    by_id = {entry["id"]: entry for entry in entries}
    assert len(by_id) == len(entries) == len(experiments.CATALOGUE)

    for switch in SWITCHES:
        covering = [entry for entry in entries if entry["variant"].get(switch) is False]
        assert covering, f"no experiment switches {switch} off"
        assert all(entry["base"].get(switch, True) is True for entry in covering)
    assert any(entry["variant"].get("warmup_steps") == 0 for entry in entries)
    assert any(entry["variant"].get("grad_clip") == 0 for entry in entries)
    assert set(CLASSICS) <= set(by_id)
    assert len(entries) == len(SWITCHES) + 2 + len(CLASSICS)

    for entry in entries:
        for key in ("title", "question", "look_for", "why", "where"):
            assert isinstance(entry[key], str) and entry[key].strip(), (entry["id"], key)
        assert_measured(entry)
        assert entry["base"] != entry["variant"] or entry["needs"], entry["id"]
    assert by_id["characters_or_byte_pairs"]["needs"] == ["variant_tokeniser"]
    assert all(entry["needs"] == [] for entry in entries if entry["id"] != "characters_or_byte_pairs")


def test_every_entry_has_a_check():
    # An entry whose effect did not hold in every seed would have a check of None and
    # wording that says so; at present every entry has one (see test_experiment_effects.py).
    assert all(entry["measured"]["check"] is not None for entry in experiments.CATALOGUE)


def test_every_number_against_another_says_which_run_is_which():
    """'2.26 against 1.89' alone does not say which is the changed model: a sentence that
    sets two numbers against each other names the variant or the baseline (or says which
    one is with or without the change)."""
    import re

    pair = re.compile(r"\d[\d.,%]*\)? against [\d(]")
    for entry in experiments.CATALOGUE:
        for text in (entry["look_for"], entry["measured"]["summary"]):
            for sentence in re.split(r"(?<=[.;])\s+", text):
                if pair.search(sentence):
                    assert re.search(r"variant|baseline|with|run", sentence), (entry["id"], sentence)


def test_every_measured_number_is_the_saved_runs():
    """The catalogue's numbers are the mean, lowest and highest of the runs saved in
    docs/experiments-results.json, recomputed the way the calibration script does."""
    results = calibration.load_results()
    for entry in experiments.CATALOGUE:
        numbers = entry["measured"]["numbers"]
        assert calibration.measured_numbers(results, entry["id"], list(numbers)) == numbers, entry["id"]


def test_every_entry_builds_two_configs_the_gpt_accepts(tmp_path):
    dataset = create_dataset(tmp_path, "Sample", None)
    tokeniser = load_tokeniser(tmp_path, create_tokeniser(tmp_path, EventBus(), dataset.id, "char", None).id)
    sizes = [len(tokeniser.encode(load_split(tmp_path, dataset.id, split))) for split in ("train", "val")]
    for entry in experiments.CATALOGUE:
        base, variant = experiments.build_configs(entry, dataset.id, "a" * 12, "b" * 12, {})
        for config in (base, variant):
            GPTKind().validate(config, *sizes)
        # Every setting is given, so a run does not depend on later changes to the defaults.
        assert {field["name"] for field in GPTKind().settings()["fields"]} <= set(base)
        assert variant["tokeniser_id"] == ("b" * 12 if entry["needs"] else "a" * 12)


def test_configs_layer_defaults_then_tiny_then_the_entry_then_the_request():
    entry = next(entry for entry in experiments.CATALOGUE if entry["id"] == "learning_rate_too_high")
    base, variant = experiments.build_configs(entry, "d" * 12, "t" * 12, None, {"steps": 40})
    tiny = GPTKind().settings()["presets"]["tiny"]
    assert {key: base[key] for key in tiny} == tiny
    assert base["batch_size"] == 32 and base["steps"] == variant["steps"] == 40
    assert variant["learning_rate"] == entry["variant"]["learning_rate"] != base["learning_rate"]
    assert (base["dataset_id"], base["tokeniser_id"]) == ("d" * 12, "t" * 12)


# Starting one


def test_an_experiment_creates_two_tagged_runs_that_both_finish(lab):
    response = start_experiment(lab, "no_mlp", overrides=QUICK)

    assert response.status_code == 200, response.json()
    started = response.json()
    baseline, variant = started["runs"]
    entry = next(entry for entry in experiments.CATALOGUE if entry["id"] == "no_mlp")
    assert baseline["experiment"] == {"id": started["id"], "name": entry["title"], "role": "baseline"}
    assert variant["experiment"] == {"id": started["id"], "name": entry["title"], "role": "variant"}
    # Queued in order: the baseline trains first.
    assert baseline["status"] == "running" and variant["status"] == "queued"
    assert variant["queue_position"] == 1
    assert baseline["config"]["use_mlp"] is True and variant["config"]["use_mlp"] is False
    assert baseline["config"]["steps"] == variant["config"]["steps"] == 3

    for run in (baseline, variant):
        finished = wait_for_status(lab.client, run["id"], "finished", "failed")
        assert finished["status"] == "finished", finished["error"]
        assert finished["experiment"]["id"] == started["id"]

    stored = json.loads((lab.data_dir / "experiments" / f"{started['id']}.json").read_text())
    assert stored["run_ids"] == [baseline["id"], variant["id"]]
    assert stored["catalogue_id"] == "no_mlp" and stored["title"] == entry["title"]
    for key in ("question", "look_for", "why", "where"):
        assert stored[key] == entry[key]
    assert stored["created_at"]

    listed = lab.client.get("/api/experiments").json()
    assert [experiment["id"] for experiment in listed] == [started["id"]]
    one = lab.client.get(f"/api/experiments/{started['id']}").json()
    assert one["run_ids"] == stored["run_ids"]
    assert [run["id"] for run in one["runs"]] == stored["run_ids"]


def test_an_experiment_whose_variant_is_invalid_creates_nothing(lab, monkeypatch):
    broken = {
        **experiments.CATALOGUE[0],
        "id": "broken",
        "variant": {"n_head": 3},  # 64 does not divide between 3 heads
    }
    monkeypatch.setattr(experiments, "CATALOGUE", [*experiments.CATALOGUE, broken])

    response = start_experiment(lab, "broken", overrides=QUICK)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_config" and "n_head" in response.json()["error"]["message"]
    assert lab.client.get("/api/runs").json() == []
    assert lab.client.get("/api/experiments").json() == []


def test_unknown_entries_settings_and_experiments_are_refused(lab):
    response = start_experiment(lab, "no_such_thing")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "experiment_not_in_catalogue")
    response = start_experiment(lab, "no_mlp", overrides={"wings": 2})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_config")
    assert "wings" in response.json()["error"]["message"]
    response = start_experiment(lab, "no_mlp", overrides={"dataset_id": "0" * 12})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_config")
    response = lab.client.get("/api/experiments/0123456789ab")
    assert (response.status_code, response.json()["error"]["code"]) == (404, "experiment_not_found")
    assert lab.client.get("/api/runs").json() == []


def test_characters_against_byte_pairs_needs_a_second_tokeniser(lab):
    response = start_experiment(lab, "characters_or_byte_pairs", overrides=QUICK)
    assert (response.status_code, response.json()["error"]["code"]) == (400, "variant_tokeniser_needed")
    assert lab.client.get("/api/runs").json() == []

    dataset_id, tokeniser_id = ids(lab)
    other = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char"}).json()
    response = lab.client.post(
        "/api/experiments",
        json={
            "catalogue_id": "characters_or_byte_pairs",
            "dataset_id": dataset_id,
            "tokeniser_id": tokeniser_id,
            "variant_tokeniser_id": other["id"],
            "overrides": QUICK,
        },
    )
    assert response.status_code == 200, response.json()
    baseline, variant = response.json()["runs"]
    assert baseline["config"]["tokeniser_id"] == tokeniser_id
    assert variant["config"]["tokeniser_id"] == other["id"]
    for run in (baseline, variant):
        assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"


def test_an_experiment_needs_room_for_both_runs_in_the_queue(lab, gate):  # noqa: F811
    post(lab.client, "active")
    for n in range(QUEUE_LIMIT - 1):
        post(lab.client, f"q{n}")

    response = start_experiment(lab, "no_mlp", overrides=QUICK)

    assert (response.status_code, response.json()["error"]["code"]) == (409, "queue_full")
    assert len(lab.client.get("/api/runs").json()) == QUEUE_LIMIT
    assert lab.client.get("/api/experiments").json() == []


# Comparing runs


def test_losses_are_light_and_count_tokens_per_step(lab):
    started = start_experiment(lab, "tiny_context", overrides={**QUICK, "eval_interval": 1}).json()
    baseline, variant = started["runs"]
    for run in (baseline, variant):
        wait_for_status(lab.client, run["id"], "finished")

    losses = lab.client.get(f"/api/runs/{variant['id']}/losses").json()

    assert [row["step"] for row in losses["steps"]] == [1, 2, 3]
    assert all(set(row) == {"step", "loss"} for row in losses["steps"])
    assert [row["step"] for row in losses["evals"]] == [1, 2, 3]
    assert all(set(row) == {"step", "train_loss", "val_loss", "sample"} for row in losses["evals"])
    full = lab.client.get(f"/api/runs/{variant['id']}/metrics").json()
    assert "layers" in full["evals"][0]
    config = get_run(lab.client, variant["id"])["config"]
    assert losses["tokens_per_step"] == config["batch_size"] * config["block_size"]
    assert config["block_size"] != get_run(lab.client, baseline["id"])["config"]["block_size"]
    assert lab.client.get("/api/runs/0123456789ab/losses").status_code == 404


def test_a_run_from_before_experiments_has_no_tag(lab):
    run = lab.client.post("/api/runs", json={"kind": "gpt", "config": sample_config(lab, **QUICK)}).json()
    assert run["experiment"] is None
    wait_for_status(lab.client, run["id"], "finished")


@pytest.mark.parametrize("missing", ["dataset_id", "tokeniser_id", "catalogue_id"])
def test_a_request_without_its_ids_is_refused(lab, missing):
    dataset_id, tokeniser_id = ids(lab)
    body = {"catalogue_id": "no_mlp", "dataset_id": dataset_id, "tokeniser_id": tokeniser_id}
    del body[missing]
    assert lab.client.post("/api/experiments", json=body).status_code in (400, 422)



def test_every_change_an_entry_makes_is_a_real_setting():
    # The kind's checks ignore unknown keys, so a misspelt one would silently do nothing.
    names = {field["name"] for field in GPTKind().settings()["fields"]}
    for entry in experiments.CATALOGUE:
        for side in ("base", "variant"):
            assert set(entry[side]) <= names, (entry["id"], side, set(entry[side]) - names)


def test_the_request_cannot_change_what_the_experiment_sets(lab):
    response = start_experiment(lab, "learning_rate_too_high", overrides={"learning_rate": 3e-3})

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "bad_config" and "learning_rate" in error["message"] and "compares" in error["message"]
    # So does a setting both runs share but the experiment chose (the deeper model).
    response = start_experiment(lab, "no_residual", overrides={"n_layer": 2})
    assert response.json()["error"]["code"] == "bad_config"
    assert lab.client.get("/api/runs").json() == []


def test_both_runs_on_one_tokeniser_encode_the_text_once(lab, monkeypatch):
    from modellab.training import worker as worker_module

    calls = []
    real = worker_module.prepare_inputs

    def counting(data_dir, config, should_stop=None):
        calls.append(threading.current_thread().name)
        return real(data_dir, config, should_stop)

    monkeypatch.setattr(worker_module, "prepare_inputs", counting)
    started = start_experiment(lab, "no_mlp", overrides=QUICK).json()
    # Only the request's own calls: once the baseline ends, the hand-over to the queued
    # variant (on the baseline's thread, or a hand-over thread) loads its inputs too.
    during_request = [name for name in calls if not name.startswith(("run-", "queue-hand-over"))]
    assert len(during_request) == 1
    for run in started["runs"]:
        wait_for_status(lab.client, run["id"], "finished")


def test_an_experiment_whose_first_run_cannot_launch_is_still_recorded(lab, monkeypatch):
    real_launch = lab.app.state.worker._launch

    def broken_launch(kind, run, *args, **kwargs):
        if run.experiment and run.experiment["role"] == "baseline":
            lab.app.state.worker._record_failure_quietly(run.id, RuntimeError("no thread for you"))
            raise RuntimeError("no thread for you")
        return real_launch(kind, run, *args, **kwargs)

    monkeypatch.setattr(lab.app.state.worker, "_launch", broken_launch)
    response = start_experiment(lab, "no_mlp", overrides=QUICK)

    assert response.status_code == 200, response.json()
    started = response.json()
    baseline, variant = started["runs"]
    assert baseline["status"] == "failed"
    # The variant does not wait behind a run that never began.
    assert wait_for_status(lab.client, variant["id"], "finished", "failed")["status"] == "finished"
    one = lab.client.get(f"/api/experiments/{started['id']}")
    assert one.status_code == 200 and [run["id"] for run in one.json()["runs"]] == [baseline["id"], variant["id"]]
