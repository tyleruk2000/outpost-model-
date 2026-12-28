"""The copying task through the lesson's routes: the dataset, the run's provenance, "Average over
50 pairs" with its probe, and every way the job can end (done, refused, stopped, timed out,
the lab shutting down, even while the saved model is still being built).

The default tests use a barely trained run on the copying text (`conftest.COPYING_CONFIG`):
its written pairs fail the checks, which is itself a path the page shows. The run that
learns to copy trains for minutes and is in the slow test at the end (`-m slow`).
"""

import threading
from shutil import copytree

import pytest
import torch

from conftest import running_lab, wait_until
from modellab.inspect import checkpoint
from modellab.interventions import copying, job, records
from modellab.interventions.hooks import capture, residual_rows
from modellab.model.gpt import GPT, GPTConfig
from test_interventions_job import FINAL, no_hooks, slot_free
from test_interventions_routes import PREFIX, finished
from test_model_prompt_forward import pin


@pytest.fixture
def lab(copying_files, tmp_path):
    folder = tmp_path / "data"
    copytree(copying_files[0], folder)
    with running_lab(folder) as running:
        yield running


def saved(lab, run_id, step=None):
    from modellab.training.runs import RunStore

    step = RunStore(lab.data_dir).get(run_id, measure=False).steps_available[-1] if step is None else step
    return {"run_id": run_id, "step": step, "expected_revision": pin(lab.data_dir, run_id, step)["expected_revision"]}


@pytest.fixture
def models(monkeypatch):
    built = []

    def keep(schema, weights):
        from modellab.inspect import model_prompt_forward

        model = model_prompt_forward.materialise_eval(schema, weights)
        built.append(model)
        return model

    monkeypatch.setattr(job, "materialise_eval", keep)
    return built


class Hold:
    """Hold the worker inside `job.<name>` until released: an injected slow step."""

    def __init__(self, monkeypatch, name, then=None):
        self.entered, self.release = threading.Event(), threading.Event()
        original = getattr(job, name)

        def slow(*args, **kwargs):
            self.entered.set()
            self.release.wait(60)
            if then is not None:
                then()
            return original(*args, **kwargs)

        monkeypatch.setattr(job, name, slow)


# The dataset and the run's provenance.


def test_the_dataset_route_makes_the_text_and_a_character_tokeniser_once(lab):
    first = lab.client.post(f"{PREFIX}/copying-dataset", json={"form": "varying", "seed": 4})
    assert first.status_code == 200, first.text
    made = first.json()
    assert made["title"] == copying.dataset_title("varying", 4) and made["lines"] == 20_000
    assert made["steps"] == 6_000 and made["made"] is True and made["seed"] == 4
    # What Train's link fills in, and the lab's own count of runs it taught (review of phase 4).
    assert made["learning_rate"] == 0.001 and made["tries"]["suggested"] == {"learnt": 5, "runs": 5}
    dataset = lab.client.get(f"/api/datasets/{made['dataset_id']}").json()
    assert dataset["name"] == made["title"]
    again = lab.client.post(f"{PREFIX}/copying-dataset", json={"form": "varying", "seed": 4}).json()
    assert (again["dataset_id"], again["tokeniser_id"], again["made"]) == (made["dataset_id"], made["tokeniser_id"], False)
    other = lab.client.post(f"{PREFIX}/copying-dataset", json={"form": "varying", "seed": 5}).json()
    assert other["dataset_id"] != made["dataset_id"]
    refused = lab.client.post(f"{PREFIX}/copying-dataset", json={"form": "loops", "seed": 0})
    assert refused.status_code == 422


def test_the_fixture_runs_tokeniser_reads_every_letter_and_the_bar(copying_files):
    assert copying_files[2]["vocab_size"] == 29  # 26 letters, the bar, the newline and the unknown token


def test_a_run_trained_on_the_copying_text_is_known_by_its_own_record(lab, copying_files, intervention_files):
    found = lab.client.get(f"{PREFIX}/copying", params={"run_id": copying_files[1]}).json()
    assert found["copying"]["form"] == "fixed" and found["copying"]["seed"] == 0
    assert found["copying"]["suggested_steps"] == 2_000
    assert found["pair"] == copying.check_pair() and found["pairs"] == 50 and found["min_usable"] == 10
    unknown = lab.client.get(f"{PREFIX}/copying", params={"run_id": "0" * 12}).json()
    assert unknown["copying"] is None


def test_a_dataset_merely_named_like_the_copying_task_is_not_taken_for_it():
    title = copying.dataset_title("fixed", 0)
    assert copying.provenance({"trained_on": {"dataset_name": title, "text_sha256": {"train": "0" * 64}}}) is None
    assert copying.provenance({"trained_on": {"dataset_name": "Notes", "text_sha256": {"train": "0" * 64}}}) is None
    assert copying.provenance({}) is None and copying.provenance({"trained_on": "x"}) is None


def test_residual_rows_reads_what_capture_reads_and_leaves_no_hook():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=30, block_size=16, n_layer=2, n_head=2, n_embd=16)).eval()
    rows = [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [7, 7, 7, 7, 7]]
    found = residual_rows(model, rows, batch=2)
    assert found.shape == (3, 3, 5, 16)
    for index, row in enumerate(rows):
        one = capture(model, row)
        for layer in range(3):
            assert torch.allclose(found[layer, index], one.resid[layer], atol=1e-6)
    assert no_hooks(model)


# "Average over 50 pairs".


def test_the_average_runs_every_written_pair_and_the_probe_and_keeps_nothing(lab, copying_files, models):
    started = lab.client.post(f"{PREFIX}/average", json=saved(lab, copying_files[1]))
    assert started.status_code == 202, started.text
    done = finished(lab.client, started.json()["ticket"])
    assert done["state"] == "ready", done
    assert done["holds_saved_state_slot"] is False and slot_free() and all(no_hooks(m) for m in models)
    result = done["result"]
    assert result["copying"]["form"] == "fixed" and result["source"]["run_id"] == copying_files[1]
    average = result["average"]
    assert average["pairs"] == len(average["written"]) == 50
    assert average["usable"] == sum(pair["usable"] for pair in average["written"])
    for pair in average["written"]:
        assert pair["usable"] == (pair["failed"] == [])
    # This barely trained run gets the clean answers wrong, so no average is drawn: the count says why.
    assert average["usable"] < average["min_usable"] == 10
    assert average["resid"]["mean"] is None and average["heads"]["p90"] is None
    assert average["position_labels"][:2] == ["line start", "letter 1"]
    assert average["position_labels"][4] == "letter 4 (changed)" and average["position_labels"][9] == "bar"
    probe = result["probe"]
    assert len(probe["accuracy"]) == 3 and all(len(row) == 13 for row in probe["accuracy"])
    assert probe["train"] == {"pairs": 1_500, "seed": 2} and probe["test"] == {"pairs": 400, "seed": 3}
    assert probe["control_kind"] == "shuffled labels" and probe["chance"] == pytest.approx(1 / 26)
    # After the embeddings the letter's own embedding is at its position, so the probe reads it
    # there in any model; at the positions before it, the label is not in the stream at all.
    assert probe["accuracy"][0][copying.CHANGED] == 1.0
    assert max(probe["accuracy"][0][:copying.CHANGED]) < 0.15
    assert max(max(row) for row in probe["control"]) < 0.15
    # Nothing to save: only a map is saved.
    refused = lab.client.post(f"{PREFIX}/save", json={"ticket": done["ticket"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "intervention_nothing_to_save"
    assert not (lab.data_dir / records.FOLDER).exists() or not list((lab.data_dir / records.FOLDER).iterdir())
    # Its progress ended on the probe's steps, counted in full.
    assert (done["stage"], done["done"], done["total"]) == ("probe", 2 * copying.PROBE_STEPS, 2 * copying.PROBE_STEPS)


def test_the_average_is_refused_for_a_run_not_trained_on_the_copying_text(lab, intervention_files):
    copytree(intervention_files[0] / "runs", lab.data_dir / "runs", dirs_exist_ok=True)
    copytree(intervention_files[0] / "datasets", lab.data_dir / "datasets", dirs_exist_ok=True)
    copytree(intervention_files[0] / "tokenisers", lab.data_dir / "tokenisers", dirs_exist_ok=True)
    refused = lab.client.post(f"{PREFIX}/average", json=saved(lab, intervention_files[1], FINAL))
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "intervention_not_copying"
    assert slot_free() and not lab.app.state.interventions.occupied


def test_stopping_the_average_keeps_nothing_and_frees_the_slot(lab, copying_files, monkeypatch, models):
    hold = Hold(monkeypatch, "capture")
    body = saved(lab, copying_files[1])
    ticket = lab.client.post(f"{PREFIX}/average", json=body).json()["ticket"]
    assert hold.entered.wait(60)
    busy = lab.client.post(f"{PREFIX}/average", json=body)
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "intervention_busy"
    assert lab.client.post(f"{PREFIX}/cancel", json={"ticket": ticket}).json()["state"] == "stopping"
    hold.release.set()
    done = finished(lab.client, ticket)
    assert done["state"] == "stopped" and "result" not in done
    assert slot_free() and not lab.app.state.interventions.occupied and all(no_hooks(m) for m in models)


def test_an_average_past_the_time_limit_stops_cleanly(lab, copying_files, monkeypatch, models):
    service = lab.app.state.interventions
    now = [0.0]
    monkeypatch.setattr(service, "clock", lambda: now[0])
    hold = Hold(monkeypatch, "capture", then=lambda: now.__setitem__(0, service.average_deadline + 1))
    ticket = lab.client.post(f"{PREFIX}/average", json=saved(lab, copying_files[1])).json()["ticket"]
    assert hold.entered.wait(60)
    hold.release.set()
    service.wait(120)
    done = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert done["state"] == "timed_out" and done["error"]["code"] == "intervention_timeout"
    # Its words are the average's, with the limit and how busy the computer was.
    assert done["error"]["message"].startswith("The average passed this lesson's time limit of 240 seconds")
    assert "load average was" in done["error"]["message"] and done["error"]["hint"].startswith("Average again")
    assert slot_free() and not service.occupied and all(no_hooks(m) for m in models)


def test_a_stop_inside_the_probe_ends_the_job_within_its_steps(lab, copying_files, monkeypatch, models):
    """Stop is checked every 25 of the probe's Adam steps, so it acts inside the probe too."""
    entered, release = threading.Event(), threading.Event()
    original = copying.probe_accuracies

    def held(*args, **kwargs):
        entered.set()
        release.wait(60)
        return original(*args, **kwargs)

    monkeypatch.setattr(copying, "probe_accuracies", held)
    ticket = lab.client.post(f"{PREFIX}/average", json=saved(lab, copying_files[1])).json()["ticket"]
    assert entered.wait(120)
    lab.client.post(f"{PREFIX}/cancel", json={"ticket": ticket})
    release.set()
    done = finished(lab.client, ticket)
    assert done["state"] == "stopped" and slot_free() and all(no_hooks(m) for m in models)


def test_the_lab_stops_a_running_average_when_it_shuts_down(copying_files, tmp_path, monkeypatch, models):
    hold = Hold(monkeypatch, "capture")
    folder = tmp_path / "data"
    copytree(copying_files[0], folder)
    with running_lab(folder) as lab:
        lab.client.post(f"{PREFIX}/average", json=saved(lab, copying_files[1]))
        assert hold.entered.wait(60)
        service = lab.app.state.interventions
        threading.Timer(0.2, hold.release.set).start()
    assert not service.occupied and slot_free() and all(no_hooks(m) for m in models)


@pytest.mark.parametrize("mode", ["start", "average"])
def test_shutting_down_while_the_saved_model_is_still_being_built_frees_the_slot(
        copying_files, tmp_path, monkeypatch, mode):
    """The reader builds the model (`materialise_eval`) before the job's first check: a shutdown
    then must still end the job, release the slot and leave the lab free (phase 2's review
    listed this path as untested)."""
    from modellab.inspect import model_prompt_forward

    entered, release = threading.Event(), threading.Event()
    original = model_prompt_forward.materialise_eval

    def loading(schema, weights):
        entered.set()
        release.wait(60)
        return original(schema, weights)

    monkeypatch.setattr(job, "materialise_eval", loading)
    folder = tmp_path / "data"
    copytree(copying_files[0], folder)
    with running_lab(folder) as lab:
        body = saved(lab, copying_files[1])
        if mode == "start":
            pair = copying.check_pair()
            body = {**body, "clean": pair["clean"], "corrupted": pair["corrupted"]}
        started = lab.client.post(f"{PREFIX}/{mode}", json=body)
        assert started.status_code == 202, started.text
        assert entered.wait(60)
        service = lab.app.state.interventions
        assert service.occupied and not slot_free()
        threading.Timer(0.3, release.set).start()
    # The lab's shutdown waited for the worker: the job stopped at its first check after the build.
    assert not service.occupied and slot_free()
    assert service._job.state == "stopped" and service._job.result is None  # noqa: SLF001 (the job, after the app has gone)
    assert not (folder / records.FOLDER).exists()


# Section 6's third map: the probe inside a single pair's map job.


def usable_anyway(monkeypatch):
    """Let the barely trained run's pairs through the checks, with a margin gap of exactly 2:
    the shares are then not about a model that copies, but every path past the checks runs.
    (No default test can train a run that learns to copy: that takes minutes, `-m slow`.)"""
    from dataclasses import replace

    from modellab.interventions.metric import margin
    from modellab.interventions.pairs import JudgedPair

    real = job.judge_pair

    def judged(pair, clean_logits, corrupted_logits, tokeniser):
        found = real(pair, clean_logits, corrupted_logits, tokeniser)
        a, b = pair.answers
        good = margin(clean_logits, a, b)
        return JudgedPair(tuple(replace(check, outcome="passed") for check in found.checks), (a, b), (False, False),
                          (good, good - 2.0))

    monkeypatch.setattr(job, "judge_pair", judged)


def a_pair(lab, run, **pair):
    written = copying.check_pair()
    return {**saved(lab, run), "clean": written["clean"], "corrupted": written["corrupted"],
            "clean_answer": written["clean_answer"], "corrupted_answer": written["corrupted_answer"], **pair}


def test_a_map_of_a_written_pair_on_a_copying_run_draws_the_probe_beside_it(lab, copying_files, monkeypatch, models):
    usable_anyway(monkeypatch)
    body = a_pair(lab, copying_files[1])
    checked = lab.client.post(f"{PREFIX}/check", json=body).json()
    assert checked["usable"] is True and checked["plan"]["probe"] is True
    started = lab.client.post(f"{PREFIX}/start", json=body)
    assert started.status_code == 202, started.text
    # The probe trains as the average's does, so the map takes the average's time limit.
    assert started.json()["deadline_seconds"] == lab.app.state.interventions.average_deadline
    done = finished(lab.client, started.json()["ticket"])
    assert done["state"] == "ready", done
    assert slot_free() and all(no_hooks(m) for m in models)
    probe = done["result"]["readings"]["probe"]
    assert done["result"]["readings"]["probe_reason"] is None
    assert len(probe["accuracy"]) == 3 and all(len(row) == copying.PROMPT_LENGTH for row in probe["accuracy"])
    assert probe["rows"] == done["result"]["maps"]["resid"]["rows"]
    assert probe["position_labels"] == copying.position_labels() and probe["label_position"] == copying.CHANGED
    assert probe["train"] == {"pairs": 1_500, "seed": 2} and probe["test"] == {"pairs": 400, "seed": 3}
    assert probe["accuracy"][0][copying.CHANGED] == 1.0  # the letter's own embedding, in any model
    assert (done["stage"], done["done"], done["total"]) == ("probe", 2 * copying.PROBE_STEPS, 2 * copying.PROBE_STEPS)
    conditions = done["result"]["conditions"]
    assert 0 < conditions["probe_seconds"] <= conditions["seconds"]
    # The next map's estimate is scaled from the map's own time, without the probe's.
    assert lab.app.state.interventions._last["seconds"] == pytest.approx(  # noqa: SLF001
        conditions["seconds"] - conditions["probe_seconds"])
    saved_map = lab.client.post(f"{PREFIX}/save", json={"ticket": done["ticket"]})
    assert saved_map.status_code == 200, saved_map.text
    kept = lab.client.get(f"{PREFIX}/records/{saved_map.json()['id']}").json()
    assert kept["readings"]["probe"]["accuracy"] == probe["accuracy"]


def test_a_pair_of_another_shape_on_a_copying_run_gets_no_probe_and_says_why(lab, copying_files, monkeypatch):
    usable_anyway(monkeypatch)
    body = a_pair(lab, copying_files[1], clean="\nabcdefgh|abc", corrupted="\nabzdefgh|abz",
                  clean_answer="d", corrupted_answer="d")
    body["corrupted_answer"] = "e"
    checked = lab.client.post(f"{PREFIX}/check", json=body).json()
    assert checked["plan"]["probe"] is False
    started = lab.client.post(f"{PREFIX}/start", json=body).json()
    assert started["deadline_seconds"] == lab.app.state.interventions.deadline  # no probe, so the map's own limit
    done = finished(lab.client, started["ticket"])
    assert done["state"] == "ready", done
    readings = done["result"]["readings"]
    assert readings["probe"] is None and readings["probe_reason"] == "other_shape"
    assert "probe_seconds" not in done["result"]["conditions"]


def test_a_written_pair_on_a_copying_run_whose_tokeniser_joins_letters_gets_no_probe_and_the_maps_limit(
        lab, copying_files, monkeypatch):
    """The limit follows what the plan decides, not the pair's text alone: a copying run whose
    tokeniser does not read one letter a token draws no probe, so its map keeps 75 s (review of
    phase 5: the job took the average's 240 s for it)."""
    usable_anyway(monkeypatch)
    monkeypatch.setattr(copying, "letter_ids", lambda tokeniser: None)
    body = a_pair(lab, copying_files[1])
    assert lab.client.post(f"{PREFIX}/check", json=body).json()["plan"]["probe"] is False
    done = finished(lab.client, lab.client.post(f"{PREFIX}/start", json=body).json()["ticket"])
    assert done["state"] == "ready", done
    assert done["result"]["readings"]["probe_reason"] == "tokeniser" and done["result"]["readings"]["probe"] is None
    assert done["deadline_seconds"] == lab.app.state.interventions.deadline


class HoldProbe:
    """Hold the worker inside the probe's training (`copying.probe_accuracies`) until released."""

    def __init__(self, monkeypatch, then=None):
        self.entered, self.release = threading.Event(), threading.Event()
        original = copying.probe_accuracies

        def held(*args, **kwargs):
            self.entered.set()
            self.release.wait(60)
            if then is not None:
                then()
            return original(*args, **kwargs)

        monkeypatch.setattr(copying, "probe_accuracies", held)


def test_stopping_a_map_inside_its_probe_keeps_nothing_and_frees_the_slot(lab, copying_files, monkeypatch, models):
    usable_anyway(monkeypatch)
    hold = HoldProbe(monkeypatch)
    ticket = lab.client.post(f"{PREFIX}/start", json=a_pair(lab, copying_files[1])).json()["ticket"]
    assert hold.entered.wait(120)
    running = lab.client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    assert running["stage"] == "probe" and running["holds_saved_state_slot"] is True and not slot_free()
    assert lab.client.post(f"{PREFIX}/cancel", json={"ticket": ticket}).json()["state"] == "stopping"
    hold.release.set()
    done = finished(lab.client, ticket)
    assert done["state"] == "stopped" and "result" not in done and done["holds_saved_state_slot"] is False
    assert slot_free() and not lab.app.state.interventions.occupied and all(no_hooks(m) for m in models)
    assert lab.app.state.interventions._last is None  # noqa: SLF001 (nothing kept for the next estimate either)


def test_a_map_with_its_probe_runs_past_75_seconds_and_stops_at_240(lab, copying_files, monkeypatch, models):
    """Past the map's 75 s inside the probe the job carries on; past 240 s it stops, saying 240."""
    usable_anyway(monkeypatch)
    real = copying.probe_accuracies
    service = lab.app.state.interventions
    now = [0.0]
    monkeypatch.setattr(service, "clock", lambda: now[0])
    hold = HoldProbe(monkeypatch, then=lambda: now.__setitem__(0, service.deadline + 1))
    ticket = lab.client.post(f"{PREFIX}/start", json=a_pair(lab, copying_files[1])).json()["ticket"]
    assert hold.entered.wait(120)
    hold.release.set()
    done = finished(lab.client, ticket)
    assert done["state"] == "ready" and done["deadline_seconds"] == service.average_deadline, done
    assert slot_free() and not service.occupied

    monkeypatch.setattr(copying, "probe_accuracies", real)
    now[0] = 0.0
    hold = HoldProbe(monkeypatch, then=lambda: now.__setitem__(0, service.average_deadline + 1))
    ticket = lab.client.post(f"{PREFIX}/start", json=a_pair(lab, copying_files[1])).json()["ticket"]
    assert hold.entered.wait(120)
    hold.release.set()
    done = finished(lab.client, ticket)
    assert done["state"] == "timed_out" and done["deadline_seconds"] == 240.0 and "result" not in done
    assert done["error"]["message"].startswith("The map passed this lesson's time limit of 240 seconds after ")
    assert slot_free() and not service.occupied and all(no_hooks(m) for m in models)


def test_the_lab_stops_a_map_inside_its_probe_when_it_shuts_down(copying_files, tmp_path, monkeypatch, models):
    usable_anyway(monkeypatch)
    hold = HoldProbe(monkeypatch)
    folder = tmp_path / "data"
    copytree(copying_files[0], folder)
    with running_lab(folder) as lab:
        started = lab.client.post(f"{PREFIX}/start", json=a_pair(lab, copying_files[1]))
        assert started.status_code == 202, started.text
        assert hold.entered.wait(120)
        service = lab.app.state.interventions
        assert service.occupied and not slot_free()
        threading.Timer(0.3, hold.release.set).start()
    assert not service.occupied and slot_free() and all(no_hooks(m) for m in models)
    assert service._job.state == "stopped" and service._job.result is None  # noqa: SLF001 (the job, after the app has gone)


def test_a_map_on_a_run_not_trained_on_the_copying_text_gets_no_probe(lab, intervention_files, monkeypatch):
    for part in ("runs", "datasets", "tokenisers"):
        copytree(intervention_files[0] / part, lab.data_dir / part, dirs_exist_ok=True)
    body = {**saved(lab, intervention_files[1], FINAL), "clean": "ab cab a", "corrupted": "ab cab c",
            "confirm_private": True}
    started = lab.client.post(f"{PREFIX}/start", json=body).json()
    assert started["deadline_seconds"] == lab.app.state.interventions.deadline
    done = finished(lab.client, started["ticket"])
    assert done["state"] == "ready", done
    assert done["result"]["usable"] is True  # the pair `test_interventions_job.py` maps on this run
    readings = done["result"]["readings"]
    assert readings["probe"] is None and readings["probe_reason"] == "not_copying"


# The run that learns to copy: minutes of training, so `-m slow`.


@pytest.mark.slow
def test_a_tiny_run_trained_through_train_learns_to_copy_and_the_average_shows_where(tmp_path):
    """The Tiny preset with the Train form's defaults and the lesson's suggestion for the fixed
    form (2,000 updates at a learning rate of 0.001), seed 0, as Train's link fills it in; 1.2 to
    7.4 minutes through Train on the owner's Mac at load 13 to 36 (review of phase 4, 28 December
    2026, which found Train's default learning rate of 0.003 taught 3 of 9 runs)."""
    from modellab.kinds.gpt_kind import GPTKind
    from conftest import copying_run

    defaults = {field["name"]: field["default"] for field in GPTKind().settings()["fields"]}
    with running_lab(tmp_path / "data") as lab:
        run_id, _ = copying_run(lab, {**defaults, **copying.SUGGESTED["fixed"], "seed": 0, "device": "cpu",
                                      "eval_interval": 1_000, "checkpoint_interval": 1_000}, timeout=900)
        done = finished(lab.client, lab.client.post(f"{PREFIX}/average", json=saved(lab, run_id)).json()["ticket"])
    assert done["state"] == "ready", done
    average, probe = done["result"]["average"], done["result"]["probe"]
    assert average["usable"] >= 45, average["written"]
    mean = average["resid"]["mean"]
    # The two cells every causal map restores by construction, and only there in the first row.
    assert mean[0][copying.CHANGED] == pytest.approx(1.0, abs=1e-3) and mean[-1][-1] == pytest.approx(1.0, abs=1e-3)
    assert max(abs(value) for position, value in enumerate(mean[0]) if position != copying.CHANGED) < 1e-3
    # The probe reads the changed letter at the last position once a block has moved it there.
    assert probe["accuracy"][-1][-1] > 0.9 and max(max(row) for row in probe["control"]) < 0.15
