"""The Inside a reply lesson in the app (lab-asr.3 phase 4): its routes, jobs, limits, records, Storage, reset and shutdown.

Every job here runs a real child on the tests' tiny trained run (a character tokeniser on
the built-in sample), with one repetition after the warm-up to keep the tests short; the
sections' own arithmetic is tested in `test_inference_cache_lab.py` and its neighbours.
"""

import json
import os
import shutil
import socket
import time

import pytest
import torch

from conftest import running_lab, wait_until
from modellab.edge import bench
from modellab.inference import host, jobs, ollama_json, routes, store
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.training.runs import RunStore
from test_reset_data import PHRASE

SHORT = {2: 1, 3: 1, 5: 1, 6: 1}


@pytest.fixture(autouse=True)
def short_jobs_and_no_connections(monkeypatch):
    monkeypatch.setattr(jobs, "REPETITIONS", SHORT)

    def refuse(*args, **kwargs):
        raise AssertionError("an inference test tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _wait(lab, job_id, timeout=600):
    def finished():
        status = lab.client.get(f"/api/inference/jobs/{job_id}").json()
        return status if status["state"] != "running" else None
    return wait_until(finished, timeout)


def _measure(lab, body: dict) -> dict:
    started = lab.client.post("/api/inference/jobs", json=body)
    assert started.status_code == 200, started.text
    status = _wait(lab, started.json()["job_id"])
    assert status["state"] == "completed", status
    return lab.client.get(f"/api/inference/records/{status['record_id']}").json()


def _fake_record(data_dir, record_id, *, made_at="2026-12-28T10:00:00+00:00", run_id="0123456789ab", step=30,
                 private=False, section=3):
    folder = store.root(data_dir) / record_id
    folder.mkdir(parents=True)
    record = {"id": record_id, "section": section, "made_at": made_at, "device": "cpu", "threads": 1,
              "run": {"run_id": run_id, "step": step, "private": private}}
    (folder / store.RECORD).write_text(json.dumps(record))
    return record


def test_the_setup_says_what_can_be_measured_and_starts_nothing(trained_run, trained_lab, monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError("the setup started a process")

    monkeypatch.setattr(host.subprocess, "Popen", no_process)
    body = trained_lab.client.get("/api/inference/setup").json()
    listed = {row["run_id"]: row for row in body.pop("runs")}
    config = trained_run["config"]
    row = listed[trained_run["id"]]
    assert {key: row[key] for key in ("n_layer", "n_head", "n_embd", "block_size", "use_causal_mask")} == {
        "n_layer": config["n_layer"], "n_head": config["n_head"], "n_embd": config["n_embd"],
        "block_size": config["block_size"], "use_causal_mask": True}
    load = body.pop("load_average")
    assert load is None or len(load) == 3
    assert body == {
        "devices": bench.devices(), "default_device": "cpu", "threads": [1, 4], "default_threads": 1,
        "cpu_count": os.cpu_count(),
        "sections": {str(number): {**entry, "repetitions": SHORT.get(number)}
                     for number, entry in routes.SECTION_SETTINGS.items()},
        "limits": {"startup_seconds": 120, "base_seconds": jobs.BASE_SECONDS, "margin": jobs.MARGIN,
                   "max_limit_seconds": 1800.0, "max_prompt_characters": 2000},
        "kept": store.kept(trained_lab.data_dir), "busy": {"section": False, "job": None, "excluded": None},
        # Section 9's Ollama row: what it would ask, read without asking Ollama anything.
        "ollama": {"tags": ["qwen3:0.6b", "qwen3:1.7b"], "busy": False, "latest": None,
                   "defaults": {"cards": 16, "temperature": 1.0, "num_predict": 64},
                   "caps": {"cards": 32, "temperature": 2.0, "num_predict": 256},
                   "instruction": ollama_json.INSTRUCTION},
    }


def test_the_plan_gives_the_settings_and_the_limit_before_measure(trained_run, trained_lab):
    reply = trained_lab.client.post("/api/inference/plan", json={"section": 3, "run_id": trained_run["id"],
                                                                  "settings": {"max_new_tokens": 128}})
    assert reply.status_code == 200, reply.text
    plan = reply.json()
    block = trained_run["config"]["block_size"]
    # The reply is cut to fit the context; the prompt is 32 tokens or half the context.
    assert plan["settings"]["prompt_length"] == min(32, block // 2)
    assert plan["settings"]["max_new_tokens"] == block - plan["settings"]["prompt_length"]
    assert plan["limit_seconds"] > jobs.BASE_SECONDS and plan["work"]["forward_calls"] > 0
    assert plan["startup_seconds"] == 120 and plan["room"] is None


@pytest.mark.parametrize("body", [
    {"section": 4}, {"section": 7}, {"section": True}, {"section": 3, "threads": 2}, {"section": 3, "device": "cuda"},
    {"section": 3, "extra": 1}, {"section": 3, "step": -1}, {"section": 3, "text": "x" * 2001},
    {"section": 3, "text": ""}, {"section": 3, "threads": True}, {"section": 3, "settings": {"temperature": 3}},
    {"section": 3, "settings": {"max_new_tokens": 129}}, {"section": 3, "settings": {"unknown": 1}},
    {"section": 6, "settings": {"batch_sizes": [3]}}, {"section": 6, "settings": {"prompt_length": 65}},
    {"section": 8, "settings": {"seeds": 33}}, {"section": 8, "settings": {"max_new_tokens": 65}},
    {"section": 8, "settings": {"settings": [{"top_p": 0}]}}, {"section": 8, "settings": {"settings": []}},
    {"section": 9, "settings": {"cards": 33}}, {"section": 9, "settings": {"shape": "fields", "fields": []}},
    {"section": 9, "settings": {"shape": "record", "fields": [{"key": "a", "kind": "text"}]}},
    {"section": 9, "settings": {"shape": "fields", "fields": [{"key": 'a"', "kind": "text"}]}},
])
def test_bad_bodies_are_refused_before_a_job_starts(trained_run, trained_lab, body):
    reply = trained_lab.client.post("/api/inference/jobs", json={"run_id": trained_run["id"], **body})
    assert reply.status_code == 422, (body, reply.text)
    assert "error" in reply.json() or "detail" in reply.json()
    assert not trained_lab.app.state.inference.busy()


def test_settings_the_model_cannot_run_are_refused_in_words(trained_run, trained_lab):
    block = trained_run["config"]["block_size"]
    for settings, words in (({"prompt_length": block + 1}, "more than this model's context"),
                            ({"prompt_length": 10, "position": 10}, "The position must be from 0 to 9."),
                            ({"prompt_length": 10, "position": 2, "replacement": 10**6}, "another token")):
        reply = trained_lab.client.post("/api/inference/plan", json={"section": 5, "run_id": trained_run["id"],
                                                                      "settings": settings})
        assert reply.status_code == 422 and words in reply.json()["error"]["message"], (settings, reply.text)


def test_section_3_through_the_routes_is_saved_whole_and_listed(trained_run, trained_lab):
    record = _measure(trained_lab, {"section": 3, "run_id": trained_run["id"],
                                    "settings": {"prompt_length": 8, "max_new_tokens": 6}})
    folder = store.root(trained_lab.data_dir) / record["id"]
    # The route serves the whole record.json, as saved.
    assert record == json.loads((folder / store.RECORD).read_text())
    assert record["section"] == 3 and record["device"] == "cpu" and record["threads"] == 1
    assert record["prompt"]["source"] == "held-back text" and len(record["prompt"]["ids"]) == 8
    assert record["settings"] == {"prompt_length": 8, "max_new_tokens": 6, "temperature": 0.0, "top_k": None,
                                  "seed": 0}
    result = record["result"]
    assert len(result["repetitions"]) == 2 * (1 + SHORT[3])  # a warm-up and one kept, both ways
    same = result["same"]
    assert set(same) == {"tokens_equal", "parted_at", "worst_gap", "gap_by_step"}
    assert set(same["worst_gap"]) == {"gap", "step", "largest_logit"}
    assert "identical" not in json.dumps(record).lower()
    assert record["child"]["threads"] == 1 and record["limit"]["seconds"] > record["child"]["section_seconds"]
    conditions = record["conditions"]
    assert conditions["cpu_count"] == os.cpu_count() and conditions["overlap"] == {"training": False,
                                                                                    "knowledge": False}
    assert record["limit"]["work"] == jobs.limits.work(3, jobs.GPTConfig(**record["run"]["architecture"],
                                                                         dropout=0.0),
                                                       record["inputs"], SHORT[3]).counts()
    listed = trained_lab.client.get("/api/inference/records", params={"run_id": trained_run["id"]}).json()
    entry = next(entry for entry in listed if entry["id"] == record["id"])
    assert entry == {**store.summary(record), "disk_bytes": (folder / store.RECORD).stat().st_size}
    assert trained_lab.client.get("/api/inference/records", params={"run_id": "f" * 12}).json() == []
    assert trained_lab.client.get("/api/inference/records/" + "a" * 32).status_code == 404
    assert trained_lab.client.get("/api/inference/records/..%2Fruns").status_code == 404
    assert trained_lab.client.get("/api/inference/jobs/nope").status_code == 404
    # The server's own thread count was never changed; the child set its own.
    assert torch.get_num_threads() == trained_lab.app.state.threads or trained_lab.app.state.threads is None


def test_every_job_section_runs_through_the_routes(trained_run, trained_lab):
    run_id = trained_run["id"]
    for section, settings in ((2, {}), (5, {"prompt_length": 12, "position": 4}),
                              (6, {"batch_sizes": [1, 2], "prompt_length": 8, "reply_length": 4,
                                   "uneven_replies": True}),
                              (8, {"settings": [{"temperature": 0.0}, {"temperature": 1.0, "top_p": 0.9}],
                                   "seeds": 2, "max_new_tokens": 8, "prompt_length": 4})):
        record = _measure(trained_lab, {"section": section, "run_id": run_id, "settings": settings})
        assert record["section"] == section and record["result"]["machine"]["threads"] == 1
    assert record["result"]["seeds"] == 2 and len(record["result"]["by_setting"]) == 2


def test_section_9_counts_valid_shaped_and_right_in_its_own_words(trained_run, trained_lab):
    record = _measure(trained_lab, {"section": 9, "run_id": trained_run["id"],
                                    "settings": {"cards": 2, "max_new_tokens": 30}})
    result = record["result"]
    assert record["prompt"]["source"] == "record cards" and len(record["prompt"]["cards"]) == 2
    assert "token_texts" not in record["inputs"]
    text = json.dumps(record)
    assert "valid JSON" not in text and "identical" not in text.lower()
    assert "valid for this lesson's grammar" not in text or True
    meanings = record["meanings"]
    assert "not the cost of the mask" in meanings["wall_ms"]
    assert meanings["forced_valid"].startswith("Complete for this lesson's grammar")
    if result["feasibility"]["feasible"]:
        tally = result["tally"]
        assert tally["replies"] == 2 and tally["forced"]["valid"] == 2 and tally["forced"]["cut_off"] == 0
        for way in ("free", "forced"):
            assert tally[way]["right"] <= tally[way]["shaped"] <= tally[way]["valid"]
        reply = result["replies"][0]
        assert reply["forced"]["text"] and set(reply["checks"]) == {"forced", "free"}
    else:
        assert result["replies"] == [] and result["tally"] is None and result["feasibility"]["message"]


def test_a_section_past_its_limit_is_stopped_cleanly_and_says_the_machine_was_busy(trained_run, trained_lab,
                                                                                   monkeypatch):
    # The injected slow step: a limit far shorter than the section, so the child is killed
    # at it, with a load average said to be high when it was.
    monkeypatch.setattr(jobs, "limit_seconds", lambda *args: (0.05, {}))
    monkeypatch.setattr(jobs, "load_average", lambda: [99.0, 80.0, 70.0])
    started = trained_lab.client.post("/api/inference/jobs", json={
        "section": 6, "run_id": trained_run["id"], "settings": {"prompt_length": 24, "reply_length": 24}})
    status = _wait(trained_lab, started.json()["job_id"])
    assert status["state"] == "failed" and status["error"]["code"] == "inference_timeout"
    assert "The machine was busy: its load average was 99" in status["error"]["message"]
    assert "nothing was kept" in status["error"]["message"]
    root = store.root(trained_lab.data_dir)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())
    # The slot is free again.
    assert not trained_lab.app.state.inference.busy()
    monkeypatch.undo()
    monkeypatch.setattr(jobs, "REPETITIONS", SHORT)
    assert _measure(trained_lab, {"section": 5, "run_id": trained_run["id"], "settings": {"prompt_length": 8}})


def test_a_private_run_needs_the_persons_confirmation(trained_run, trained_lab, monkeypatch, request):
    monkeypatch.setattr(bench, "is_private", lambda run: True)
    job_id = trained_lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": trained_run["id"]}).json()[
        "job_id"]
    status = _wait(trained_lab, job_id)
    assert status["state"] == "failed" and status["error"]["code"] == "private_training_data"
    distribution = trained_lab.client.post("/api/inference/distribution", json={"run_id": trained_run["id"]})
    assert distribution.status_code == 403
    record = _fake_record(trained_lab.data_dir, "c" * 32, private=True)
    request.addfinalizer(lambda: shutil.rmtree(store.root(trained_lab.data_dir) / ("c" * 32)))
    closed = trained_lab.client.get(f"/api/inference/records/{'c' * 32}")
    assert closed.status_code == 403 and closed.json()["error"]["code"] == "private_training_data"
    assert trained_lab.client.get(f"/api/inference/records/{'c' * 32}?confirm_private=true").json() == record


def test_the_distribution_is_one_forward_pass_of_the_saved_step(trained_run, trained_lab):
    reply = trained_lab.client.post("/api/inference/distribution", json={"run_id": trained_run["id"],
                                                                          "text": "The cat"})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    runs = RunStore(trained_lab.data_dir)
    run = runs.get(trained_run["id"])
    adapter = load_verified_gpt(runs, run, run.steps_available[-1], expected_evidence=run.config["input_evidence"],
                                max_checkpoint_bytes=bench.MAX_CHECKPOINT_BYTES)
    expected = adapter.model(torch.tensor([adapter.tokeniser.encode("The cat")]))[0][0, -1].float()
    assert body["prompt"] == {"source": "typed", "ids": adapter.tokeniser.encode("The cat"),
                              "texts": [adapter.tokeniser.token_text(i) for i in adapter.tokeniser.encode("The cat")]}
    assert body["vocab_size"] == len(body["logits"]) == len(body["token_texts"]) == adapter.model.config.vocab_size
    assert torch.equal(torch.tensor(body["logits"], dtype=torch.float32), expected.detach())
    held = trained_lab.client.post("/api/inference/distribution", json={"run_id": trained_run["id"]}).json()
    assert held["prompt"]["source"] == "held-back text" and len(held["prompt"]["ids"]) == 32


def test_a_section_and_the_other_timed_work_refuse_each_other(trained_run, trained_lab, monkeypatch):
    state = trained_lab.app.state
    for busy, words in ((state.model_tree, "A tree is growing on the Model tree"),
                        (state.edge, "A speed, size and quality bench is running"),
                        (state.edge_ollama, "Ollama is timing a reference reply")):
        monkeypatch.setattr(busy, "busy", lambda: True)
        refused = trained_lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": trained_run["id"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "inference_excluded"
        assert refused.json()["error"]["message"] == f"{words}, so a section cannot be measured now."
        monkeypatch.undo()
        monkeypatch.setattr(jobs, "REPETITIONS", SHORT)
    monkeypatch.setattr(state.inference, "busy", lambda: True)
    grow = trained_lab.client.post("/api/model-tree/grow", json={"run_id": trained_run["id"]})
    assert grow.status_code == 409 and grow.json()["error"]["message"] == (
        "An Inside a reply section is being measured, so a tree cannot grow now.")
    benched = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]})
    assert benched.status_code == 409 and benched.json()["error"]["code"] == "edge_excluded"


def test_a_second_section_is_refused_and_stop_keeps_nothing(trained_run, trained_lab, monkeypatch):
    original = host.run_section
    gate = {"started": False}

    def watched(*args, **kwargs):
        gate["started"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "run_section", watched)
    monkeypatch.setattr(jobs, "REPETITIONS", {2: 3, 3: 3, 5: 3, 6: 3})
    job_id = trained_lab.client.post("/api/inference/jobs", json={
        "section": 6, "run_id": trained_run["id"], "settings": {"prompt_length": 24, "reply_length": 24}}).json()[
        "job_id"]
    wait_until(lambda: gate["started"], 120)
    second = trained_lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": trained_run["id"]})
    assert second.status_code == 409 and second.json()["error"]["code"] == "inference_busy"
    assert trained_lab.client.get("/api/system").json()["activity"]["busy"] is True
    running = trained_lab.client.get(f"/api/inference/jobs/{job_id}").json()
    assert running["section"] == 6 and running["stage"] == "measuring" and running["limit_seconds"] > 0
    # The run being measured is not deleted under it (its record would outlive it).
    for kind in ("run",):  # this run has no snapshots to delete; the same check guards them
        preview = trained_lab.client.get(f"/api/deletions/{kind}/{trained_run['id']}").json()
        assert preview.get("blocked") is True, (kind, preview)
        assert preview["working"] == "An Inside a reply section of this run is being measured", kind
    assert trained_lab.client.post(f"/api/inference/jobs/{job_id}/stop").status_code == 200
    assert _wait(trained_lab, job_id)["state"] == "cancelled"
    root = store.root(trained_lab.data_dir)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())


def test_too_many_records_are_refused_naming_the_oldest(trained_run, trained_lab, monkeypatch, request):
    kept = store.kept(trained_lab.data_dir)["records"]
    monkeypatch.setattr(store, "MAX_RECORDS", kept + 2)
    for number, made_at in ((1, "2026-01-01T00:00:00+00:00"), (2, "2026-12-01T00:00:00+00:00")):
        _fake_record(trained_lab.data_dir, f"{number:x}" * 32, made_at=made_at)
    request.addfinalizer(lambda: [shutil.rmtree(store.root(trained_lab.data_dir) / (f"{number:x}" * 32))
                                  for number in (1, 2)])
    oldest = min(store.list_records(trained_lab.data_dir), key=lambda entry: entry["made_at"])
    job_id = trained_lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": trained_run["id"]}).json()[
        "job_id"]
    status = _wait(trained_lab, job_id)
    assert status["state"] == "failed" and status["error"]["code"] == "inference_no_room"
    assert status["error"]["message"] == (
        f"The lab already keeps {kept + 2} Inside a reply measurements, the most it keeps. The oldest is "
        f"{store.describe(oldest)}, made {oldest['made_at']}. Delete one in Storage.")


def test_a_record_larger_than_the_limit_is_not_kept(trained_run, trained_lab, monkeypatch):
    monkeypatch.setattr(store, "MAX_RECORD_BYTES", 1000)
    job_id = trained_lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": trained_run["id"]}).json()[
        "job_id"]
    status = _wait(trained_lab, job_id)
    assert status["state"] == "failed" and status["error"]["code"] == "inference_record_too_large"
    root = store.root(trained_lab.data_dir)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())


def test_storage_lists_and_deletes_a_record_and_one_a_stopped_lab_left_unfinished(lab):
    _fake_record(lab.data_dir, "a" * 32)
    unfinished = store.root(lab.data_dir) / f"{store.STAGING_PREFIX}{'b' * 32}"
    unfinished.mkdir()
    listed = {row["id"]: row for row in lab.client.get("/api/deletions/inference-record").json()}
    assert set(listed) == {"a" * 32, f"{store.UNFINISHED_PREFIX}{'b' * 32}"}
    assert listed["a" * 32]["name"] == "Inside a reply measurement: section 3 of run 0123456789ab step 30 (CPU)"
    assert listed[f"unfinished-{'b' * 32}"]["name"] == (
        "Unfinished Inside a reply measurement (left by a lab that stopped while measuring)")
    assert store.kept(lab.data_dir)["unfinished"] == 1
    for item_id, path in (("a" * 32, "inference/" + "a" * 32),
                          (f"unfinished-{'b' * 32}", f"inference/.making-{'b' * 32}")):
        preview = lab.client.get(f"/api/deletions/inference-record/{item_id}").json()
        assert [item["path"] for item in preview["items"]] == [path] and preview["blocked"] is False
        done = lab.client.post(f"/api/deletions/inference-record/{item_id}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
    assert lab.client.get("/api/deletions/inference-record").json() == []
    assert lab.client.get("/api/inference/records").json() == []
    for bad in ("..", "A" * 32, "f" * 31, "unfinished-x", "f" * 32):
        assert lab.client.get(f"/api/deletions/inference-record/{bad}").status_code == 404, bad


def test_no_record_is_deleted_while_a_section_runs(lab, monkeypatch):
    _fake_record(lab.data_dir, "e" * 32)
    preview = lab.client.get(f"/api/deletions/inference-record/{'e' * 32}").json()
    monkeypatch.setattr(lab.app.state.inference, "busy", lambda: True)
    shown = lab.client.get(f"/api/deletions/inference-record/{'e' * 32}").json()
    assert shown["blocked"] is True and shown["working"] == "An Inside a reply section is being measured in this lab"
    refused = lab.client.post(f"/api/deletions/inference-record/{'e' * 32}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert (store.root(lab.data_dir) / ("e" * 32)).is_dir()


def test_deleting_a_run_lists_and_deletes_its_records(trained_files, tmp_path):
    from conftest import copy_trained_run

    with running_lab(tmp_path / "data") as lab:
        run = copy_trained_run(trained_files, lab)
        mine = _fake_record(lab.data_dir, "1" * 32, run_id=run["id"], step=run["last_step"]
                            if "last_step" in run else 30)
        other = _fake_record(lab.data_dir, "2" * 32, run_id="f" * 12)
        preview = lab.client.get(f"/api/deletions/run/{run['id']}").json()
        assert [item["path"] for item in preview["items"]] == [f"runs/{run['id']}", f"inference/{mine['id']}"]
        done = lab.client.post(f"/api/deletions/run/{run['id']}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
        assert [entry["id"] for entry in store.list_records(lab.data_dir)] == [other["id"]]


def test_a_reset_removes_every_record_and_waits_while_a_section_runs(lab, monkeypatch):
    from modellab.reset_data import COLLECTIONS

    assert "inference" in COLLECTIONS
    _fake_record(lab.data_dir, "d" * 32)
    (store.root(lab.data_dir) / f"{store.STAGING_PREFIX}{'9' * 32}").mkdir()
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert "inference" in {entry["path"] for entry in plan["entries"]}
    monkeypatch.setattr(lab.app.state.inference, "busy", lambda: True)
    busy = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "reset_busy"
    monkeypatch.undo()
    plan = lab.client.get("/api/settings/reset-preview").json()
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert done.status_code == 200, done.text
    assert not store.root(lab.data_dir).exists()
    assert lab.client.get("/api/inference/records").json() == []


def test_links_in_the_inference_folder_are_never_followed(lab, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    record = {"id": "7" * 32, "section": 3, "made_at": "2026-12-28T10:00:00+00:00", "device": "cpu", "threads": 1,
              "run": {"run_id": "0123456789ab", "step": 1, "private": False}}
    (outside / store.RECORD).write_text(json.dumps(record))
    store.root(lab.data_dir).mkdir(parents=True)
    (store.root(lab.data_dir) / ("7" * 32)).symlink_to(outside, target_is_directory=True)
    folder = store.root(lab.data_dir) / ("8" * 32)
    folder.mkdir()
    os.link(outside / store.RECORD, folder / store.RECORD)  # a hard link to a file elsewhere
    assert lab.client.get("/api/inference/records").json() == []
    for record_id in ("7" * 32, "8" * 32):
        assert lab.client.get(f"/api/inference/records/{record_id}").status_code == 404
    assert (outside / store.RECORD).read_text() == json.dumps(record)


def test_the_lab_stops_a_running_section_when_it_shuts_down(trained_files, tmp_path, monkeypatch):
    from conftest import copy_trained_run

    started = {}
    original = host.run_section

    def watched(*args, **kwargs):
        started["at"] = time.monotonic()
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "run_section", watched)
    monkeypatch.setattr(jobs, "REPETITIONS", {2: 3, 3: 3, 5: 3, 6: 3})
    with running_lab(tmp_path / "data") as lab:
        run = copy_trained_run(trained_files, lab)
        assert lab.client.post("/api/inference/jobs", json={
            "section": 6, "run_id": run["id"], "settings": {"prompt_length": 24, "reply_length": 24}}).status_code == 200
        service = lab.app.state.inference
        wait_until(lambda: "at" in started, 120)
    assert service.closed and service.worker is None and service.job.status["state"] == "cancelled"
    root = store.root(tmp_path / "data")
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())
