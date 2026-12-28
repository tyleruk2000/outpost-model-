"""The edge bench in the app: its routes and whole replies, what it refuses beside, Storage, reset and shutdown (lab-4gh.9, phase 2)."""

import json
import os
import shutil
import socket
import time

import pytest

from conftest import running_lab, wait_until
from modellab.edge import bench, host, protocol, store, variants
from modellab.training.runs import RunStore
from test_reset_data import PHRASE

# Two repetitions of two warm replies keep the route tests short; the ladder's full
# settings are tested in test_edge_bench.py.
REPETITIONS, WARM = 2, 2


@pytest.fixture(autouse=True)
def short_ladder_and_no_connections(monkeypatch):
    monkeypatch.setattr(bench, "REPETITIONS", REPETITIONS)
    monkeypatch.setattr(bench, "WARM_REPLIES", WARM)

    def refuse(*args, **kwargs):
        raise AssertionError("an edge test tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _wait(lab, job_id, timeout=600):
    def finished():
        status = lab.client.get(f"/api/edge/jobs/{job_id}").json()
        return status if status["state"] != "running" else None
    return wait_until(finished, timeout)


def _fake_bench(data_dir, bench_id, *, made_at="2026-12-26T10:00:00+00:00", size=100, private=False):
    folder = store.root(data_dir) / bench_id
    folder.mkdir(parents=True)
    record = {"id": bench_id, "made_at": made_at, "runs": [{"run_id": "0123456789ab", "step": 30, "private": private}],
              "settings": {"device": "cpu"}}
    (folder / store.RECORD).write_text(json.dumps(record))
    (folder / "f32.safetensors").write_bytes(b"0" * size)
    return record


def test_the_overview_says_what_can_be_benched_and_starts_and_contacts_nothing(trained_run, trained_lab, monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError("the overview started a process")

    monkeypatch.setattr(host.subprocess, "Popen", no_process)
    reply = trained_lab.client.get("/api/edge/overview")
    assert reply.status_code == 200
    config = trained_run["config"]
    tokeniser = trained_lab.client.get(f"/api/tokenisers/{config['tokeniser_id']}").json()
    run = RunStore(trained_lab.data_dir).get(trained_run["id"])
    expected_run = {
        "run_id": trained_run["id"], "status": "finished", "steps": run.steps_available,
        "last_step": run.steps_available[-1], "private": bench.is_private(run), "dataset_id": config["dataset_id"],
        "tokeniser_id": config["tokeniser_id"], "n_layer": config["n_layer"], "n_head": config["n_head"],
        "n_embd": config["n_embd"], "block_size": config["block_size"], "vocab_size": tokeniser["vocab_size"],
        "f32_bytes": variants.worked_out_bytes(bench.run_config(trained_lab.data_dir, run), "f32")}
    body = reply.json()
    listed = {row["run_id"]: row for row in body.pop("runs")}
    assert listed[trained_run["id"]] == expected_run
    assert body == {
        "devices": bench.devices(), "default_device": "cpu", "threads": [1, 4], "default_threads": 1,
        "cpu_count": os.cpu_count(),
        "engines": {"supported": variants.supported_engines(), "chosen": variants.engine()},
        "variants": [{"id": variant.id, "label": variant.label, "stores": variant.stores,
                      "computes_in": variant.computes_in, "deprecated": variant.deprecated,
                      "available": variants.unavailable_reason(variant.id) is None,
                      "reason": variants.unavailable_reason(variant.id)} for variant in variants.VARIANTS],
        "limits": {"max_runs": 3, "max_new_tokens": 64, "max_prompt_characters": 2000, "repetitions": REPETITIONS,
                   "warm_replies": WARM, "max_weight_bytes": protocol.MAX_WEIGHT_BYTES, "max_benches": 20,
                   "max_bytes": 1024**3, "startup_seconds": 120, "quality_max_seconds": 1800.0,
                   "timing_max_seconds": 900.0},
        "kept": store.kept(trained_lab.data_dir),
        "busy": {"bench": False, "excluded": None},
    }
    assert body["kept"]["max_benches"] == store.MAX_BENCHES and body["kept"]["max_bytes"] == store.MAX_BYTES


def test_the_plan_shows_the_disk_before_start_worked_out_from_the_shapes(trained_run, trained_lab):
    reply = trained_lab.client.get("/api/edge/plan", params={"run_ids": [trained_run["id"]]})
    assert reply.status_code == 200, reply.text
    run = RunStore(trained_lab.data_dir).get(trained_run["id"])
    config = bench.run_config(trained_lab.data_dir, run)
    files = []
    for variant in variants.VARIANTS:
        reason = variants.unavailable_reason(variant.id)
        if reason:
            files.append({"id": variant.id, "available": False, "reason": reason})
            continue
        numbers = (variants.dynamic_numbers_bytes(config) + bench.DYNAMIC_ALLOWANCE if variant.id == "int8-dynamic"
                   else 8 + variants.worked_out_bytes(config, variant.id) + bench.HEADER_ALLOWANCE)
        files.append({"id": variant.id, "available": True,
                      "worked_out_bytes": variants.worked_out_bytes(config, variant.id), "at_most_bytes": numbers})
    body = reply.json()
    free = body.pop("free_disk_bytes")
    assert free > 0
    assert body == {"runs": [{"run_id": trained_run["id"], "files": files}],
                    "at_most_bytes": sum(row.get("at_most_bytes", 0) for row in files),
                    "kept": store.kept(trained_lab.data_dir), "disk_reserve_bytes": bench.DISK_RESERVE_BYTES,
                    "fits": True, "reason": None}
    for bad in ({"run_ids": ["nope"]}, {}, {"run_ids": ["a" * 12] * 4}):
        assert trained_lab.client.get("/api/edge/plan", params=bad).status_code == 422, bad
    assert trained_lab.client.get("/api/edge/plan", params={"run_ids": ["0" * 12]}).status_code == 404


def test_a_bench_through_the_routes_is_saved_whole_and_listed(trained_run, trained_lab):
    started = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]})
    assert started.status_code == 200, started.text
    assert set(started.json()) == {"job_id"}
    status = _wait(trained_lab, started.json()["job_id"])
    elapsed = status.pop("elapsed_seconds")
    assert elapsed > 0
    bench_id = status.pop("bench_id")
    assert status == {"state": "completed", "stage": "saving", "done": 0, "total": 0}
    saved = trained_lab.client.get(f"/api/edge/benches/{bench_id}").json()
    # The route serves the whole bench.json, as saved.
    assert saved == json.loads((store.root(trained_lab.data_dir) / bench_id / store.RECORD).read_text())
    assert saved["settings"]["repetitions"] == REPETITIONS and saved["settings"]["warm_replies"] == WARM
    for row in saved["variants"]:
        if row["available"]:
            assert len(row["timing"]["repetitions"]) == REPETITIONS
    listed = trained_lab.client.get("/api/edge/benches").json()
    entry = next(entry for entry in listed if entry["id"] == bench_id)
    assert entry == {"id": bench_id, "made_at": saved["made_at"],
                     "runs": [{"run_id": trained_run["id"], "step": saved["runs"][0]["step"],
                               "private": saved["runs"][0]["private"]}],
                     "device": "cpu", "disk_bytes": sum(
                         path.stat().st_size for path in (store.root(trained_lab.data_dir) / bench_id).iterdir())}
    assert trained_lab.client.get("/api/edge/benches/" + "a" * 32).status_code == 404
    assert trained_lab.client.get("/api/edge/benches/..%2Fruns").status_code == 404
    assert trained_lab.client.get("/api/edge/jobs/nope").status_code == 404


def test_bad_bodies_are_refused_before_a_job_starts(trained_run, trained_lab):
    for body in ({"run_ids": []}, {"run_ids": ["nope"]}, {"run_ids": [trained_run["id"]], "threads": 2},
                 {"run_ids": [trained_run["id"]], "device": "cuda"}, {"run_ids": [trained_run["id"]], "extra": 1},
                 {"run_ids": [trained_run["id"]], "step": -1}, {"run_ids": [trained_run["id"]], "prompt": "x" * 2001},
                 {"run_ids": [trained_run["id"]], "threads": True}, {"run_ids": [trained_run["id"]], "threads": 4.0},
                 {"run_ids": [trained_run["id"], trained_run["id"]]}, {"run_ids": [trained_run["id"]], "step": True}):
        reply = trained_lab.client.post("/api/edge/benches", json=body)
        assert reply.status_code == 422, body
    assert trained_lab.app.state.edge.job is None or trained_lab.app.state.edge.job.status["state"] != "running"


def test_a_private_run_needs_the_persons_confirmation(trained_run, trained_lab, monkeypatch, request):
    monkeypatch.setattr(bench, "is_private", lambda run: True)
    job_id = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]}).json()["job_id"]
    status = _wait(trained_lab, job_id)
    assert status["state"] == "failed" and status["error"]["code"] == "private_training_data"
    record = _fake_bench(trained_lab.data_dir, "c" * 32, private=True)
    request.addfinalizer(lambda: shutil.rmtree(store.root(trained_lab.data_dir) / ("c" * 32)))
    closed = trained_lab.client.get(f"/api/edge/benches/{'c' * 32}")
    assert closed.status_code == 403 and closed.json()["error"]["code"] == "private_training_data"
    assert trained_lab.client.get(f"/api/edge/benches/{'c' * 32}?confirm_private=true").json() == record


def test_a_bench_and_a_growing_tree_refuse_each_other(trained_run, trained_lab, monkeypatch):
    state = trained_lab.app.state
    monkeypatch.setattr(state.model_tree, "busy", lambda: True)
    refused = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]})
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "edge_excluded"
    assert refused.json()["error"]["message"] == "A tree is growing on the Model tree, so a bench cannot start now."
    assert trained_lab.client.get("/api/edge/overview").json()["busy"] == {
        "bench": False, "excluded": "A tree is growing on the Model tree"}
    monkeypatch.undo()
    monkeypatch.setattr(state.edge, "busy", lambda: True)
    grow = trained_lab.client.post("/api/model-tree/grow", json={"run_id": trained_run["id"]})
    assert grow.status_code == 409 and grow.json()["error"]["code"] == "model_tree_excluded"
    assert grow.json()["error"]["message"] == "A speed, size and quality bench is running, so a tree cannot grow now."


def test_a_second_bench_is_refused_and_stop_keeps_nothing(trained_run, trained_lab, monkeypatch):
    original = host.run_child
    gate = {"started": False}

    def slow(*args, **kwargs):
        gate["started"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "run_child", slow)
    job_id = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]}).json()["job_id"]
    wait_until(lambda: gate["started"], 120)
    second = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]})
    assert second.status_code == 409 and second.json()["error"]["code"] == "edge_busy"
    assert trained_lab.client.get("/api/system").json()["activity"]["busy"] is True
    stopping = trained_lab.client.post(f"/api/edge/jobs/{job_id}/cancel")
    assert stopping.status_code == 200
    assert _wait(trained_lab, job_id)["state"] == "cancelled"
    root = store.root(trained_lab.data_dir)
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())


def test_too_many_or_too_large_benches_are_refused_with_what_to_delete(trained_run, trained_lab, monkeypatch, request):
    kept = store.kept(trained_lab.data_dir)["benches"]
    monkeypatch.setattr(store, "MAX_BENCHES", kept + 2)
    for number in range(2):
        _fake_bench(trained_lab.data_dir, f"{number + 1:x}" * 32)
    request.addfinalizer(lambda: [shutil.rmtree(store.root(trained_lab.data_dir) / (f"{number + 1:x}" * 32))
                                  for number in range(2)])
    shown = trained_lab.client.get("/api/edge/plan", params={"run_ids": [trained_run["id"]]}).json()
    assert shown["fits"] is False and shown["reason"] == (f"The lab already keeps {kept + 2} benches, the most it "
                                                          "keeps. Delete one in Storage.")
    job_id = trained_lab.client.post("/api/edge/benches", json={"run_ids": [trained_run["id"]]}).json()["job_id"]
    status = _wait(trained_lab, job_id)
    assert status["state"] == "failed" and status["error"]["code"] == "edge_no_room"
    monkeypatch.setattr(store, "MAX_BENCHES", 20)
    monkeypatch.setattr(store, "MAX_BYTES", 1000)
    shown = trained_lab.client.get("/api/edge/plan", params={"run_ids": [trained_run["id"]]}).json()
    assert shown["fits"] is False and shown["reason"].startswith("The benches kept would pass 0 MiB.")


def test_storage_lists_and_deletes_a_bench_and_one_a_stopped_lab_left_unfinished(lab):
    record = _fake_bench(lab.data_dir, "a" * 32)
    unfinished = store.root(lab.data_dir) / f"{store.STAGING_PREFIX}{'b' * 32}"
    unfinished.mkdir()
    (unfinished / "f32.safetensors").write_bytes(b"0" * 50)
    listed = {row["id"]: row for row in lab.client.get("/api/deletions/edge-bench").json()}
    assert set(listed) == {"a" * 32, f"{store.UNFINISHED_PREFIX}{'b' * 32}"}
    assert listed["a" * 32]["name"] == "Speed, size and quality bench of run 0123456789ab step 30 (CPU)"
    assert listed[f"unfinished-{'b' * 32}"]["name"] == (
        "Unfinished speed, size and quality bench (left by a lab that stopped while making it)")
    # What is kept counts the unfinished bench too.
    assert store.kept(lab.data_dir) == {"benches": 1, "unfinished": 1,
                                        "bytes": len(json.dumps(record)) + 100 + 50,
                                        "max_benches": store.MAX_BENCHES, "max_bytes": store.MAX_BYTES}
    for item_id, path in (("a" * 32, "edge/" + "a" * 32), (f"unfinished-{'b' * 32}", f"edge/.making-{'b' * 32}")):
        preview = lab.client.get(f"/api/deletions/edge-bench/{item_id}").json()
        assert [item["path"] for item in preview["items"]] == [path] and preview["blocked"] is False
        done = lab.client.post(f"/api/deletions/edge-bench/{item_id}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
    assert lab.client.get("/api/deletions/edge-bench").json() == []
    assert lab.client.get("/api/edge/benches").json() == []
    for bad in ("..", "A" * 32, "f" * 31, "unfinished-x", "f" * 32):
        assert lab.client.get(f"/api/deletions/edge-bench/{bad}").status_code == 404, bad


def test_no_bench_is_deleted_while_one_runs(lab, monkeypatch):
    _fake_bench(lab.data_dir, "e" * 32)
    preview = lab.client.get(f"/api/deletions/edge-bench/{'e' * 32}").json()
    monkeypatch.setattr(lab.app.state.edge, "busy", lambda: True)
    shown = lab.client.get(f"/api/deletions/edge-bench/{'e' * 32}").json()
    assert shown["blocked"] is True and shown["working"] == "A speed, size and quality bench is running in this lab"
    refused = lab.client.post(f"/api/deletions/edge-bench/{'e' * 32}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert (store.root(lab.data_dir) / ("e" * 32)).is_dir()


def test_a_reset_removes_every_bench_and_waits_while_one_runs(lab, monkeypatch):
    from modellab.reset_data import COLLECTIONS

    assert "edge" in COLLECTIONS
    _fake_bench(lab.data_dir, "d" * 32)
    (store.root(lab.data_dir) / f"{store.STAGING_PREFIX}{'9' * 32}").mkdir()
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert "edge" in {entry["path"] for entry in plan["entries"]}
    monkeypatch.setattr(lab.app.state.edge, "busy", lambda: True)
    busy = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "reset_busy"
    monkeypatch.undo()
    plan = lab.client.get("/api/settings/reset-preview").json()
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert done.status_code == 200, done.text
    assert not store.root(lab.data_dir).exists()
    assert lab.client.get("/api/edge/benches").json() == []


def test_links_in_the_edge_folder_are_never_followed(lab, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    record = {"id": "7" * 32, "made_at": "2026-12-26T10:00:00+00:00", "runs": [], "settings": {"device": "cpu"}}
    (outside / store.RECORD).write_text(json.dumps(record))
    store.root(lab.data_dir).mkdir(parents=True)
    (store.root(lab.data_dir) / ("7" * 32)).symlink_to(outside, target_is_directory=True)
    folder = store.root(lab.data_dir) / ("8" * 32)
    folder.mkdir()
    os.link(outside / store.RECORD, folder / store.RECORD)  # a hard link to a file elsewhere
    assert lab.client.get("/api/edge/benches").json() == []
    for bench_id in ("7" * 32, "8" * 32):
        assert lab.client.get(f"/api/edge/benches/{bench_id}").status_code == 404
    assert (outside / store.RECORD).read_text() == json.dumps(record)


def test_the_overview_lists_the_newest_run_first_so_the_default_is_the_newest(trained_files, tmp_path):
    """The screen benches the first run listed by default; it must be the newest, not the lowest ID (phase 4 review)."""
    from conftest import copy_trained_run

    with running_lab(tmp_path / "data") as lab:
        older = copy_trained_run(trained_files, lab)
        # A copy of the same run under an ID that sorts last, made later, so an order by
        # ID and an order by date disagree.
        newer_id = "ffffffffffff"
        assert older["id"] < newer_id
        runs = lab.data_dir / "runs"
        shutil.copytree(runs / older["id"], runs / newer_id)
        config = json.loads((runs / newer_id / "config.json").read_text())
        config.update(id=newer_id, created_at="2999-01-01T00:00:00+00:00")
        (runs / newer_id / "config.json").write_text(json.dumps(config))
        listed = [row["run_id"] for row in lab.client.get("/api/edge/overview").json()["runs"]]
    assert listed == [newer_id, older["id"]]


def test_the_lab_stops_a_running_bench_when_it_shuts_down(trained_files, tmp_path, monkeypatch):
    from conftest import copy_trained_run

    started = {}
    original = host.run_child

    def watched(*args, **kwargs):
        started["at"] = time.monotonic()
        return original(*args, **kwargs)

    monkeypatch.setattr(host, "run_child", watched)
    with running_lab(tmp_path / "data") as lab:
        run = copy_trained_run(trained_files, lab)
        assert lab.client.post("/api/edge/benches", json={"run_ids": [run["id"]]}).status_code == 200
        service = lab.app.state.edge
        wait_until(lambda: "at" in started, 120)
    assert service.closed and service.worker is None and service.job.status["state"] == "cancelled"
    root = store.root(tmp_path / "data")
    assert not any(path.name.startswith(store.STAGING_PREFIX) for path in root.iterdir())
