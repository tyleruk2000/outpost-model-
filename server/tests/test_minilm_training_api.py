"""Expose the local MiniLM runner through the ordinary Run queue and capability list."""

import hashlib
import os
import shutil
from pathlib import Path
from threading import Event

import pytest

from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import attach, settings_from
from modellab.embeddings.store import COLLECTION, decode_jsonl, publish
from test_runs_api import wait_for_status


def test_minilm_is_an_embed_only_kind_and_refuses_a_missing_runtime(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(tmp_path / "missing"))
    kinds = lab.client.get("/api/kinds").json()
    model = next(kind for kind in kinds if kind["id"] == "minilm")
    assert model["capabilities"] == ["embed"] and model["abilities"] == []
    bundle = publish(lab.data_dir, authored_bundle())
    result = lab.client.post("/api/runs", json={"kind": "minilm", "config": {"pair_bundle_id": bundle.bundle_id}})
    assert result.status_code == 503 and result.json()["error"]["code"] == "minilm_runtime"
    assert lab.client.get("/api/runs").json() == []


def test_private_pair_bundle_refuses_both_check_and_train_before_starting_a_child(lab):
    public = authored_bundle()
    private = attach(settings_from(public.header), "Private example", True, public.corpus_id, public.families,
                     public.sources, public.passages, public.near_matches, public.queries, public.judgements)
    bundle = publish(lab.data_dir, private)
    config = {"pair_bundle_id": bundle.bundle_id}
    for path, body in (("/api/embeddings/minilm/prepare", config),
                       ("/api/runs", {"kind": "minilm", "config": config})):
        refused = lab.client.post(path, json=body)
        assert (refused.status_code, refused.json()["error"]["code"]) == (403, "minilm_private")
    assert lab.client.get("/api/runs").json() == []
    assert not (lab.data_dir / "minilm-work").exists()


@pytest.mark.skipif(os.getenv("MODELLAB_MINILM_TEST_SESSION") != "1", reason="Run the explicit pinned app acceptance.")
def test_pinned_model_trains_through_ordinary_train_and_runs(lab, monkeypatch):
    source = Path(os.environ["MODELLAB_MINILM_TEST_INPUT"])
    bundle = publish(lab.data_dir, decode_jsonl((source / "bundle.jsonl").read_bytes()))
    # Let the real worker commit and announce update one, then stop at a reproducible boundary.
    first_step = Event()
    allow_next_update = Event()
    bus = lab.app.state.worker.bus
    publish_event = bus.publish

    def observe(row):
        publish_event(row)
        if row.get("type") == "run.step" and row.get("step") == 1:
            first_step.set()
            allow_next_update.wait(20)

    monkeypatch.setattr(bus, "publish", observe)
    try:
        result = lab.client.post("/api/runs", json={"kind": "minilm", "config": {
            "pair_bundle_id": bundle.bundle_id, "steps": 2, "checkpoint_interval": 1, "batch_queries": 1,
        }})
        assert result.status_code == 200, result.text
        run_id = result.json()["id"]
        assert first_step.wait(90), lab.client.get(f"/api/runs/{run_id}").json()
        stopped = lab.client.post(f"/api/runs/{run_id}/stop")
        assert stopped.status_code == 200, stopped.text
    finally:
        allow_next_update.set()
    run = wait_for_status(lab.client, run_id, "stopped", "failed")
    assert run["status"] == "stopped", run["error"]
    assert run["checkpoints"] == [0, 1]
    assert run["config"]["minilm_input_evidence"]["identity"]["bundle_id"] == bundle.bundle_id
    stored = lab.app.state.worker.store.read_metrics(run["id"])
    assert [(row["type"], row["step"]) for row in stored if row["type"] in {"run.checkpoint", "run.embedding_eval"}] == [
        ("run.checkpoint", 0), ("run.embedding_eval", 0), ("run.checkpoint", 1), ("run.embedding_eval", 1),
    ]
    refused = lab.client.post(f"/api/runs/{run['id']}/one-step", json={"step": 1})
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "ability_unavailable"

    root = "/api/embeddings/minilm"
    local = lab.client.post(root + "/verify")
    assert local.status_code == 200, local.text
    assert local.json()["base"]["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    shutil.rmtree(lab.data_dir / COLLECTION)
    monkeypatch.setenv("MODELLAB_MINILM_ASSETS", str(lab.data_dir / "missing-base"))
    meta = lab.client.get(root + "/runs/" + run["id"]).json()
    [base, tuned] = meta["steps"]
    checkpoint = root + "/runs/" + run["id"] + "/steps/1"
    selection = {"expected_revision": tuned["revision"], "confirm_private": False}
    text = {"text": "How do I prime a pump?", "trace": {"layer": 5, "head": 11, "position": 1, "coordinate": 383}}
    stale = lab.client.post(checkpoint + "/inspect", json={**text, "expected_revision": base["revision"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "minilm_checkpoint_changed"
    inspected = lab.client.post(checkpoint + "/inspect", json={**selection, **text})
    assert inspected.status_code == 200, inspected.text
    observation = inspected.json()
    assert observation["revision"] == tuned["revision"]
    assert len(observation["observation"]["final"]["vector"]) == 384
    assert observation["observation"]["trace"]["selection"]["layer"] == 5
    ranked = lab.client.post(checkpoint + "/evaluate", json={**selection, "compare_base": True})
    assert ranked.status_code == 200, ranked.text
    pair = ranked.json()
    assert pair["reference_revision"] == base["revision"] and pair["revision"] == tuned["revision"]
    assert pair["compact"]["splits"]["validation"]["examined_queries"] > 0
    original_question = next(row for row in bundle.queries if row.id == pair["query_id"])
    returned_passages = pair["evidence"]["passages"]
    assert 0 < len(returned_passages) <= 12
    assert pair["evidence"] == {"bundle_id": bundle.bundle_id, "question": original_question.text,
                                "passages": {row.id: row.text for row in bundle.passages if row.id in returned_passages}}
    print("Pinned held-back evidence", pair["compact"]["splits"]["validation"]["success_at_3"],
          pair["reference"]["compact"]["splits"]["validation"]["success_at_3"], pair["paired"]["validation"])
    exported = lab.client.post(checkpoint + "/export", json=selection)
    assert exported.status_code == 200, exported.text
    receipt = exported.json()
    payload = lab.data_dir / receipt["folder"]
    assert receipt["revision"] == tuned["revision"] and (payload / "model.safetensors").is_file()
    assert hashlib.sha256((payload / "lineage.json").read_bytes()).hexdigest() == receipt["lineage_sha256"]

    wrong_step = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 0})
    assert (wrong_step.status_code, wrong_step.json()["error"]["code"]) == (409, "not_latest_checkpoint")
    continued = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1})
    assert continued.status_code == 200, continued.text
    run = wait_for_status(lab.client, run_id, "finished", "failed")
    assert run["status"] == "finished", run["error"]
    assert run["checkpoints"] == [0, 1, 2]
    receipts = lab.client.get(root + "/runs/" + run_id).json()["steps"]
    assert receipts[:2] == [base, tuned] and receipts[2]["revision"] != tuned["revision"]
    metrics = lab.client.get(f"/api/runs/{run_id}/metrics").json()
    assert [entry["step"] for entry in metrics["steps"]] == [1, 2]
    assert [entry["step"] for entry in metrics["embedding_evals"]] == [0, 1, 2]
    for suffix in ("losses", "trained-on"):
        wrong_view = lab.client.get(f"/api/runs/{run_id}/{suffix}")
        assert (wrong_view.status_code, wrong_view.json()["error"]["code"]) == (400, "ability_unavailable")
    generate = lab.client.post("/api/generate", json={"run_id": run_id, "step": 2, "text": "Hello"})
    assert (generate.status_code, generate.json()["error"]["code"]) == (400, "ability_unavailable")
    if os.getenv("MODELLAB_MINILM_TEST_EXPORT") == "1":
        setup = lab.client.get(root + "/onnx/setup")
        assert setup.json()["configured"] is True
        path = root + f"/onnx/runs/{run_id}/steps/1/compare"
        missing = lab.client.post(path, json={**selection, "per_channel": True, "reuse_only": True})
        assert (missing.status_code, missing.json()["error"]["code"]) == (404, "minilm_export_missing")
        converted = lab.client.post(path, json={**selection, "per_channel": True})
        assert converted.status_code == 200, converted.text
        result = converted.json()
        assert result["revision"] == tuned["revision"] and result["per_channel"] is True
        assert result["q8_case_count"] == 47 and result["quantised_matmuls"] == 36
        assert result["initializers"]["word_table_bytes"] == 46_881_792
        assert result["initializers"]["int8_bytes"] == 10_616_832
        artifact = lab.data_dir / result["folder"]
        assert (artifact / "graphs" / result["id"] / "model.q8.onnx").is_file()
        monkeypatch.setenv("MODELLAB_MINILM_EXPORT_PYTHON", str(lab.data_dir / "absent-tool"))
        assert lab.client.get(root + "/onnx/setup").json()["configured"] is False
        reopened = lab.client.post(path, json={**selection, "per_channel": True, "reuse_only": True})
        assert reopened.status_code == 200 and reopened.json() == result
        native = artifact / "graphs" / result["id"] / "native-checks.json"
        original = native.read_bytes()
        changed = native.with_name("replacement.json")
        changed.write_bytes(original.replace(b"46881792", b"46881793"))
        assert changed.read_bytes() != original
        changed.replace(native)
        mismatched = lab.client.post(path, json={**selection, "per_channel": True, "reuse_only": True})
        assert (mismatched.status_code, mismatched.json()["error"]["code"]) == (409, "minilm_export_artifact")
        native.write_bytes(original)
        (artifact / "evidence" / "q8-worker.json").unlink()
        partial = lab.client.post(path, json={**selection, "per_channel": True})
        assert (partial.status_code, partial.json()["error"]["code"]) == (409, "minilm_export_artifact")
        print("Pinned ordinary export verdict", result["passed"], result["q8_failures"], result["q8_min_cosine"])


def test_setup_is_passive_and_explicit_verification_reports_missing_runtime(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(tmp_path / "unavailable"))
    root = "/api/embeddings/minilm"
    assert lab.client.get(root + "/setup").json()["runtime_present"] is False
    checked = lab.client.post(root + "/verify")
    assert checked.status_code == 503 and checked.json()["error"]["code"] == "minilm_runtime"
    assert not list(lab.data_dir.glob(".minilm-job-*"))


def test_explicit_child_is_busy_for_idle_and_reset_and_reaped_on_stop(lab, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from modellab.embeddings import optional
    from test_minilm_optional import fake_worker
    from test_runs_api import wait_for

    fake_worker(tmp_path, monkeypatch, "slow")
    original = lab.data_dir / "datasets"
    original.mkdir(exist_ok=True)
    preview = lab.client.get("/api/settings/reset-preview").json()
    with ThreadPoolExecutor() as pool:
        requesting = pool.submit(lab.client.post, "/api/embeddings/minilm/verify")
        try:
            def miniLM_activity():
                system = lab.client.get("/api/system").json()["activity"]
                entered = list((lab.data_dir / "minilm-work").glob(".job-*/entered"))
                return system if entered and system["inspections"].get("minilm") == 1 else False

            active = wait_for(miniLM_activity, timeout=5)
            assert active["busy"]
            with optional._ACTIVITY:
                [child] = optional._SESSIONS[lab.data_dir.resolve()]
                assert child._process.poll() is None
            refused = lab.client.post("/api/settings/reset", json={
                "token": preview["token"], "confirmation": "DELETE MODEL LAB DATA",
            })
            assert refused.status_code == 409 and refused.json()["error"]["code"] == "reset_busy"
            assert original.is_dir()
        finally:
            optional.stop_local_sessions(lab.data_dir)
        finished = requesting.result(5)
        assert finished.status_code == 503 and finished.json()["error"]["code"] == "minilm_stopping"
    assert child._process.poll() is not None
    assert optional.active_session_count(lab.data_dir) == 0
    assert not list((lab.data_dir / "minilm-work").iterdir())
    assert lab.client.get("/api/system").json()["activity"]["inspections"]["minilm"] == 0
    assert lab.client.post("/api/embeddings/minilm/verify").json()["error"]["code"] == "minilm_stopping"
    exported = lab.data_dir / "minilm-exports"
    exported.mkdir()
    (exported / "authored").write_text("temporary")
    fresh_preview = lab.client.get("/api/settings/reset-preview").json()
    listed = {row["path"] for row in fresh_preview["entries"]}
    assert {"minilm-work", "minilm-exports"} <= listed
    deleted = lab.client.post("/api/settings/reset", json={
        "token": fresh_preview["token"], "confirmation": "DELETE MODEL LAB DATA",
    })
    assert deleted.status_code == 200 and not exported.exists()
    assert not (lab.data_dir / "minilm-work").exists()


def test_measured_ranks_bind_both_splits_and_all_candidates_to_frozen_grades(monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace

    from modellab.embeddings import minilm_routes
    from modellab.embeddings.minilm_inputs import project_minilm_input
    from modellab.errors import LabError
    from modellab.minilm_session_protocol import decode_object

    bundle = authored_bundle()
    _, selection = project_minilm_input(bundle)
    frozen = decode_object(selection)["evaluation"]
    questions = {item["id"]: item for item in frozen["queries"]}
    ranked = {}
    compact = {"splits": {split: {"known_answer_queries": 0, "queries": []} for split in ("train", "validation")}}
    for query_id, item in questions.items():
        rows = [{"id": passage, "grade": item["grades"].get(passage), "rank": rank, "score": 0.5, "reason": None}
                for rank, passage in enumerate(sorted(item["inventory_ids"]), 1)]
        ranked[query_id] = {"query_version": item["version"], "split": item["split"],
                           "answer_status": item["answer_status"], "rows": rows}
        split = compact["splits"][item["split"]]
        first = next((row["rank"] for row in rows if row["grade"] in (2, 3)), None)
        split["queries"].append({"query_id": query_id, "query_version": item["version"], "inventory_count": len(rows),
                                 "judged_count": len(item["grades"]), "first_known_answer_rank": first})
        split["known_answer_queries"] += first is not None
    receipt = SimpleNamespace(identity=SimpleNamespace(model_dump=lambda: {"step": 0}), evaluation_sha256="a" * 64)
    measured = {"identity": {"step": 0}, "recorded_evaluation_sha256": receipt.evaluation_sha256,
                "compact": compact, "rankings": ranked}
    run = SimpleNamespace(config={})
    with pytest.raises(LabError, match="expected saved evidence"):
        minilm_routes._checked_ranks({**measured, "compact": {}}, receipt, run, questions)

    # Independently exercise the frozen-data join after compact schema checking.
    monkeypatch.setattr(minilm_routes, "validate_compact_evaluation", lambda *_: None)
    assert minilm_routes._checked_ranks(measured, receipt, run, questions).keys() == questions.keys()
    train = next(item for item in questions.values() if item["split"] == "train")
    final = next(row for row in bundle.queries if row.split == "final")
    final_passage = next(row for row in bundle.passages if row.split == "final")
    for change in ("foreign", "wrong_grade", "duplicate", "final_question", "wrong_compact_rank"):
        forged = deepcopy(measured)
        ranking = forged["rankings"][train["id"]]
        match change:
            case "foreign":
                ranking["rows"][0]["id"] = final_passage.id
            case "wrong_grade":
                ranking["rows"][0]["grade"] = None
            case "duplicate":
                ranking["rows"][1] = ranking["rows"][0]
            case "final_question":
                forged["rankings"][final.id] = ranking
            case "wrong_compact_rank":
                forged["compact"]["splits"]["train"]["queries"][0]["judged_count"] = 0
        with pytest.raises(LabError, match="expected saved evidence"):
            minilm_routes._checked_ranks(forged, receipt, run, questions)
