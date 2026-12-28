"""The web fixture for the knowledge search's flow (lab-e5i phase 6), made by the lab's own server code.

Every receipt in `web/src/features/knowledge/searchFixture.json` is made here through the real
search route: a word search that matches, one that matches nothing, a search with a scratch
encoder trained here for one step, and the same encoder given a blank question. Times are from
the machine that made it. Each receipt is cut to the fields the flow reads (the passages'
vectors are left out), and the drift test compares those fields' shape, without times.

`progress` is the order of the code's own progress reports during the scratch encoder's search
(`retrieval.search_snapshot` called with a recorder): the question's encoding is reported done
before the first batch of passages is encoded.

`minilm_order` is read from the source of `minilm_worker._run`, the separate process that runs
MiniLM: the order in which it times each part. The worker needs the pinned runtime and the
model's weights, which a fresh clone does not have, so its order is read from the code rather
than from a run. It shows the question encoded, then the passages, in one process with one
thread (`torch.set_num_threads(1)`).

Without `MODELLAB_WRITE_SEARCH_FIXTURE=1` the receipts are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_SEARCH_FIXTURE=1 uv run --offline pytest tests/test_knowledge_search_fixture.py -q
"""

import ast
import json
import os
from pathlib import Path

from modellab.knowledge.types import PreviewRequest
from test_knowledge_jobs import finish
from test_knowledge_retrieval import _saved_encoder
from test_knowledge_sources import DATASET_ID, saved_dataset

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "knowledge" / "searchFixture.json"
WORKER = REPO / "server" / "modellab" / "knowledge" / "minilm_worker.py"
ABOUT = ("Made by the lab's own server code (server/tests/test_knowledge_search_fixture.py) through the real search "
         "route, on a small snapshot written in the test and a scratch encoder trained there for one step. Each "
         "receipt is cut to the fields the flow reads. Times are from the machine that made it. minilm_order is read "
         "from the source of server/modellab/knowledge/minilm_worker.py. Remake it with MODELLAB_WRITE_SEARCH_FIXTURE=1.")
KEPT = ("id", "snapshot_id", "question", "top_k", "candidate_count", "selected_chunk_ids", "no_match_reason",
        "elapsed_ms", "timings")


def _snapshot(lab):
    title = "Falcon operations"
    note = "Falcon has three servers."
    saved_dataset(
        lab.data_dir, [(title, 0, note), ("Owl", 0, "An owl hides in a tree."), ("Duplicate", 0, note)],
        [(title, len(note), "The rack is yellow."), ("Owl", 23, ""), ("Duplicate", len(note), "")],
    )
    service = lab.app.state.knowledge
    return service.store.save("snapshots", service.preview(PreviewRequest(dataset_id=DATASET_ID)))


def _searched(lab, snapshot, method, question):
    start = lab.client.post("/api/knowledge/search", json={
        "snapshot_id": snapshot.id, "question": question, "retrieval": method, "top_k": 2,
    })
    assert start.status_code == 202, start.text
    job = finish(lab, start.json()["id"])
    assert job["state"] == "complete", job
    return lab.client.get(f"/api/knowledge/searches/{job['result_id']}").json()


def _cut(receipt: dict) -> dict:
    """The fields the flow reads; the candidates without their vectors."""
    out = {key: receipt[key] for key in KEPT if key in receipt}
    out["retrieval"] = receipt["retrieval"]
    out["candidates"] = [{key: row[key] for key in ("chunk_id", "rank", "score", "reason")} for row in receipt["candidates"]]
    if "projection" in receipt:
        projection = receipt["projection"]
        out["projection"] = {key: projection[key] for key in ("unavailable_reason", "query_unavailable_reason", "valid_passage_count")}
    return out


def minilm_order() -> list[str]:
    """The timing keys in the order `minilm_worker._run` times them, read from its source."""
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run")
    returned = next(node for node in ast.walk(run) if isinstance(node, ast.Return))
    timings = next(value for key, value in zip(returned.value.keys, returned.value.values, strict=True)
                   if isinstance(key, ast.Constant) and key.value == "timings")
    # Local name -> the key it is returned under.
    names = {value.id: key.value for key, value in zip(timings.keys, timings.values, strict=True)}
    order = []
    for node in ast.walk(run):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names and isinstance(node.value, ast.Call):
                    order.append((node.lineno, names[target.id]))
    return [key for _, key in sorted(order)]


def _make(lab) -> dict:
    from modellab.knowledge.retrieval import search_snapshot
    from modellab.knowledge.retrieval_types import SearchInput

    snapshot = _snapshot(lab)
    run = _saved_encoder(lab)
    pin = lab.client.post("/api/knowledge/models/pin", json={"kind": "scratch_encoder", "run_id": run, "step": 1})
    assert pin.status_code == 200, pin.text
    encoder = {"kind": "scratch_encoder", "run_id": run, "step": 1, "expected_revision": pin.json()["revision"]}
    question = "How many servers does Falcon have?"
    receipts = {
        "words": _searched(lab, snapshot, {"kind": "bm25"}, question),
        "words_no_match": _searched(lab, snapshot, {"kind": "bm25"}, "astronomy"),
        "encoder": _searched(lab, snapshot, encoder, question),
        "encoder_blank": _searched(lab, snapshot, encoder, "   "),
    }
    reported: list[str] = []
    body = SearchInput.model_validate({"snapshot_id": snapshot.id, "question": question, "retrieval": encoder, "top_k": 2})
    search_snapshot(lab.data_dir, lab.app.state.knowledge.store.load("snapshots", snapshot.id), body, lambda: None,
                    lambda stage, done, total: reported.append(f"{stage} {done} of {total}"))
    return {"about": ABOUT, "receipts": {name: _cut(receipt) for name, receipt in receipts.items()},
            "progress": reported, "minilm_order": minilm_order()}


def timed(receipt: dict) -> list[str]:
    """The steps the search timed: every key of `timings` the receipt holds a value for (null when it did not run)."""
    return sorted(key for key, value in receipt.get("timings", {}).items() if value is not None)


def _shape(receipt: dict) -> dict:
    """What the drift check compares: everything the flow draws, without times or ids."""
    return {"kind": receipt["retrieval"]["kind"], "timings": timed(receipt),
            "candidates": receipt["candidate_count"], "ranked": sum(row["rank"] is not None for row in receipt["candidates"]),
            "selected": len(receipt["selected_chunk_ids"]), "no_match": receipt["no_match_reason"],
            "projection": receipt.get("projection")}


def test_the_web_fixture_is_made_by_the_server(lab):
    made = _make(lab)
    receipts = made["receipts"]
    assert timed(receipts["words"]) == ["scoring_ms", "source_load_ms"]
    assert receipts["words_no_match"]["no_match_reason"] == "no_matching_terms"
    assert timed(receipts["encoder"]) == sorted(
        ["source_load_ms", "model_load_ms", "encoding_question_ms", "encoding_passages_ms", "scoring_ms", "projection_ms"])
    assert receipts["encoder_blank"]["no_match_reason"] in ("empty_query", "invalid_query")
    assert receipts["encoder_blank"]["projection"]["query_unavailable_reason"] == "invalid_query"
    # One after the other: the question's encoding is reported done before any passage is encoded.
    stages = [line.split()[0] for line in made["progress"]]
    assert stages.index("encoding_question") < stages.index("encoding_chunks")
    assert made["minilm_order"] == ["asset_verification_ms", "encoder_input_ms", "asset_verification_ms",
                                    "model_load_ms", "encoding_question_ms", "encoding_passages_ms"]
    if os.environ.get("MODELLAB_WRITE_SEARCH_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT
    assert set(saved) == set(made) and set(saved["receipts"]) == set(receipts)
    for name, receipt in receipts.items():
        assert set(saved["receipts"][name]) == set(receipt), name
        assert _shape(saved["receipts"][name]) == _shape(receipt), name
    assert [line.split()[0] for line in saved["progress"]] == stages
    assert saved["minilm_order"] == made["minilm_order"]
