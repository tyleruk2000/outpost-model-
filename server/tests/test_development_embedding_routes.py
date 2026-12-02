"""Public development evidence availability and exact saved report identity."""
import hashlib
import json
import os
from pathlib import Path

import pytest


_ROUTE = "/api/embeddings/development"


def test_missing_report_and_rerun_do_not_start_unconfigured_tools(lab, monkeypatch):
    monkeypatch.delenv("MODELLAB_DEVELOPMENT_EVAL_CONFIG", raising=False)
    got = lab.client.get(_ROUTE)
    assert got.json() == {"revision": None, "configured": False, "collections": {}}
    refused = lab.client.post(_ROUTE + "/rerun", json={})
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "development_setup"
    assert not (lab.data_dir / "minilm-work").exists()


def test_refuse_saved_pointer_to_missing_generation(lab):
    directory = lab.data_dir / "minilm-exports" / "retrieval-development"
    directory.mkdir(parents=True)
    (directory / "latest.json").write_text(json.dumps("0" * 64))
    got = lab.client.get(_ROUTE)
    assert got.status_code == 409 and got.json()["error"]["code"] == "development_evidence"


@pytest.mark.skipif(not os.getenv("MODELLAB_DEVELOPMENT_TEST_REPORT"), reason="Use the explicit frozen report.")
def test_actual_saved_report_checks_query_and_digest(lab):
    data = Path(os.environ["MODELLAB_DEVELOPMENT_TEST_REPORT"]).read_bytes()
    revision = hashlib.sha256(data).hexdigest()
    directory = lab.data_dir / "minilm-exports" / "retrieval-development"
    (directory / revision).mkdir(parents=True)
    (directory / "latest.json").write_text(json.dumps(revision))
    saved = directory / revision / "development-report.json"
    saved.write_bytes(data)
    overview = lab.client.get(_ROUTE).json()
    assert overview["revision"] == revision
    assert overview["index"]["chunks"] == 237
    hybrid = overview["collections"]["hybrid"]
    assert len(hybrid["questions"]) == 146
    assert hybrid["arms"]["shipping"]["metrics"]["no_answer_false_positive"]["numerator"] == 1
    assert hybrid["arms"]["tuned"]["policy"]["unanchored_floor"] == 0
    params = {"revision": revision, "query_id": hybrid["questions"][0]["id"], "corpus": "hybrid"}
    detail = lab.client.get(_ROUTE + "/question", params=params).json()
    assert set(detail["arms"]) == {"shipping", "tuned"}
    assert detail["arms"]["shipping"]["ranking"][0]["text"]
    assert lab.client.get(_ROUTE + "/question", params={**params, "revision": "0" * 64}).status_code == 409
    saved.write_bytes(data + b" ")
    assert lab.client.get(_ROUTE).status_code == 409


def test_recorded_example_is_explicit_independent_and_exact(lab, monkeypatch):
    monkeypatch.delenv("MODELLAB_DEVELOPMENT_EVAL_CONFIG", raising=False)
    assert lab.client.get(_ROUTE).json()["revision"] is None
    got = lab.client.get(_ROUTE + "/example")
    assert got.status_code == 200
    overview = got.json()
    revision = "78f542e22e6ebe75e32b7ec6a523d62c04ab5bbca1b84ee113d72d7c25a2c02e"
    assert overview["revision"] == revision and overview["recorded_on"] == "2026-12-02"
    assert overview["collections"]["outpost"]["arms"]["shipping-q8"]["coverage"]["judged_pairs"] == 29
    assert overview["collections"]["hybrid"]["arms"]["tuned"]["metrics"]["success_at_3"]["numerator"] == 122
    params = {"revision": revision, "query_id": overview["collections"]["hybrid"]["questions"][0]["id"], "corpus": "hybrid"}
    assert lab.client.get(_ROUTE + "/question", params=params).status_code == 409
    recorded = lab.client.get(_ROUTE + "/question", params={**params, "recorded": True}).json()
    assert recorded["arms"]["shipping"]["ranking"][0]["passage"]["segments"]
    assert recorded["arms"]["shipping"]["ranking"][0]["why"]
    assert lab.client.get(_ROUTE).json()["revision"] is None
    assert not (lab.data_dir / "minilm-work").exists()
