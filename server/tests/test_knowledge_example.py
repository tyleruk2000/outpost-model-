"""Run the standalone Knowledge-base example against a private practice lab."""

import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from modellab.training.runs import RunStore
from test_knowledge_native import native_case
from test_knowledge_retrieval import _saved_encoder
from test_lifecycle_example import ROOT, practice, real_lab, request


def invoke(base, *command):
    proxy = "http://127.0.0.1:1"
    return subprocess.run(
        [sys.executable, "examples/knowledge_base.py", "--base-url", base, *command],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
        env={**os.environ, "http_proxy": proxy, "HTTP_PROXY": proxy, "no_proxy": "", "NO_PROXY": ""},
    )


def run(base, *command):
    result = invoke(base, *command)
    assert result.returncode == 0, (result.stdout, result.stderr)
    return json.loads(result.stdout)


def test_cli_imports_searches_previews_compares_and_reopens(real_lab, practice, native_case):
    source, model = native_case
    for folder in ("datasets", "tokenisers", "runs"):
        shutil.copytree(source / folder, practice / folder, dirs_exist_ok=True)
    checkpoint = RunStore(practice).checkpoint_path(model.run_id, model.step)
    weights = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    base = f"http://127.0.0.1:{real_lab}"
    private = ("--confirm-private",)
    snapshot = run(base, "prepare", "--notes", "examples/knowledge_base_notes/falcon-3.txt", *private)
    assert snapshot["private"] is True
    receipt = run(base, "search", "--snapshot", snapshot["id"], "--question", "How many servers?", *private)
    assert "Falcon has 3 servers." in receipt["passages"][0]["text"]
    assert receipt["retrieval"]["kind"] == "bm25"

    args = ("--search", receipt["id"], "--native-run", model.run_id, "--step", str(model.step),
            "--max-new-tokens", "2", *private)
    preview = run(base, "preview", *args)
    assert preview["weights_change"] is False
    assert "Falcon has 3 servers." not in preview["arms"][0]["text"]
    assert "Falcon has 3 servers." in preview["arms"][1]["text"]
    assert request(real_lab, "/api/knowledge")["comparisons"]["items"] == []
    saved = run(base, "compare", *args, "--expected-prompt-digest", preview["digest"])
    assert saved["state"] == "complete" and saved["preview"] == preview
    assert [len(arm["output_ids"]) for arm in saved["arms"]] == [2, 2]
    assert run(base, "show", "--comparison", saved["id"], *private) == saved
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == weights
    empty = run(base, "search", "--snapshot", snapshot["id"], "--question", "Quasar?", *private)
    assert empty["no_match_reason"] == "no_matching_terms" and empty["passages"] == []
    single = run(base, "preview", "--search", empty["id"], "--native-run", model.run_id,
                 "--step", str(model.step), "--max-new-tokens", "2", "--model-only", *private)
    assert [arm["name"] for arm in single["arms"]] == ["without_passages"]


def test_cli_supplies_both_sources_when_the_notes_disagree(real_lab):
    base = f"http://127.0.0.1:{real_lab}"
    conflicting = run(base, "prepare", "--notes", "examples/knowledge_base_notes/falcon-3.txt",
                      "--notes", "examples/knowledge_base_notes/falcon-5.txt", "--confirm-private")
    receipt = run(base, "search", "--snapshot", conflicting["id"], "--question", "How many servers does Falcon have?",
                  "--top-k", "2", "--confirm-private")
    assert {row["text"].splitlines()[0] for row in receipt["passages"]} == {
        "Falcon has 3 servers.", "Falcon has 5 servers.",
    }


def test_cli_searches_with_the_exact_saved_encoder(real_lab, practice, lab):
    run_id = _saved_encoder(lab)
    for folder in ("runs", "embedding_corpora"):
        shutil.copytree(lab.data_dir / folder, practice / folder, dirs_exist_ok=True)
    base = f"http://127.0.0.1:{real_lab}"
    snapshot = run(base, "prepare", "--notes", "examples/knowledge_base_notes/falcon-5.txt",
                   "--chunk-size", "48", "--overlap", "8", "--confirm-private")
    receipt = run(base, "search", "--snapshot", snapshot["id"], "--question", "How many servers?",
                  "--encoder-run", run_id, "--encoder-step", "1", "--confirm-private")
    identity = receipt["retrieval"]
    assert (identity["kind"], identity["run_id"], identity["step"]) == ("scratch_encoder", run_id, 1)
    assert len(receipt["encoded_query"]["coordinates"]) == 32
    candidate = next(row for row in receipt["candidates"] if row["rank"] == 1)
    evidence = candidate["dense"]
    assert len(evidence["encoding"]["coordinates"]) == 32
    assert candidate["score"] == pytest.approx(
        evidence["dot_product"] / (evidence["query_norm"] * evidence["chunk_norm"])
    )
    assert receipt["projection"]["unavailable_reason"] == "rank_deficient"


@pytest.mark.parametrize("base", ["http://localhost:8321", "http://192.0.2.1:8321", "http://127.0.0.1:8321/api"])
def test_cli_rejects_nonlocal_or_nonroot_addresses_before_contact(base):
    result = invoke(base, "connect")
    assert result.returncode == 2
    assert "http://127.0.0.1:PORT" in result.stderr
