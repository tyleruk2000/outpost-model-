"""The parent owns the corpus and precise identity admitted into a MiniLM run."""

import json

import pytest

from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import canonical
from modellab.embeddings.minilm_inputs import project_minilm_input
from modellab.errors import LabError
from modellab.training import minilm_input


def test_invalid_settings_cannot_change_execution_mode_or_runtime():
    for field, value in (("device", "mps"), ("base_id", "elsewhere"), ("steps", True),
                         ("dropout", 0.9), ("interpreter", "/tmp/random")):
        with pytest.raises(LabError) as issue:
            minilm_input.minilm_settings({"pair_bundle_id": "pair_" + "b" * 64, field: value})
        assert issue.value.code == "bad_config"


def test_independent_projected_bundle_comparison_rejects_different_bytes():
    bundle = authored_bundle()
    expected, selection = project_minilm_input(bundle)
    settings = minilm_input.minilm_settings({"pair_bundle_id": bundle.bundle_id})
    frozen = minilm_input.verify_projection(settings, expected, selection)
    assert frozen.bundle_id == bundle.bundle_id and frozen.selection_sha256
    changed = json.loads(selection)
    changed["training"]["queries"] = []
    with pytest.raises(LabError) as rejected:
        minilm_input.verify_projection(settings, expected, canonical(changed))
    assert rejected.value.code == "minilm_inputs"


def test_admission_requires_exact_checkpoint_identifiers(monkeypatch, tmp_path):
    bundle = authored_bundle()
    frozen = minilm_input.project_pair_bundle(bundle)
    settings = minilm_input.minilm_settings({"pair_bundle_id": bundle.bundle_id, "seed": 31})
    receipt = {
        "identity": {"run_id": minilm_input.PREPARATION_RUN, "step": 0, "bundle_id": bundle.bundle_id,
                     "bundle_sha256": frozen.bundle_sha256, "selection_sha256": frozen.selection_sha256,
                     "prepared_sha256": "1" * 64, "base_id": settings.base_id,
                     "base_weights_sha256": minilm_input.BASE_WEIGHTS_SHA256,
                     "tokeniser_sha256": minilm_input.BASE_TOKENISER_SHA256,
                     "config_sha256": settings.training_config_sha256()},
        "private": False, "split_evidence": frozen.split_evidence,
        "counts": {"eligible_training_queries": frozen.training_queries, "retained_training_queries": frozen.training_queries,
                   "training_passages": frozen.training_passages, "retained_training_passages": frozen.training_passages,
                   "excluded_queries": 0, "excluded_passages": 0, "excluded_negative_edges": 0},
        "exclusions": {"queries": {}, "passages": {}, "negative_edges": {}},
    }

    class Worker:
        def __init__(self, _data_dir, run_id):
            self.root = tmp_path
            assert run_id == minilm_input.PREPARATION_RUN

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            for member in (self.root / "projection").iterdir():
                member.unlink()
            (self.root / "projection").rmdir()

        def exchange(self, operation, step, arguments=None, **kwargs):
            if operation == "close":
                return {}
            assert operation == "prepare" and step == 0
            assert arguments == {"config": settings.training_config(), "confirm_private": False}
            assert (self.root / "projection" / "bundle.jsonl").read_bytes() == frozen.bundle_jsonl
            return receipt

    monkeypatch.setattr(minilm_input, "load_pair_bundle", lambda *_: bundle)
    monkeypatch.setattr(minilm_input, "MiniLMSession", Worker)
    prepared = minilm_input.prepare_minilm_inputs(tmp_path, settings)
    assert prepared.evidence.identity.selection_sha256 == frozen.selection_sha256
    assert prepared.evidence.identity_for("aced1234aced", 5).step == 5
    for field, wrong in (("bundle_sha256", "2" * 64), ("selection_sha256", "3" * 64),
                         ("config_sha256", "4" * 64), ("base_weights_sha256", "5" * 64),
                         ("tokeniser_sha256", "6" * 64), ("step", True)):
        original = receipt["identity"][field]
        receipt["identity"][field] = wrong
        try:
            with pytest.raises(LabError) as rejected:
                minilm_input.prepare_minilm_inputs(tmp_path, settings)
            assert rejected.value.code == "minilm_inputs"
        finally:
            receipt["identity"][field] = original
