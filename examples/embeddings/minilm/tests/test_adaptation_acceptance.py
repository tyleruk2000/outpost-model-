"""Full-width ranking and comparison checks with an explicit last-coordinate control."""

from types import SimpleNamespace

import torch


def test_rank_uses_coordinate_383_ties_unknown_and_no_rank():
    from evaluate import rank_inventory

    unit = torch.zeros(384)
    unit[-1] = 1.0
    candidates = {"a": unit.clone(), "b": unit.clone(), "c": -unit, "z": torch.zeros(384)}
    rows = rank_inventory(unit, candidates, {"a": 3, "c": 0})
    assert [(r["id"], r["rank"], r["grade"], r["score"]) for r in rows] == [
        ("a", 1, 3, 1.0),
        ("b", 2, None, 1.0),
        ("c", 3, 0, -1.0),
        ("z", None, None, None),
    ]
    assert rows[-1]["reason"] == "invalid_passage"
    assert all(r["reason"] == "invalid_query" for r in rank_inventory(torch.zeros(384), candidates, {}))


def test_cli_exposes_recovery_and_measurement_verbs():
    import subprocess
    import sys
    from pathlib import Path

    cli = Path(__file__).resolve().parents[1] / "minilm.py"
    for verb, option in (
        ("adapt", "--until-step"),
        ("resume", "--expect-sha256"),
        ("inspect-checkpoint", "--trace"),
        ("inspect-tuned", "--trace"),
        ("export", "--confirm-private"),
        ("evaluate", "--compare-base"),
    ):
        command = subprocess.run(
            [sys.executable, str(cli), verb, "--help"], check=False, capture_output=True, text=True
        )
        assert command.returncode == 0 and option in command.stdout


def test_comparison_tracks_known_misses_and_unknown_coverage():
    from evaluate import EvaluationResult, compare_evaluations

    def outcome(ranks):
        rows, rankings = [], {}
        for i, (rank, grade) in enumerate(zip(ranks, [2, 3, 2, 0])):
            key = str(i)
            rows.append({"query_id": key, "inventory_count": 4, "first_known_answer_rank": rank})
            rankings[key] = {"answer_status": "known_answer", "rows": [{"id": "p", "grade": grade}]}
        return EvaluationResult({"recipe": {}, "splits": {"validation": {"queries": rows}}}, rankings)

    assert compare_evaluations(outcome([2, 1, None, None]), outcome([1, None, None, None])) == {
        "validation": {"wins": 1, "losses": 1, "ties": 1}
    }


def test_independent_process_continues_across_authored_epoch(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import pytest
    from safetensors import safe_open

    if not (base := os.getenv("MODELLAB_MINILM_TEST_ASSETS")) or not (
        inputs := os.getenv("MODELLAB_MINILM_TEST_AUTHORED")
    ):
        pytest.skip("Select the approved three-question authored projection and pinned weights.")
    cli = Path(__file__).resolve().parents[1] / "minilm.py"

    def run(*args):
        cmd = [sys.executable, str(cli), *map(str, args)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=240)
        return [json.loads(line) for line in result.stdout.splitlines()]

    for name in ("whole", "stop", "restored"):
        (tmp_path / name).mkdir(mode=0o700)
    options = ["--run-id", "abcdef012345", "--steps", "3", "--checkpoint-interval", "3", "--dropout", "0.1"]
    run("adapt", base, inputs, tmp_path / "whole", *options, "--trace-last", tmp_path / "trace-a")
    stopped = run("adapt", base, inputs, tmp_path / "stop", *options, "--until-step", "2")
    run(
        "resume",
        tmp_path / "stop/step_2.safetensors",
        tmp_path / "restored",
        "--expect-sha256",
        stopped[-2]["sha256"],
        "--trace-last",
        tmp_path / "trace-b",
    )
    assert (tmp_path / "trace-a").read_bytes() == (tmp_path / "trace-b").read_bytes()
    with (
        safe_open(tmp_path / "whole/step_3.safetensors", framework="pt") as a,
        safe_open(tmp_path / "restored/step_3.safetensors", framework="pt") as b,
    ):
        keys = a.keys()
        assert keys == b.keys()
        for key in keys:
            if key == "record.json":
                records = [json.loads(f.get_tensor(key).numpy().tobytes()) for f in (a, b)]
                for r in records:
                    del r["last_metrics"]["duration_seconds"]
                assert records[0] == records[1] and records[0]["sampler"]["epoch"] == 1
            else:
                assert torch.equal(a.get_tensor(key), b.get_tensor(key)), key


def test_observation_counts_stretches_unknown_omission_and_empty_denominator():
    from evaluate import evaluate_adaptation, validate_observation
    from inputs import TOKENISER_FILES, EvaluationQuery, Passage

    vector = torch.zeros(384)
    vector[383] = 1

    class Encoder:
        model = torch.nn.Identity()
        receipt = SimpleNamespace(sha256={n: "a" * 64 for n in TOKENISER_FILES})

        def __init__(self):
            self.calls = []

        def tokenise(self, text):
            return SimpleNamespace(stretches=(0, 1), omitted_utf16_units=2, ids=(101, 100, 201, 102))

        def embed(self, text):
            self.calls.append(text)
            return SimpleNamespace(encoding=self.tokenise(text), final=SimpleNamespace(vector=vector))

    encoder = Encoder()
    inputs = SimpleNamespace(
        evaluation_queries=(EvaluationQuery("q", 1, "question", "validation", ("p",), {}, "undetermined"),),
        evaluation_passages=(Passage("p", "passage"),),
        splits={
            "train": SimpleNamespace(families=0),
            "validation": SimpleNamespace(families=1, inventory_sha256="a" * 64),
        },
    )
    result = evaluate_adaptation(encoder, inputs, step=0)
    assert sorted(encoder.calls) == ["passage", "question"]
    assert encoder.model.training
    obs = result.compact["splits"]["validation"]
    assert obs["success_at_3"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert obs["encoding"]["query_stretches"] == obs["encoding"]["passage_stretches"] == 2
    assert obs["encoding"]["query_unknown_pieces"] == obs["encoding"]["passage_unknown_pieces"] == 1
    assert obs["encoding"]["query_omitted_utf16_units"] == obs["encoding"]["passage_omitted_utf16_units"] == 2
    validate_observation(encoder, inputs, 0, result.compact)
