"""Run the learner's checks in both modes and follow all twelve answers into training."""

from collections import Counter
from functools import wraps
from inspect import Parameter, getfile, signature
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from xml.etree import ElementTree

import pytest
import torch

SERVER = Path(__file__).resolve().parents[1]
EXERCISES = SERVER.parent / "exercises"
LESSONS = (
    "01_char_tokeniser", "02_bpe_merge_step", "03_embeddings", "04_one_attention_head",
    "05_causal_mask", "06_multi_head_attention", "07_mlp", "08_block",
    "09_full_model", "10_loss", "11_training_step", "12_sampling",
)


def call_signature(fn):
    """Compare how arguments are passed independently of optional type annotations."""
    contract = signature(fn)
    parameters = [arg.replace(annotation=Parameter.empty) for arg in contract.parameters.values()]
    return contract.replace(parameters=parameters, return_annotation=contract.empty)


@pytest.mark.parametrize("mode", ["learner", "lab"])
def test_exercise_suite(mode, tmp_path, monkeypatch):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("EXERCISE_SOLUTIONS", None)
    exercise_tree = EXERCISES
    if mode == "lab":
        env["EXERCISE_SOLUTIONS"] = "lab"
    else:
        monkeypatch.syspath_prepend(str(EXERCISES))
        monkeypatch.delenv("EXERCISE_SOLUTIONS", raising=False)
        import solutions

        check_distribution = os.environ.get("EXERCISE_CHECK_STARTERS") == "1"
        if check_distribution:
            # A release check runs directly on untouched files, including source archives.
            assert {path.parent.name for path in EXERCISES.glob("*/exercise.py")} == set(LESSONS)
        else:
            # The normal server gate must also work during edits to the learner's files.
            exercise_tree = shutil.copytree(
                EXERCISES, tmp_path / "exercises",
                ignore=shutil.ignore_patterns("exercise.py", "__pycache__", ".pytest_cache"),
            )
        for folder in LESSONS:
            name = solutions.FUNCTIONS[folder]
            contract = call_signature(getattr(solutions, name))
            if check_distribution:
                starter = solutions.load_answer(folder)
                assert Path(getfile(starter)).resolve() == EXERCISES / folder / "exercise.py"
                assert starter.__name__ == name, folder
                assert call_signature(starter) == contract, folder
            else:
                (exercise_tree / folder / "exercise.py").write_text(
                    f"def {name}{contract}:\n    raise NotImplementedError('{folder}')\n", encoding="utf-8",
                )
    report = tmp_path / "exercises.xml"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(exercise_tree), "-q", "--tb=no",
         f"--basetemp={tmp_path / 'pytest'}", f"--junitxml={report}"],
        cwd=SERVER, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == (1 if mode == "learner" else 0), result.stdout + result.stderr
    seen = set()
    stub_messages = {}
    for case in ElementTree.parse(report).findall(".//testcase"):
        folder, = set(case.get("classname").split(".")) & set(LESSONS)
        seen.add(folder)
        assert case.find("error") is None and case.find("skipped") is None
        if mode == "learner":
            failure = case.find("failure")
            assert failure is not None, f"{folder}/{case.get('name')} passed with the unfinished answers"
            message = failure.get("message", "")
            assert message.startswith("NotImplementedError:")
            assert stub_messages.setdefault(folder, message) == message
        else:
            assert case.find("failure") is None
    assert seen == set(LESSONS)
    if mode == "learner":
        assert len(set(stub_messages.values())) == len(LESSONS)


def test_every_hint_links_to_a_concept_guide():
    for folder in LESSONS:
        hints = EXERCISES / folder / "HINTS.md"
        links = re.findall(r"\]\(([^)#]+)\)", hints.read_text(encoding="utf-8"))
        assert any(
            (hints.parent / link).resolve().parent == SERVER.parent / "docs" / "concepts"
            and (hints.parent / link).is_file()
            for link in links
        ), folder


def test_reference_model_matches_lab_logits_and_gradients(monkeypatch):
    monkeypatch.syspath_prepend(str(EXERCISES))
    monkeypatch.setenv("EXERCISE_SOLUTIONS", "lab")
    from solutions import load_answers
    from train_model import ExerciseGPT

    # The reference computes all heads in parallel. The exercises call one head at a time.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = ExerciseGPT(vocab_size=8, answers=load_answers())
    ids = torch.tensor([[1, 2, 3], [4, 2, 5]])
    targets = torch.tensor([[2, 3, 4], [2, 5, 6]])
    expected, expected_loss = model.weights(ids, targets=targets)
    actual = model(ids)
    actual_loss = model.answers.loss(actual, targets)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_loss, expected_loss)
    weights = tuple(model.parameters())
    for exercise_grad, lab_grad in zip(
        torch.autograd.grad(actual_loss, weights), torch.autograd.grad(expected_loss, weights),
        strict=True,
    ):
        torch.testing.assert_close(exercise_grad, lab_grad)


def test_assembly_trains_twenty_steps_and_uses_every_answer(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXERCISES))
    monkeypatch.setenv("EXERCISE_SOLUTIONS", "lab")
    import solutions

    calls = Counter()

    def tracked(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            calls[fn.__name__] += 1
            return fn(*args, **kwargs)
        return call

    for name in solutions.FUNCTIONS.values():
        monkeypatch.setattr(solutions, name, tracked(getattr(solutions, name)))
    real_step = solutions.training_step
    updated = []

    def measure_update(model, *args):
        # Follow a set of learned weights in the actual model the script is about to sample.
        weight = model.weights.blocks[0].attn.qkv.weight
        before = weight.detach().clone()
        loss = real_step(model, *args)
        updated.append(not torch.equal(before, weight))
        return loss

    monkeypatch.setattr(solutions, "training_step", measure_update)
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            runpy.run_path(str(EXERCISES / "train_model.py"), run_name="__main__")
    finally:
        torch.set_num_threads(threads)
    output = capsys.readouterr().out
    steps = re.findall(r"^step (\d+)  loss ([^\n]+)$", output, re.MULTILINE)
    assert [int(step) for step, _ in steps] == list(range(1, 21))
    assert all(math.isfinite(float(loss)) for _, loss in steps)
    assert updated == [True] * 20
    sample = output.split("Sample: ", 1)[1].removesuffix("\n")
    assert sample.startswith("# Bein") and len(sample) >= 6 + 32
    assert calls["sample_token"] == 32
    assert set(calls) == set(solutions.FUNCTIONS.values())
    assert calls["training_step"] == calls["loss"] == 20
