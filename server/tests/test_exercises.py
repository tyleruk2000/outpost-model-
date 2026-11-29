"""Run the learner's checks in both modes and follow all twelve answers into training."""

from collections import Counter
from functools import wraps
import math
import os
from pathlib import Path
import re
import runpy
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


@pytest.mark.parametrize("mode", ["learner", "lab"])
def test_exercise_suite(mode, tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env.pop("EXERCISE_SOLUTIONS", None)
    if mode == "lab":
        env["EXERCISE_SOLUTIONS"] = "lab"
    report = tmp_path / "exercises.xml"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "../exercises", "-q", "--tb=no",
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
            assert failure is not None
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
    assert "Sample:" in output
    assert set(calls) == set(solutions.FUNCTIONS.values())
    assert calls["training_step"] == calls["loss"] == 20
