"""The examples run from the server environment, with no existing lab data."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


SERVER = Path(__file__).resolve().parents[1]
EXAMPLES = SERVER.parent / "examples"
SCRIPTS = (
    "train_tiny.py", "sample.py", "read_attention.py", "logit_lens.py",
    "one_training_step.py", "train_bpe.py", "score_text.py", "attention_numpy.py",
)


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_runs(script, tmp_path):
    # Use the same interpreter as 'uv run python' without syncing dependencies.
    lab_data = tmp_path / "lab"
    result = subprocess.run(
        [sys.executable, f"../examples/{script}"], cwd=SERVER,
        env={**os.environ, "MODELLAB_DATA": str(lab_data), "TMPDIR": str(tmp_path)},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    assert not lab_data.exists()


def test_readme_lists_every_example():
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    assert set(SCRIPTS) == {path.name for path in EXAMPLES.glob("*.py")}
    for script in SCRIPTS:
        assert f"]({script})" in readme


def test_numpy_logits_match_pytorch_at_every_position(tmp_path, monkeypatch):
    import numpy as np
    import torch

    monkeypatch.syspath_prepend(str(EXAMPLES))
    from attention_numpy import export_weights, numpy_logits
    from train_tiny import train

    # The standalone example sets a seed and selects one CPU thread for training.
    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            model, tokeniser, checkpoint = train(tmp_path)
    finally:
        torch.set_num_threads(threads)
    ids = tokeniser.encode("the cat")
    with torch.no_grad():
        expected, _ = model(torch.tensor([ids]))
    weights, heads = export_weights(checkpoint)
    assert all(isinstance(value, np.ndarray) for value in weights.values())
    actual = numpy_logits(weights, heads, ids)
    np.testing.assert_allclose(actual, expected[0].numpy(), rtol=0, atol=1e-4)


def test_numpy_example_has_no_torch_after_export():
    import ast

    source = (EXAMPLES / "attention_numpy.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    export = next(node for node in tree.body if getattr(node, "name", None) == "export_weights")
    forward_source = "\n".join(source.splitlines()[export.end_lineno:])
    assert "torch." not in forward_source
    for node in ast.walk(ast.parse(forward_source)):
        if isinstance(node, ast.Import):
            assert all(name.name.split(".")[0] != "torch" for name in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch"
