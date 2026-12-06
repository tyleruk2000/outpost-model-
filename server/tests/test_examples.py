"""Check what a learner can read from each standalone CPU example."""

import ast
from dataclasses import asdict
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from modellab.model.gpt import Capture


SERVER = Path(__file__).resolve().parents[1]
EXAMPLES = SERVER.parent / "examples"


@pytest.fixture
def run_example(tmp_path):
    def run(name):
        # The documented uv command selects this Python. Keep its data and scratch space isolated.
        lab_data = tmp_path / "lab"
        result = subprocess.run(
            [sys.executable, f"../examples/{name}.py"], cwd=SERVER,
            env={**os.environ, "MODELLAB_DATA": str(lab_data), "TMPDIR": str(tmp_path)},
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert not lab_data.exists()
        return result.stdout.splitlines()
    return run


@pytest.fixture(scope="module")
def trained_example(tmp_path_factory):
    # Use the same corpus and seed as the scripts. Restore global state for other tests.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(EXAMPLES))
        from train_tiny import train

    threads = torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=[]):
            return train(tmp_path_factory.mktemp("example-checkpoint"))
    finally:
        torch.set_num_threads(threads)


def test_train_tiny_reports_batches_and_saved_weights(run_example, trained_example):
    first, last, saved = run_example("train_tiny")
    for step, line in [(1, first), (40, last)]:
        number, loss = re.fullmatch(r"Step\s+(\d+)\s+batch loss ([\d.]+) nats per token", line).groups()
        assert int(number) == step
        assert 0 < float(loss) < math.inf
    count, = re.fullmatch(r"Saved ([\d,]+) parameters to temporary checkpoint tiny.pt\.", saved).groups()
    model, _, _ = trained_example
    assert int(count.replace(",", "")) == sum(parameter.numel() for parameter in model.parameters())


def test_sample_continues_the_prompt_with_three_settings(run_example):
    rows = [line for line in run_example("sample") if line.startswith("Temperature")]
    settings = ["1.0, top-k None", "0.6, top-k None", "1.0, top-k 5"]
    samples = []
    for row, setting in zip(rows, settings, strict=True):
        label, text = row.split(": ", 1)
        assert label == f"Temperature {setting}"
        sample = ast.literal_eval(text)
        assert sample.startswith("The ") and len(sample) == 4 + 60
        samples.append(sample)
    assert len(set(samples)) == 3


def test_attention_shows_the_chosen_row_and_masks_the_future(run_example, trained_example):
    lines = run_example("read_attention")
    assert "Layer 1, head 1, reading 't' at token 3" in lines
    weights = []
    for index, (character, line) in enumerate(zip("water", lines[-6:-1], strict=True), 1):
        token, label, weight = line.split()
        assert int(token) == index and ast.literal_eval(label) == character
        weights.append(float(weight))
    model, chars, _ = trained_example
    captured = Capture()
    model(torch.tensor([chars.encode("water")]), capture=captured)
    assert weights == pytest.approx(captured.attn[0][0, 0, 2].tolist(), abs=0.0000051)
    assert all(0 < w <= 1 for w in weights[:3])
    assert weights[3:] == [0., 0.]
    assert sum(weights) == pytest.approx(1., abs=3e-5)
    assert float(lines[-1].removeprefix("Row sum ")) == pytest.approx(sum(weights), abs=3e-5)


def test_lens_ranks_three_next_characters_after_each_stage(run_example, trained_example):
    rows = run_example("logit_lens")[-2:]
    model, chars, _ = trained_example
    captured = Capture()
    model(torch.tensor([chars.encode("The ")]), capture=captured)
    for stage, line, stream in zip(["Embeddings", "After block 1"], rows, captured.resid, strict=True):
        assert line.startswith(stage)
        guesses = re.findall(r"""('(?:\\.|[^'])*'|"(?:\\.|[^"])*") ([\d.]+)%""", line)
        probs, ids = model.unembed(stream)[0, -1].softmax(-1).topk(3)
        assert [ast.literal_eval(token) for token, _ in guesses] == [chars.token_text(i) for i in ids.tolist()]
        assert [float(p) for _, p in guesses] == pytest.approx((100 * probs).tolist(), abs=0.051)


def test_one_step_reports_shifted_targets_and_same_batch_loss(run_example):
    inputs, targets, grad, losses = run_example("one_training_step")
    x = ast.literal_eval(inputs.removeprefix("Input  "))
    y = ast.literal_eval(targets.removeprefix("Target "))
    assert len(x) == len(y) == 32 and x[1:] == y[:-1]
    assert float(grad.split()[4]) > 0
    before, after = re.fullmatch(r"Same-batch loss before ([\d.]+), after ([\d.]+) nats per token", losses).groups()
    assert 0 < float(after) < float(before)


def test_bpe_prints_pair_merges_and_round_trips_the_phrase(run_example):
    summary, *merges, lengths, token_list, decoded = run_example("train_bpe")
    assert summary.startswith("Learned 32 merges") and len(merges) == 5
    for line in merges:
        left, rest = line.strip().split(" + ")
        right, rest = rest.split(" → ")
        new, count = rest.rsplit(" (", 1)
        assert ast.literal_eval(left) + ast.literal_eval(right) == ast.literal_eval(new)
        assert int(count.split()[0]) >= 2
    tokens = ast.literal_eval(token_list)
    assert "".join(piece for _, piece in tokens) == ast.literal_eval(decoded.removeprefix("Decoded ")) == "the water"
    assert lengths == f"9 bytes → {len(tokens)} tokens" and len(tokens) < 9


def test_score_text_reports_next_character_probabilities_and_mean_loss(run_example):
    lines = run_example("score_text")
    losses = []
    for position, (char, line) in enumerate(zip("eep water.", lines[3:-1], strict=True), 1):
        index, token, p, cost = re.fullmatch(
            r"\s*(\d+) (.+?)\s+probability ([\d.]+)\s+loss ([\d.]+) nats", line
        ).groups()
        assert int(index) == position and ast.literal_eval(token) == char
        loss = float(cost)
        assert float(p) == pytest.approx(math.exp(-loss), abs=0.0001)
        losses.append(loss)
    assert float(lines[-1].split()[2]) == pytest.approx(sum(losses) / len(losses), abs=0.0001)


def test_numpy_lists_five_distinct_next_characters_by_logit(run_example, trained_example):
    lines = run_example("attention_numpy")
    assert lines[-6] == "Top next tokens after 'The ' by NumPy logit:"
    guesses = [line.strip().rsplit(": ", 1) for line in lines[-5:]]
    model, chars, _ = trained_example
    logits, _ = model(torch.tensor([chars.encode("The ")]))
    scores, ids = logits[0, -1].topk(5)
    assert [ast.literal_eval(token) for token, _ in guesses] == [chars.token_text(i) for i in ids.tolist()]
    assert [float(score) for _, score in guesses] == pytest.approx(scores.tolist(), abs=0.0001)


def test_readme_lists_every_example():
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\]\(([\w]+\.py)\)", readme)) == {path.name for path in EXAMPLES.glob("*.py")}


@pytest.mark.parametrize("switch", ["use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp", "n_layer"])
def test_numpy_rejects_each_missing_stage(tmp_path, monkeypatch, switch):
    from modellab.model.gpt import GPTConfig

    monkeypatch.syspath_prepend(str(EXAMPLES))
    from attention_numpy import export_weights

    config = GPTConfig(7, n_layer=1, n_head=3, n_embd=12, block_size=8)
    setattr(config, switch, 2 if switch == "n_layer" else False)
    checkpoint = tmp_path / "checkpoint.pt"
    # The configuration is rejected before the example reads any weights.
    torch.save({"config": asdict(config), "model": {}}, checkpoint)
    with pytest.raises(ValueError, match=switch):
        export_weights(checkpoint)


def test_numpy_supports_untied_weights_and_eval_dropout(tmp_path, monkeypatch):
    import numpy as np
    from modellab.model.gpt import GPT, GPTConfig

    monkeypatch.syspath_prepend(str(EXAMPLES))
    from attention_numpy import export_weights, numpy_logits

    config = GPTConfig(7, n_layer=1, n_head=3, n_embd=12, block_size=8, tie_weights=False, dropout=0.5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        model = GPT(config).eval()
    checkpoint = tmp_path / "untied.pt"
    torch.save({"config": asdict(config), "model": model.state_dict()}, checkpoint)
    ids = [3, 1, 2, 4]
    expected, _ = model(torch.tensor([ids]))
    arrays, heads = export_weights(checkpoint)
    np.testing.assert_allclose(numpy_logits(arrays, heads, ids), expected[0].detach().numpy(), rtol=0, atol=1e-4)


def test_numpy_logits_match_pytorch_at_every_position(trained_example, monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(EXAMPLES))
    from attention_numpy import export_weights, numpy_logits

    model, tokeniser, checkpoint = trained_example
    ids = tokeniser.encode("the cat")
    with torch.no_grad():
        expected, _ = model(torch.tensor([ids]))
    weights, heads = export_weights(checkpoint)
    assert all(isinstance(value, np.ndarray) for value in weights.values())
    actual = numpy_logits(weights, heads, ids)
    np.testing.assert_allclose(actual, expected[0].numpy(), rtol=0, atol=1e-4)


def test_numpy_example_has_no_torch_after_export():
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


def ngram_example(tmp_path, *args):
    return subprocess.run(
        [sys.executable, "../examples/ngram_baseline.py", *map(str, args)],
        cwd=SERVER, capture_output=True, text=True, timeout=30,
        env={**os.environ, "PYTHONPATH": str(SERVER), "TMPDIR": str(tmp_path),
             "MODELLAB_DATA": str(tmp_path / "unused-default")},
    )


def test_ngram_worked_example_counts_then_scores_held_back_targets(tmp_path):
    import hashlib
    import json

    result = ngram_example(tmp_path)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["inspection"]["row_total"] == output["inspection"]["candidate_count"] == 13
    assert output["inspection"]["probability"] == 14 / 16
    assert output["unseen"]["row_total"] == 0
    assert output["unseen"]["probability"] == 1 / 3
    assert output["evaluation"]["target_id_sha256"] == hashlib.sha256(bytes.fromhex("0100000001000000")).hexdigest()
    assert len(output["draws"]) == 4
    assert not (tmp_path / "unused-default").exists()


def test_ngram_export_reproduces_the_api_in_a_fresh_process(lab, tmp_path):
    import json
    from shared_deletion import delete_item
    from test_ngram_service import finished, fit, inputs, stream

    settings = inputs(lab, private=True, train="é é é é", val="éééé", kind="bpe")
    _, model_id = fit(lab, settings)
    url = f"/api/ngram/models/{model_id}"
    ids = [97, 195, 169]  # The last two byte tokens decode together but re-encode to a merged ID.
    inspect = lab.client.post(url + "/inspect", json={"ids": ids, "candidate_id": 32}).json()
    events = stream(lab, url, {"ids": ids, "seed": 37, "max_new_tokens": 6, "confirm_private": True,
                               "temperature": 0.8, "top_k": 11})
    job = lab.client.post(url + "/evaluate", json={"reference": None}).json()
    score = finished(lab, job["job_id"])["result"]
    path = tmp_path / "export.json"
    response = lab.client.get(url + "/export")
    assert response.status_code == 200
    path.write_bytes(response.content)
    assert delete_item(lab.client, "ngram-model", model_id).status_code == 200

    args = ["--model", path, "--prompt-ids", *ids, "--candidate", 32, "--seed", 37,
            "--draws", 6, "--temperature", 0.8, "--top-k", 11, "--lab-data", lab.data_dir]
    refusal = ngram_example(tmp_path, *args)
    assert refusal.returncode != 0 and "--confirm-private" in refusal.stderr and refusal.stdout == ""
    result = ngram_example(tmp_path, *args, "--confirm-private")
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    for key in ("history_ids", "row_total", "candidate_count", "numerator", "denominator", "probability"):
        assert output["inspection"][key] == inspect[key]
    assert output["draws"] == events[1:-1]
    assert output["ids"] == events[-1]["ids"] and output["text"] == events[-1]["text"]
    assert output["evaluation"] == score
    assert lab.client.get(url).status_code == 404
    assert path.read_bytes() == response.content
    assert not (tmp_path / "unused-default").exists()

    original_val = lab.data_dir / "datasets" / settings["dataset_id"] / "val.txt"
    original_val.write_text("a" * 4, encoding="utf-8")
    changed = ngram_example(tmp_path, *args, "--confirm-private")
    assert changed.returncode != 0 and changed.stdout == "" and "text" in changed.stderr
