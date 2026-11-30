"""Prompt-to-prediction acceptance check against a separately implemented GGUF runtime."""

import json
from contextlib import closing
from importlib.util import find_spec

import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab.lab import open_lab
from test_runs_api import wait_for

# Fix the prompts before converting the first checkpoint. Punctuation, attached
# digits, whitespace and consecutive unseen code points exercise token boundaries.
PROMPTS = (
    "red", " red", "red-blue", " red-blue", " seal.", "can't", "a12", "two words",
    "  red", "red  ", "red\tblue", "\n", "one\n\ntwo", " \t ", "café",
    "cafe\u0301", "red\u00a0blue", "🦔", "🦔🦊", "You: red\nModel:",
)
CORPUS = (
    " red-blue seal. can't a12 café red blue two words one. "
    "You: red\nModel: blue\n"
) * 180


def train_checkpoint(lab, directory, kind):
    """Use the ordinary dataset, tokeniser and training routes and reopen saved weights."""
    source = directory / "source"
    source.mkdir()
    (source / "training.txt").write_text(CORPUS, encoding="utf-8")
    response = lab.client.post("/api/datasets", json={"name": "Export check", "source_dir": str(source)})
    response.raise_for_status()
    dataset_id = response.json()["id"]
    wait_for(lambda: lab.client.get(f"/api/datasets/{dataset_id}").json()["status"] == "ready")
    response = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": kind, "vocab_size": 320})
    response.raise_for_status()
    tokeniser_id = response.json()["id"]
    wait_for(lambda: lab.client.get(f"/api/tokenisers/{tokeniser_id}").json()["status"] == "ready")
    config = {
        **TINY_RUN_CONFIG, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id,
        "steps": 12, "warmup_steps": 2, "eval_interval": 12, "block_size": 32, "batch_size": 8,
    }
    run_id = train_to_completion(lab, config)
    loaded = open_lab(lab.data_dir).load(run_id, step=12)
    if kind == "bpe":
        assert loaded.tokeniser.merges
        assert any(i >= 256 for i in loaded.encode(" seal."))
    return loaded


def prediction(logits):
    assert torch.as_tensor(logits).isfinite().all()
    probabilities = torch.softmax(torch.as_tensor(logits).double(), dim=-1)
    return probabilities, probabilities.topk(5).indices.tolist()


def runtime_prediction(runtime, ids):
    runtime.reset()
    runtime.eval(ids)
    # scores is a capacity-sized buffer. The last evaluated row is at n_tokens - 1.
    assert runtime.n_tokens == len(ids)
    return prediction(runtime.scores[runtime.n_tokens - 1].copy())


def compare(runtime, loaded):
    rows = []
    for prompt in PROMPTS:
        ids = loaded.encode(prompt)
        runtime_ids = runtime.tokenize(prompt.encode(), add_bos=False, special=False)
        logits, _ = loaded.forward(ids, capture=False)
        probabilities, top = prediction(logits[0, -1].detach())
        fixed_p, fixed_top = runtime_prediction(runtime, ids)
        row = {
            "prompt": prompt, "lab_ids": ids, "runtime_ids": runtime_ids,
            "lab_top5": top, "same_input_top5": fixed_top,
            "same_input_error": (probabilities - fixed_p).abs().max().item(),
        }
        if runtime_ids and all(0 <= i < len(probabilities) for i in runtime_ids):
            runtime_p, runtime_top = runtime_prediction(runtime, runtime_ids)
            difference = (probabilities - runtime_p).abs()
            token = int(difference.argmax())
            row.update(runtime_top5=runtime_top, error=difference[token].item(),
                       max_error_token=token, lab_probability=probabilities[token].item(),
                       runtime_probability=runtime_p[token].item())
        rows.append(row)
    return rows


# Record each loadable candidate, in the order tried. The unsupported metadata
# spelling "poro" failed to open before any prediction; its error is in the report.
CANDIDATES = (("char", "rwkv"), ("char", "unigram"), ("char", "soprano"),
              ("bpe", "gpt-2"), ("bpe", "poro-chat"))


@pytest.fixture(scope="module")
def checkpoints(trained_lab, tmp_path_factory):
    if find_spec("gguf") is None or find_spec("llama_cpp") is None:
        pytest.skip("Install the optional GGUF experiment requirements")
    return {kind: train_checkpoint(trained_lab, tmp_path_factory.mktemp(kind), kind)
            for kind in ("char", "bpe")}


@pytest.fixture(scope="module", params=CANDIDATES, ids=[mode for _, mode in CANDIDATES])
def comparison(request, checkpoints, tmp_path_factory):
    import llama_cpp
    from gguf_experiment import write_candidate

    kind, candidate = request.param
    loaded = checkpoints[kind]
    directory = tmp_path_factory.mktemp(candidate)
    path = directory / "candidate.gguf"
    write_candidate(path, loaded, candidate)
    with closing(llama_cpp.Llama(
        model_path=str(path), n_gpu_layers=0, offload_kqv=False, op_offload=False,
        n_threads=1, n_ctx=loaded.config.block_size, logits_all=True, verbose=False,
    )) as runtime:
        rows = compare(runtime, loaded)
    evidence = {"kind": kind, "candidate": candidate, "vocab_size": loaded.config.vocab_size,
                "step": loaded.step, "rows": rows}
    (directory / "comparison.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    return rows


@pytest.mark.slow
def test_gguf_weights_given_identical_token_ids(comparison):
    for row in comparison:
        assert row["same_input_top5"] == row["lab_top5"], row
        assert row["same_input_error"] <= 1e-2, row


class PromptParityMismatch(AssertionError):
    """A readable candidate changed a prompt's token IDs or its next prediction."""


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=PromptParityMismatch,
                   reason="These candidates failed the 20-prompt gate; re-evaluate any unexpected pass")
def test_gguf_runtime_parity(comparison):
    failures = [row for row in comparison
                if row["runtime_ids"] != row["lab_ids"]
                or row.get("runtime_top5") != row["lab_top5"]
                or row["error"] > 1e-2]
    if failures:
        raise PromptParityMismatch(json.dumps(failures, ensure_ascii=False))
