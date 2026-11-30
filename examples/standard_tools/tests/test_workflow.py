"""Exercise the public scripts in new processes with no network or lab imports."""

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


EXAMPLE = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_script(tmp_path):
    guard = tmp_path / "local_only"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        """
import importlib.abc
import sys

def forbid_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.sendto"}:
        raise RuntimeError(f"network attempted: {event}")

class ForbidLab(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "modellab":
            raise RuntimeError("a standalone script imported modellab")

sys.addaudithook(forbid_network)
sys.meta_path.insert(0, ForbidLab())
""",
        encoding="utf-8",
    )

    def run(script, *args, before_script=None):
        env = {**os.environ, "PYTHONPATH": str(guard), "HF_HOME": str(tmp_path / "empty_hub")}
        command = [sys.executable]
        if before_script is not None:
            command.extend(["-c", before_script])
        command.extend([str(EXAMPLE / script), *map(str, args)])
        return subprocess.run(
            command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    return run


def corpus(path, documents):
    path.mkdir()
    for filename, text in documents.items():
        (path / filename).write_text(text, encoding="utf-8")
    return path


def trained_base(run, tmp_path):
    texts = corpus(
        tmp_path / "texts",
        {
            "a.txt": "Rain fills the barrel. Close the lid.",
            "b.md": "The barrel holds water. Open the tap.",
            "c.txt": "qqqqqqqqqqqq",
            "d.md": "Use the water on the garden in the morning.",
        },
    )
    model = tmp_path / "model"
    result = run("train.py", "--texts", texts, "--output", model, "--steps", 4)
    assert result.returncode == 0, result.stderr
    return model


def test_scratch_saves_real_model_and_reloads_in_fresh_process(run_script, tmp_path):
    model = trained_base(run_script, tmp_path)
    assert (model / "model.safetensors").stat().st_size > 0
    assert (model / "tokenizer.json").stat().st_size > 0
    split = json.loads((model / "split.json").read_text())
    assert {doc["path"] for doc in split["train"]} == {"a.txt", "b.md", "d.md"}
    heldout = split["validation"]
    assert [doc["path"] for doc in heldout] == ["c.txt"]
    assert heldout[0]["sha256"] == hashlib.sha256(b"qqqqqqqqqqqq").hexdigest()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    torch.set_num_threads(1)
    tokeniser = AutoTokenizer.from_pretrained(model, local_files_only=True)
    # The held-out text repeats a rare byte. If it reached the BPE trainer, it
    # would have produced at least one merged pair of that byte.
    assert tokeniser.encode("qqqqqqqqqqqq") == [tokeniser.get_vocab()["q"]] * 12
    metrics = json.loads((model / "metrics.json").read_text())
    assert metrics["steps"] == 4 and metrics["validation_target_tokens"] == 12
    assert math.isfinite(metrics["validation_loss_before"])
    test_model = AutoModelForCausalLM.from_pretrained(model, local_files_only=True).eval()
    test_model.loss_type = "ForCausalLM"
    ids = torch.tensor([tokeniser.encode("qqqqqqqqqqqq") + [tokeniser.eos_token_id]])
    with torch.no_grad():
        expected_loss = test_model(ids, labels=ids).loss.item()
    assert metrics["validation_loss_after"] == pytest.approx(expected_loss)

    prompt = "Rain fills"
    result = run_script("inspect_saved.py", "--model", model, "--prompt", prompt, "--new-tokens", 4)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)
    prompt_ids = tokeniser(prompt, return_tensors="pt").input_ids
    assert [piece["id"] for piece in actual["prompt_tokens"]] == prompt_ids[0].tolist()
    assert tokeniser.decode(prompt_ids[0], clean_up_tokenization_spaces=False) == prompt
    with torch.no_grad():
        distribution = test_model(prompt_ids).logits[0, -1].softmax(dim=-1)
    candidate = actual["next_token_candidates"][0]
    assert candidate["id"] == distribution.argmax().item()
    assert candidate["probability"] == pytest.approx(distribution.max().item())
    assert actual["generated_ids"][0] == candidate["id"]
    assert 1 <= len(actual["generated_ids"]) <= 4
    assert actual["generated_text"] == tokeniser.decode(
        actual["generated_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def test_adapter_preserves_base_and_tokeniser_and_requires_matching_model(run_script, tmp_path):
    model = trained_base(run_script, tmp_path)
    weights_before = (model / "model.safetensors").read_bytes()
    texts = corpus(
        tmp_path / "adapt_texts",
        {
            "a.txt": "The shed has a blue door. Oil the hinges.",
            "b.md": "The blue gate swings into the garden.",
            "c.txt": "Close the blue gate before you water the plants.",
        },
    )
    adapter = tmp_path / "adapter"
    result = run_script("adapt.py", "--model", model, "--texts", texts, "--output", adapter, "--steps", 3)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((adapter / "metrics.json").read_text())
    assert metrics["steps"] == 3 and metrics["frozen_weights_unchanged"] is True
    assert 0 < metrics["trainable_parameters"] < metrics["model_parameters"]
    assert metrics["trainable_weights_changed"] is True
    assert math.isfinite(metrics["validation_loss_before"])
    assert math.isfinite(metrics["validation_loss_after"])
    assert metrics["validation_loss_before"] != metrics["validation_loss_after"]
    assert weights_before == (model / "model.safetensors").read_bytes()
    assert (adapter / "adapter_model.safetensors").stat().st_size > 0
    assert not (adapter / "model.safetensors").exists()

    from transformers import AutoTokenizer

    base_tokeniser = AutoTokenizer.from_pretrained(model, local_files_only=True)
    adapter_tokeniser = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    assert adapter_tokeniser.get_vocab() == base_tokeniser.get_vocab()
    assert adapter_tokeniser.encode("The blue gate") == base_tokeniser.encode("The blue gate")

    moved_base = shutil.copytree(model, tmp_path / "moved-base")
    base = run_script("inspect_saved.py", "--model", moved_base, "--prompt", "The blue")
    adapted = run_script(
        "inspect_saved.py", "--model", moved_base, "--adapter", adapter, "--prompt", "The blue"
    )
    assert base.returncode == 0, base.stderr
    assert adapted.returncode == 0, adapted.stderr
    base_values, adapted_values = json.loads(base.stdout), json.loads(adapted.stdout)
    assert base_values["prompt_tokens"] == adapted_values["prompt_tokens"]
    assert base_values["next_token_candidates"] != adapted_values["next_token_candidates"]

    config_path = moved_base / "config.json"
    different_config = json.loads(config_path.read_text())
    different_config["layer_norm_epsilon"] = 0.01
    config_path.write_text(json.dumps(different_config), encoding="utf-8")
    wrong_base = run_script(
        "inspect_saved.py", "--model", moved_base, "--adapter", adapter, "--prompt", "The blue"
    )
    assert wrong_base.returncode != 0
    assert "matching base model" in wrong_base.stderr


def test_requires_distinct_local_documents_and_wont_overwrite_output(run_script, tmp_path):
    texts = corpus(tmp_path / "too_few", {"a.txt": "A door opens.", "b.md": "A door opens.\n"})
    output = tmp_path / "output"
    result = run_script("train.py", "--texts", texts, "--output", output, "--steps", 1)
    assert result.returncode != 0
    assert "two distinct non-empty" in result.stderr
    assert not output.exists()

    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    result = run_script("train.py", "--texts", texts, "--output", output, "--steps", 1)
    assert result.returncode != 0
    assert "new output folder" in result.stderr
    assert marker.read_text(encoding="utf-8") == "keep"


def test_model_id_requires_an_explicit_local_folder(run_script):
    result = run_script("inspect_saved.py", "--model", "org/a-hub-model", "--prompt", "Rain")
    assert result.returncode != 0
    assert "local model folder" in result.stderr
    assert "network attempted" not in result.stderr


def test_validation_loss_weights_each_target_once_across_padded_batches(run_script, tmp_path):
    # Seed 42 picks these five documents from file names sorted 00 through 24.
    # The long document crosses a window boundary, and the two batches have
    # different valid target counts.
    heldout_lengths = {16: 79, 12: 5, 9: 29, 19: 2, 18: 20}
    texts = corpus(
        tmp_path / "weighted_texts",
        {
            f"{index:02}.txt": "q" * heldout_lengths[index]
            if index in heldout_lengths else f"Garden note {index:02}."
            for index in range(25)
        },
    )
    model_path = tmp_path / "weighted_model"
    result = run_script("train.py", "--texts", texts, "--output", model_path, "--steps", 2)
    assert result.returncode == 0, result.stderr

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    tokeniser = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True).eval()
    q = tokeniser.get_vocab()["q"]
    eos = tokeniser.eos_token_id
    rows = [
        [q] * 64, [q] * 16 + [eos],
        [q] * 5 + [eos], [q] * 29 + [eos], [q] * 2 + [eos], [q] * 20 + [eos],
    ]
    total = 0.0
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor([row])
            logits = model(ids, use_cache=False).logits[0]
            total += F.cross_entropy(logits[:-1], ids[0, 1:], reduction="sum").item()

    metrics = json.loads((model_path / "metrics.json").read_text())
    assert metrics["validation_target_tokens"] == 135
    assert metrics["validation_windows"] == 6
    assert metrics["validation_loss_after"] == pytest.approx(total / 135)


def test_missing_base_tensors_fail_instead_of_using_fresh_weights(run_script, tmp_path):
    from safetensors.torch import load_file, save_file

    model = trained_base(run_script, tmp_path)
    weight_file = model / "model.safetensors"
    weights = load_file(weight_file)
    # The original saved model omits the alias but has a real tensor for the pair.
    assert "transformer.wte.weight" in weights
    assert "lm_head.weight" not in weights
    intact = run_script("inspect_saved.py", "--model", model, "--prompt", "Rain")
    assert intact.returncode == 0, intact.stderr

    originals = weight_file.read_bytes()
    for missing in ("transformer.h.0.attn.c_attn.weight", "transformer.wte.weight"):
        replacement = model / "incomplete.safetensors"
        save_file({key: value for key, value in weights.items() if key != missing},
                  replacement, metadata={"format": "pt"})
        replacement.replace(weight_file)
        result = run_script("inspect_saved.py", "--model", model, "--prompt", "Rain")
        assert result.returncode != 0
        assert "missing required base tensors" in result.stderr
        assert missing in result.stderr
    weight_file.write_bytes(originals)


def test_missing_adapter_tensor_fails_instead_of_using_fresh_weights(run_script, tmp_path):
    from safetensors.torch import load_file, save_file

    model = trained_base(run_script, tmp_path)
    texts = corpus(tmp_path / "fresh", {"a.txt": "Paint the door.", "b.txt": "Oil the hinge."})
    adapter = tmp_path / "adapter"
    result = run_script("adapt.py", "--model", model, "--texts", texts, "--output", adapter, "--steps", 1)
    assert result.returncode == 0, result.stderr
    weight_file = adapter / "adapter_model.safetensors"
    weights = load_file(weight_file)
    missing = next(key for key in weights if key.endswith("lora_B.weight"))
    replacement = adapter / "incomplete.safetensors"
    save_file({key: value for key, value in weights.items() if key != missing},
              replacement, metadata={"format": "pt"})
    replacement.replace(weight_file)
    result = run_script("inspect_saved.py", "--model", model, "--adapter", adapter, "--prompt", "Rain")
    assert result.returncode != 0
    assert "missing required LoRA tensors" in result.stderr
    assert "lora_B" in result.stderr


def test_adapter_validation_rejects_recorded_base_overlap_and_labels_unknown_scope(run_script, tmp_path):
    model = trained_base(run_script, tmp_path)
    texts = corpus(tmp_path / "overlap", {
        "a.txt": "A fresh document about rain.",
        # b.md was used to train the base, with a different relative path.
        "b.txt": "The barrel holds water. Open the tap.\n",
    })
    output = tmp_path / "adapter"
    args = ("--model", model, "--texts", texts, "--output", output, "--steps", 1)
    result = run_script("adapt.py", *args)
    assert result.returncode != 0
    assert "b.txt" in result.stderr and "recorded base training" in result.stderr
    assert not output.exists()

    # Simulate a compatible external checkpoint whose original training data is unknown.
    (model / "split.json").unlink()
    config_file = model / "config.json"
    config = json.loads(config_file.read_text())
    config.pop("standard_tools_tokeniser_sha256", None)
    config_file.write_text(json.dumps(config), encoding="utf-8")
    result = run_script("adapt.py", *args)
    assert result.returncode == 0, result.stderr
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["validation_scope"] == "adapter_updates_only_base_training_unknown"


def test_scratch_rejects_a_swapped_token_id_even_if_vocabulary_size_stays_the_same(run_script, tmp_path):
    model = trained_base(run_script, tmp_path)
    tokeniser_file = model / "tokenizer.json"
    tokeniser = json.loads(tokeniser_file.read_text())
    vocab = tokeniser["model"]["vocab"]
    vocab["R"], vocab["T"] = vocab["T"], vocab["R"]
    tokeniser_file.write_text(json.dumps(tokeniser), encoding="utf-8")
    result = run_script("inspect_saved.py", "--model", model, "--prompt", "Rain")
    assert result.returncode != 0
    assert "original scratch tokeniser" in result.stderr


# Inject failures at the filesystem boundary after some real files have been written.
# The script is otherwise run through its normal entry point.
SAVE_FAULT = """
import runpy
import sys
from pathlib import Path

sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
from train import PreTrainedTokenizerFast

save_original = PreTrainedTokenizerFast.save_pretrained

def fail_after_save(self, output, *args, **kwargs):
    save_original(self, output, *args, **kwargs)
    raise OSError("simulated tokeniser write failure")

PreTrainedTokenizerFast.save_pretrained = fail_after_save
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize("script", ["train.py", "adapt.py"])
def test_failed_save_leaves_no_partial_output_and_allows_retry(run_script, tmp_path, script):
    model_args = () if script == "train.py" else ("--model", trained_base(run_script, tmp_path))
    texts = corpus(tmp_path / "input", {"a.txt": "Paint the door.", "b.txt": "Oil the hinge."})
    folder = tmp_path / "results"
    folder.mkdir()
    output = folder / "model"
    args = (*model_args, "--texts", texts, "--output", output, "--steps", 1)
    failed = run_script(script, *args, before_script=SAVE_FAULT)
    assert failed.returncode != 0
    assert "simulated tokeniser write failure" in failed.stderr
    assert list(folder.iterdir()) == []
    retry = run_script(script, *args)
    assert retry.returncode == 0, retry.stderr
    assert list(folder.iterdir()) == [output]
    assert (output / "metrics.json").is_file()


def test_late_output_collision_preserves_even_an_empty_destination(run_script, tmp_path):
    texts = corpus(tmp_path / "input", {"a.txt": "Paint the door.", "b.txt": "Oil the hinge."})
    output = tmp_path / "model"
    create_empty = SAVE_FAULT.replace(
        'raise OSError("simulated tokeniser write failure")',
        'Path(sys.argv[sys.argv.index("--output") + 1]).mkdir(exist_ok=True)',
    )
    result = run_script(
        "train.py", "--texts", texts, "--output", output, "--steps", 1, before_script=create_empty,
    )
    assert result.returncode != 0
    assert "new output folder" in result.stderr
    assert output.is_dir() and list(output.iterdir()) == []


def test_nonfinite_loss_names_a_real_learning_rate_option(run_script, tmp_path):
    texts = corpus(tmp_path / "input", {"a.txt": "Paint the door.", "b.txt": "Oil the hinge."})
    output = tmp_path / "model"
    result = run_script(
        "train.py", "--texts", texts, "--output", output, "--steps", 2, "--learning-rate", "1e30",
    )
    assert result.returncode != 0
    assert "non-finite" in result.stderr and "--learning-rate" in result.stderr
    assert not output.exists()
