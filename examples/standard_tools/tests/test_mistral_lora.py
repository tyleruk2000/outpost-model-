"""The Mistral runner (lab-4gh.10, phase 4) on a tiny stand-in model folder, so it runs
anywhere; and, where the real files are present, checks on them.

The stand-in is a two-layer `MistralForCausalLM` with random weights and a word-level
tokeniser over the authored examples' words, saved as a model folder with Mistral's chat
template shape (`<s>[INST] ... [/INST] answer</s>`). The real model's tests skip, with the
reason, unless `MODELLAB_TEST_MISTRAL_DIR` names the checked folder of the pinned files;
the real training run is opt-in with `MODELLAB_TEST_MISTRAL_TRAIN=1` as well."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys

import pytest
import torch

EXAMPLE = Path(__file__).resolve().parents[1]
ROOT = EXAMPLE.parents[1]
sys.path.insert(0, str(EXAMPLE))

from mistral_lora import common, generate, recipe, run  # noqa: E402
from remote_run import roundtrip  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("peft_format", ROOT / "server" / "modellab" / "remote_run" / "peft_format.py")
peft_format = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(peft_format)

MISTRAL_DIR = os.environ.get("MODELLAB_TEST_MISTRAL_DIR")
needs_mistral = pytest.mark.skipif(not MISTRAL_DIR, reason=(
    "needs MODELLAB_TEST_MISTRAL_DIR naming a folder of the pinned Mistral-7B-Instruct-v0.2 files "
    "(runtime/mistral_lora/policy.json); they are only read"))
needs_mistral_training = pytest.mark.skipif(not MISTRAL_DIR or os.environ.get("MODELLAB_TEST_MISTRAL_TRAIN") != "1", reason=(
    "needs MODELLAB_TEST_MISTRAL_DIR and MODELLAB_TEST_MISTRAL_TRAIN=1: it loads Mistral 7B (about 14.5 GB) on the GPU"))

TEMPLATE = ("{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}[INST] {{ m['content'] }} [/INST]"
            "{% else %} {{ m['content'] }}{{ eos_token }}{% endif %}{% endfor %}")


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    import socket

    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args[1:2] or args[:1])
        raise OSError("a Mistral runner test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield
    assert attempts == []


def _tokeniser(examples):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    words = sorted({word for e in examples for text in (e["user"], e["assistant"]) for word in text.split()})
    specials = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
    vocab = {token: i for i, token in enumerate(specials + words)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    core.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", vocab["<s>"])])
    fast = PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                   additional_special_tokens=["[INST]", "[/INST]"])
    fast.chat_template = TEMPLATE
    return fast, len(vocab)


EXAMPLES = common.policy()["examples"]


def tiny_folder(tmp_path) -> tuple[Path, dict]:
    from transformers import MistralConfig, MistralForCausalLM

    folder = tmp_path / "tiny-mistral"
    tokenizer, size = _tokeniser(EXAMPLES["train"] + EXAMPLES["held_back"])
    config = MistralConfig(vocab_size=size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
                           sliding_window=None, bos_token_id=1, eos_token_id=2)
    torch.manual_seed(0)
    MistralForCausalLM(config).save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    files = {path.name: dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
             for path in folder.iterdir()}
    return folder, files


def settings(**recipe_changes):
    frozen = common.policy()
    recipe_ = {**frozen["recipe"], "dtype": "float32", "device": "cpu", "updates": 4, "save_steps": [2, 4],
               "adamw": {**frozen["recipe"]["adamw"], "lr": 0.01}, **recipe_changes}
    return {**frozen, "recipe": recipe_, "limits": {"max_update_seconds": 120}}


# ------------------------------------------------------------------ the policy and the pinned files


def test_the_policy_pins_the_same_files_as_the_server_s_download_manifest():
    manifest = json.loads((ROOT / "server" / "modellab" / "remote_run" / "mistral_manifest.json").read_bytes())
    frozen = common.policy()
    assert (frozen["model"], frozen["revision"]) == (manifest["model"], manifest["revision"])
    assert frozen["asset_files"] == {name: dict(bytes=item["bytes"], sha256=item["sha256"])
                                     for name, item in manifest["files"].items()}
    shards = [name for name in frozen["asset_files"] if name.endswith(".safetensors")]
    assert len(shards) == 3 and not any(name.endswith(".bin") for name in frozen["asset_files"])


def test_the_recipe_is_the_design_s():
    fixed = common.policy()["recipe"]
    assert fixed["adapter"] == dict(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"])
    assert (fixed["dtype"], fixed["adapter_dtype"], fixed["device"], fixed["updates"]) == ("bfloat16", "float32", "mps", 12)


def test_the_compare_prompt_of_the_worked_example_is_held_back_not_trained_on():
    examples = common.policy()["examples"]
    assert examples["held_back"][0]["user"] == "My order arrived damaged. What do I do?"
    assert not {e["user"] for e in examples["train"]} & {e["user"] for e in examples["held_back"]}


def test_check_files_refuses_a_missing_extra_resized_or_changed_file(tmp_path):
    folder, files = tiny_folder(tmp_path)
    assert set(common.check_files(folder, files).values()) == {"sha256"}
    with pytest.raises(ValueError, match="pinned list"):
        common.check_files(folder, {**files, "more.json": dict(bytes=1, sha256="0" * 64)})
    (folder / "stray.txt").write_text("x")
    with pytest.raises(ValueError, match="pinned list"):
        common.check_files(folder, files)
    (folder / "stray.txt").unlink()
    with pytest.raises(ValueError, match="plain file"):
        common.check_files(folder, {**files, "config.json": {**files["config.json"], "bytes": 1}})
    with pytest.raises(ValueError, match="SHA-256"):
        common.check_files(folder, {**files, "config.json": {**files["config.json"], "sha256": "0" * 64}})


def test_a_quick_check_reads_the_weights_for_size_only(tmp_path):
    folder, files = tiny_folder(tmp_path)
    changed = {**files, "model.safetensors": {**files["model.safetensors"], "sha256": "0" * 64}}
    assert common.check_files(folder, changed, weights=False)["model.safetensors"] == "size"
    with pytest.raises(ValueError):
        common.check_files(folder, changed, weights=True)


def test_a_linked_file_is_refused(tmp_path):
    folder, files = tiny_folder(tmp_path)
    (tmp_path / "elsewhere.json").write_bytes((folder / "config.json").read_bytes())
    (folder / "config.json").unlink()
    (folder / "config.json").symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(OSError):
        common.check_files(folder, files)


# ------------------------------------------------------------------ examples and their labels


def test_rows_apply_the_template_once_and_label_only_the_answer(tmp_path):
    folder, _ = tiny_folder(tmp_path)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    made = recipe.rows(tokenizer, EXAMPLES["train"][:2], 160)
    for row, example in zip(made, EXAMPLES["train"]):
        answer = [token for token, label in zip(row["input_ids"], row["labels"]) if label != recipe.IGNORE]
        assert tokenizer.decode(answer) == example["assistant"] + " </s>" or \
            tokenizer.decode(answer).replace(" </s>", "</s>") == example["assistant"] + "</s>"
        assert row["labels"][:len(row["input_ids"]) - row["answer_tokens"]] == [recipe.IGNORE] * (
            len(row["input_ids"]) - row["answer_tokens"])
        assert row["input_ids"][0] == tokenizer.bos_token_id and row["prompt"].count("[INST]") == 1
    with pytest.raises(ValueError, match="tokens"):
        recipe.rows(tokenizer, EXAMPLES["train"][:1], 10)


# ------------------------------------------------------------------ the probe and the run


def test_the_probe_makes_one_update_and_saves_nothing(tmp_path):
    folder, files = tiny_folder(tmp_path)
    report = run.execute("probe", folder, tmp_path / "out", settings=settings(), files=files, examples=EXAMPLES,
                         device="cpu")
    assert [u["step"] for u in report["updates"]] == [1] and "saves" not in report
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["report.json"]
    assert report["shapes"]["q_proj"] == [64, 64] and report["shapes"]["v_proj"] == [32, 64]
    assert report["adapter"]["elements"] == 2 * 8 * ((64 + 64) + (64 + 32))
    assert report["memory"]["peak_process_resident_bytes"] > 0 and report["memory"]["peak_mps_driver_bytes"] is None
    assert json.loads((tmp_path / "out" / "report.json").read_bytes()) == report


def test_the_run_saves_float32_adapter_tensors_in_the_lab_s_own_format(tmp_path):
    folder, files = tiny_folder(tmp_path)
    report = run.execute("train", folder, tmp_path / "out", settings=settings(), files=files, examples=EXAMPLES,
                         device="cpu")
    assert [save["step"] for save in report["saves"]] == [2, 4]
    assert [u["step"] for u in report["updates"]] == [1, 2, 3, 4]
    assert report["held_back_loss_after"] < report["held_back_loss_before"]
    from safetensors import safe_open
    with safe_open(str(tmp_path / "out" / "step-4.safetensors"), "pt") as stream:
        names = set(stream.keys())
        manifest = json.loads(stream.metadata()["manifest"])
        dtypes = {stream.get_tensor(name).dtype for name in names}
    assert dtypes == {torch.float32}
    assert all(peft_format.LAB_NAME.fullmatch(name.removeprefix("adapter.")) for name in names) and len(names) == 8
    assert manifest["step"] == 4 and manifest["kind"] == "mistral_lora" and len(manifest["losses"]) == 4
    assert manifest["source_revision"] == common.source_revision()
    raw = (tmp_path / "out" / "step-4.safetensors").read_bytes()
    assert report["saves"][1]["sha256"] == hashlib.sha256(raw).hexdigest()


def test_the_run_refuses_an_existing_output_folder(tmp_path):
    folder, files = tiny_folder(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run.execute("probe", folder, tmp_path / "out", settings=settings(), files=files, examples=EXAMPLES, device="cpu")


def test_the_run_refuses_a_model_folder_that_differs_from_the_pins(tmp_path):
    folder, files = tiny_folder(tmp_path)
    changed = {**files, "config.json": {**files["config.json"], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="SHA-256"):
        run.execute("probe", folder, tmp_path / "out", settings=settings(), files=changed, examples=EXAMPLES, device="cpu")


def test_the_memory_watch_stops_when_available_memory_falls_under_its_floor():
    stops = []
    with recipe.Watch({"min_available_bytes": 1 << 60}, period=0.01, stop=stops.append) as watch:
        pass
    assert len(stops) == 1 and "under the floor" in stops[0] and watch.stopped == stops[0]


def test_the_memory_watch_stops_when_swap_grows_past_its_allowance(monkeypatch):
    import psutil
    stops, used = [], [1000]

    class Swap:
        @property
        def used(self):
            return used[0]
    monkeypatch.setattr(psutil, "swap_memory", lambda: Swap())
    watch = recipe.Watch({"max_swap_growth_bytes": 500}, stop=stops.append)
    watch.sample()
    assert stops == []
    used[0] = 1600
    watch.sample()
    assert len(stops) == 1 and "swap in use grew by 600 bytes" in stops[0]


# ------------------------------------------------------------------ run here, and the round trip on a saved base


def _export_from(save: Path, tmp_path: Path) -> Path:
    from safetensors import safe_open
    tensors = {}
    with safe_open(str(save), "pt") as stream:
        for name in stream.keys():
            t = stream.get_tensor(name)
            tensors[peft_format.exported_name(name.removeprefix("adapter."))] = (
                "F16", tuple(t.shape), peft_format.float32_to_float16(t.numpy().tobytes()))
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(peft_format.write_safetensors(tensors, peft_format.METADATA))
    config = peft_format.adapter_config(base_repository="mistralai/Mistral-7B-Instruct-v0.2", model_type="mistral", rank=8,
                                        alpha=16, dropout=0.0, target_modules=["q_proj", "v_proj"])
    (folder / "adapter_config.json").write_bytes(peft_format.config_bytes(config))
    return folder


def _trained(tmp_path):
    folder, files = tiny_folder(tmp_path)
    run.execute("train", folder, tmp_path / "out", settings=settings(), files=files, examples=EXAMPLES, device="cpu")
    return folder, tmp_path / "out" / "step-4.safetensors"


def test_run_here_gives_the_same_greedy_text_every_run_and_times_each(tmp_path):
    folder, save = _trained(tmp_path)
    export = _export_from(save, tmp_path)
    prompt = "[INST] " + EXAMPLES["held_back"][0]["user"] + " [/INST]"
    result = generate.run(folder, export, prompt, max_tokens=6, runs=2, device="cpu", dtype="float32", files=None)
    texts = {r["text"] for r in result["runs"]}
    assert len(texts) == 1 and all(r["reply_tokens"] <= 6 for r in result["runs"])
    assert all(0 < r["first_token_milliseconds"] <= r["milliseconds"] for r in result["runs"])
    assert result["runs"][0]["prompt_tokens"] == len(prompt.split()) + 1  # the start token added once


def test_run_here_refuses_an_export_folder_with_anything_else_in_it(tmp_path):
    folder, save = _trained(tmp_path)
    export = _export_from(save, tmp_path)
    (export / "README.md").write_text("x")
    with pytest.raises(SystemExit, match="exactly the two files"):
        generate.run(folder, export, "[INST] hi [/INST]", max_tokens=2, runs=1, device="cpu", dtype="float32", files=None)


def test_the_round_trip_on_a_saved_base_holds_for_the_trained_adapter(tmp_path):
    folder, save = _trained(tmp_path)
    export = _export_from(save, tmp_path)
    result = roundtrip.run_on_base(export, save, alpha=16, base_dir=folder, device="cpu", dtype="float32")
    assert result["holds"] is True, result
    assert result["missing"] == [] and result["left_over"] == [] and result["model"]["layers"] == 2
    print("measured share", result["measured_share"])


def test_the_round_trip_on_a_saved_base_fails_for_an_adapter_on_the_wrong_layer(tmp_path):
    folder, save = _trained(tmp_path)
    export = _export_from(save, tmp_path)
    raw = (export / "adapter_model.safetensors").read_bytes()
    tensors, metadata = peft_format.read_safetensors(raw)
    swapped = {name.replace("layers.0.", "layers.X.").replace("layers.1.", "layers.0.").replace("layers.X.", "layers.1."): v
               for name, v in tensors.items()}
    (export / "adapter_model.safetensors").write_bytes(peft_format.write_safetensors(swapped, metadata))
    result = roundtrip.run_on_base(export, save, alpha=16, base_dir=folder, device="cpu", dtype="float32")
    assert result["holds"] is False


# ------------------------------------------------------------------ the real files, where present


def _header(path: Path) -> dict:
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        assert 0 < size < 1 << 22
        return json.loads(stream.read(size))


@needs_mistral
def test_the_real_folder_matches_the_pins_by_size():
    assert set(common.check_files(Path(MISTRAL_DIR), common.policy()["asset_files"], weights=False)) == \
        set(common.policy()["asset_files"])


@needs_mistral
def test_the_real_shapes_read_from_the_files_headers_are_the_design_s():
    """Read from the three shards' headers, no tensor loaded: 32 layers, q_proj 4,096 x 4,096,
    v_proj 1,024 x 4,096, every weight bfloat16; so the adapter holds 3,407,872 numbers."""
    shapes, dtypes = {}, set()
    for shard in sorted(Path(MISTRAL_DIR).glob("model-*.safetensors")):
        for name, entry in _header(shard).items():
            if name != "__metadata__":
                shapes[name] = entry["shape"]
                dtypes.add(entry["dtype"])
    layers = 1 + max(int(name.split(".")[2]) for name in shapes if name.startswith("model.layers."))
    assert (layers, dtypes, len(shapes)) == (32, {"BF16"}, 291)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == [4096, 4096]
    assert shapes["model.layers.0.self_attn.v_proj.weight"] == [1024, 4096]
    elements = sum(8 * (shapes[f"model.layers.{i}.self_attn.{m}.weight"][1] + shapes[f"model.layers.{i}.self_attn.{m}.weight"][0])
                   for i in range(layers) for m in ("q_proj", "v_proj"))
    assert elements == 3_407_872


@needs_mistral
def test_the_real_examples_fit_the_recipe_s_positions():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MISTRAL_DIR, local_files_only=True)
    frozen = common.policy()
    for split in ("train", "held_back"):
        made = recipe.rows(tokenizer, frozen["examples"][split], frozen["recipe"]["max_positions"])
        assert all(row["input_ids"][0] == 1 and row["input_ids"][-1] == 2 for row in made)


@needs_mistral_training
def test_the_real_probe_makes_one_update_on_the_gpu(tmp_path):
    frozen = common.policy()
    report = run.execute("probe", Path(MISTRAL_DIR), tmp_path / "out", settings=frozen, files=frozen["asset_files"],
                         examples=frozen["examples"], device="mps", check_weights=False)
    assert report["adapter"]["elements"] == 3_407_872 and len(report["updates"]) == 1
