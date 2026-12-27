"""The whole-model round trip of a Workers AI export on a tiny random Mistral model
(lab-4gh.10, phase 2). The files are written by the server's own format module,
`server/modellab/remote_run/peft_format.py`, loaded here by its path (it uses the standard
library only), so these tests check exactly what the lab writes."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

EXAMPLE = Path(__file__).resolve().parents[1]
ROOT = EXAMPLE.parents[1]
sys.path.insert(0, str(EXAMPLE))

from remote_run import roundtrip  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("peft_format", ROOT / "server" / "modellab" / "remote_run" / "peft_format.py")
peft_format = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(peft_format)

MISTRAL = "mistralai/Mistral-7B-Instruct-v0.2"


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    """Any attempt to connect out (or to look a name up) fails the test, even one a library
    would catch: each is recorded and the list must stay empty."""
    import socket

    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args[1:2] or args[:1])
        raise OSError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield
    assert attempts == []


def lab_tensors(layers=2, hidden=64, kv=32, rank=8, seed=3, scale=0.3):
    generator = torch.Generator().manual_seed(seed)
    found = {}
    for layer in range(layers):
        for module, out in (("q_proj", hidden), ("v_proj", kv)):
            stem = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            found[f"{stem}.lora_A.default.weight"] = torch.randn((rank, hidden), generator=generator) * scale
            found[f"{stem}.lora_B.default.weight"] = torch.randn((out, rank), generator=generator) * scale
    return found


def write(tmp_path, tensors, *, rename=lambda name: name, rank=8, alpha=16, change=lambda name, entry: entry):
    lab = tmp_path / "step-12.safetensors"
    lab.write_bytes(peft_format.write_safetensors(
        {"adapter." + name: ("F32", tuple(t.shape), t.numpy().tobytes()) for name, t in tensors.items()}, {"manifest": "{}"}))
    export = tmp_path / "files"
    export.mkdir()
    converted = {rename(peft_format.exported_name(name)): ("F16", tuple(t.shape), peft_format.float32_to_float16(t.numpy().tobytes()))
                 for name, t in tensors.items()}
    converted = {name: change(name, entry) for name, entry in converted.items()}
    (export / "adapter_model.safetensors").write_bytes(peft_format.write_safetensors(converted, peft_format.METADATA))
    config = peft_format.adapter_config(base_repository=MISTRAL, model_type="mistral", rank=rank, alpha=alpha,
                                        dropout=0.0, target_modules=["q_proj", "v_proj"])
    (export / "adapter_config.json").write_bytes(peft_format.config_bytes(config))
    return export, lab


def test_the_names_written_are_the_names_peft_itself_saves(tmp_path):
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open

    base = roundtrip._model_for({k: v for k, v in lab_tensors().items()})
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    in_memory = [name for name, _ in model.named_parameters() if ".lora_" in name]
    assert sorted(in_memory) == sorted(lab_tensors())  # the lab trains under PEFT's in-memory names
    model.save_pretrained(tmp_path / "peft")
    with safe_open(str(tmp_path / "peft" / "adapter_model.safetensors"), "pt") as stream:
        saved, metadata = set(stream.keys()), stream.metadata()
    assert saved == {peft_format.exported_name(name) for name in in_memory}
    assert metadata == peft_format.METADATA


def test_the_exported_adapter_loaded_with_peft_gives_the_lab_s_logits(tmp_path):
    export, lab = write(tmp_path, lab_tensors())
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is True, result
    assert (result["missing"], result["left_over"]) == ([], [])
    assert result["file_dtypes"] == ["torch.float16"]
    assert result["peft_read"] == dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                       base_model_name_or_path=MISTRAL)
    assert result["top_token_agreement"] == "36 of 36"
    assert result["max_abs"] <= result["allowed"] == roundtrip.TOLERANCE["share_of_adapter_effect"] * result["adapter_effect"]
    print("measured", result["max_abs"], result["mean_abs"], result["adapter_effect"])


def test_a_small_adapter_s_round_trip_holds_too(tmp_path):
    export, lab = write(tmp_path, lab_tensors(scale=0.01))
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is True, result
    assert 0 < result["adapter_effect"] < 0.1


@pytest.mark.parametrize("rename", [
    lambda name: name.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight"),
    lambda name: name.replace("layers.0.", "layers.9.") if "layers.0." in name else name,
    lambda name: name.replace("base_model.model.", ""),
])
def test_a_deliberately_wrong_name_fails_the_round_trip(tmp_path, rename):
    export, lab = write(tmp_path, lab_tensors(), rename=rename)
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is False


def test_swapping_two_layers_tensors_fails_the_round_trip(tmp_path):
    tensors = lab_tensors()
    swap = {"layers.0.": "layers.1.", "layers.1.": "layers.0."}
    export, lab = write(tmp_path, tensors, rename=lambda name: next(
        (name.replace(old, new) for old, new in swap.items() if old in name), name))
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is False and result["max_abs"] > 100 * result["allowed"]


def test_the_script_runs_alone_with_no_network_and_no_lab_import(tmp_path):
    export, lab = write(tmp_path, lab_tensors())
    guard = tmp_path / "local_only"
    guard.mkdir()
    attempts = tmp_path / "attempts.txt"
    (guard / "sitecustomize.py").write_text(
        "import importlib.abc, sys\n"
        f"ATTEMPTS = {str(attempts)!r}\n"
        "def forbid(event, args):\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:\n"
        "        open(ATTEMPTS, 'a').write(event + '\\n')\n"
        "        raise RuntimeError(f'network attempted: {event}')\n"
        "class ForbidLab(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] == 'modellab':\n"
        "            raise RuntimeError('a standalone script imported modellab')\n"
        "sys.addaudithook(forbid)\nsys.meta_path.insert(0, ForbidLab())\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(guard), "HF_HOME": str(tmp_path / "empty_hub")}
    done = subprocess.run([sys.executable, str(EXAMPLE / "remote_run" / "roundtrip.py"), "--export", str(export),
                           "--lab", str(lab), "--alpha", "16"], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1])["holds"] is True
    # Even an attempt a library caught and carried on from would be written here.
    assert not attempts.exists()


@pytest.mark.parametrize("alpha, rank", [(8, 8), (32, 8), (8, 16)])
def test_a_config_that_misstates_alpha_or_rank_fails_the_round_trip(tmp_path, alpha, rank):
    """The reference is merged with the lab's own alpha and the rank of its own A, never with
    what the exported config says, so a misstated scale cannot hide in both sides."""
    export, lab = write(tmp_path, lab_tensors(), alpha=alpha, rank=rank)
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is False


def _transposed(entry):
    dtype, shape, data = entry
    matrix = torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(shape)
    return dtype, shape[::-1], matrix.T.contiguous().numpy().tobytes()


def _swap_a_and_b(tensors):
    def rename(name):
        return name.replace(".lora_A.", ".lora_X.").replace(".lora_B.", ".lora_A.").replace(".lora_X.", ".lora_B.")
    return rename


@pytest.mark.parametrize("fault", ["swap_a_and_b", "transposed_a", "scrambled_b"])
def test_a_wrongly_written_matrix_fails_the_round_trip(tmp_path, fault):
    """A and B swapped, A transposed, or B's numbers transposed under its own shape: each must
    fail, whether PEFT refuses to load it or loads it and gives other logits."""
    q_a = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    q_b = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    if fault == "swap_a_and_b":
        export, lab = write(tmp_path, lab_tensors(), rename=_swap_a_and_b(None))
    elif fault == "transposed_a":
        export, lab = write(tmp_path, lab_tensors(), change=lambda n, e: _transposed(e) if n == q_a else e)
    else:
        def scramble(name, entry):
            if name != q_b:
                return entry
            dtype, shape, data = _transposed(entry)
            return dtype, shape[::-1], data
        export, lab = write(tmp_path, lab_tensors(), change=scramble)
    result = roundtrip.run(export, lab, alpha=16)
    assert result["holds"] is False
