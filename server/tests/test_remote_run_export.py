"""Export an adapter as the two files Workers AI's recorded rules ask for, checked before and
after writing (lab-4gh.10, phase 2). Fixtures only: nothing the lab trains today has an
accepted base, so a Mistral-named adapter of tiny shapes stands in."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import struct
import subprocess

import pytest
import torch

from modellab.remote_run import export, peft_format, roundtrip, rules
from prerequisites import OPTIONAL_RUNTIME, needs_optional_runtime


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    """Any attempt to connect out fails the test rather than passing silently."""
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


RULES = rules.load()
MISTRAL = "mistralai/Mistral-7B-Instruct-v0.2"
NOW = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)


def lab_tensors(layers=2, hidden=64, kv=32, rank=8, seed=0, scale=0.05):
    """Float32 tensors named as the lab's trainers save them, Mistral's attention shapes in small."""
    generator = torch.Generator().manual_seed(seed)
    found = {}
    for layer in range(layers):
        for module, out in (("q_proj", hidden), ("v_proj", kv)):
            stem = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            a = torch.randn((rank, hidden), generator=generator) * scale
            b = torch.randn((out, rank), generator=generator) * scale
            found[f"{stem}.lora_A.default.weight"] = ("F32", (rank, hidden), a.numpy().tobytes())
            found[f"{stem}.lora_B.default.weight"] = ("F32", (out, rank), b.numpy().tobytes())
    return found


def adapter(**changes):
    made = export.LabAdapter(source=dict(kind="fixture", id="f" * 12, step=12, sha256="0" * 64),
                             base="Mistral 7B Instruct v0.2", base_repository=MISTRAL, rank=8, alpha=16,
                             dropout=0.0, target_modules=("q_proj", "v_proj"), tensors=lab_tensors())
    return replace(made, **changes)


def exports_folder(data_dir):
    return data_dir / "remote-run" / "exports"


# ------------------------------------------------------------------ the format


def test_names_are_mapped_exactly_as_peft_saves_them():
    assert peft_format.exported_name("base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight") \
        == "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
    assert peft_format.exported_name("base_model.model.model.layers.27.self_attn.v_proj.lora_B.default.weight") \
        == "base_model.model.model.layers.27.self_attn.v_proj.lora_B.weight"
    for wrong in ("adapter.base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
                  "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                  "base_model.model.model.layers.0.self_attn.q_proj.lora_C.default.weight"):
        with pytest.raises(ValueError):
            peft_format.exported_name(wrong)


def test_float16_values_equal_the_rounded_float32_ones():
    values = torch.tensor([0.0, -0.0, 1.0, 1 / 3, 1e-3, -2.5e-6, 3e-8, 65504.0, -65504.0, 1.0009765625, 1.00048828125],
                          dtype=torch.float32)
    values = torch.cat([values, torch.randn(10_000, generator=torch.Generator().manual_seed(1))])
    mine = peft_format.float32_to_float16(values.numpy().tobytes())
    assert mine == values.to(torch.float16).numpy().tobytes()


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 65520.0, -1e6])
def test_a_value_float16_cannot_hold_is_refused(value):
    with pytest.raises(ValueError):
        peft_format.float32_to_float16(struct.pack("<2f", 1.0, value))


def test_the_written_file_reads_back_whole_with_a_padded_header():
    tensors = {"b": ("F16", (2, 3), bytes(12)), "a": ("F16", (1,), b"\x00\x3c")}
    raw = peft_format.write_safetensors(tensors, peft_format.METADATA)
    size = int.from_bytes(raw[:8], "little")
    assert size % 8 == 0
    header = json.loads(raw[8:8 + size])
    assert header["__metadata__"] == {"format": "pt"}
    assert header["a"]["data_offsets"] == [0, 2] and header["b"]["data_offsets"] == [2, 14]
    assert peft_format.read_safetensors(raw) == (tensors, {"format": "pt"})


def _file(header: dict, payload: bytes) -> bytes:
    text = json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + payload


@pytest.mark.parametrize("raw", [
    b"\x00" * 4,
    (10**9).to_bytes(8, "little") + b"{}",
    _file({"a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}, b"\x00\x00\x00\x00"),
    _file({"a": {"dtype": "F16", "shape": [1], "data_offsets": [2, 4]}}, b"\x00\x00\x00\x00"),
    _file({"a": {"dtype": "F16", "shape": [2], "data_offsets": [0, 2]}}, b"\x00\x00"),
    _file({"a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
           "b": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}, b"\x00\x00"),
    _file({"a": {"dtype": "Q4", "shape": [1], "data_offsets": [0, 1]}}, b"\x00"),
    b"\x1d\x00\x00\x00\x00\x00\x00\x00" + b'{"a": 1, "a": 2, "b": 3333}' + b"  ",
])
def test_a_damaged_safetensors_file_is_refused(raw):
    with pytest.raises(ValueError):
        peft_format.read_safetensors(raw)


def test_the_header_is_bounded():
    header = {f"t{i}": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]} for i in range(6000)}
    with pytest.raises(ValueError, match="header length"):
        peft_format.read_safetensors(_file(header, b""))


def test_a_lab_save_gives_its_adapter_tensors_and_leaves_the_optimiser_state():
    tensors = {"adapter." + name: value for name, value in lab_tensors(layers=1).items()}
    tensors["adam.exp_avg.x"] = ("F32", (2,), bytes(8))
    tensors["rng.cpu"] = ("U8", (4,), bytes(4))
    found = export.read_lab_save(peft_format.write_safetensors(tensors, {"manifest": "{}"}))
    assert set(found) == set(lab_tensors(layers=1))
    tensors["adapter.base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"] = ("F16", (8, 64), bytes(1024))
    with pytest.raises(ValueError, match="not F32"):
        export.read_lab_save(peft_format.write_safetensors(tensors))


def test_the_config_holds_the_fields_the_recorded_rules_and_peft_read():
    config = peft_format.adapter_config(base_repository=MISTRAL, model_type="mistral", rank=8, alpha=16,
                                        dropout=0.0, target_modules=["v_proj", "q_proj"])
    assert config == {"base_model_name_or_path": MISTRAL, "bias": "none", "lora_alpha": 16, "lora_dropout": 0.0,
                      "model_type": "mistral", "peft_type": "LORA", "r": 8, "target_modules": ["q_proj", "v_proj"],
                      "task_type": "CAUSAL_LM"}
    assert json.loads(peft_format.config_bytes(config)) == config


# ------------------------------------------------------------------ the export


def test_an_eligible_adapter_is_written_as_exactly_the_two_recorded_files(tmp_path):
    report = export.export(tmp_path, adapter(), RULES, now=NOW, new_id="a" * 32)
    folder = exports_folder(tmp_path) / ("a" * 32)
    assert sorted(path.name for path in (folder / "files").iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert sorted(path.name for path in folder.iterdir()) == ["export.json", "files"]
    assert list(exports_folder(tmp_path).iterdir()) == [folder]
    assert report["folder"] == f"remote-run/exports/{'a' * 32}/files"
    assert report["base"] == dict(name="Mistral 7B Instruct v0.2", repository=MISTRAL,
                                  model_id="@cf/mistral/mistral-7b-instruct-v0.2-lora", model_type="mistral")
    config = json.loads((folder / "files" / "adapter_config.json").read_bytes())
    assert config["model_type"] == "mistral" and config["r"] == 8 and config["base_model_name_or_path"] == MISTRAL
    tensors, metadata = peft_format.read_safetensors((folder / "files" / "adapter_model.safetensors").read_bytes())
    assert metadata == {"format": "pt"}
    assert sorted(tensors) == sorted(peft_format.exported_name(name) for name in lab_tensors())
    assert {dtype for dtype, _, _ in tensors.values()} == {"F16"}
    for name, (_, shape, data) in lab_tensors().items():
        assert tensors[peft_format.exported_name(name)] == ("F16", shape, peft_format.float32_to_float16(data))
    assert json.loads((folder / "export.json").read_bytes()) == report
    outcomes = {check["id"]: check["outcome"] for check in report["checks_before"] + report["checks_after"]}
    assert outcomes == {"base": "pass", "model_type": "pass", "rank": "pass", "tensors": "pass", "values": "pass",
                        "size": "pass", "file_names": "pass", "number_type": "not_stated", "tensor_names": "not_stated",
                        "room": "pass", "written_names": "pass", "written_size": "pass", "written_tensors": "pass",
                        "written_config": "pass", "round_trip": "pass"}
    assert report["sent_anywhere"] is False
    assert report["format"]["unverified"] == peft_format.UNVERIFIED
    assert [item["name"] for item in report["files"]] == ["adapter_config.json", "adapter_model.safetensors"]


def test_the_report_labels_the_unverified_choices_in_one_place():
    checks = {check["id"]: check for check in export.plan_files(adapter(), RULES)[3]}
    for check_id in ("number_type", "tensor_names"):
        assert checks[check_id]["outcome"] == "not_stated"
        assert checks[check_id]["detail"] == peft_format.UNVERIFIED
        assert checks[check_id]["facts"] == ["lora_file_types"]
    assert "not verified against Cloudflare" in peft_format.UNVERIFIED


def test_the_round_trip_is_within_the_worked_out_float16_bound_and_says_what_it_does_not_show(tmp_path):
    trip = export.export(tmp_path, adapter(), RULES, now=NOW)["round_trip"]
    assert trip["holds"] is True and trip["layers_compared"] == 4 and trip["failing"] == []
    # Measured on this fixture: the float16 rounding changes each layer's change by well under a
    # thousandth of its size, and never more than the bound allows.
    assert 0 < trip["largest_difference"] <= trip["largest_bound"]
    assert trip["largest_difference"] < 1e-3 * trip["largest_change"]
    assert "not a model's logits" in trip["not_shown"]


def test_the_round_trip_fails_when_the_exported_numbers_are_not_the_lab_s():
    lab = {peft_format.exported_name(name): value for name, value in lab_tensors().items()}
    wrong = {name: ("F16", shape, peft_format.float32_to_float16(data)) for name, (_, shape, data) in lab.items()}
    name = "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight"
    swapped = "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight"
    wrong[name], wrong[swapped] = wrong[swapped], wrong[name]
    trip = roundtrip.compare(lab, wrong, scale=2.0)
    assert trip["holds"] is False
    assert {(layer["layer"], layer["module"]) for layer in trip["failing"]} == {(0, "v_proj"), (1, "v_proj")}


def _exported(lab):
    return {name: ("F16", shape, peft_format.float32_to_float16(data)) for name, (_, shape, data) in lab.items()}


def _transposed(entry):
    dtype, shape, data = entry
    matrix = torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(shape)
    return dtype, shape[::-1], matrix.T.contiguous().numpy().tobytes()


def _scrambled(entry):
    """The numbers transposed but the recorded shape kept, as a writer that forgot to transpose back."""
    dtype, shape, data = _transposed(entry)
    return dtype, shape[::-1], data


STEM = "base_model.model.model.layers.0.self_attn.q_proj"


@pytest.mark.parametrize("fault", ["swap_a_and_b", "transposed_a", "transposed_b", "scrambled_a", "missing_b"])
def test_the_round_trip_fails_rather_than_breaks_for_a_wrongly_written_layer(fault):
    """Each fault a writer could make on one layer, on a square layer (q_proj: inputs equal
    outputs) where shapes alone could hide a swap. The round trip must say it does not hold,
    for that layer, and not raise."""
    lab = {peft_format.exported_name(name): value for name, value in lab_tensors().items()}
    wrong = _exported(lab)
    a, b = f"{STEM}.lora_A.weight", f"{STEM}.lora_B.weight"
    if fault == "swap_a_and_b":
        wrong[a], wrong[b] = wrong[b], wrong[a]
    elif fault == "transposed_a":
        wrong[a] = _transposed(wrong[a])
    elif fault == "transposed_b":
        wrong[b] = _transposed(wrong[b])
    elif fault == "scrambled_a":
        wrong[a] = _scrambled(wrong[a])
    else:
        del wrong[b]
    trip = roundtrip.compare(lab, wrong, scale=2.0)
    assert trip["holds"] is False
    assert {(layer["layer"], layer["module"]) for layer in trip["failing"]} == {(0, "q_proj")}
    json.dumps(trip, allow_nan=False)


def test_the_round_trip_fails_when_the_exported_scale_is_not_the_lab_s():
    """The exported side is applied with alpha / r as the written config says, the lab's side
    with the lab's own recipe, so a config that misstates alpha or r fails."""
    lab = {peft_format.exported_name(name): value for name, value in lab_tensors().items()}
    assert roundtrip.compare(lab, _exported(lab), scale=2.0, exported_scale=2.0)["holds"] is True
    assert roundtrip.compare(lab, _exported(lab), scale=2.0, exported_scale=4.0)["holds"] is False
    # alpha and r written the wrong way round (8 / 16 for 16 / 8). A scale wrong by a share
    # near float16's own rounding (2^-11) is within the bound and is not caught.
    assert roundtrip.compare(lab, _exported(lab), scale=2.0, exported_scale=0.5)["holds"] is False


def test_an_export_whose_config_misstates_alpha_is_refused(tmp_path, monkeypatch):
    """The config is written as planned (so the read-back check of the config passes), but the
    plan itself states a different alpha from the lab's: only the round trip can catch that."""
    real = peft_format.adapter_config
    monkeypatch.setattr(peft_format, "adapter_config", lambda **fields: {**real(**fields), "lora_alpha": fields["rank"]})
    with pytest.raises(export.ExportRefused) as refused:
        export.export(tmp_path, adapter(), RULES, now=NOW)
    assert {check["id"] for check in refused.value.checks if check["outcome"] == "fail"} == {"round_trip"}
    assert list(exports_folder(tmp_path).iterdir()) == []


@pytest.mark.parametrize("change, failing", [
    (dict(base="Qwen3-0.6B", base_repository="Qwen/Qwen3-0.6B"), {"base", "model_type"}),
    (dict(rank=33, tensors=lab_tensors(rank=33)), {"rank"}),
    (dict(target_modules=("q_proj", "k_proj", "v_proj")), {"tensors"}),
    (dict(tensors={k: v for k, v in lab_tensors().items() if "v_proj.lora_B" not in k}), {"tensors"}),
    (dict(tensors={**lab_tensors(), "base_model.model.lm_head.weight": ("F32", (1,), bytes(4))}), {"tensors"}),
    (dict(rank=4), {"tensors"}),
    (dict(tensors={k: ("F32", v[1], struct.pack(f"<{len(v[2]) // 4}f", *([1e6] * (len(v[2]) // 4))))
                   for k, v in lab_tensors().items()}), {"values"}),
])
def test_an_adapter_that_fails_a_rule_is_refused_and_nothing_is_written(tmp_path, change, failing):
    with pytest.raises(export.ExportRefused) as refused:
        export.export(tmp_path, adapter(**change), RULES, now=NOW)
    assert {check["id"] for check in refused.value.checks if check["outcome"] == "fail"} == failing
    assert not exports_folder(tmp_path).exists() or list(exports_folder(tmp_path).iterdir()) == []


def test_a_file_at_the_recorded_size_limit_is_refused(tmp_path, monkeypatch):
    small = replace(RULES, record={**RULES.record, "values": {**RULES.record["values"],
                    "max_file_bytes_exclusive": {**RULES.record["values"]["max_file_bytes_exclusive"], "value": 1000}}})
    with pytest.raises(export.ExportRefused) as refused:
        export.export(tmp_path, adapter(), small, now=NOW)
    assert [check["id"] for check in refused.value.checks if check["outcome"] == "fail"] == ["size"]


def test_the_exports_folder_is_bounded_in_count_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "MAX_EXPORTS", 2)
    export.export(tmp_path, adapter(), RULES, now=NOW)
    export.export(tmp_path, adapter(), RULES, now=NOW)
    with pytest.raises(export.ExportRefused) as refused:
        export.export(tmp_path, adapter(), RULES, now=NOW)
    assert [check["id"] for check in refused.value.checks if check["outcome"] == "fail"] == ["room"]
    monkeypatch.setattr(export, "MAX_EXPORTS", 20)
    monkeypatch.setattr(export, "MAX_EXPORT_BYTES", export.usage(tmp_path)["bytes"] + 100)
    with pytest.raises(export.ExportRefused):
        export.export(tmp_path, adapter(), RULES, now=NOW)
    assert export.usage(tmp_path)["count"] == 2


def test_an_export_never_replaces_another(tmp_path):
    export.export(tmp_path, adapter(), RULES, now=NOW, new_id="b" * 32)
    before = (exports_folder(tmp_path) / ("b" * 32) / "export.json").read_bytes()
    with pytest.raises(Exception, match="already exists"):
        export.export(tmp_path, adapter(alpha=32), RULES, now=NOW, new_id="b" * 32)
    assert (exports_folder(tmp_path) / ("b" * 32) / "export.json").read_bytes() == before
    assert [p.name for p in exports_folder(tmp_path).iterdir()] == ["b" * 32]


def test_a_crash_while_writing_leaves_nothing_half_made(tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise OSError("disk went away")
    monkeypatch.setattr(export, "_after", crash)
    with pytest.raises(OSError):
        export.export(tmp_path, adapter(), RULES, now=NOW)
    assert list(exports_folder(tmp_path).iterdir()) == []
    assert export.list_exports(tmp_path) == []


def test_a_hidden_folder_a_killed_export_left_is_never_listed_and_goes_at_the_next_export(tmp_path):
    left = exports_folder(tmp_path) / (".staging-" + "c" * 32)
    (left / "files").mkdir(parents=True)
    (left / "files" / "adapter_model.safetensors").write_bytes(b"half")
    assert export.list_exports(tmp_path) == []
    assert export.usage(tmp_path)["count"] == 0
    export.export(tmp_path, adapter(), RULES, now=NOW)
    assert not left.exists()


def test_written_files_that_differ_from_the_plan_are_refused_and_removed(tmp_path, monkeypatch):
    real = export.plan_files

    def planned_then_tampered(*args):
        files, config, converted, checks = real(*args)
        converted = dict(converted)
        name = sorted(converted)[0]
        dtype, shape, data = converted[name]
        converted[name] = (dtype, shape, bytes(len(data)))
        return files, config, converted, checks
    monkeypatch.setattr(export, "plan_files", planned_then_tampered)
    with pytest.raises(export.ExportRefused) as refused:
        export.export(tmp_path, adapter(), RULES, now=NOW)
    failed = {check["id"] for check in refused.value.checks if check["outcome"] == "fail"}
    assert failed == {"written_tensors", "round_trip"}
    assert list(exports_folder(tmp_path).iterdir()) == []


def test_exports_are_listed_newest_first_and_a_damaged_one_hides_no_other(tmp_path):
    export.export(tmp_path, adapter(), RULES, now=NOW, new_id="1" * 32)
    export.export(tmp_path, adapter(), RULES, now=NOW.replace(hour=13), new_id="2" * 32)
    damaged = exports_folder(tmp_path) / ("3" * 32)
    damaged.mkdir()
    (damaged / "export.json").write_text("{not json")
    assert [report["id"] for report in export.list_exports(tmp_path)] == ["2" * 32, "1" * 32]


def test_reading_an_export_says_whether_its_files_still_have_their_recorded_hashes(tmp_path):
    export.export(tmp_path, adapter(), RULES, now=NOW, new_id="d" * 32)
    assert export.read_export(tmp_path, "d" * 32)["intact"] is True
    model = exports_folder(tmp_path) / ("d" * 32) / "files" / "adapter_model.safetensors"
    raw = bytearray(model.read_bytes())
    raw[-1] ^= 1
    model.write_bytes(bytes(raw))
    found = export.read_export(tmp_path, "d" * 32)
    assert (found["intact"], found["changed"]) == (False, ["adapter_model.safetensors"])
    (model.parent / "notes.txt").write_text("x")
    assert export.read_export(tmp_path, "d" * 32)["extra"] == ["notes.txt"]
    with pytest.raises(Exception):
        export.read_export(tmp_path, "../" + "d" * 29)


def test_reading_an_export_whose_files_folder_has_gone_names_both_files_and_an_extra_beside_the_report(tmp_path):
    import shutil

    export.export(tmp_path, adapter(), RULES, now=NOW, new_id="e" * 32)
    folder = exports_folder(tmp_path) / ("e" * 32)
    (folder / "copy.txt").write_text("x")
    found = export.read_export(tmp_path, "e" * 32)
    assert (found["intact"], found["changed"], found["extra"]) == (False, [], ["copy.txt"])
    shutil.rmtree(folder / "files")
    found = export.read_export(tmp_path, "e" * 32)
    assert found["intact"] is False
    assert found["changed"] == ["adapter_config.json", "adapter_model.safetensors"]


def test_a_link_in_place_of_the_exports_folder_part_is_not_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    data = tmp_path / "data"
    (data / "remote-run").mkdir(parents=True)
    (data / "remote-run" / "exports").symlink_to(outside)
    with pytest.raises(OSError):
        export.export(data, adapter(), RULES, now=NOW)
    assert list(outside.iterdir()) == []


def test_only_one_export_is_written_at_a_time(tmp_path):
    with export.holding():
        with pytest.raises(Exception, match="Another export"):
            export.export(tmp_path, adapter(), RULES, now=NOW)


# ------------------------------------------------------------------ the whole-model round trip

ROUNDTRIP = Path(__file__).resolve().parents[2] / "examples" / "standard_tools" / "remote_run" / "roundtrip.py"


@needs_optional_runtime
def test_what_the_export_writes_loads_with_peft_onto_a_tiny_mistral_and_gives_the_lab_s_logits(tmp_path):
    """The server's whole export, then PEFT in the standard-tools runtime: the files the lab
    wrote, read by PEFT itself, against the lab's adapter merged by hand (no PEFT names)."""
    tensors = lab_tensors(scale=0.3)
    report = export.export(tmp_path, adapter(tensors=tensors), RULES, now=NOW)
    lab = tmp_path / "step-12.safetensors"
    lab.write_bytes(peft_format.write_safetensors({"adapter." + name: value for name, value in tensors.items()}))
    attempts = tmp_path / "attempts.txt"
    guard = tmp_path / "local_only"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import sys\n"
        f"ATTEMPTS = {str(attempts)!r}\n"
        "def forbid(event, args):\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:\n"
        "        open(ATTEMPTS, 'a').write(event + '\\n')\n"
        "        raise RuntimeError(f'network attempted: {event}')\n"
        "sys.addaudithook(forbid)\n", encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(guard), "HF_HOME": str(tmp_path / "empty_hub"),
           "HOME": str(tmp_path)}
    done = subprocess.run([str(OPTIONAL_RUNTIME), str(ROUNDTRIP), "--export", str(tmp_path / report["folder"]),
                           "--lab", str(lab), "--alpha", str(adapter().alpha)], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["holds"] is True and (result["missing"], result["left_over"]) == ([], [])
    assert result["file_dtypes"] == ["torch.float16"] and result["top_token_agreement"] == "36 of 36"
    assert result["max_abs"] <= result["allowed"]
    # Even an attempt a library caught and carried on from would be written here.
    assert not attempts.exists()
