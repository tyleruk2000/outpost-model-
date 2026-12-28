"""The real benches Speed, size and quality shows as its recorded example (lab-4gh.9, phase 6).

`web/src/features/edge/edgeEvidence.json` is written by `scripts/record_edge_evidence.py`
through a running lab's own routes; nothing here remakes it (that takes a trained Small
GPT and minutes of benching). These tests check that the file says what it was made from
and under what load, that it was made with the lab's own bench settings, and that it names
no folder on the machine that made it.
"""

import importlib.util
import json
import re
from datetime import date
from pathlib import Path

import pytest

from modellab.edge import bench, variants
from modellab.model.gpt import PRESETS

REPO = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = REPO / "web" / "src" / "features" / "edge" / "edgeEvidence.json"
TEXT = EVIDENCE_PATH.read_text()
EVIDENCE = json.loads(TEXT)


def _writer():
    spec = importlib.util.spec_from_file_location("record_edge_evidence", REPO / "scripts" / "record_edge_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(value):
    return isinstance(value, list) and len(value) == 3 and all(isinstance(n, (int, float)) and n >= 0 for n in value)


def test_the_evidence_names_no_folder_on_the_machine_that_made_it():
    for marker in ("/Users/", "/private/", "/home/", "/var/folders/", "/tmp/"):
        assert marker not in TEXT, marker


def test_the_writer_refuses_to_write_a_machine_path():
    writer = _writer()
    with pytest.raises(SystemExit, match="names a folder"):
        writer.check_no_paths({"benches": [{"note": "saved in /Users/someone/data"}]})
    writer.check_no_paths({"benches": [{"file": "f32.safetensors"}]})


def test_the_writer_refuses_the_owners_ports(monkeypatch):
    writer = _writer()
    for port in ("8321", "8399"):
        monkeypatch.setattr("sys.argv", ["record_edge_evidence.py", "--lab", f"http://127.0.0.1:{port}"])
        with pytest.raises(SystemExit, match="owner's lab"):
            writer.main()


def test_it_says_when_where_and_under_what_load_it_was_recorded():
    assert EVIDENCE["version"] == 1
    recorded_on = date.fromisoformat(EVIDENCE["recorded_on"])
    machine = EVIDENCE["machine"]
    assert machine["label"] and machine["platform"] and machine["machine"] and machine["python"] and machine["torch"]
    assert EVIDENCE["benches"], "no bench recorded"
    for entry in EVIDENCE["benches"]:
        assert _load(entry["load_before"]) and _load(entry["load_after"])
        record = entry["bench"]
        assert date.fromisoformat(record["made_at"][:10]) == recorded_on
        assert _load(record["conditions"]["load_before"]) and _load(record["conditions"]["load_after"])
        assert record["conditions"]["torch"] == machine["torch"] and record["conditions"]["python"] == machine["python"]
        for variant in record["variants"]:
            for repetition in (variant.get("timing") or {}).get("repetitions") or []:
                assert _load(repetition["load_before"]) and _load(repetition["load_after"])


def test_it_was_made_with_the_labs_own_settings_from_its_own_trained_runs():
    runs = {row["run_id"]: row for row in EVIDENCE["training"]}
    assert {row["preset"] for row in runs.values()} == {"tiny", "small"}
    for row in runs.values():
        shape = {key: row["config"][key] for key in PRESETS[row["preset"]]}
        assert shape == PRESETS[row["preset"]]
        assert row["last_evaluation"]["step"] == row["config"]["steps"]
    by_preset = {row["preset"]: row["run_id"] for row in runs.values()}
    cpu = next(entry for entry in EVIDENCE["benches"] if entry["device"] == "cpu")
    assert [run["run_id"] for run in cpu["bench"]["runs"]] == [by_preset["small"], by_preset["tiny"]]
    for entry in EVIDENCE["benches"]:
        settings = entry["bench"]["settings"]
        assert entry["request"]["threads"] == settings["threads"] == 1 and settings["device"] == entry["device"]
        assert settings["repetitions"] == bench.REPETITIONS and settings["warm_replies"] == bench.WARM_REPLIES
        assert settings["max_new_tokens"] == bench.MAX_NEW_TOKENS and settings["temperature"] == 0
        assert [variant["id"] for variant in entry["bench"]["variants"]] == [variant.id for variant in variants.VARIANTS]
        assert entry["bench"]["runs"][0]["run_id"] in EVIDENCE["vocab"]


def test_the_ollama_reference_if_present_is_labelled_and_local():
    reference = EVIDENCE["ollama"]
    if reference is None:
        pytest.skip("No Ollama reference was recorded with this evidence.")
    assert _load(reference["load_before"]) and _load(reference["load_after"])
    assert reference["reply"]["model"] == reference["request"]["model"]
    assert re.fullmatch(r"[a-z0-9.\-]+:[a-z0-9.\-]+", reference["request"]["model"])
