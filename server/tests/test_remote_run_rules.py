"""The dated record of Cloudflare's rules for adapters on Workers AI (lab-4gh.10, phase 1).

The record was read once from Cloudflare's pages on 26 December 2026; the lab and these
tests read only the file. Each value the code uses must be held by the quotation it
names, so a value cannot drift from what was read.
"""
from datetime import date
import json
import socket

import pytest

from modellab.remote_run import rules


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    """Any attempt to connect out fails the test rather than passing silently."""
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def test_every_fact_is_quoted_from_a_recorded_cloudflare_page_on_the_read_date():
    record = json.loads(rules.RULES_PATH.read_text(encoding="utf-8"))
    assert record["read"] == "2026-12-26"
    assert date.fromisoformat(record["due"]) > date.fromisoformat(record["read"])
    pages = record["pages"]
    assert pages and all(page["address"].startswith("https://developers.cloudflare.com/") for page in pages.values())
    ids = [fact["id"] for fact in record["facts"]]
    assert len(ids) == len(set(ids))
    for fact in record["facts"]:
        assert fact["page"] in pages, fact["id"]
        assert isinstance(fact["quote"], str) and fact["quote"].strip(), fact["id"]


def test_each_value_the_code_uses_is_held_by_the_quotations_it_names():
    loaded = rules.load()
    for name, value in loaded.record["values"].items():
        quotes = " ".join(loaded.fact(fact)["quote"] for fact in value["facts"])
        for part in value["contains"]:
            assert part in quotes, (name, part)
    assert loaded.max_rank == 32
    assert loaded.max_file_bytes_exclusive == 300_000_000
    assert loaded.file_names == ("adapter_config.json", "adapter_model.safetensors")
    assert loaded.model_types == ("mistral", "gemma", "llama")
    assert loaded.max_adapters == 100


def test_the_accepted_bases_are_exactly_the_model_pages_that_show_the_lora_row():
    loaded = rules.load()
    survey = loaded.record["catalogue_survey"]
    pages = {loaded.record["pages"][loaded.fact(base["facts"][0])["page"]]["address"] for base in loaded.accepted_bases}
    assert pages == set(survey["pages_with_lora_row"])
    for base in loaded.accepted_bases:
        assert any(loaded.fact(fact)["quote"] == "| LoRA | Yes |" for fact in base["facts"]), base["model_id"]
        assert any(base["model_id"] in loaded.fact(fact)["quote"] for fact in base["facts"]), base["model_id"]
    mistral = loaded.accepted("mistralai/Mistral-7B-Instruct-v0.2")
    assert mistral["model_id"] == "@cf/mistral/mistral-7b-instruct-v0.2-lora"
    assert "`mistralai/Mistral-7B-Instruct-v0.2`" in loaded.fact("autotrain_bases")["quote"]
    assert loaded.accepted("Qwen/Qwen3-0.6B") is None
    assert loaded.accepted(None) is None


def test_what_could_not_be_read_is_recorded_as_not_checked_not_filled_in():
    ids = {item["id"] for item in rules.load().record["not_checked"]}
    assert {"tensor_names_and_type", "upstream_revision", "adapter_billing"} <= ids
    for item in rules.load().record["not_checked"]:
        assert item["what"].strip() and item["why"].strip()


def test_the_record_is_due_for_a_fresh_check_after_its_due_date():
    loaded = rules.load()
    assert loaded.summary(date(2026, 12, 27))["overdue"] is False
    assert loaded.summary(date(2027, 3, 26))["overdue"] is False
    assert loaded.summary(date(2027, 3, 27))["overdue"] is True


def test_a_record_whose_value_is_not_in_its_quotation_is_refused(tmp_path):
    record = json.loads(rules.RULES_PATH.read_text(encoding="utf-8"))
    record["values"]["max_rank"]["value"] = 64
    record["values"]["max_rank"]["contains"] = ["64"]
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="max_rank"):
        rules.load(path)


def test_a_record_naming_an_unknown_fact_is_refused(tmp_path):
    record = json.loads(rules.RULES_PATH.read_text(encoding="utf-8"))
    record["values"]["max_adapters"]["facts"] = ["no_such_fact"]
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        rules.load(path)


@pytest.mark.parametrize("name, value", [
    ("max_rank", 64), ("max_rank", True), ("max_file_bytes_exclusive", 400_000_000),
    ("max_file_bytes_exclusive", 314_572_800), ("file_names", ["a.json", "b.safetensors"]),
    ("model_types", ["mistral", "gemma", "llama", "qwen"]), ("model_types", ["mistral"]),
    ("max_adapters", 1000), ("free_neurons_per_day", 100_000), ("usd_per_1000_neurons", "0.5"),
    ("api_base", "https://example.com/"),
])
def test_a_value_edited_by_hand_without_its_quotation_is_refused(tmp_path, name, value):
    """Only the value changed: its quotation still says what was read, so the record is refused."""
    record = json.loads(rules.RULES_PATH.read_text(encoding="utf-8"))
    record["values"][name]["value"] = value
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        rules.load(path)


@pytest.mark.parametrize("field, value", [
    ("upstream", "Qwen/Qwen3-0.6B"), ("model_id", "@cf/qwen/qwen3-0.6b"), ("model_type", "llama"),
])
def test_an_accepted_base_edited_by_hand_without_its_quotation_is_refused(tmp_path, field, value):
    """Editing the Mistral entry alone (say, to name the lab's Qwen as its upstream) is refused."""
    record = json.loads(rules.RULES_PATH.read_text(encoding="utf-8"))
    record["accepted_bases"][0][field] = value
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="mistral|qwen3"):
        rules.load(path)
