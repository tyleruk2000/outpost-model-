"""Which adapters could run on Workers AI, checked against the dated rules record
(lab-4gh.10, phase 1). Today the answer for everything the lab trains is no, and the
base is the reason."""
import socket

import pytest

from modellab.remote_run import eligibility, lab_adapters, rules
from modellab.remote_run.eligibility import AdapterFacts


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


RULES = rules.load()


def _check(result, check_id):
    return next(check for check in result["checks"] if check["id"] == check_id)


def test_the_chat_lesson_adapter_has_a_fitting_shape_but_the_wrong_base():
    result = eligibility.assess(lab_adapters.QWEN_RECIPE, RULES)
    assert result["verdict"] == "cannot_run"
    assert result["reason"] == "wrong_base"
    assert result["checks"][0]["id"] == "base" and result["checks"][0]["outcome"] == "fail"
    assert _check(result, "rank")["outcome"] == "pass"
    assert _check(result, "rank")["value"] == "8"
    size = _check(result, "size")
    assert size["outcome"] == "pass"
    # 28 layers x 8 x ((1024 + 2048) + (1024 + 1024)) numbers, 4 bytes each.
    assert lab_adapters.QWEN_RECIPE.tensor_bytes == 1_146_880 * 4
    assert "4,587,520 bytes" in size["value"]
    assert _check(result, "number_type")["outcome"] == "not_stated"
    assert not any(check["id"] == "model_type" for check in result["checks"])


def test_a_mistral_adapter_of_the_planned_shape_meets_every_stated_rule():
    result = eligibility.assess(lab_adapters.MISTRAL_PATH, RULES)
    assert result["verdict"] == "can_export"
    assert result["reason"] is None
    base = _check(result, "base")
    assert base["outcome"] == "pass"
    assert "@cf/mistral/mistral-7b-instruct-v0.2-lora" in base["value"]
    assert _check(result, "model_type")["outcome"] == "pass"
    assert _check(result, "model_type")["value"] == "mistral"
    # 32 layers x 8 x ((4096 + 4096) + (4096 + 1024)) numbers, 2 bytes each in float16.
    assert lab_adapters.MISTRAL_PATH.tensor_bytes == 3_407_872 * 2


@pytest.mark.parametrize("change, failing", [
    (dict(rank=(33,)), "rank"),
    (dict(rank=(1, 64)), "rank"),
    (dict(tensor_bytes=300_000_000), "size"),
    (dict(base_repository="someone/another-model", base="Another model"), "base"),
    (dict(base_repository=None, base="The lab's own GPT"), "base"),
])
def test_each_stated_rule_refuses_with_its_own_reason(change, failing):
    facts = AdapterFacts(**{**lab_adapters.MISTRAL_PATH.__dict__, **change})
    result = eligibility.assess(facts, RULES)
    assert result["verdict"] == "cannot_run"
    assert _check(result, failing)["outcome"] == "fail"
    assert result["reason"] == {"rank": "rank_too_large", "size": "file_too_large", "base": "wrong_base"}[failing]


def test_a_size_that_is_not_worked_out_is_said_to_be_so_not_passed():
    result = eligibility.assess(lab_adapters.MODEL_TREE_RECIPE, RULES)
    assert _check(result, "size")["outcome"] == "not_worked_out"
    assert result["verdict"] == "cannot_run"


def test_every_check_names_the_rule_it_was_checked_against_and_its_quoted_source():
    result = eligibility.assess(lab_adapters.MISTRAL_PATH, RULES)
    for check in result["checks"]:
        assert check["rule"].strip()
        assert check["facts"], check["id"]
        for fact in check["facts"]:
            RULES.fact(fact)


def test_of_what_the_lab_trains_only_the_mistral_adapter_can_run_there():
    kinds = lab_adapters.lab_kinds()
    assert {kind["id"] for kind in kinds} == {"chat_lesson", "own_qwen", "gpt2", "model_tree", "mistral"}
    for kind in kinds:
        expected = "can_export" if kind["id"] == "mistral" else "cannot_run"
        assert eligibility.assess(kind["facts"], RULES)["verdict"] == expected, kind["id"]


def test_the_model_tree_recipe_matches_the_model_tree_code():
    from modellab.model import lora
    from modellab.model_tree import build
    assert lab_adapters.MODEL_TREE_RANKS == build.RANKS
    assert lab_adapters.MODEL_TREE_LAYERS == lora.ADAPTED_LAYERS


@pytest.mark.parametrize("change", [dict(rank=(32,)), dict(rank=(1, 32)), dict(tensor_bytes=299_999_999)])
def test_a_value_at_the_edge_of_each_rule_still_meets_it(change):
    facts = AdapterFacts(**{**lab_adapters.MISTRAL_PATH.__dict__, **change})
    result = eligibility.assess(facts, RULES)
    assert result["verdict"] == "can_export"
    assert all(check["outcome"] in ("pass", "not_stated") for check in result["checks"])
