"""continue_confirmation reports exactly the kinds whose Continue start() refuses unconfirmed."""
from types import SimpleNamespace

import pytest

from modellab.fine_tuning import gpt2_training
from modellab.training import minilm_input
from modellab.training.continue_confirmation import continue_confirmation


@pytest.mark.parametrize("private", [True, False])
def test_minilm_and_gpt2_follow_their_recorded_privacy(monkeypatch, private):
    monkeypatch.setattr(minilm_input, "recorded_evidence", lambda config: (None, SimpleNamespace(private=private)))
    monkeypatch.setattr(gpt2_training, "recorded_inputs", lambda config: SimpleNamespace(effective_private=private))
    minilm = continue_confirmation("minilm", {})
    gpt2 = continue_confirmation("gpt2_lora", {})
    assert (minilm is not None, gpt2 is not None) == (private, private)
    if private:
        assert minilm["code"] == "minilm_private"


def test_a_plain_run_and_an_unreadable_record_need_none():
    assert continue_confirmation("gpt", {"trained_on": {"dataset_private": True}}) is None
    assert continue_confirmation("minilm", {"not": "a record"}) is None
