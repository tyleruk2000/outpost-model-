"""The explicit thinking switch in the Ollama adapter, with a fake Ollama (no daemon)."""

import pytest

from modellab.errors import LabError
from modellab.knowledge.ollama import chat_payload
from test_knowledge_ollama import DIGEST, MODEL, OllamaReply, SHOW, frame, make_provider

QUESTION = [{"role": "user", "content": "What is 17 multiplied by 24?"}]
QWEN = {"capabilities": ["completion", "thinking"], "architecture": "qwen3", "digest": DIGEST}


def test_without_an_explicit_choice_the_payload_is_unchanged():
    # The knowledge-base lab's existing behaviour: thinking off for a thinking Qwen.
    assert chat_payload(MODEL, QUESTION, {}, QWEN)["think"] is False
    assert "think" not in chat_payload(MODEL, QUESTION, {}, {**QWEN, "capabilities": ["completion"]})


@pytest.mark.parametrize("think", [True, False])
def test_an_explicit_choice_is_sent_as_the_think_field(think):
    payload = chat_payload(MODEL, QUESTION, {}, QWEN, think=think)
    assert payload["think"] is think


def test_asking_a_model_without_the_thinking_capability_to_think_is_refused():
    with pytest.raises(LabError) as caught:
        chat_payload(MODEL, QUESTION, {}, {**QWEN, "capabilities": ["completion"]}, think=True)
    assert caught.value.code == "ollama_no_thinking"
    # Off is still sent, so the request says exactly what was asked for.
    assert chat_payload(MODEL, QUESTION, {}, {**QWEN, "capabilities": ["completion"]}, think=False)["think"] is False


def test_generate_sends_the_choice_and_reports_the_moment_the_chat_request_starts(monkeypatch):
    daemon = OllamaReply(chat=[frame(thinking="Seventeen times"), frame(content="408"),
                               frame(done=True, eval_count=9, prompt_eval_count=24, done_reason="stop")])
    started, pieces = [], []
    provider = make_provider(monkeypatch, daemon)
    result = provider.generate(MODEL, DIGEST, QUESTION, {"max_new_tokens": 2048}, think=True,
                               on_request=lambda: started.append(len(daemon.calls)), on_piece=pieces.append)
    assert daemon.payload["think"] is True
    # The callback runs after the metadata checks and before the chat request.
    assert started == [daemon.calls.index(("POST", "/api/chat"))]
    assert result["thinking"] == "Seventeen times" and result["output"] == "408"
    assert result["metrics"]["eval_count"] == 9
    assert pieces == [{"content": "", "thinking": "Seventeen times"}, {"content": "408", "thinking": ""}]


def test_generate_refuses_thinking_for_a_model_that_cannot_before_sending_text(monkeypatch):
    daemon = OllamaReply(show={**SHOW, "capabilities": ["completion"]})
    with pytest.raises(LabError) as caught:
        make_provider(monkeypatch, daemon).generate(MODEL, DIGEST, QUESTION, {}, think=True)
    assert caught.value.code == "ollama_no_thinking"
    assert ("POST", "/api/chat") not in daemon.calls
