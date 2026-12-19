"""A refused answer input says, in tokens, how far the input is from fitting."""
import pytest

from modellab.errors import LabError
from modellab.knowledge.native import _arm
from modellab.knowledge.prompts import assemble_text
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.store import ReadyTokeniser

PASSAGE = {"id": "a" * 32, "text": "Keep a torch by the door and water in the cupboard."}


def ready():
    text, _ = assemble_text("Where is the stopcock?", [PASSAGE])
    return ReadyTokeniser("a" * 12, b"", "b" * 64, CharTokeniser.train(text + "?"))


def test_question_and_reply_too_long_for_the_window_gives_the_counts():
    question = "Where is the stopcock?"
    empty, _ = assemble_text(question, [])
    with pytest.raises(LabError) as error:
        _arm("without_passages", question, [], ready(), 64, 16, "require_fit")
    assert error.value.code == "knowledge_context_small"
    # One character is one token here: the instructions, question and labels, plus the reply budget.
    assert f"need {len(empty) + 16} tokens" in error.value.message
    assert "reads 64" in error.value.message


def test_passage_outside_the_newest_window_gives_the_counts():
    question = "Where is the stopcock?"
    with pytest.raises(LabError) as error:
        _arm("with_passages", question, [PASSAGE], ready(), 64, 16, "take_suffix")
    assert error.value.code == "knowledge_evidence_outside_window"
    message = error.value.message
    assert message.startswith("No complete passage fits in the model's first input window.")
    tail = len(f"Q: {question}\nA:")
    passage = len(f"[1] {PASSAGE['text']}\n")
    assert "the newest 64 tokens" in message
    assert f"question and answer labels after the passages take {tail}" in message
    assert f"the shortest chosen passage needs {passage}" in message
    assert tail + passage > 64


def test_a_short_question_and_passage_fit_the_newest_window():
    passage = {"id": "b" * 32, "text": "Learn where the stopcock is."}
    arm = _arm("with_passages", "Stopcock?", [passage], ready(), 64, 16, "take_suffix")
    assert arm["first_window_chunk_ids"] == ["b" * 32]


def test_a_passage_left_out_for_the_reply_budget_is_not_refused_as_outside_a_window():
    # Keep input through output reads the whole input, so it has no first window to fall
    # outside: the arm comes back with no passage and the comparison refuses it as one that
    # cannot fit with the reply (native.py build, knowledge_no_evidence_fits).
    # The instructions, question and labels with a 16-token reply need 99 of the 100 tokens.
    arm = _arm("with_passages", "Where is the stopcock?", [PASSAGE], ready(), 100, 16, "require_fit")
    assert arm["included_chunk_ids"] == []
    assert arm["omitted_chunks"] == [{"chunk_id": PASSAGE["id"], "reason": "context_budget"}]
