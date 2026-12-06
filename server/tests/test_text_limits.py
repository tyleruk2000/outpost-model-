"""Text limits are counted in UTF-8 bytes, once, and the routes agree (lab-15p)."""

import pytest
from pydantic import ValidationError

from modellab import text_limits
from modellab.fine_tuning.gpt2_contracts import CompareRequest
from modellab.knowledge import limits as knowledge_limits

# Each takes more bytes than characters: 2, 3 and 4 bytes per character.
ACCENTED, KANA, EMOJI = "é", "あ", "🙂"


def test_utf8_length_counts_bytes_not_characters():
    assert text_limits.utf8_length("abc") == 3
    assert text_limits.utf8_length(ACCENTED) == 2
    assert text_limits.utf8_length(KANA) == 3
    assert text_limits.utf8_length(EMOJI) == 4
    with pytest.raises(UnicodeEncodeError):
        text_limits.utf8_length("\ud800")


def test_within_bytes_is_inclusive_and_refuses_unwritable_text():
    assert text_limits.within_bytes(KANA * 2, 6)
    assert not text_limits.within_bytes(KANA * 2 + "a", 6)
    assert not text_limits.within_bytes("\ud800", 10)


def test_the_knowledge_question_limit_is_the_routes():
    assert text_limits.KNOWLEDGE_QUESTION.bytes == knowledge_limits.MAX_QUESTION_BYTES
    assert text_limits.KNOWLEDGE_QUESTION.characters == knowledge_limits.MAX_QUESTION_CHARS


def _compare(prompt: str) -> CompareRequest:
    return CompareRequest(run_id="0123456789ab", zero_revision="a" * 64, step=0, expected_revision="b" * 64,
                          prompt=prompt, operation_id="01234567-89ab-cdef-0123-456789abcdef")


def test_the_gpt2_comparison_prompt_limit_is_the_locked_contract_s_own():
    # `gpt2_contracts.py` is a member of the GPT-2 product lock (runtime/gpt2_product/
    # source-hashes.json), so the limit is defined there and the shared module reads it
    # from there: the lock stays the source of truth, and the comparison uses the same name.
    from modellab.fine_tuning import gpt2_comparison, gpt2_contracts
    assert text_limits.GPT2_COMPARE_PROMPT == text_limits.TextLimit(gpt2_contracts.MAX_COMPARE_PROMPT,
                                                                    gpt2_contracts.MAX_COMPARE_PROMPT)
    import inspect
    selected = inspect.getsource(gpt2_comparison.ComparisonJobs._selected)
    assert "c.MAX_COMPARE_PROMPT" in selected and ">256" not in selected.replace(" ", "")
    limit = text_limits.GPT2_COMPARE_PROMPT.bytes
    assert _compare(KANA * (limit // 3) + "a" * (limit % 3)).prompt
    with pytest.raises(ValidationError):
        _compare(KANA * (limit // 3) + "a" * (limit % 3 + 1))
    # It counts characters too.
    assert text_limits.GPT2_COMPARE_PROMPT.characters == limit
    with pytest.raises(ValidationError):
        _compare("a" * (limit + 1))


@pytest.mark.parametrize("text", ["a" * 4096, KANA * 1365 + "a"])
def test_a_prompt_at_the_byte_limit_is_within_it(text):
    assert text_limits.within_bytes(text, text_limits.PROMPT.bytes)
    assert not text_limits.within_bytes(text + "a", text_limits.PROMPT.bytes)
