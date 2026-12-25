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


def test_the_tokeniser_encode_route_takes_at_most_its_advertised_bytes(lab, tmp_path):
    from test_tokenisers_char import dataset_of
    dataset_id = dataset_of(lab, tmp_path, "ab" * 50)
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char", "vocab_size": None}).json()
    limit = lab.client.get("/api/limits").json()["text"]["tokeniser_text"]
    assert limit == {"bytes": text_limits.TOKENISER_TEXT.bytes, "characters": None} and limit["bytes"] == 64 * 1024
    path = f"/api/tokenisers/{tokeniser['id']}/encode"
    at = KANA * (limit["bytes"] // 3) + "a" * (limit["bytes"] % 3)
    assert lab.client.post(path, json={"text": at}).status_code == 200
    over = lab.client.post(path, json={"text": at + "a"})
    assert over.status_code == 422 and over.json()["error"]["code"] == "invalid_request"


def test_a_dataset_name_has_an_advertised_maximum(lab):
    limit = lab.client.get("/api/limits").json()["text"]["dataset_name"]
    assert limit == {"bytes": text_limits.DATASET_NAME.bytes, "characters": text_limits.DATASET_NAME.characters}
    from modellab.datasets.routes import NewDataset
    assert NewDataset(name=EMOJI * limit["characters"]).name
    with pytest.raises(ValidationError):
        NewDataset(name="a" * (limit["characters"] + 1))
    over = lab.client.post("/api/datasets", json={"name": "a" * (limit["characters"] + 1)})
    assert over.status_code == 422


def test_the_training_lesson_prompt_limit_is_the_shared_one():
    from modellab.inspect import training_lesson
    assert training_lesson.MAX_PROMPT_BYTES == text_limits.TRAINING_LESSON_PROMPT.bytes == 1024
    assert text_limits.advertised()["training_lesson_prompt"] == {"bytes": 1024, "characters": None}


def test_the_upload_route_enforces_the_advertised_file_limit(lab, monkeypatch):
    """`UploadSources.tsx` reads the figure from here, so it does not write "50 MB" (lab-ebu)."""
    from modellab.datasets import limits as dataset_limits
    from modellab.datasets import sources, uploads
    advertised = lab.client.get("/api/limits").json()["datasets"]["upload_file_bytes"]
    assert advertised == dataset_limits.UPLOAD_FILE_BYTES == sources.MAX_BYTES == 50_000_000
    monkeypatch.setattr(uploads, "UPLOAD_FILE_BYTES", 1_000_000)
    sent = lab.client.post("/api/uploads", files={"file": ("a.txt", b"a" * 1_000_000, "text/plain")})
    assert sent.status_code == 200
    refused = lab.client.post("/api/uploads", files={"file": ("b.txt", b"a" * 1_000_001, "text/plain")})
    assert refused.status_code == 413
    assert refused.json()["error"]["code"] == "upload_too_large"
    assert "limit of 1 MB" in refused.json()["error"]["message"]


def test_pasted_text_and_its_title_have_advertised_limits(lab):
    from modellab.datasets import sources
    advertised = lab.client.get("/api/limits").json()["text"]
    assert advertised["pasted_text"] == {"bytes": 50_000_000, "characters": None}
    # The pasted text limit is the upload limit, defined once.
    assert sources.MAX_BYTES == text_limits.PASTED_TEXT.bytes
    title = advertised["pasted_title"]
    assert title == {"bytes": text_limits.PASTED_TITLE.bytes, "characters": 200}
    # Counted in characters (code points), as the page counts them: 200 emoji fit.
    assert sources.TextSource(type="text", title=EMOJI * title["characters"], text="a").title
    with pytest.raises(ValidationError):
        sources.TextSource(type="text", title="a" * (title["characters"] + 1), text="a")


def test_every_copy_of_the_upload_limit_is_the_one_figure(monkeypatch):
    """The archive reader's limit and the pasted-text message follow `UPLOAD_FILE_BYTES`,
    and the teaching text writes that figure (lab-46x review)."""
    from pathlib import Path
    from modellab.datasets import formats, sources
    from modellab.datasets.limits import UPLOAD_FILE_BYTES
    assert formats.MAX_INPUT == UPLOAD_FILE_BYTES
    monkeypatch.setattr(sources, "MAX_BYTES", 1_000_000)
    with pytest.raises(ValidationError, match="limit of 1 MB"):
        sources.TextSource(type="text", title="a", text="a" * 1_000_001)
    controls = Path(__file__).parents[2] / "web/src/content/controls/datasets.ts"
    assert f"up to {UPLOAD_FILE_BYTES / 1_000_000:g} MB each" in controls.read_text(encoding="utf-8")


def test_zim_titles_and_counts_are_defined_once_and_advertised(lab):
    from modellab.datasets import limits as dataset_limits
    from modellab.datasets import outpost, sources
    body = lab.client.get("/api/limits").json()
    assert body["text"]["zim_title"] == {"bytes": text_limits.ZIM_TITLE.bytes, "characters": 512}
    assert body["datasets"] == {
        "zim_article_count": {"minimum": 1, "maximum": 2000, "suggested": 100},
        "zim_title_count": {"minimum": 1, "maximum": 2000, "suggested": None},
        "upload_file_bytes": 50_000_000,
    }
    assert outpost.MAX_ARTICLES == dataset_limits.ZIM_ARTICLE_COUNT.maximum
    longest = text_limits.ZIM_TITLE.characters

    def zim(**selection):
        return sources.ZimSource(type="zim", path="/a.zim", **selection)

    assert zim(title_prefix=EMOJI * longest).title_prefix
    assert zim(titles=[EMOJI * longest] * 2000).titles
    assert zim(article_count=2000).article_count == 2000
    for selection in ({"title_prefix": "a" * (longest + 1)}, {"titles": ["a" * (longest + 1)]},
                      {"titles": ["a"] * 2001}, {"article_count": 2001}, {"article_count": 0},
                      # read_zim refuses these when the build runs; the request is refused first.
                      {"title_prefix": " "}, {"titles": ["no break"]}):
        with pytest.raises(ValidationError):
            zim(**selection)


# A Persian word written with a zero-width non-joiner (U+200C), and an emoji family joined
# by zero-width joiners (U+200D). Python's `str.isprintable` refuses both marks (lab-5dj).
PERSIAN = "می‌خواهم"
FAMILY = "\U0001f468‍\U0001f469‍\U0001f467"


def test_zim_titles_may_join_two_visible_characters_with_a_zero_width_joiner_or_non_joiner():
    from modellab.datasets import sources

    def zim(**selection):
        return sources.ZimSource(type="zim", path="/a.zim", **selection)

    assert zim(titles=[PERSIAN, FAMILY, "Heart ❤️‍\U0001f525"]).titles
    # A prefix may stop just after the mark, as a word typed so far does.
    assert zim(title_prefix=PERSIAN[:3]).title_prefix == "می‌"
    assert zim(title_prefix=PERSIAN[:2]).title_prefix
    with pytest.raises(ValidationError):
        zim(titles=[PERSIAN[:3]])
    # Still refused: the marks on their own, at the start, doubled or beside a space, and every
    # other invisible or control character, such as a zero-width space or a right-to-left override.
    for text in ("‍", "‌", "‍abc", " ‌", "a‌‌b", "a‌‌", "a ‍b", "a‍ b",
                 "a​b", "a‮b", "a⁦b", "a\nb", "a\x1b[31mb", "a\x00b", "a﻿b"):
        for selection in ({"titles": [text]}, {"title_prefix": text}):
            with pytest.raises(ValidationError):
                zim(**selection)


def test_a_zim_title_over_the_limit_is_refused_before_it_is_read_character_by_character(monkeypatch):
    """`readable_title` walks a title in Python; a 50 MB prefix must not be walked (lab-5dj review)."""
    from modellab.datasets import limits as dataset_limits
    walked = []
    monkeypatch.setattr(dataset_limits, "readable_title", lambda text, **_: walked.append(len(text)) or True)
    longest = text_limits.ZIM_TITLE.characters
    assert dataset_limits.zim_selection_problem(None, "a" * 20_000_000, None)
    assert dataset_limits.zim_selection_problem(None, None, ["a" * (longest + 1)])
    assert walked == []
    assert dataset_limits.zim_selection_problem(None, "a" * longest, None) is None
    assert walked == [longest]
