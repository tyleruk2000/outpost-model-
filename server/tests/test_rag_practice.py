"""Frozen public RAG ingredients and stage-specific measurement rules."""
import pytest

from modellab.knowledge.practice_lesson import (
    assess_ranking, build_snapshot, fixture_inputs, fixture_rubric, resolve_query, rerank_shortlist, reciprocal_fusion,
)


def test_frozen_cases_hold_separate_question_history_and_grades():
    fixture = fixture_inputs()
    rubric = fixture_rubric(fixture)
    snapshot = build_snapshot(fixture)
    assert len(snapshot.chunks) == len(fixture["notes"]) == 8
    assert tuple(chunk.text for chunk in snapshot.chunks) == tuple(note["text"] for note in fixture["notes"])
    assert len({chunk.id for chunk in snapshot.chunks}) == 8
    assert snapshot.verify_identity()
    assert not snapshot.private
    assert all("grades" not in row for row in fixture["cases"])
    assert all(set(row["grades"]) == {note["id"] for note in fixture["notes"]}
               for row in rubric["cases"] if row["complete"])


def test_rewrite_preserves_current_words_and_never_replaces_an_explicit_subject():
    assert resolve_query("Can I lift it straight away?", [{"role": "user", "content": "I am reading XR-71."}]) == {
        "original": "Can I lift it straight away?", "resolved": "Can I lift it straight away? XR-71",
        "status": "resolved", "subject": "XR-71", "history_index": 0,
    }
    current = resolve_query("What colour seal does KD-8 take?", [{"role": "user", "content": "I was on XR-71."}])
    assert current["resolved"] == current["original"]
    assert current["status"] == "explicit_subject"
    ambiguous = resolve_query("Can I lift it?", [{"role": "user", "content": "XR-71 and KD-8."}])
    assert ambiguous["status"] == "needs_subject" and ambiguous["resolved"] is None


def test_fusion_preserves_two_independent_rank_signals_and_stable_ties():
    ids = ("a", "b", "c")
    result = reciprocal_fusion(ids, {
        "bm25": {"a": {"rank": 1, "score": 8.0}, "b": {"rank": 2, "score": 2.0},
                 "c": {"rank": None, "score": 0.0}},
        "minilm": {"a": {"rank": 2, "score": 0.4}, "b": {"rank": 1, "score": 0.8},
                   "c": {"rank": None, "score": None}},
    }, k=60)
    assert [row["id"] for row in result] == ["a", "b", "c"]
    assert result[0]["score"] == pytest.approx(1 / 61 + 1 / 62)
    assert result[0]["contributions"] == {"bm25": 1 / 61, "minilm": 1 / 62}
    assert result[-1]["rank"] is None
    with pytest.raises(ValueError, match="inventory"):
        reciprocal_fusion(ids, {"bm25": {"different": {"rank": 1, "score": 1.}}}, k=60)


def test_rerank_counts_actual_pairs_and_cannot_add_an_excluded_answer():
    first = {"id": "a", "rank": 1, "score": 0.03}
    second = {"id": "b", "rank": 2, "score": 0.02}
    outside = {"id": "c", "rank": 3, "score": 0.01}
    reranked = rerank_shortlist([first, second, outside], {"a": "transfer then latch", "b": "transfer latch",
                                                          "c": "the transfer latch from here"},
                               "The transfer latch", depth=2)
    assert [row["id"] for row in reranked] == ["b", "a"]
    assert reranked[0]["matched_pairs"] == ["transfer latch"]
    assert [row["before_rank"] for row in reranked] == [2, 1]


def test_relevance_hit_recall_and_no_answer_have_different_eligibility():
    partial = {"answer_status": "known_answer", "complete": False, "grades": {"b": 2, "c": 1}}
    result = assess_ranking(["a", "b"], partial, top_k=5)
    assert result["hit_at_5"] is True and result["recall_at_5"] is None
    assert result["known_ndcg_at_5"] == pytest.approx(3 / 1.5849625007 / (3 + 1 / 1.5849625007))
    assert result["judged_in_top_5"] == 1
    empty = assess_ranking([], {**partial, "complete": True}, top_k=5)
    assert empty["hit_at_5"] is False and empty["recall_at_5"] == 0
    no_answer = assess_ranking(["a"], {"answer_status": "declared_no_answer", "complete": True,
                                      "grades": {"a": 1}}, top_k=5)
    assert no_answer["no_answer_result"] is True and no_answer["hit_at_5"] is None


def test_answer_preview_uses_original_question_and_binds_known_support_when_retrieval_misses(tmp_path, monkeypatch):
    from modellab.knowledge import practice_lesson
    from modellab.knowledge.practice_answers import answer_preview, answer_trial

    def unavailable(*_args, **_kwargs):
        return {"state": "unavailable", "error": {"code": "missing", "message": "Fixture refusal."}}

    monkeypatch.setattr(practice_lesson, "_branch", unavailable)
    search = practice_lesson.search_case(tmp_path, "follow-up")
    assert search["rewrite"]["resolved"].endswith(" XR-71")
    assert search["context_ids"] == []

    class Provider:
        sent = []

        def describe(self, model, digest, **_kwargs):
            return {"model": model, "digest": digest, "architecture": "qwen3",
                    "capabilities": ["thinking"], "version": "0.40.16"}

        def generate(self, model, digest, messages, settings, *, expected_payload, **_kwargs):
            self.sent.append((model, digest, messages, settings, expected_payload))
            return {"output": "Wait ten minutes [1]. [99]", "thinking": "", "metrics": {},
                    "done_reason": "stop", "context": {"fit": "unverified"}}

    provider = Provider()
    preview = answer_preview(search, provider)
    assert provider.sent == []
    assert preview["arms"][1]["state"] == "unavailable"
    gold = next(row for row in preview["arms"] if row["name"] == "known_support")
    assert gold["messages"][-1]["content"].endswith("Q: Can I lift it straight away?\nA:")
    assert gold["messages"][1] == search["case"]["history"][0]
    assert gold["chunk_ids"] and gold["chunk_ids"][0] not in search["context_ids"]
    assert "grade" not in str(gold["payload"])
    from modellab.errors import LabError
    with pytest.raises(LabError, match="changed"):
        answer_trial(search, provider, "0" * 64)
    assert provider.sent == []
    evidence = answer_trial(search, provider, preview["digest"])
    reply = next(row for row in evidence["arms"] if row["name"] == "known_support")
    assert reply["markers"]["unknown"] == [99]
    assert reply["cited_supporting_ids"] == gold["chunk_ids"]
    assert reply["quality_review"] == "unreviewed"
    assert all("XR-71?" not in sent[2][-1]["content"] for sent in provider.sent)
