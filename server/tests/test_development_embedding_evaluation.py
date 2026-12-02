"""Fixed development judgements and their metric eligibility."""
import pytest
import torch

from modellab.embeddings.evaluation import compare_development, measure_development
from modellab.model.encoder import PassageScore, WIDTH, rank_cosines


def question(identifier, grades, status="known_answer"):
    return {"id": identifier, "version": 1, "inventory_ids": ["a", "b", "c"],
            "grades": grades, "answer_status": status}


def score(passage_id, cosine, rank):
    return PassageScore(passage_id, cosine, rank, None)


def test_actual_full_cosine_tie_order_and_metric_denominators():
    first, second = torch.eye(WIDTH)[:2]
    vectors = {"b": first, "a": first, "c": second}
    ordered = rank_cosines(first, vectors)
    result = measure_development([
        question("partial", {"b": 2}),
        question("complete", {"a": 3, "b": 0, "c": 2}),
        question("unknown", {}, "undetermined"),
        question("no-answer", {"a": 0, "b": 0, "c": 0}, "declared_no_answer"),
    ], {"partial": ordered, "complete": [], "no-answer": [score("b", 0.46, 1)]})
    partial, complete, unknown, no_answer = result["queries"]
    assert [row["id"] for row in partial["ranking"]] == ["a", "b", "c"]
    assert partial["ranking"][0]["grade"] is None
    assert partial["ndcg_at_5"] == pytest.approx(0.6309297536)
    assert partial["recall_at_5"] is None
    assert complete["ndcg_at_5"] == complete["success_at_3"] == complete["recall_at_5"] == 0
    assert unknown["ndcg_at_5"] is unknown["no_answer_false_positive"] is None
    assert no_answer["no_answer_false_positive"] is True
    assert result["coverage"] == {"questions": 4, "candidate_pairs": 12, "judged_pairs": 7,
                                  "complete_queries": 2, "missing_rankings": 1}
    assert result["metrics"]["success_at_3"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert result["metrics"]["no_answer_false_positive"]["denominator"] == 1


def test_paired_missing_result_is_zero_and_changed_identity_refused():
    questions = [question("one", {"a": 2}), question("two", {}, "undetermined")]
    before = measure_development(questions, {})
    after = measure_development(questions, {"one": [score("a", 1, 1)]})
    assert before["metrics"]["ndcg_at_5"] == {"numerator": 0, "denominator": 1, "rate": 0}
    assert before["metrics"]["no_answer_false_positive"]["rate"] is None
    assert compare_development(before, after)["ndcg_at_5"] == {"wins": 1, "ties": 0, "losses": 0}
    with pytest.raises(ValueError, match="judgements"):
        compare_development(before, measure_development([dict(questions[0], version=2), questions[1]], {}))


@pytest.mark.parametrize("bad_rank", [
    [score("other", 1, 1)], [score("a", 1, 2)], [score("a", 1, 1), score("a", 0, 2)],
    [score("b", 1, 1), score("a", 1, 2)], [score("a", float("nan"), 1)],
])
def test_refuse_false_inventory_scores_or_order(bad_rank):
    with pytest.raises(ValueError, match="ranking"):
        measure_development([question("one", {"a": 2})], {"one": bad_rank})
