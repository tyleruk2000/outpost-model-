"""Surprise: how unexpected the model found each token of a text.

`/api/inspect/surprise` scores every token of any text (up to `MAX_TOKENS`) by its
loss, −ln of the probability the model gave it, reading texts longer than the context
in overlapping windows; `surprise.surprise` is the scoring on its own, for reuse.
"""

import math
import random

import pytest
import torch
import torch.nn.functional as F
from test_kinds import trained_run as train_by_hand
from test_runs_api import start, wait_for_status

from modellab.datasets.store import load_split
from modellab.errors import LabError
from modellab.inspect import surprise as scoring
from modellab.kinds.registry import load_adapter

BLOCK = 64  # the trained run's context (TINY_RUN_CONFIG)


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error(response, status: int = 400) -> dict:
    assert response.status_code == status, response.json()
    return response.json()["error"]


def score(lab, run, **body):
    return lab.client.post("/api/inspect/surprise", json={"run_id": run["id"], **body})


def val_text(lab, run, chars: int) -> str:
    return load_split(lab.data_dir, run["config"]["dataset_id"], "val")[:chars]


@pytest.fixture(scope="module")
def earlier_run(trained_lab, trained_run) -> dict:
    """A second, shorter run with the same tokeniser as `trained_run`: a checkpoint
    that has learnt less, to compare with."""
    started = start(trained_lab, {**trained_run["config"], "steps": 3, "warmup_steps": 1, "eval_interval": 3})
    finished = wait_for_status(trained_lab.client, started["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    return finished


@pytest.fixture(scope="module")
def short_context_run(trained_lab, trained_run) -> dict:
    """A run with the same tokeniser and half the context (32), with a snapshot (a
    weights-only save) at step 2 and its final checkpoint at step 4."""
    config = {**trained_run["config"], "block_size": 32, "steps": 4, "warmup_steps": 1, "eval_interval": 4,
              "snapshot_interval": 2}
    finished = wait_for_status(trained_lab.client, start(trained_lab, config)["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    assert finished["snapshots"] == [2] and finished["checkpoints"] == [4]
    return finished


@pytest.fixture
def scoring_calls(monkeypatch) -> list[int]:
    """How many tokens each call of `surprise.surprise` scored, in order."""
    calls: list[int] = []
    real = scoring.surprise

    def counted(adapter, ids):
        calls.append(len(ids))
        return real(adapter, ids)

    monkeypatch.setattr(scoring, "surprise", counted)
    return calls


# The windows


def test_a_text_within_the_context_is_one_window():
    assert scoring.windows(10, BLOCK) == [0]
    assert scoring.windows(BLOCK, BLOCK) == [0]


def test_windows_start_every_half_context_and_the_last_ends_at_the_text():
    assert scoring.windows(65, 64) == [0, 1]
    assert scoring.windows(100, 64) == [0, 32, 36]
    assert scoring.windows(200, 64) == [0, 32, 64, 96, 128, 136]
    assert scoring.windows(5, 1) == [0, 1, 2, 3, 4]  # a context of one: stride at least 1


def test_each_token_is_scored_from_its_earliest_window():
    # Window 0 scores tokens 0-63; window 32 the tokens after them up to its end (95);
    # the last window (136, ending at 200) the rest.
    plan = scoring.assignments(200, 64)
    assert plan[0] == (0, 0, 64)
    assert all(context >= 32 for start, lo, hi in plan[1:] for context in range(lo - start, hi - start))
    covered = [i for start, lo, hi in plan for i in range(lo, hi)]
    assert covered == list(range(200))


# The route


def test_mean_loss_of_a_short_passage_is_the_cross_entropy(trained_lab, trained_run):
    text = val_text(trained_lab, trained_run, 50)
    result = ok(score(trained_lab, trained_run, text=text))

    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    ids = adapter.tokeniser.encode(text)
    logits = adapter.forward(ids, set())["logits"]  # (T, V)
    expected = F.cross_entropy(logits[:-1], torch.tensor(ids[1:])).item()

    assert result["mean_loss"] == pytest.approx(expected, abs=1e-4)
    assert result["perplexity"] == pytest.approx(math.exp(expected), rel=1e-3)
    V = adapter.describe()["vocab_size"]
    assert result["uniform_loss"] == pytest.approx(math.log(V), abs=1e-4)
    assert result["windows"] == 1 and result["truncated"] is False
    assert [t["token"]["id"] for t in result["tokens"]] == ids


def test_each_token_reports_its_probability_rank_and_the_models_guess(trained_lab, trained_run):
    text = val_text(trained_lab, trained_run, 30)
    tokens = ok(score(trained_lab, trained_run, text=text))["tokens"]
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    logits = adapter.forward([t["token"]["id"] for t in tokens], set())["logits"]  # (T, V)

    first = tokens[0]
    assert first["loss"] is None and first["prob"] is None and first["rank"] is None
    assert first["expected"] is None and first["context"] == 0
    for i, token in enumerate(tokens[1:], start=1):
        probs = F.softmax(logits[i - 1], dim=-1)  # (V,): the prediction made at i - 1
        id = token["token"]["id"]
        assert token["prob"] == pytest.approx(probs[id].item(), abs=1e-4)
        assert token["loss"] == pytest.approx(-math.log(probs[id].item()), abs=1e-3)
        assert token["rank"] == int((probs > probs[id]).sum()) + 1
        assert token["expected"]["id"] == int(probs.argmax())
        assert token["context"] == i
        if token["rank"] == 1:
            assert token["expected"]["id"] == id


def test_a_long_text_is_read_in_windows_that_give_every_token_half_the_context(trained_lab, trained_run):
    text = val_text(trained_lab, trained_run, 300)
    result = ok(score(trained_lab, trained_run, text=text))
    tokens = result["tokens"]
    assert len(tokens) == 300
    assert result["stride"] == BLOCK // 2
    assert result["windows"] == len(scoring.windows(300, BLOCK))
    assert result["truncated"] is False
    assert [t["context"] for t in tokens[:BLOCK]] == list(range(BLOCK))
    assert all(t["context"] >= BLOCK // 2 for t in tokens[BLOCK:])
    assert all(t["context"] < BLOCK for t in tokens)

    # A token past the first window is scored as the window that holds it says.
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    ids = [t["token"]["id"] for t in tokens]
    i = 150
    window_start = i - tokens[i]["context"]
    logits = adapter.forward(ids[window_start : window_start + BLOCK], set())["logits"]
    probs = F.softmax(logits[i - window_start - 1], dim=-1)
    assert tokens[i]["prob"] == pytest.approx(probs[ids[i]].item(), abs=1e-4)


def test_a_token_the_tokeniser_never_saw_is_scored_and_listed(trained_lab, trained_run):
    text = val_text(trained_lab, trained_run, 40) + "☃" + val_text(trained_lab, trained_run, 20)
    result = ok(score(trained_lab, trained_run, text=text))
    assert result["unknown"] == [40]
    snowman = result["tokens"][40]
    assert snowman["loss"] is not None and math.isfinite(snowman["loss"])
    assert snowman["loss"] > result["mean_loss"]


def test_the_ids_of_a_text_can_be_sent_instead(trained_lab, trained_run):
    text = val_text(trained_lab, trained_run, 40)
    from_text = ok(score(trained_lab, trained_run, text=text))
    ids = [t["token"]["id"] for t in from_text["tokens"]]
    assert ok(score(trained_lab, trained_run, ids=ids))["tokens"] == from_text["tokens"]


def test_one_token_has_nothing_to_predict_it_from(trained_lab, trained_run):
    result = ok(score(trained_lab, trained_run, text="T"))
    assert result["tokens"][0]["loss"] is None
    assert result["mean_loss"] is None and result["perplexity"] is None


def test_an_empty_text_is_refused(trained_lab, trained_run):
    assert error(score(trained_lab, trained_run, text=""))["code"] == "empty_prompt"


def test_more_than_twenty_thousand_tokens_is_refused_and_twenty_thousand_is_read(trained_lab, trained_run):
    refused = error(score(trained_lab, trained_run, ids=[1] * 20_001))
    assert refused["code"] == "text_too_long"
    assert "20,000" in refused["message"] and "20,001" in refused["message"]
    result = ok(score(trained_lab, trained_run, ids=[1] * 20_000))
    assert len(result["tokens"]) == 20_000


def test_comparing_two_checkpoints_reads_at_most_ten_thousand_tokens(trained_lab, trained_run):
    step = trained_run["steps_available"][-1]
    refused = error(score(trained_lab, trained_run, ids=[1] * 10_001, step2=step))
    assert refused["code"] == "text_too_long"
    assert "10,000" in refused["message"] and "10,001" in refused["message"]
    assert len(ok(score(trained_lab, trained_run, ids=[1] * 10_000, step2=step))["second"]) == 10_000


# A second checkpoint


def test_a_second_checkpoint_scores_the_same_tokens(trained_lab, trained_run, earlier_run):
    text = val_text(trained_lab, trained_run, 120)
    result = ok(score(trained_lab, trained_run, text=text, run2=earlier_run["id"], step2=3))
    second = result["second"]
    assert [t["token"] for t in second] == [t["token"] for t in result["tokens"]]
    assert second[0]["loss"] is None
    assert all(math.isfinite(t["loss"]) for t in second[1:])
    assert math.isfinite(result["difference_mean"])
    assert result["difference_mean"] == pytest.approx(result["second_mean_loss"] - result["mean_loss"], abs=2e-4)
    assert result["second_compared_by"] == "tokeniser"
    # Three steps of training have learnt less than thirty.
    assert result["difference_mean"] > 0


def test_without_a_second_checkpoint_there_is_no_second(trained_lab, trained_run):
    result = ok(score(trained_lab, trained_run, text="To be"))
    assert result["second"] is None and result["difference_mean"] is None


def test_the_same_run_is_the_default_second_run(trained_lab, trained_run):
    result = ok(score(trained_lab, trained_run, text="To be, or not", step2=trained_run["steps_available"][-1]))
    assert result["difference_mean"] == pytest.approx(0, abs=1e-6)


def test_a_second_checkpoint_with_another_tokeniser_is_refused(trained_lab, trained_run, bpe_run):
    refused = error(score(trained_lab, trained_run, text="To be", run2=bpe_run["id"], step2=bpe_run["steps_available"][-1]))
    assert refused["code"] == "tokeniser_mismatch"
    assert refused["hint"]


def test_a_missing_second_checkpoint_is_not_found(trained_lab, trained_run):
    response = score(trained_lab, trained_run, text="To be", step2=999_999)
    assert error(response, 404)["code"] == "checkpoint_not_found"


def test_without_a_lab_tokeniser_the_check_is_by_vocabulary_size():
    assert scoring.compare_tokenisers({"tokeniser_id": "a"}, 10, {"tokeniser_id": "a"}, 10) == "tokeniser"
    assert scoring.compare_tokenisers({}, 10, {}, 10) == "vocab_size"
    with pytest.raises(LabError) as caught:
        scoring.compare_tokenisers({"tokeniser_id": "a"}, 10, {"tokeniser_id": "b"}, 10)
    assert caught.value.code == "tokeniser_mismatch"
    with pytest.raises(LabError) as caught:
        scoring.compare_tokenisers({}, 10, {}, 11)
    assert caught.value.code == "tokeniser_mismatch" and "size" in caught.value.message


# Abilities


def test_a_model_without_the_causal_mask_is_refused_with_the_reason(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, use_causal_mask=False)
    refused = error(lab.client.post("/api/inspect/surprise", json={"run_id": run.id, "text": "To be"}))
    assert refused["code"] == "ability_unavailable" and "causal mask" in refused["message"]


# The scoring on its own


def test_the_models_own_greedy_text_surprises_it_less_than_the_same_tokens_shuffled(trained_lab, trained_run):
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    prompt = adapter.tokeniser.encode("To be")
    written = [step["token"]["id"] for step in adapter.generate(prompt, max_new_tokens=100, temperature=0)]
    greedy = prompt + written
    shuffled = list(greedy)
    random.Random(0).shuffle(shuffled)

    def mean(ids: list[int]) -> float:
        return scoring.mean_loss(scoring.surprise(adapter, ids))

    assert mean(greedy) < mean(shuffled)


class OneAtATime:
    """The trained adapter without its batched path, as another kind's would be."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.tokeniser = adapter.tokeniser

    def describe(self):
        return self.adapter.describe()

    def forward(self, ids, want):
        return self.adapter.forward(ids, want)


def test_the_batched_path_scores_as_one_window_at_a_time_does(trained_lab, trained_run):
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    ids = adapter.tokeniser.encode(val_text(trained_lab, trained_run, 400))
    batched = scoring.surprise(adapter, ids)
    single = scoring.surprise(OneAtATime(adapter), ids)
    assert [t["rank"] for t in batched] == [t["rank"] for t in single]
    for a, b in zip(batched[1:], single[1:], strict=True):
        assert a["loss"] == pytest.approx(b["loss"], abs=1e-4)



def test_a_refused_second_checkpoint_is_refused_before_anything_is_scored(
    trained_lab, trained_run, bpe_run, scoring_calls
):
    body = {"text": "To be, or not to be"}
    mismatch = score(trained_lab, trained_run, **body, run2=bpe_run["id"], step2=bpe_run["steps_available"][-1])
    assert error(mismatch)["code"] == "tokeniser_mismatch"
    assert error(score(trained_lab, trained_run, **body, step2=999_999), 404)["code"] == "checkpoint_not_found"
    assert scoring_calls == []


def test_the_first_checkpoint_again_is_scored_once(trained_lab, trained_run, scoring_calls):
    result = ok(score(trained_lab, trained_run, text="To be, or not", step2=trained_run["steps_available"][-1]))
    assert len(scoring_calls) == 1
    assert result["second"] == result["tokens"] and result["difference_mean"] == 0
    assert result["same_windows"] is True


def test_a_second_run_with_another_context_stays_aligned_and_says_its_windows_differ(
    trained_lab, trained_run, short_context_run
):
    text = val_text(trained_lab, trained_run, 120)
    result = ok(score(trained_lab, trained_run, text=text, run2=short_context_run["id"], step2=4))
    first, second = result["tokens"], result["second"]
    assert [t["token"] for t in second] == [t["token"] for t in first]
    assert result["same_windows"] is False
    assert result["windows"] == len(scoring.windows(120, 64))
    assert result["second_windows"] == len(scoring.windows(120, 32)) and result["second_stride"] == 16
    assert all(t["context"] < 32 for t in second) and max(t["context"] for t in first) == 63
    assert math.isfinite(result["difference_mean"])


def test_the_second_checkpoint_can_be_a_snapshot_of_the_same_run(trained_lab, short_context_run):
    result = ok(score(trained_lab, short_context_run, text="To be, or not to be", step=4, step2=2))
    assert result["second"] is not None and result["same_windows"] is True
    assert all(math.isfinite(t["loss"]) for t in result["second"][1:])
    assert result["second"] != result["tokens"]


def test_a_tiny_probability_is_reported_without_rounding_to_zero():
    token = {"token": {"id": 0, "text": "a"}, "loss": -math.log(3.21987654e-6), "prob": 3.21987654e-6,
             "rank": 40, "expected": {"id": 1, "text": "b"}, "context": 5}
    assert scoring._rounded([token])[0]["prob"] == 3.21988e-6


def test_every_scored_probability_is_above_zero(trained_lab, trained_run):
    text = "zzzz qqqq " + val_text(trained_lab, trained_run, 60)
    tokens = ok(score(trained_lab, trained_run, text=text))["tokens"]
    for token in tokens[1:]:
        assert token["prob"] > 0
        assert token["prob"] == pytest.approx(math.exp(-token["loss"]), rel=1e-3)
