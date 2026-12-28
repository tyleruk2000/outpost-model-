"""The distillation lesson's students (phase 3, lab-asr.4): the GPT student's loss and read-out, and the word counter.

Hand-worked values come from the design: p = (0.9, 0.1) on two initials and a student
giving them q = (0.5, 0.5) costs 0.693 nats with either target; q = (0.8, 0.2) costs 0.362
soft and 0.223 hard. Training runs here are tiny (a few updates of a two-layer model) and
compare floats with a tolerance, so they hold on Linux as on the Mac.
"""

import math
import threading

import pytest
import torch

from modellab.distil import counts, task, train
from modellab.training.loop import GLOBAL_RNG_LOCK


def logits_for(probabilities: dict) -> torch.Tensor:
    """Logits whose softmax over all 44 characters puts `probabilities` on the named initials and ~0 elsewhere."""
    row = torch.full((task.VOCAB_SIZE,), -1e4)
    for label, p in probabilities.items():
        row[train.INITIAL_IDS[task.LABELS.index(label)]] = math.log(p)
    return row


def test_the_hard_and_soft_losses_match_the_hand_worked_values():
    soft = train.soft_targets([{"water": 0.9, "food": 0.1}, {"water": 0.9, "food": 0.1}])
    hard = train.hard_targets(["water", "water"])
    even = torch.stack([logits_for({"water": 0.5, "food": 0.5})] * 2)
    leaning = torch.stack([logits_for({"water": 0.8, "food": 0.2})] * 2)
    assert float(train.loss_of(even, soft)) == pytest.approx(0.693, abs=1e-3)
    assert float(train.loss_of(even, hard)) == pytest.approx(0.693, abs=1e-3)
    assert float(train.loss_of(leaning, soft)) == pytest.approx(0.362, abs=1e-3)
    assert float(train.loss_of(leaning, hard)) == pytest.approx(0.223, abs=1e-3)


def test_targets_put_nothing_outside_the_seven_initials():
    soft = train.soft_targets([{label: 1 / 7 for label in task.LABELS}])
    assert float(soft.sum()) == pytest.approx(1.0)
    outside = [i for i in range(task.VOCAB_SIZE) if i not in train.INITIAL_IDS]
    assert len(outside) == 37 and float(soft[0, outside].abs().sum()) == 0.0
    assert train.INITIALS == ("w", "f", "p", "m", "h", "c", "o")


def test_the_loss_pushes_down_characters_that_start_no_label():
    # A loss over the seven initials alone would cost nothing here; over all 44 it does.
    row = torch.zeros(task.VOCAB_SIZE)
    row[train.TOKENISER.encode("z")[0]] = 10.0
    row[train.INITIAL_IDS[0]] = 5.0
    assert float(train.loss_of(row[None], train.hard_targets(["water"]))) > 4.9


def test_padding_does_not_change_the_answer_position_scores():
    model = train.make_model(train.settings("tiny"), seed=0).eval()
    with torch.no_grad():
        alone_idx, alone_at = train.batch(["boil water"])
        padded_idx, padded_at = train.batch(["boil water", "a much longer query about generators"])
        alone = train.answer_logits(model, alone_idx, alone_at)[0]
        padded = train.answer_logits(model, padded_idx, padded_at)[0]
    assert padded_idx.shape[1] > alone_idx.shape[1] and int(padded_idx[0, -1]) == train.PAD
    assert torch.allclose(alone, padded, atol=1e-5)


def test_the_answer_position_is_the_separator():
    idx, at = train.batch(["abc", "de"])
    assert at.tolist() == [3, 2]
    assert train.TOKENISER.decode([int(idx[0, 3])]) == ">" and train.TOKENISER.decode([int(idx[1, 2])]) == ">"


def test_predict_holds_the_answer_to_the_labels():
    model = train.make_model(train.settings("tiny"), seed=1)
    answers = train.predict(model, ["boil water", "torch batteries"])
    for answer in answers:
        assert answer.label in task.LABELS
        assert sum(answer.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert answer.label == max(answer.probabilities, key=answer.probabilities.get)
        assert answer.free_is_label == (answer.free in train.INITIALS)


def test_predict_scores_with_dropout_off_and_leaves_the_mode_as_it_was():
    """The chosen student has dropout 0.2: scored in training mode, its answers would change from call to call."""
    model = train.make_model(train.settings("tiny", dropout=0.5), seed=2).train()
    queries = [f"query number {n}" for n in range(40)]
    first = train.predict(model, queries)
    second = train.predict(model, queries)
    assert [a.probabilities for a in first] == [a.probabilities for a in second]
    assert model.training
    with torch.no_grad():
        idx, at = train.batch(queries)
        model.eval()
        held = torch.softmax(train.answer_logits(model, idx, at)[:, list(train.INITIAL_IDS)], dim=-1)
    assert [a.probabilities["water"] for a in first] == pytest.approx(held[:, 0].tolist(), abs=1e-6)


ROWS = [{"text": text, "label": label, "distribution": {label: 1.0}}
        for text, label in [("boil water", "water"), ("store water", "water"), ("tinned food", "food"),
                            ("cook food", "food"), ("torch batteries", "power"), ("power cut", "power")]]


def test_a_short_training_learns_six_lines_and_records_its_curve():
    chosen = train.settings("tiny", steps=120, batch_size=6, warmup_steps=5)
    trained = train.train(ROWS, "hard", 0, chosen,
                          check=lambda model: {"right": sum(a.label == r["label"] for a, r in
                                                            zip(train.predict(model, [r["text"] for r in ROWS]), ROWS))})
    assert trained.ended == "complete" and trained.steps_done == 120
    assert [point["step"] for point in trained.curve] == [0, 15, 30, 45, 60, 75, 90, 105, 120]
    assert trained.curve[0]["loss"] is None and trained.curve[-1]["loss"] < trained.curve[1]["loss"]
    assert trained.curve[-1]["right"] == 6
    assert trained.record()["parameters"] == train.parameters(trained.model)


def test_the_same_seed_gives_the_same_student_and_the_arms_differ_only_in_target():
    chosen = train.settings("tiny", steps=10, batch_size=4, warmup_steps=2)
    a = train.train(ROWS, "hard", 3, chosen)
    b = train.train(ROWS, "hard", 3, chosen)
    c = train.train(ROWS, "soft", 3, chosen)  # the distributions are one-hot here, so the targets are equal
    for x, y, z in zip(a.model.parameters(), b.model.parameters(), c.model.parameters()):
        assert torch.allclose(x, y) and torch.allclose(x, z, atol=1e-6)


def test_a_student_with_dropout_gets_its_seeds_weights_while_another_thread_draws():
    """In the server a student trains beside other work that seeds and draws from PyTorch's shared generator
    (a Train run's dropout, a model being built), holding the lab's lock as the lab's code does."""
    chosen = train.settings("tiny", steps=40, batch_size=4, warmup_steps=2, dropout=0.3)
    alone = train.train(ROWS, "hard", 1, chosen).model.state_dict()
    stop = threading.Event()

    def other_work():
        while not stop.is_set():
            with GLOBAL_RNG_LOCK:
                torch.manual_seed(123)
                torch.rand(64)

    neighbour = threading.Thread(target=other_work, daemon=True)
    neighbour.start()
    try:
        beside = train.train(ROWS, "hard", 1, chosen).model.state_dict()
    finally:
        stop.set()
        neighbour.join()
    assert all(torch.equal(alone[name], beside[name]) for name in alone)


def test_building_or_training_a_student_leaves_the_shared_generator_where_it_was():
    with GLOBAL_RNG_LOCK:
        torch.manual_seed(77)
        before = torch.get_rng_state()
    train.train(ROWS, "hard", 2, train.settings("tiny", steps=5, batch_size=2, warmup_steps=1, dropout=0.3))
    assert torch.equal(torch.get_rng_state(), before)


def test_stop_and_the_time_limit_end_between_updates():
    chosen = train.settings("tiny", steps=50, batch_size=2, warmup_steps=2)
    calls = []

    def stop():
        calls.append(1)
        if len(calls) > 3:
            raise train.Stopped

    stopped = train.train(ROWS, "hard", 0, chosen, check_stop=stop)
    assert stopped.ended == "stopped" and stopped.steps_done == 3
    timed = train.train(ROWS, "hard", 0, chosen, max_seconds=0)
    assert timed.ended == "time limit" and timed.steps_done == 0


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        train.settings("medium")
    with pytest.raises(ValueError):
        train.settings("tiny", colour=1)
    with pytest.raises(ValueError):
        train.train(ROWS, "warm", 0, train.settings())
    with pytest.raises(ValueError):
        train.train(ROWS, "hard", 0, train.settings(steps=train.MAX_STEPS + 1))
    assert train.settings("small")["n_layer"] == 4 and train.settings("small")["learning_rate"] == 0.001
    assert train.settings()["batch_size"] == 32 and train.settings()["learning_rate"] == 0.003


def test_the_tiny_student_has_the_designs_parameter_count():
    assert train.parameters(train.make_model(train.settings("tiny"), 0)) == 107_008
    assert train.parameters(train.make_model(train.settings("small"), 0)) == 815_360


# ---- the word-count student ----


def test_word_counts_match_a_hand_worked_example():
    rows = [{"text": "boil water", "label": "water"}, {"text": "water filter", "label": "water"},
            {"text": "tinned food", "label": "food"}]
    model = counts.fit(rows)
    # Vocabulary: boil, filter, food, tinned, water (5). water: 4 words, food: 2.
    assert model.vocabulary == ("boil", "filter", "food", "tinned", "water")
    assert model.lines["water"] == 2 and model.lines["food"] == 1 and model.lines["power"] == 0
    scores = model.scores("water food")
    water = math.log(2 / 3) + math.log((2 + 1) / (4 + 5)) + math.log((0 + 1) / (4 + 5))
    food = math.log(1 / 3) + math.log((0 + 1) / (2 + 5)) + math.log((1 + 1) / (2 + 5))
    assert scores["water"] == pytest.approx(water) and scores["food"] == pytest.approx(food)
    assert scores["power"] == -math.inf
    label, probabilities = model.classify("water food")
    assert label == "water" and probabilities["water"] == pytest.approx(1 / (1 + math.exp(food - water)))
    # Unknown words are left out: the prior decides.
    assert model.classify("zebra")[0] == "water"


def test_soft_word_counts_add_fractions():
    rows = [{"text": "boil water", "label": "water", "distribution": {"water": 0.75, "food": 0.25}}]
    model = counts.fit(rows, "soft")
    assert model.lines["water"] == 0.75 and model.lines["food"] == 0.25
    assert model.words["food"]["boil"] == 0.25 and model.totals["water"] == 1.5


def test_the_heaviest_words_pull_towards_their_label():
    model = counts.fit(ROWS)
    heavy = model.heaviest(2)
    assert {word for word, _ in heavy["water"]} == {"water", "boil"} or heavy["water"][0][0] == "water"
    assert all(margin > 0 for word, margin in heavy["power"])
    assert heavy["medical"] == []
    assert model.size() == {"vocabulary": 10, "numbers": 10 + 7}
