"""Training the lab's Tiny GPT on question -> answer, question -> steps -> answer, and a filler control.

The data, the held-back split and the answer reading are checked exactly; training runs
for a few updates only, on the CPU, so these tests take seconds."""

import pytest

from modellab.thinking import steps


def test_the_three_forms_differ_only_in_the_middle_and_filler_is_as_long_as_the_steps():
    assert steps.line(47, 38, "direct") == "47+38: so 85\n"
    assert steps.line(47, 38, "steps") == "47+38: 7+8=15, 4+3+1=8 so 85\n"
    assert steps.line(47, 38, "filler") == "47+38: " + "." * len("7+8=15, 4+3+1=8") + " so 85\n"
    assert steps.line(99, 99, "steps") == "99+99: 9+9=18, 9+9+1=19 so 198\n"
    assert len(steps.line(47, 38, "filler")) == len(steps.line(47, 38, "steps"))
    # Every written working gives the right sum by the code's own reading.
    for a in range(10, 100):
        for b in range(10, 100):
            assert steps._answer_from(steps.working(a, b)) == a + b


def test_no_held_back_pair_is_trained_on_in_either_order_and_the_split_is_fixed():
    train, checked = steps.split()
    assert len(checked) == steps.CHECKED and len(set(checked)) == steps.CHECKED
    trained = {(min(a, b), max(a, b)) for a, b in train}
    assert not trained & {(min(a, b), max(a, b)) for a, b in checked}
    assert len(train) + 2 * steps.HELD_PAIRS - sum(1 for a in range(10, 100) for b in [a]
                                                   if (a, a) not in trained) == 90 * 90
    assert steps.split() == (train, checked)
    for form in steps.FORMS:
        text = steps.training_text(form, 0)
        assert text.count("\n") == len(train) and set(text) <= set(steps.CHARACTERS)
        for a, b in checked[:20]:
            assert steps.prompt(a, b) not in text


@pytest.mark.parametrize("written, expected", [
    ("so 85", {"answer": 85, "right": True, "followed": True}),
    ("7+8=15, 4+3+1=8 so 85\n12+", {"answer": 85, "right": True, "steps_right": True, "agrees": True}),
    ("7+8=15, 4+3+0=7 so 75", {"answer": 75, "right": False, "steps_right": False, "steps_answer": 75, "agrees": True}),
    ("7+8=15, 4+3+1=8 so 84", {"answer": 84, "right": False, "steps_right": True, "steps_answer": 85, "agrees": False}),
    ("............... so 85", {"answer": 85, "right": True}),
    ("7+8=1", {"answer": None, "right": False, "followed": False, "steps_right": False}),
])
def test_reading_what_a_model_wrote(written, expected):
    got = steps.read(47, 38, written)
    for key, value in expected.items():
        assert got[key] == value, (key, got)
    if set(written.split(" so")[0]) <= {"."} or written.startswith("so"):
        assert "steps_right" not in got


def test_a_short_run_trains_checks_and_counts_the_same_token_budget_for_every_form(monkeypatch):
    monkeypatch.setattr(steps, "CHECKED", 12)
    monkeypatch.setattr(steps, "CHECKS", 2)
    seen = []
    results = {form: steps.train_arm(form, 0, 20, progress=lambda step, curve: seen.append(step)) for form in steps.FORMS}
    assert seen.count(0) == 3 and seen.count(10) == 3 and seen.count(20) == 3
    budgets = {r["tokens_seen"] for r in results.values()}
    assert budgets == {20 * 32 * 64}
    assert results["direct"]["problems_seen"] > results["steps"]["problems_seen"]
    assert results["steps"]["characters_per_problem"] == results["filler"]["characters_per_problem"]
    for r in results.values():
        assert [p["step"] for p in r["curve"]] == [0, 10, 20] and r["final"]["checked"] == 12
        assert len(r["answers"]) == 12 and r["curve"][1]["loss"] is not None
    # The same seed gives the same model and the same answers.
    again = steps.train_arm("steps", 0, 20)
    assert [x["text"] for x in again["answers"]] == [x["text"] for x in results["steps"]["answers"]]


def test_the_settings_are_the_train_forms_tiny_defaults():
    from modellab.kinds.gpt_kind import GPTKind
    settings = GPTKind().settings()
    used = steps.train_settings()
    assert used["learning_rate"] == settings["presets"]["tiny"]["learning_rate"]
    assert (used["n_layer"], used["n_head"], used["n_embd"], used["block_size"]) == (2, 2, 64, 64)
    assert used["batch_size"] == 32


def test_each_update_uses_the_rate_a_train_run_uses_for_the_same_update(monkeypatch):
    """Update n uses lr_at(n), as `training/loop.py train_gpt` does, so the first update is not at rate 0."""
    from modellab.training.schedule import lr_at
    monkeypatch.setattr(steps, "CHECKED", 4)
    monkeypatch.setattr(steps, "CHECKS", 1)
    rates = []
    real = steps.training_step

    def recording(model, optimiser, inputs, targets, lr, clip):
        rates.append(lr)
        return real(model, optimiser, inputs, targets, lr, clip)

    monkeypatch.setattr(steps, "training_step", recording)
    steps.train_arm("direct", 0, 6)
    settings = steps.train_settings()
    expected = [lr_at(step, base_lr=settings["learning_rate"], warmup_steps=settings["warmup_steps"], total_steps=6)
                for step in range(1, 7)]
    assert rates == expected
    assert rates[0] > 0


def test_a_stop_ends_training():
    class Stop(Exception):
        pass

    calls = []

    def check_stop():
        calls.append(1)
        if len(calls) > 3:
            raise Stop()

    with pytest.raises(Stop):
        steps.train_arm("direct", 0, 50, check_stop=check_stop)


def test_the_recorded_result_is_the_one_the_guide_quotes():
    """The guide's table and the screen's recorded view read the same file; the numbers must agree."""
    import json
    from pathlib import Path

    recorded = json.loads(steps_runs_file().read_text(encoding="utf-8"))
    guide = (Path(__file__).resolve().parents[2] / "docs" / "concepts" / "thinking-models.md").read_text(encoding="utf-8")
    assert recorded["steps"] == 4000 and recorded["seeds"] == [0, 1, 2] and recorded["device"] == "cpu"
    assert recorded["threads"] == 8 and "default of 8\nthreads" in guide  # another thread count gives other numbers
    assert recorded["recorded_at"] == "2026-12-06" and recorded["torch"] in guide and recorded["python"] in guide
    for form, title in (("direct", "Answer only"), ("steps", "Worked steps, then answer"), ("filler", "Dots, then answer")):
        arms = [arm for arm in recorded["arms"] if arm["form"] == form]
        finals = [arm["final"]["right"] for arm in arms]
        at_2000 = [next(c["right"] for c in arm["curve"] if c["step"] == 2000) for arm in arms]
        row = f"| {title} | {finals[0]}, {finals[1]} and {finals[2]} | {arms[0]['problems_seen']:,} | {at_2000[0]}, {at_2000[1]} and {at_2000[2]} |"
        assert row in guide, row
    assert recorded["arms"][0]["parameters"] == 105_472 and "105,472 parameters" in guide


def steps_runs_file():
    from modellab.thinking import steps_runs
    return steps_runs.RECORDED
