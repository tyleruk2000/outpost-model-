import json
import math

import pytest
import torch

from modellab.errors import LabError
from modellab.model.gpt import GPT, GPTConfig
from modellab.training.loop import HIST_BUCKETS, make_optimiser, restore_checkpoint, train_gpt
from modellab.training.schedule import lr_at


def of_type(rows: list[dict], type: str) -> list[dict]:
    return [row for row in rows if row["type"] == type]


def test_tiny_model_overfits_small_text(ctx_factory):
    # A batch of 64 rather than the default 32: with the learning rate decaying to a
    # tenth over only 300 steps, 32 windows a step leave the loss at about 1.3.
    ctx, rows = ctx_factory(
        steps=300, learning_rate=3e-3, warmup_steps=50, batch_size=64, eval_interval=100
    )
    train_gpt(ctx)

    steps = of_type(rows, "run.step")
    final_eval = of_type(rows, "run.eval")[-1]
    assert final_eval["step"] == 300
    assert final_eval["train_loss"] < 1.0
    assert final_eval["train_loss"] < steps[0]["loss"] / 2


def test_reports_step_eval_and_checkpoint_rows(ctx_factory):
    ctx, rows = ctx_factory(steps=40, eval_interval=15, checkpoint_interval=25)
    train_gpt(ctx)

    steps = of_type(rows, "run.step")
    assert [row["step"] for row in steps] == list(range(1, 41))
    assert set(steps[0]) == {"type", "run_id", "step", "loss", "lr", "grad_norm", "grad_clip",
                            "input_tokens", "step_duration_s", "tokens_per_s"}
    assert steps[0]["run_id"] == ctx.run.id
    # Step n uses lr_at(n), so even the first update moves the weights.
    config = ctx.run.config
    for row in steps:
        expected = lr_at(
            row["step"],
            base_lr=config["learning_rate"],
            warmup_steps=config["warmup_steps"],
            total_steps=config["steps"],
        )
        assert row["lr"] == pytest.approx(expected)
    assert steps[0]["lr"] > 0
    assert all(row["tokens_per_s"] > 0 and row["grad_norm"] > 0 for row in steps)

    evals = of_type(rows, "run.eval")
    assert [row["step"] for row in evals] == [15, 30, 40]
    for row in evals:
        assert isinstance(row["sample"], str) and len(row["sample"]) == 200
        assert row["train_loss"] > 0 and row["val_loss"] > 0
        names = [layer["name"] for layer in row["layers"]]
        assert "tok_emb.weight" in names and "blocks.1.mlp.fc.bias" in names
        assert len(names) == len(set(names))
        for layer in row["layers"]:
            assert layer["weight_norm"] > 0 or layer["name"].endswith("bias")
            for hist in (layer["weight_hist"], layer["grad_hist"]):
                assert set(hist) == {"min", "max", "counts"}
                assert len(hist["counts"]) == HIST_BUCKETS
                assert hist["min"] <= hist["max"]

    checkpoints = of_type(rows, "run.checkpoint")
    assert [row["step"] for row in checkpoints] == [25, 40]
    run = ctx.store.get(ctx.run.id)
    assert (run.checkpoints, run.step) == ([25, 40], 40)

    # Every reported row is plain JSON and is in metrics.jsonl, in order.
    assert json.loads(json.dumps(rows)) == ctx.store.read_metrics(ctx.run.id) == rows

    saved = torch.load(ctx.store.checkpoint_path(ctx.run.id, 40), weights_only=True)
    assert set(saved) == {"model", "optimiser", "step", "config", "batch_rng", "training_rng"}
    assert saved["training_rng"] == {"version": 1, "device": "cpu", "dropout": "inactive"}
    assert saved["step"] == 40
    assert saved["config"]["vocab_size"] == ctx.tokeniser.vocab_size
    assert saved["config"]["n_embd"] == 64


def test_histogram_counts_cover_every_number_in_the_tensor(ctx_factory):
    ctx, rows = ctx_factory(steps=3, eval_interval=50)
    train_gpt(ctx)
    layers = {layer["name"]: layer for layer in of_type(rows, "run.eval")[-1]["layers"]}
    assert sum(layers["tok_emb.weight"]["weight_hist"]["counts"]) == ctx.tokeniser.vocab_size * 64
    assert sum(layers["ln_f.bias"]["grad_hist"]["counts"]) == 64


def test_resume_matches_uninterrupted(ctx_factory):
    ctx_a, rows_a = ctx_factory(steps=60, eval_interval=20)
    train_gpt(ctx_a)

    ctx_b, rows_b = ctx_factory(steps=60, eval_interval=20, stop_after=30)
    train_gpt(ctx_b)
    assert of_type(rows_b, "run.step")[-1]["step"] == 30
    ctx_resumed, rows_resumed = ctx_factory(ctx_b.run, resume_step=30)
    train_gpt(ctx_resumed)

    resumed_steps = of_type(rows_resumed, "run.step")
    assert resumed_steps[0]["step"] == 31
    final_a = of_type(rows_a, "run.step")[-1]
    final_b = resumed_steps[-1]
    assert final_b["step"] == final_a["step"] == 60
    assert final_b["loss"] == pytest.approx(final_a["loss"], abs=1e-5)


def test_stop_writes_a_checkpoint(ctx_factory):
    ctx, rows = ctx_factory(steps=60, stop_after=17)
    train_gpt(ctx)

    assert of_type(rows, "run.step")[-1]["step"] == 17
    assert [row["step"] for row in of_type(rows, "run.checkpoint")] == [17]
    assert ctx.store.get(ctx.run.id).checkpoints == [17]
    saved = torch.load(ctx.store.checkpoint_path(ctx.run.id, 17), weights_only=True)
    assert saved["step"] == 17


def test_training_steps_run_in_training_mode_after_an_evaluation(ctx_factory, monkeypatch):
    # Evaluating and sampling switch the model to evaluation mode (dropout off). Every
    # forward pass that builds gradients must still be in training mode, or training
    # would silently carry on without dropout after the first evaluation.
    modes: list[bool] = []
    original_forward = GPT.forward

    def spy(self, *args, **kwargs):
        if torch.is_grad_enabled():
            modes.append(self.training)
        return original_forward(self, *args, **kwargs)

    monkeypatch.setattr(GPT, "forward", spy)
    ctx, rows = ctx_factory(steps=6, dropout=0.1, eval_interval=2)
    train_gpt(ctx)

    assert [row["step"] for row in of_type(rows, "run.eval")] == [2, 4, 6]
    assert modes == [True] * 6


def test_stop_before_the_first_step_saves_no_checkpoint(ctx_factory):
    ctx, rows = ctx_factory(steps=60, stop_after=0)
    train_gpt(ctx)

    assert rows == []
    assert ctx.store.get(ctx.run.id).checkpoints == []


# Copying real numbers into "meta" tensors keeps nothing, and PyTorch warns so.
@pytest.mark.filterwarnings("ignore:for .*copying from a non-meta parameter")
def test_restore_loads_a_checkpoint_into_a_model_on_another_device(ctx_factory):
    # Resuming on a Mac or a GPU: the model and optimiser are on that device, but the
    # batch generator is on the CPU and only takes a CPU state. The "meta" device
    # (tensors with shapes but no data) stands in for any non-CPU device here.
    ctx, _ = ctx_factory(steps=60, stop_after=5)
    train_gpt(ctx)
    path = ctx.store.checkpoint_path(ctx.run.id, 5)
    saved = torch.load(path, weights_only=True)

    config = GPTConfig(
        vocab_size=ctx.tokeniser.vocab_size, n_layer=2, n_head=2, n_embd=64, block_size=64
    )
    with torch.device("meta"):
        model = GPT(config)
    optimiser = make_optimiser(model, 3e-3, 0.1)
    generator = torch.Generator()

    assert restore_checkpoint(path, model, optimiser, generator) == 5
    assert torch.equal(generator.get_state(), saved["batch_rng"])
    assert next(model.parameters()).device.type == "meta"
    first_state = next(iter(optimiser.state.values()))
    assert first_state["exp_avg"].device.type == "meta"


def test_a_loss_that_is_not_finite_stops_the_run(ctx_factory, monkeypatch):
    # Make the fourth training forward pass return NaN, as a learning rate far too
    # high eventually would.
    original_forward = GPT.forward
    calls = []

    def breaking(self, *args, **kwargs):
        logits, loss = original_forward(self, *args, **kwargs)
        if torch.is_grad_enabled():
            calls.append(1)
            if len(calls) == 4:
                loss = loss * float("nan")
        return logits, loss

    monkeypatch.setattr(GPT, "forward", breaking)
    ctx, rows = ctx_factory(steps=10, eval_interval=2)

    with pytest.raises(LabError) as caught:
        train_gpt(ctx)

    assert caught.value.code == "loss_not_finite"
    assert "step 4" in caught.value.message
    assert "learning rate" in caught.value.hint
    assert [row["step"] for row in rows if row["type"] == "run.step"] == [1, 2, 3]
    text = (ctx.store.root / ctx.run.id / "metrics.jsonl").read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert all(math.isfinite(row["loss"]) for row in rows if row["type"] == "run.step")
