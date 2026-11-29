"""`modellab.lab`: using a trained model from a Python prompt, outside the app."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_kinds import DummyKind
from test_kinds import trained_run as train_by_hand

from modellab import lab as lab_module
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.lab import open_lab
from modellab.model.gpt import GPT, Capture, GPTConfig
from modellab.training.runs import RunStore

SERVER = Path(__file__).resolve().parents[1]
PROMPT = "The quick brown fox"


@pytest.fixture
def dummy():
    """The test `DummyKind`, registered for one test."""
    kind = DummyKind()
    registry.register(kind)
    yield kind
    registry.unregister(kind.id)


@pytest.fixture
def shared(trained_lab):
    """The shared app with a trained run (see conftest)."""
    return trained_lab


def test_importing_the_module_starts_nothing_and_leaves_the_app_out():
    script = (
        "import sys, threading\n"
        "before = threading.active_count()\n"
        "import modellab.lab\n"
        "assert 'modellab.app' not in sys.modules, 'modellab.app was imported'\n"
        "assert threading.active_count() == before, 'a thread was started'\n"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=SERVER, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr


def test_open_lab_uses_modellab_data_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_DATA", str(tmp_path / "elsewhere"))
    assert open_lab().data_dir == (tmp_path / "elsewhere").resolve()
    assert open_lab(tmp_path / "given").data_dir == tmp_path / "given"
    # Opening reads and writes nothing.
    assert not (tmp_path / "elsewhere").exists() and not (tmp_path / "given").exists()


def test_runs_lists_the_trained_run(shared, trained_run):
    runs = open_lab(shared.data_dir).runs()
    assert trained_run["id"] in [run.id for run in runs]


def test_load_reproduces_the_top_candidate_explore_shows(shared, trained_run):
    response = shared.client.post("/api/inspect", json={"run_id": trained_run["id"], "text": PROMPT, "parts": ["odds"]})
    assert response.status_code == 200, response.json()
    shown = response.json()["odds"]["raw"][0]

    loaded = open_lab(shared.data_dir).load(trained_run["id"])
    ids = loaded.encode(PROMPT)
    logits, capture = loaded.forward(ids)

    assert logits.shape == (1, len(ids), loaded.config.vocab_size)
    assert int(torch.argmax(logits[0, -1])) == shown["id"]
    assert float(torch.softmax(logits[0, -1], dim=-1).max()) == pytest.approx(shown["prob"], abs=1e-3)
    assert isinstance(capture, Capture) and len(capture.resid) == loaded.config.n_layer + 1
    assert loaded.decode(ids) == PROMPT


def test_loaded_holds_the_model_its_tokeniser_and_adapter(shared, trained_run):
    loaded = open_lab(shared.data_dir).load(trained_run["id"])
    assert isinstance(loaded.model, GPT) and isinstance(loaded.config, GPTConfig)
    assert loaded.model.config is loaded.config
    assert loaded.adapter.model is loaded.model and loaded.adapter.tokeniser is loaded.tokeniser
    assert loaded.step == trained_run["steps_available"][-1] and loaded.run.id == trained_run["id"]
    assert next(loaded.model.parameters()).device.type == "cpu" and not loaded.model.training
    logits, capture = loaded.forward(loaded.encode(PROMPT), capture=False)
    assert capture is None and not logits.requires_grad


def test_load_opens_a_snapshot_step(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    loaded = open_lab(lab.data_dir).load(run.id, step=2)
    assert loaded.step == 2
    saved = torch.load(RunStore(lab.data_dir).snapshot_path(run.id, 2), weights_only=True)
    assert torch.equal(loaded.model.tok_emb.weight, saved["model"]["tok_emb.weight"])


def test_load_reports_a_missing_run(tmp_path):
    with pytest.raises(LabError) as caught:
        open_lab(tmp_path).load("000000000000")
    assert caught.value.code == "run_not_found"


def test_the_usage_example_in_the_docstring_runs(shared, trained_run, monkeypatch, capsys):
    lines = [line[4:] for line in lab_module.__doc__.splitlines() if line.startswith("    ")]
    assert any(".forward(" in line for line in lines), "the docstring has no example"
    monkeypatch.setenv("MODELLAB_DATA", str(shared.data_dir))
    exec(compile("\n".join(lines), "modellab.lab example", "exec"), {})  # noqa: S102 (the docstring's own example)
    assert capsys.readouterr().out.strip()


def test_load_refuses_a_run_of_another_kind(lab, ctx_factory, dummy):
    run = RunStore(lab.data_dir).create("dummy", {"steps": 2})
    ctx, _ = ctx_factory(run=run)
    ctx.tokeniser = ctx.train_ids = ctx.val_ids = None
    dummy.train(ctx)
    with pytest.raises(LabError) as caught:
        open_lab(lab.data_dir).load(run.id)
    assert caught.value.code == "not_a_gpt"
    assert "Counting dummy" in caught.value.message


def test_switch_off_matches_explores_switched_off_odds(shared, trained_run):
    ablation = {"components": [{"kind": "block", "layer": 0}, {"kind": "head", "layer": 1, "head": 1}], "mode": "mean"}
    body = {"run_id": trained_run["id"], "text": PROMPT, "parts": ["odds"], "ablation": ablation}
    shown = shared.client.post("/api/inspect", json=body).json()["odds"]["raw"][0]

    loaded = open_lab(shared.data_dir).load(trained_run["id"])
    edits = loaded.switch_off(ablation["components"], mode="mean")
    logits, _ = loaded.forward(loaded.encode(PROMPT), capture=False, edits=edits)
    probs = torch.softmax(logits[0, -1], dim=-1)
    assert int(probs.argmax()) == shown["id"]
    assert float(probs.max()) == pytest.approx(shown["prob"], abs=1e-3)
    with pytest.raises(LabError) as caught:
        loaded.switch_off([{"kind": "head", "layer": 9, "head": 0}])
    assert caught.value.code == "bad_ablation"


def test_text_is_the_split_training_read(shared, trained_run, monkeypatch):
    from typing import get_type_hints
    from modellab.datasets.shards import TokenSource
    from modellab.lab import Lab, Trainer

    assert get_type_hints(Lab.text)["return"] is TokenSource
    assert get_type_hints(Trainer)["train_ids"] is TokenSource
    assert "source[:1].item()" in Lab.text.__doc__
    monkeypatch.setattr(TokenSource, "tensor", lambda self: pytest.fail("reading a slice materialised the split"))
    lab = open_lab(shared.data_dir)
    train, val = lab.text(trained_run["id"], "train"), lab.text(trained_run["id"], "val")
    assert isinstance(train[:1].item(), int)
    assert len(train) > len(val) > 0
    assert lab.load(trained_run["id"]).decode(train[:20].tolist()) != ""


def test_trainer_takes_the_step_one_step_takes(shared, trained_run):
    step = trained_run["checkpoints"][-1]
    shown = shared.client.post(f"/api/runs/{trained_run['id']}/one-step", json={"step": step}).json()
    trainer = open_lab(shared.data_dir).trainer(trained_run["id"], step=step)
    assert trainer.model.training and trainer.step == step
    assert trainer.model is not open_lab(shared.data_dir).load(trained_run["id"], step).model
    inputs, targets = trainer.next_batch()
    assert [[token["id"] for token in window["inputs"]] for window in shown["batch"]] == inputs[:4].tolist()
    _, loss = trainer.model(inputs, targets)
    assert loss.item() == pytest.approx(shown["forward"]["loss"], abs=1e-4)
    assert trainer.learning_rate(step + 1) == pytest.approx(shown["update"]["lr"])
    # A seed draws another batch, from a generator of its own.
    assert not torch.equal(trainer.next_batch(seed=5)[0], inputs)
