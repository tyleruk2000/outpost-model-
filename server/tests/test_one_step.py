"""One training step, taken apart: the sandbox step is the loop's own step, and its
numbers add up."""

from shared_deletion import delete_item
import math
import shutil
import threading

import pytest
import torch
from conftest import TINY_RUN_CONFIG
from test_kinds import dummy_kind  # noqa: F401 (a fixture)
from test_queue import gate  # noqa: F401 (a fixture)
from test_runs_api import wait_for

from modellab.datasets.store import create_dataset
from modellab.kinds.base import TrainContext
from modellab.model.gpt import GPT, GPTConfig
from modellab.tokenisers.store import create_tokeniser
from modellab.training import one_step
from modellab.training.loop import train_gpt
from modellab.training.runs import RunStore
from modellab.training.worker import prepare_inputs

# Small batches keep the module quick; four windows are all the response shows anyway.
CONFIG = {
    **TINY_RUN_CONFIG,
    "batch_size": 4,
    "steps": 4,
    "warmup_steps": 2,
    "eval_interval": 4,
    "checkpoint_interval": 2,
    "snapshot_interval": 3,
}


def train_by_hand(lab, resume: tuple[dict, int] | None = None, *, stop_after=None, **change) -> dict:
    """A tiny GPT trained by the loop itself on the whole sample (the inputs the worker
    would prepare), with `change` made to `CONFIG`: its id, config, each step's loss
    and its store. With `resume`, (a run this made, a checkpoint step), that run is
    carried on from the checkpoint instead, as the worker would carry it on."""
    store = RunStore(lab.data_dir)
    if resume is None:
        dataset = create_dataset(lab.data_dir, "Sample", None)
        tokeniser = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
        config = {**CONFIG, "dataset_id": dataset.id, "tokeniser_id": tokeniser.id, **change}
        stored = store.create("gpt", config)
    else:
        stored, config = store.get(resume[0]["id"]), resume[0]["config"]
    inputs = prepare_inputs(lab.data_dir, config)
    rows: list[dict] = []
    ctx = TrainContext(
        run=stored,
        store=store,
        data_dir=lab.data_dir,
        tokeniser=inputs.tokeniser,
        train_ids=inputs.train_ids,
        val_ids=inputs.val_ids,
        device="cpu",
        report=lambda row: (store.append_metric(stored.id, row), rows.append(row)),
        wait_if_paused=lambda: None,
        should_stop=lambda: stop_after is not None and store.get(stored.id, measure=False).step >= stop_after,
        resume_step=resume[1] if resume else None,
    )
    train_gpt(ctx)
    store.set_status(stored.id, "finished")
    losses = {row["step"]: row["loss"] for row in rows if row["type"] == "run.step"}
    return {"id": stored.id, "config": config, "losses": losses, "store": store}


@pytest.fixture(scope="module")
def run(trained_lab) -> dict:
    """The run most tests read: full checkpoints at steps 2 and 4, and a snapshot (the
    weights alone) at step 3."""
    trained = train_by_hand(trained_lab)
    info = trained["store"].get(trained["id"])
    assert (info.checkpoints, info.snapshots) == ([2, 4], [3])
    return trained


def take(lab, run_id: str, **body):
    """POST a one-step request with `body` and return the response."""
    return lab.client.post(f"/api/runs/{run_id}/one-step", json=body)


def ok(lab, run_id: str, **body) -> dict:
    response = take(lab, run_id, **body)
    assert response.status_code == 200, response.json()
    return response.json()


def saved_weights(run: dict, step: int) -> dict:
    """The weights the run saved after `step`, from its checkpoint or its snapshot."""
    store: RunStore = run["store"]
    path = store.checkpoint_path(run["id"], step)
    if not path.exists():
        path = store.snapshot_path(run["id"], step)
    return torch.load(path, map_location="cpu", weights_only=True)["model"]


# The step is the loop's own step


@pytest.mark.parametrize("weight", ["largest", {"parameter": "blocks.0.attn.qkv.weight", "index": [3, 7]}])
def test_one_step_from_a_checkpoint_is_the_loops_next_step(trained_lab, run, weight):
    result = ok(trained_lab, run["id"], step=2, steps=1, weight=weight)

    # The loss the loop reported at step 3, and the weight as the loop left it.
    assert result["step"] == 3
    assert result["forward"]["loss"] == pytest.approx(run["losses"][3], abs=1e-6)
    update = result["update"]
    after = saved_weights(run, 3)[update["parameter"]][tuple(update["index"])].item()
    assert update["new_value"] == pytest.approx(after, abs=1e-6)
    assert update["t"] == 3


def test_two_steps_from_a_checkpoint_are_the_loops_next_two(trained_lab, run):
    result = ok(trained_lab, run["id"], step=2, steps=2, weight={"parameter": "ln_f.weight", "index": [5]})

    assert [row["loss_before"] for row in result["history"]] == pytest.approx(
        [run["losses"][3], run["losses"][4]], abs=1e-6
    )
    after = saved_weights(run, 4)["ln_f.weight"][5].item()
    assert result["update"]["new_value"] == pytest.approx(after, abs=1e-6)


def test_new_value_is_the_adamw_update_from_the_reported_numbers(trained_lab, run):
    for weight in ("largest", {"parameter": "blocks.1.mlp.fc.weight", "index": [0, 0]}):
        update = ok(trained_lab, run["id"], step=2, steps=1, weight=weight)["update"]
        beta1, beta2, eps, t = update["beta1"], update["beta2"], update["eps"], update["t"]
        lr, decay, g = update["lr"], update["weight_decay"], update["grad_after_clip"]

        m = beta1 * update["m_before"] + (1 - beta1) * g
        v = beta2 * update["v_before"] + (1 - beta2) * g * g
        assert update["m"] == pytest.approx(m, rel=1e-5, abs=1e-12)
        assert update["v"] == pytest.approx(v, rel=1e-5, abs=1e-15)
        m_hat, v_hat = m / (1 - beta1**t), v / (1 - beta2**t)
        assert update["m_hat"] == pytest.approx(m_hat, rel=1e-5, abs=1e-12)
        assert update["v_hat"] == pytest.approx(v_hat, rel=1e-5, abs=1e-15)
        step_size = lr * m_hat / (math.sqrt(v_hat) + eps)
        assert update["step_size"] == pytest.approx(step_size, rel=1e-4, abs=1e-12)
        decay_term = update["value"] * lr * decay
        assert update["value"] - update["new_value"] == pytest.approx(step_size + decay_term, rel=1e-4, abs=1e-9)

        # The arithmetic is written out with those numbers in it.
        lines = update["arithmetic"]
        assert [set(line) for line in lines] == [{"label", "expression", "value"}] * len(lines)
        labels = [line["label"] for line in lines]
        assert labels[:2] == ["gradient after clipping", "first moment"]
        assert labels[-1] == "new value"
        by_label = {line["label"]: line for line in lines}
        assert by_label["first moment"]["value"] == update["m"]
        assert by_label["new value"]["value"] == update["new_value"]
        assert one_step.number(beta1) in by_label["first moment"]["expression"]
        assert one_step.number(update["m_before"]) in by_label["first moment"]["expression"]


def test_the_weight_decay_term_is_in_the_new_value(trained_lab, run):
    # The matrix weight furthest from zero, where the decay term is largest.
    table = saved_weights(run, 2)["tok_emb.weight"]
    index = [int(i) for i in torch.unravel_index(table.abs().argmax(), table.shape)]
    update = ok(trained_lab, run["id"], step=2, steps=1, weight={"parameter": "tok_emb.weight", "index": index})["update"]
    decay_term = update["value"] * update["lr"] * update["weight_decay"]
    assert abs(decay_term) > 0.005 * abs(update["step_size"])

    moved = update["value"] - update["new_value"]
    assert moved == pytest.approx(update["step_size"] + decay_term, rel=1e-5)
    assert moved != pytest.approx(update["step_size"], rel=1e-5)  # the decay term shows


def test_the_whole_model_and_optimiser_after_the_steps_are_the_loops(trained_lab, run):
    ok(trained_lab, run["id"], step=2, steps=1)
    model = one_step._session.model.state_dict()
    snapshot = saved_weights(run, 3)
    assert model.keys() == snapshot.keys()
    for name, tensor in snapshot.items():
        assert torch.allclose(model[name], tensor, rtol=0, atol=1e-6), name

    ok(trained_lab, run["id"], step=2, steps=2)
    saved = torch.load(run["store"].checkpoint_path(run["id"], 4), map_location="cpu", weights_only=True)
    model = one_step._session.model.state_dict()
    for name, tensor in saved["model"].items():
        assert torch.allclose(model[name], tensor, rtol=0, atol=1e-6), name
    optimiser = one_step._session.optimiser.state_dict()
    for number, state in saved["optimiser"]["state"].items():
        for part in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.allclose(optimiser["state"][number][part], state[part], rtol=0, atol=1e-7), (number, part)


def test_the_largest_weight_has_the_largest_gradient_before_clipping(trained_lab, run):
    result = ok(trained_lab, run["id"], step=2, steps=1)
    update = result["update"]
    norms = {layer["name"]: layer["grad_norm"] for layer in result["backward"]["layers"]}
    assert abs(update["grad"]) <= norms[update["parameter"]] + 1e-9
    # Clipping scales every gradient by the same factor.
    if result["backward"]["clipped"]:
        scale = result["backward"]["clip_at"] / (result["backward"]["total_norm"] + 1e-6)
        assert update["grad_after_clip"] == pytest.approx(update["grad"] * scale, rel=1e-5)
    else:
        assert update["grad_after_clip"] == update["grad"]


def test_largest_gradient_picks_the_single_largest_number_across_parameters():
    model = GPT(GPTConfig(vocab_size=10, n_layer=1, n_head=2, n_embd=8, block_size=4))
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.01)
    model.blocks[0].mlp.fc.weight.grad[5, 2] = -3.0
    model.ln_f.bias.grad[1] = 2.5

    assert one_step.largest_gradient(model) == ("blocks.0.mlp.fc.weight", [5, 2])


# The rest of the report


def test_the_report_shows_the_batch_forward_and_backward(trained_lab, run):
    result = ok(trained_lab, run["id"], step=2, steps=1)
    T = CONFIG["block_size"]

    assert (result["dropout"], result["batch_size"]) == (0.0, 4)
    assert len(result["batch"]) == 4
    for window in result["batch"]:
        inputs, targets = window["inputs"], window["targets"]
        assert len(inputs) == len(targets) == T
        assert set(inputs[0]) == {"id", "text"}
        # The targets are the inputs shifted one place left.
        assert [token["id"] for token in inputs[1:]] == [token["id"] for token in targets[:-1]]
    per_position = result["forward"]["per_position"]
    assert [len(row) for row in per_position] == [T] * 4
    # All four windows are the whole batch here, so the loss is their mean.
    mean = sum(map(sum, per_position)) / (4 * T)
    assert mean == pytest.approx(result["forward"]["loss"], rel=1e-5)

    backward = result["backward"]
    names = [layer["name"] for layer in backward["layers"]]
    # From the output back to the embeddings; the tied matrix once, at the output end.
    assert names[0] == "tok_emb.weight" and "shared" in backward["layers"][0]["note"]
    assert names[1:3] == ["ln_f.bias", "ln_f.weight"]
    assert names[3] == "blocks.1.mlp.proj.bias"
    assert names[-1] == "pos_emb.weight"
    assert sorted(names) == sorted(parameter["name"] for parameter in result["parameters"])
    total = math.sqrt(sum(layer["grad_norm"] ** 2 for layer in backward["layers"]))
    assert backward["total_norm"] == pytest.approx(total, rel=1e-5)
    assert backward["clip_at"] == CONFIG["grad_clip"]
    assert backward["clipped"] == (backward["total_norm"] > backward["clip_at"])

    assert result["after"]["loss_before"] == pytest.approx(result["forward"]["loss"], abs=1e-6)
    assert result["history"] == [result["after"]]


def test_one_dimensional_parameters_are_not_decayed(trained_lab, run):
    flat = ok(trained_lab, run["id"], step=2, steps=1, weight={"parameter": "ln_f.weight", "index": [0]})["update"]
    assert (flat["decayed"], flat["weight_decay"]) == (False, 0.0)
    matrix = ok(trained_lab, run["id"], step=2, steps=1, weight={"parameter": "tok_emb.weight", "index": [1, 2]})
    assert (matrix["update"]["decayed"], matrix["update"]["weight_decay"]) == (True, CONFIG["weight_decay"])
    parameters = {parameter["name"]: parameter for parameter in matrix["parameters"]}
    assert parameters["ln_f.weight"] == {"name": "ln_f.weight", "shape": [64], "decayed": False}
    assert parameters["tok_emb.weight"]["decayed"] is True


def test_a_fresh_model_learns_from_one_step(trained_lab, run):
    result = ok(trained_lab, run["id"], step=None, steps=1)

    assert result["step"] == 1 and result["update"]["t"] == 1
    assert (result["update"]["m_before"], result["update"]["v_before"]) == (0.0, 0.0)
    assert result["after"]["loss_after"] < result["after"]["loss_before"]
    # A new run's first step: the same starting weights and the same first batch.
    store: RunStore = run["store"]
    first = [row for row in store.read_metrics(run["id"]) if row.get("step") == 1 and row["type"] == "run.step"]
    assert result["forward"]["loss"] == pytest.approx(first[0]["loss"], abs=1e-6)


def test_with_dropout_the_sandbox_matches_legacy_continue_and_repeats_exactly(trained_lab):
    # The sandbox starts a fresh dropout stream, as Continue did for older saves.
    trained = train_by_hand(trained_lab, dropout=0.2, steps=2, checkpoint_interval=1, snapshot_interval=0, stop_after=1)
    body = {"step": 1, "steps": 1, "weight": {"parameter": "blocks.0.mlp.fc.weight", "index": [1, 1]}}
    first = ok(trained_lab, trained["id"], **body)

    path = trained["store"].checkpoint_path(trained["id"], 1)
    legacy = torch.load(path, map_location="cpu", weights_only=True)
    assert legacy.pop("training_rng")["dropout"] == "recorded"
    del legacy["cpu_rng"]
    torch.save(legacy, path)
    one_step.forget_session()  # calculate again from a save without the newer RNG members
    again = ok(trained_lab, trained["id"], **body)
    trained = train_by_hand(trained_lab, resume=(trained, 1))

    assert first == again and first["dropout"] == 0.2
    assert first["forward"]["loss"] == pytest.approx(trained["losses"][2], abs=1e-6)
    after = saved_weights(trained, 2)["blocks.0.mlp.fc.weight"][1, 1].item()
    assert first["update"]["new_value"] == pytest.approx(after, abs=1e-6)
    # The losses before and after are both measured with dropout off, so they compare.
    assert first["after"]["loss_before"] != first["forward"]["loss"]
    assert first["after"]["loss_after"] < first["after"]["loss_before"]


def test_several_steps_give_a_history_and_repeat_exactly(trained_lab, run):
    body = {"step": None, "steps": 3, "seed": 7}
    first = ok(trained_lab, run["id"], **body)
    one_step.forget_session()
    again = ok(trained_lab, run["id"], **body)

    assert len(first["history"]) == 3 and first["step"] == 3
    assert first["history"][-1] == first["after"]
    assert first == again


def test_a_seed_draws_each_steps_batch_from_its_own_generator(trained_lab, run):
    two = ok(trained_lab, run["id"], step=2, steps=2, seed=5)
    one = ok(trained_lab, run["id"], step=2, steps=1, seed=6)
    # Step k's batch comes from seed + k, whatever the weights.
    assert two["batch"] == one["batch"]
    own = ok(trained_lab, run["id"], step=2, steps=1)
    assert own["batch"] != one["batch"]


def test_nothing_is_written_to_the_run(trained_lab, run):
    directory = trained_lab.data_dir / "runs" / run["id"]

    def files() -> dict:
        return {
            str(path.relative_to(directory)): (path.stat().st_mtime_ns, path.stat().st_size)
            for path in directory.rglob("*")
        }

    before = files()
    ok(trained_lab, run["id"], step=2, steps=2)
    ok(trained_lab, run["id"], step=None, steps=1)
    assert files() == before


# Refusals


def test_a_snapshot_step_needs_a_full_checkpoint(trained_lab, run):
    response = take(trained_lab, run["id"], step=3, steps=1)
    assert (response.status_code, response.json()["error"]["code"]) == (409, "needs_full_checkpoint")
    response = take(trained_lab, run["id"], step=7, steps=1)
    assert response.json()["error"]["code"] == "checkpoint_not_found"


@pytest.mark.parametrize(
    "weight",
    [
        {"parameter": "no.such.weight", "index": [0]},
        {"parameter": "ln_f.weight", "index": [64]},
        {"parameter": "ln_f.weight", "index": [-1]},
        {"parameter": "tok_emb.weight", "index": [0]},
    ],
)
def test_a_weight_that_is_not_there_is_refused(trained_lab, run, weight):
    response = take(trained_lab, run["id"], step=2, steps=1, weight=weight)
    assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_weight")


@pytest.mark.parametrize("steps", [0, 21])
def test_steps_are_one_to_twenty(trained_lab, run, steps):
    assert take(trained_lab, run["id"], step=2, steps=steps).status_code == 422


def test_an_unknown_run_is_not_found(trained_lab):
    assert take(trained_lab, "0123456789ab", step=None).json()["error"]["code"] == "run_not_found"


def test_a_kind_without_the_ability_is_refused(lab, dummy_kind):  # noqa: F811
    stored = RunStore(lab.data_dir).create("dummy", {"steps": 3})
    response = take(lab, stored.id, step=None)
    assert response.json()["error"]["code"] == "ability_unavailable"
    assert "one training step" in response.json()["error"]["message"]


def test_a_run_whose_dataset_is_gone_says_so(lab):
    from test_runs_api import sample_config

    config = sample_config(lab)
    stored = RunStore(lab.data_dir).create("gpt", config)
    RunStore(lab.data_dir).set_status(stored.id, "stopped")
    assert take(lab, stored.id, step=None).status_code == 200
    # The prepared inputs are kept for the latest run; a dataset removed since is still noticed.
    shutil.rmtree(lab.data_dir / "datasets" / config["dataset_id"])

    response = take(lab, stored.id, step=None)

    error = response.json()["error"]
    assert error["code"] == "dataset_not_found"
    assert "no longer" in error["message"] and stored.id in error["message"]


def test_a_run_whose_tokeniser_is_gone_says_so(lab):
    from test_runs_api import sample_config

    config = sample_config(lab)
    stored = RunStore(lab.data_dir).create("gpt", config)
    RunStore(lab.data_dir).set_status(stored.id, "stopped")
    shutil.rmtree(lab.data_dir / "tokenisers" / config["tokeniser_id"])

    error = take(lab, stored.id, step=None).json()["error"]
    assert error["code"] == "tokeniser_not_found" and "no longer" in error["message"]


def test_one_step_leaves_the_global_random_state_as_it_was(trained_lab, run):
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    ok(trained_lab, run["id"], step=None, steps=1)
    assert torch.equal(torch.rand(3), expected)


# The stepped model is kept between requests


@pytest.fixture(scope="module")
def dropout_run(trained_lab) -> dict:
    """A run with dropout on, with full checkpoints at steps 1 and 2."""
    return train_by_hand(trained_lab, dropout=0.2, steps=2, checkpoint_interval=1, snapshot_interval=0)


@pytest.fixture
def count_steps(monkeypatch) -> list[int]:
    """Counts the training steps One step takes (one entry per forward and backward)."""
    calls: list[int] = []
    real = one_step.compute_gradients

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(one_step, "compute_gradients", counting)
    return calls


@pytest.mark.parametrize("which", ["run", "dropout_run"])
def test_a_continued_session_answers_as_a_cold_start_would(trained_lab, request, which, count_steps):
    trained = request.getfixturevalue(which)
    one_step.forget_session()
    for steps in (1, 2, 3):
        continued = ok(trained_lab, trained["id"], step=1 if which == "dropout_run" else 2, steps=steps, seed=None)
    assert len(count_steps) == 3  # one more step each time

    one_step.forget_session()
    cold = ok(trained_lab, trained["id"], step=1 if which == "dropout_run" else 2, steps=3, seed=None)
    assert len(count_steps) == 6
    assert continued == cold


def test_another_weight_at_the_same_step_takes_no_step(trained_lab, run, count_steps):
    one_step.forget_session()
    ok(trained_lab, run["id"], step=2, steps=2)
    weight = {"parameter": "blocks.1.attn.proj.weight", "index": [2, 5]}
    reused = ok(trained_lab, run["id"], step=2, steps=2, weight=weight)
    assert len(count_steps) == 2

    one_step.forget_session()
    assert reused == ok(trained_lab, run["id"], step=2, steps=2, weight=weight)


def test_fewer_steps_or_another_view_starts_afresh(trained_lab, run, count_steps):
    one_step.forget_session()
    ok(trained_lab, run["id"], step=2, steps=3)
    ok(trained_lab, run["id"], step=2, steps=2)  # fewer: afresh
    assert len(count_steps) == 5
    ok(trained_lab, run["id"], step=2, steps=3, seed=4)  # another seed: afresh
    ok(trained_lab, run["id"], step=None, steps=1)  # another starting point: afresh
    assert len(count_steps) == 9


def test_many_steps_of_a_big_model_at_once_are_refused(lab):
    from test_runs_api import sample_config

    config = sample_config(lab, n_layer=4, n_embd=256, n_head=4)
    stored = RunStore(lab.data_dir).create("gpt", config)
    RunStore(lab.data_dir).set_status(stored.id, "stopped")

    response = take(lab, stored.id, step=None, steps=one_step.BIG_MODEL_STEPS + 1)

    error = response.json()["error"]
    assert error["code"] == "too_many_steps" and "one at a time" in error["hint"]


def test_refused_request_keeps_the_previous_dropout_session(trained_lab, dropout_run, count_steps, monkeypatch):
    one_step.forget_session()
    run_id = dropout_run["id"]
    ok(trained_lab, run_id, step=1, steps=1)
    monkeypatch.setattr(one_step, "BIG_MODEL", 0)
    refused = take(trained_lab, run_id, step=1, steps=7, seed=91)
    assert refused.json()["error"]["code"] == "too_many_steps"
    continued = ok(trained_lab, run_id, step=1, steps=2)
    assert len(count_steps) == 2
    one_step.forget_session()
    assert ok(trained_lab, run_id, step=1, steps=2) == continued


def test_the_session_is_forgotten_when_its_run_is_continued_or_deleted(lab, ctx_factory):
    from test_kinds import trained_run
    from test_runs_api import wait_for_status

    stored = trained_run(lab, ctx_factory, steps=2, checkpoint_interval=1)
    ok(lab, stored.id, step=1, steps=1)
    assert one_step._session is not None
    # Carried on: steps after its checkpoint are taken again, and rewritten.
    RunStore(lab.data_dir).set_status(stored.id, "stopped")
    assert lab.client.post(f"/api/runs/{stored.id}/continue").status_code == 200
    assert one_step._session is None
    wait_for_status(lab.client, stored.id, "finished", "failed")

    ok(lab, stored.id, step=1, steps=1)
    assert delete_item(lab.client, "run", stored.id).status_code == 200
    assert one_step._session is None


def test_the_session_is_forgotten_when_a_run_is_rewound(trained_lab, run):
    ok(trained_lab, run["id"], step=2, steps=1)
    from modellab.kinds import registry

    registry.forget_adapters("0123456789ab")  # another run's: kept
    assert one_step._session is not None
    registry.forget_adapters(run["id"])
    assert one_step._session is None


def test_the_session_is_forgotten_when_the_lab_shuts_down(tmp_path):
    from conftest import TEST_HOSTS
    from fastapi.testclient import TestClient
    from test_runs_api import sample_config

    from modellab.app import create_app

    with TestClient(create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS)) as client:

        class Lab:
            pass

        here = Lab()
        here.client, here.data_dir = client, tmp_path / "data"
        stored = RunStore(here.data_dir).create("gpt", sample_config(here))
        RunStore(here.data_dir).set_status(stored.id, "stopped")
        ok(here, stored.id, step=None, steps=1)
        assert one_step._session is not None
    assert one_step._session is None


# PyTorch's shared random generator


class Held:
    """Hold the request between drawing the batch and starting the forward pass."""

    def __init__(self, monkeypatch) -> None:
        self.inside = threading.Event()
        self.release = threading.Event()
        real = one_step._take_step

        def held(*args, **kwargs):
            self.inside.set()
            assert self.release.wait(30)
            return real(*args, **kwargs)

        monkeypatch.setattr(one_step, "_take_step", held)

    def run(self, data_dir, run_id: str, **body) -> tuple[threading.Thread, dict]:
        """Start a cold One step request on its own thread; returns it and where its answer goes."""
        one_step.forget_session()
        answer: dict = {}

        def request() -> None:
            answer.update(one_step.one_step(data_dir, run_id, body.get("step"), None, 1, "largest"))

        thread = threading.Thread(target=request)
        thread.start()
        assert self.inside.wait(30)
        return thread, answer


def test_a_run_started_during_one_step_gets_its_own_first_weights_and_loss(trained_lab, run, monkeypatch):
    alone = train_by_hand(trained_lab, dropout=0.1, steps=1, checkpoint_interval=1, snapshot_interval=0)

    held = Held(monkeypatch)
    sandbox, _ = held.run(trained_lab.data_dir, run["id"], step=2)
    result: dict = {}
    trainer = threading.Thread(
        target=lambda: result.update(
            train_by_hand(trained_lab, dropout=0.1, steps=1, checkpoint_interval=1, snapshot_interval=0)
        ),
        name="trainer",
    )
    trainer.start()
    try:
        trainer.join(5)
        assert not trainer.is_alive(), "A dropout-free sandbox blocked independent training"
    finally:
        held.release.set()
        sandbox.join(30)
        trainer.join(30)

    assert result["losses"][1] == alone["losses"][1]
    for name, tensor in saved_weights(alone, 1).items():
        assert torch.equal(saved_weights(result, 1)[name], tensor), name


def test_loading_a_model_during_one_step_does_not_change_its_answer(trained_lab, run, dropout_run, monkeypatch):
    from modellab.kinds import registry

    one_step.forget_session()
    expected = one_step.one_step(trained_lab.data_dir, dropout_run["id"], None, None, 1, "largest")
    registry.forget_adapters(run["id"])

    held = Held(monkeypatch)
    sandbox, answer = held.run(trained_lab.data_dir, dropout_run["id"], step=None)
    loader = threading.Thread(target=lambda: registry.load_adapter(trained_lab.data_dir, run["id"], 2))
    loader.start()
    try:
        loader.join(5)
        assert not loader.is_alive(), "Loading was blocked outside the dropout forward pass"
    finally:
        held.release.set()
        sandbox.join(30)
        loader.join(30)

    assert answer == expected


def test_one_step_says_when_a_training_runs_dropout_may_have_disturbed_it(trained_lab, run, dropout_run):
    def body(run_id):
        one_step.forget_session()
        return one_step.one_step(trained_lab.data_dir, run_id, None, None, 1, "largest", lambda: True)

    disturbed = body(dropout_run["id"])
    assert disturbed["deterministic"] is False and "random generator" in disturbed["note"]
    # Without dropout of its own, nothing it does depends on the generator once built.
    assert body(run["id"])["deterministic"] is True
    quiet = ok(trained_lab, dropout_run["id"], step=None)
    assert (quiet["deterministic"], quiet["note"]) == (True, None)


def test_the_worker_says_when_a_run_trains_on_the_cpu_with_dropout(lab, gate):  # noqa: F811
    worker = lab.app.state.worker
    plain = lab.client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "device": "cpu"}}).json()
    assert worker.shares_cpu_generator() is False
    gate.open(plain["id"])
    wait_for(lambda: worker.active_run_id is None)
    dropping = lab.client.post(
        "/api/runs", json={"kind": "gate", "config": {"steps": 3, "device": "cpu", "dropout": 0.1}}
    ).json()
    assert worker.shares_cpu_generator() is True
    gate.open(dropping["id"])
    wait_for(lambda: worker.active_run_id is None)
    assert worker.shares_cpu_generator() is False


def test_with_clipping_off_the_arithmetic_says_so(lab):
    from test_runs_api import sample_config

    stored = RunStore(lab.data_dir).create("gpt", sample_config(lab, grad_clip=0.0, batch_size=4))
    RunStore(lab.data_dir).set_status(stored.id, "stopped")
    result = ok(lab, stored.id, step=None)
    assert result["backward"]["clipped"] is False
    line = result["update"]["arithmetic"][0]
    assert "switched off" in line["expression"] and "within" not in line["expression"]

def test_loading_cold_checkpoint_preserves_the_training_rng(trained_lab, run):
    from modellab.kinds import registry

    registry.forget_adapters(run["id"])
    before = torch.get_rng_state()
    registry.load_adapter(trained_lab.data_dir, run["id"], 2)
    assert torch.equal(torch.get_rng_state(), before)


def test_active_dropout_training_and_one_step_keep_both_streams(trained_lab, dropout_run, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from modellab.training import loop

    settings = dict(dropout=0.2, steps=1, checkpoint_interval=1, snapshot_interval=0)
    baseline = train_by_hand(trained_lab, **settings)
    def sandbox():
        one_step.forget_session()
        return one_step.one_step(trained_lab.data_dir, dropout_run["id"], 1, None, 1, "largest")
    expected_step = sandbox()
    trainer_ready, start_batch = threading.Event(), threading.Event()
    attempting, entered = threading.Event(), threading.Event()
    sandbox_forward, finish_forward = threading.Event(), threading.Event()
    batch, compute, forward = loop.get_batch, loop.compute_gradients, GPT.forward

    def held_batch(*args, **kwargs):
        if threading.current_thread().name.startswith("trainer"):
            trainer_ready.set()
            assert start_batch.wait(10)
        return batch(*args, **kwargs)

    def training_gradients(*args, **kwargs):
        if threading.current_thread().name.startswith("trainer"):
            attempting.set()
        return compute(*args, **kwargs)

    def held_forward(model, *args, **kwargs):
        if model.training and threading.current_thread().name.startswith("sandbox"):
            sandbox_forward.set()
            assert finish_forward.wait(10)
        if model.training and threading.current_thread().name.startswith("trainer"):
            entered.set()
        return forward(model, *args, **kwargs)

    monkeypatch.setattr(loop, "get_batch", held_batch)
    monkeypatch.setattr(loop, "compute_gradients", training_gradients)
    monkeypatch.setattr(GPT, "forward", held_forward)
    with ThreadPoolExecutor(1, "trainer") as trainer, ThreadPoolExecutor(1, "sandbox") as viewer:
        training = trainer.submit(train_by_hand, trained_lab, **settings)
        try:
            assert trainer_ready.wait(10)
            step = viewer.submit(sandbox)
            assert sandbox_forward.wait(10)
            start_batch.set()
            assert attempting.wait(10)
            assert not entered.wait(0.2), "Training drew dropout from the borrowed session stream"
        finally:
            finish_forward.set()
            start_batch.set()
        actual = training.result(timeout=10)
        assert step.result(timeout=10) == expected_step
    assert actual["losses"] == baseline["losses"]
    weights = saved_weights(actual, 1)
    for name, tensor in saved_weights(baseline, 1).items():
        assert torch.equal(tensor, weights[name]), name
