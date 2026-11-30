"""Check the lesson against the actual modules in a separate forward pass."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest
import torch
from test_kinds import trained_run as train
from test_locations import add as add_location

from modellab.kinds import registry
from modellab.training.runs import RunStore


def calculate(lab, run, **body):
    return lab.client.post(f"/api/runs/{run}/neurons/calculation", json={"layer": 0, "neuron": 0, **body})


def oracle(lab, run, step, ids, position, layer, neuron):
    adapter = registry.load_adapter(lab.data_dir, run, step)
    # Observe the ordinary whole-model call on a private copy. Nothing replays its attention here.
    model = deepcopy(adapter.model)
    mlp = model.blocks[layer].mlp
    seen = {}
    def record_fc(module, args, out):
        seen["inputs"] = args[0][0, position]
        seen["pre_activation"] = out[0, position, neuron]
    def record_proj(module, args):
        seen["activation"] = args[0][0, position, neuron]
    with torch.inference_mode(), mlp.fc.register_forward_hook(record_fc), mlp.proj.register_forward_pre_hook(record_proj):
        model(torch.tensor([ids]))
        seen["weights"] = mlp.fc.weight[neuron]
        seen["bias"] = mlp.fc.bias[neuron]
        seen["products"] = seen["inputs"] * seen["weights"]
        seen["weighted_sum"] = seen["products"].sum()
    return {key: value.tolist() for key, value in seen.items()}


@pytest.mark.parametrize("residual,norm", [(True, True), (True, False), (False, True), (False, False)])
def test_saved_step_matches_every_value_of_the_full_forward_pass(lab, ctx_factory, residual, norm):
    run = train(lab, ctx_factory, use_residual=residual, use_layer_norm=norm, snapshot_interval=2)
    weights = list((lab.data_dir / "runs" / run.id).rglob("*.pt"))
    before = [hashlib.sha256(path.read_bytes()).digest() for path in weights]
    for text, step, layer, neuron, position in [("first", 2, 0, 5, 1), ("another", 4, 1, 31, 4)]:
        adapter = registry.load_adapter(lab.data_dir, run.id, step)
        ids = adapter.tokeniser.encode(text)
        response = calculate(lab, run.id, text=text, step=step, position=position, layer=layer, neuron=neuron)
        assert response.status_code == 200, response.text
        result = response.json()
        assert (result["run_id"], result["step"], result["position"], result["layer"], result["neuron"]) == (run.id, step, position, layer, neuron)
        assert result["activation_function"] == "gelu"
        assert result["tokens"] == [{"id": i, "text": adapter.tokeniser.token_text(i)} for i in ids]
        assert result["dimensions"] == {"input_width": adapter.model.config.n_embd, "neurons": adapter.model.blocks[layer].mlp.fc.out_features,
                                        "layers": adapter.model.config.n_layer, "context": adapter.model.config.block_size}
        assert result["uses_residual"] == residual and result["uses_layer_norm"] == norm
        for key, value in oracle(lab, run.id, step, ids, position, layer, neuron).items():
            assert result[key] == pytest.approx(value, abs=1e-6), key
        assert result["pre_activation"] == pytest.approx(sum(result["products"]) + result["bias"], abs=1e-6)
    assert weights and before == [hashlib.sha256(path.read_bytes()).digest() for path in weights]


@pytest.mark.parametrize("body,code", [
    ({}, "bad_prompt"), ({"ids": [], "text": "a"}, "bad_prompt"), ({"text": ""}, "empty_prompt"),
    ({"ids": [-1]}, "bad_token"), ({"ids": [0], "position": 1}, "bad_position"),
    ({"ids": [0], "layer": -1}, "bad_neuron"), ({"ids": [0], "neuron": 10000}, "bad_neuron"),
    ({"ids": [0], "step": 1000}, "checkpoint_not_found"),
])
def test_invalid_request(trained_lab, trained_run, body, code):
    response = calculate(trained_lab, trained_run["id"], **body)
    assert response.status_code in (400, 404) and response.json()["error"]["code"] == code


def test_concurrent_calculations_keep_their_own_context(trained_lab, trained_run):
    run = trained_run["id"]
    context = trained_run["config"]["block_size"]
    prompts = [[1, 2], [3] * context + [4, 5]]
    registry.load_adapter(trained_lab.data_dir, run, None)  # both requests share this adapter
    barrier = Barrier(2)
    def request(ids):
        barrier.wait(timeout=5)
        response = calculate(trained_lab, run, ids=ids)
        assert response.status_code == 200, response.text
        return response.json()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(request, prompts))
    for ids, result in zip(prompts, results, strict=True):
        assert result["truncated"] == (len(ids) > context)
        retained = ids[-context:]
        assert [t["id"] for t in result["tokens"]] == retained
        assert result["position"] == len(retained) - 1
        expected = oracle(trained_lab, run, result["step"], retained, len(retained) - 1, 0, 0)
        assert result["inputs"] == pytest.approx(expected["inputs"], abs=1e-6)


def test_attention_only(lab, ctx_factory):
    run = train(lab, ctx_factory, use_mlp=False)
    assert calculate(lab, run.id, text="abc").json()["error"]["code"] == "ability_unavailable"


def test_another_kind_even_if_it_advertises_neurons(lab, monkeypatch):
    from test_kinds import DummyKind, DummyAdapter
    monkeypatch.setattr(DummyAdapter, "describe", lambda self: {"kind": "dummy", "abilities": ["neurons"]})
    registry.register(DummyKind())
    try:
        store = RunStore(lab.data_dir)
        run = store.create("dummy", {"steps": 3})
        torch.save({"table": torch.zeros(26, 4)}, store.checkpoint_path(run.id, 3))
        error = calculate(lab, run.id, text="abc").json()["error"]
        assert error["code"] == "ability_unavailable" and "GPT" in error["message"]
    finally:
        registry.unregister("dummy")


def test_non_finite_checkpoint(lab, ctx_factory):
    run = train(lab, ctx_factory)
    path = RunStore(lab.data_dir).checkpoint_path(run.id, 4)
    saved = torch.load(path, weights_only=False)
    saved["model"]["blocks.0.mlp.fc.weight"][0, 0] = float("nan")
    torch.save(saved, path)
    registry.forget_adapters(run.id)
    assert calculate(lab, run.id, ids=[1]).json()["error"]["code"] == "model_not_finite"


def test_disconnected_location_with_warm_adapter(lab, ctx_factory, tmp_path):
    disk = tmp_path / "lesson-disk"
    location = add_location(lab, disk)
    run = train(lab, ctx_factory, checkpoint_location_id=location)
    assert calculate(lab, run.id, ids=[1]).status_code == 200
    disk.rename(tmp_path / "offline")
    response = calculate(lab, run.id, ids=[1])
    assert response.status_code == 409 and "location" in response.json()["error"]["code"]


def test_cold_lesson_cache_preserves_backpropagation(trained_lab, trained_run):
    from modellab.lab import Lab

    run_id = trained_run["id"]
    registry.forget_adapters(run_id)
    assert calculate(trained_lab, run_id, ids=[1, 2]).status_code == 200
    model = Lab(trained_lab.data_dir).load(run_id).model
    logits, _ = model(torch.tensor([[1, 2]]))
    logits.sum().backward()
    assert all(not weight.is_inference() for weight in model.parameters())
    assert model.tok_emb.weight.grad is not None
    model.zero_grad(set_to_none=True)
