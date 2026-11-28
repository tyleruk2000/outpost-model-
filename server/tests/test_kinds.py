from pathlib import Path

import pytest
import torch

from conftest import TINY_RUN_CONFIG
from modellab.datasets.store import create_dataset, load_split
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.base import TrainContext
from modellab.kinds.gpt_kind import GPTKind
from modellab.kinds.registry import load_adapter
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import create_tokeniser, load_tokeniser
from modellab.training.runs import RunStore


def trained_run(lab, ctx_factory, **config):
    """Train a tiny GPT for a few steps on the sample, with a stored character tokeniser."""
    dataset = create_dataset(lab.data_dir, "Sample", None)
    info = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
    tokeniser = load_tokeniser(lab.data_dir, info.id)
    run = RunStore(lab.data_dir).create(
        "gpt", {**TINY_RUN_CONFIG, "dataset_id": dataset.id, "tokeniser_id": info.id, "steps": 4, **config}
    )
    ctx, _ = ctx_factory(run=run)
    ctx.tokeniser = tokeniser
    ctx.train_ids = torch.tensor(tokeniser.encode(load_split(lab.data_dir, dataset.id, "train")[:3000]))
    ctx.val_ids = torch.tensor(tokeniser.encode(load_split(lab.data_dir, dataset.id, "val")[:1000]))
    GPTKind().train(ctx)
    return ctx.run


# The adapter


def test_forward_returns_attention_and_residual_streams(lab, ctx_factory):
    run = trained_run(lab, ctx_factory)
    adapter = load_adapter(lab.data_dir, run.id, None)
    ids = adapter.tokeniser.encode("To be, or not")
    T, C, H = len(ids), TINY_RUN_CONFIG["n_embd"], TINY_RUN_CONFIG["n_head"]

    out = adapter.forward(ids, {"attn", "resid"})

    assert out["logits"].shape == (T, adapter.tokeniser.vocab_size)
    assert len(out["attn"]) == TINY_RUN_CONFIG["n_layer"]
    assert all(pattern.shape == (H, T, T) for pattern in out["attn"])
    assert len(out["resid"]) == TINY_RUN_CONFIG["n_layer"] + 1
    assert all(stream.shape == (T, C) for stream in out["resid"])
    assert "tok_emb" not in out and "pos_emb" not in out
    assert out["logits"].device.type == "cpu" and not out["logits"].requires_grad


def test_unembed_of_the_last_stream_gives_the_logits(lab, ctx_factory):
    run = trained_run(lab, ctx_factory)
    adapter = load_adapter(lab.data_dir, run.id, None)
    out = adapter.forward(adapter.tokeniser.encode("Hello"), {"resid", "tok_emb", "pos_emb"})

    assert torch.allclose(adapter.unembed(out["resid"][-1]), out["logits"], atol=1e-5)
    assert out["tok_emb"].shape == out["pos_emb"].shape == out["resid"][0].shape


def test_describe_embedding_table_and_generate(lab, ctx_factory):
    run = trained_run(lab, ctx_factory)
    adapter = load_adapter(lab.data_dir, run.id, 4)
    arch = adapter.describe()
    vocab = adapter.tokeniser.vocab_size

    assert arch == {
        "kind": "gpt",
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 64,
        "block_size": 64,
        "vocab_size": vocab,
        "parameters": arch["parameters"],
    }
    assert arch["parameters"] > 0
    assert adapter.embedding_table().shape == (vocab, 64)
    steps = list(adapter.generate(adapter.tokeniser.encode("A"), max_new_tokens=3, seed=1))
    assert [step["index"] for step in steps] == [0, 1, 2]


def test_forward_refuses_a_prompt_longer_than_the_context(lab, ctx_factory):
    run = trained_run(lab, ctx_factory)
    adapter = load_adapter(lab.data_dir, run.id, None)
    with pytest.raises(LabError) as caught:
        adapter.forward([0] * 65, set())
    assert caught.value.code == "bad_prompt"
    assert "64" in caught.value.message


def test_load_adapter_keeps_the_two_most_recent(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, checkpoint_interval=2)
    assert RunStore(lab.data_dir).get(run.id).checkpoints == [2, 4]
    at_2 = load_adapter(lab.data_dir, run.id, 2)
    assert load_adapter(lab.data_dir, run.id, 2) is at_2
    # No step means the latest checkpoint, and is the same entry as asking for it.
    latest = load_adapter(lab.data_dir, run.id, None)
    assert latest is load_adapter(lab.data_dir, run.id, 4)
    assert latest is not at_2
    assert load_adapter(lab.data_dir, run.id, 2) is at_2  # both are still kept

    # A third adapter pushes out the one used longest ago (step 4; step 2 was just used).
    other = trained_run(lab, ctx_factory)
    load_adapter(lab.data_dir, other.id, None)
    assert load_adapter(lab.data_dir, run.id, 2) is at_2
    assert load_adapter(lab.data_dir, run.id, 4) is not latest


def test_load_adapter_errors(lab, ctx_factory):
    run = trained_run(lab, ctx_factory)
    with pytest.raises(LabError) as caught:
        load_adapter(lab.data_dir, run.id, 3)
    assert (caught.value.code, caught.value.status) == ("checkpoint_not_found", 404)

    with pytest.raises(LabError) as caught:
        load_adapter(lab.data_dir, "0123456789ab", None)
    assert (caught.value.code, caught.value.status) == ("run_not_found", 404)

    empty = RunStore(lab.data_dir).create("gpt", {**TINY_RUN_CONFIG, "tokeniser_id": run.config["tokeniser_id"]})
    with pytest.raises(LabError) as caught:
        load_adapter(lab.data_dir, empty.id, None)
    assert (caught.value.code, caught.value.status) == ("checkpoint_not_found", 404)

    unknown = RunStore(lab.data_dir).create("nope", {"tokeniser_id": run.config["tokeniser_id"]})
    (lab.data_dir / "runs" / unknown.id / "checkpoints" / "step_1.pt").write_bytes(b"")
    with pytest.raises(LabError) as caught:
        load_adapter(lab.data_dir, unknown.id, None)
    assert (caught.value.code, caught.value.status) == ("kind_not_found", 404)


# Validation and settings


def test_validate_refuses_a_validation_split_shorter_than_a_window():
    with pytest.raises(LabError) as caught:
        GPTKind().validate({**TINY_RUN_CONFIG, "block_size": 64}, train_tokens=10_000, val_tokens=50)
    assert caught.value.code == "dataset_too_small"
    assert "50" in caught.value.message and "65" in caught.value.message


def test_validate_refuses_a_training_split_shorter_than_a_window():
    with pytest.raises(LabError) as caught:
        GPTKind().validate(TINY_RUN_CONFIG, train_tokens=64, val_tokens=10_000)
    assert caught.value.code == "dataset_too_small"
    assert "64" in caught.value.message and "65" in caught.value.message


def test_validate_accepts_the_tiny_config():
    GPTKind().validate(TINY_RUN_CONFIG, train_tokens=65, val_tokens=65)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"n_embd": 66, "n_head": 4}, "n_embd"),
        ({"sample_prompt": ""}, "sample_prompt"),
        ({"n_layer": 0}, "n_layer"),
        ({"learning_rate": 5.0}, "learning_rate"),
        ({"batch_size": 2.5}, "batch_size"),
        ({"steps": True}, "steps"),
        ({"device": "abacus"}, "device"),
        ({"dropout": "lots"}, "dropout"),
    ],
)
def test_validate_refuses_bad_values_and_names_the_field(change, field):
    with pytest.raises(LabError) as caught:
        GPTKind().validate({**TINY_RUN_CONFIG, **change}, train_tokens=10_000, val_tokens=10_000)
    assert caught.value.code == "bad_config"
    assert field in caught.value.message


def test_validate_refuses_a_missing_field():
    config = {key: value for key, value in TINY_RUN_CONFIG.items() if key != "warmup_steps"}
    with pytest.raises(LabError) as caught:
        GPTKind().validate(config, train_tokens=10_000, val_tokens=10_000)
    assert caught.value.code == "bad_config" and "warmup_steps" in caught.value.message


def test_settings_describe_every_config_field_and_the_presets():
    settings = GPTKind().settings()
    fields = {field["name"]: field for field in settings["fields"]}
    assert set(fields) == set(TINY_RUN_CONFIG)
    for field in fields.values():
        assert field["type"] in {"int", "float", "text", "choice"}
        assert field["label"] and field["help"] and field["too_low"] and field["too_high"]
        assert {"default", "min", "max"} <= set(field)
        if field["type"] == "choice":
            assert field["default"] in field["choices"]
    assert set(settings["presets"]) == {"tiny", "small", "medium"}
    assert [settings["presets"][name]["learning_rate"] for name in ("tiny", "small", "medium")] == [3e-3, 1e-3, 6e-4]
    assert settings["presets"]["small"]["n_embd"] == 128
    assert fields["sample_prompt"]["default"] == "\n"
    assert fields["device"]["default"] == "auto"
    # Every preset, with the defaults for the rest, is a config that validates.
    defaults = {name: field["default"] for name, field in fields.items()}
    for preset in settings["presets"].values():
        GPTKind().validate({**defaults, "dataset_id": "x", "tokeniser_id": "y", **preset}, 10_000, 10_000)


# The registry and the route


def test_get_api_kinds_lists_gpt_with_its_settings(lab):
    response = lab.client.get("/api/kinds")
    assert response.status_code == 200
    kinds = {kind["id"]: kind for kind in response.json()}
    gpt = kinds["gpt"]
    assert set(gpt) == {"id", "name", "capabilities", "explore_panels", "settings"}
    assert gpt["name"] == "Text generator (GPT)"
    assert gpt["capabilities"] == ["generate"]
    assert gpt["explore_panels"] == ["tokens", "embeddings", "attention", "layers", "odds", "step", "compare"]
    learning_rate = next(field for field in gpt["settings"]["fields"] if field["name"] == "learning_rate")
    assert learning_rate["help"]


def test_unknown_kind_is_not_found():
    with pytest.raises(LabError) as caught:
        registry.get("nope")
    assert (caught.value.code, caught.value.status) == ("kind_not_found", 404)


class DummyAdapter:
    """Just enough of an adapter to show the dummy kind's checkpoint can be loaded."""

    def __init__(self, tokeniser: Tokeniser, value: float):
        self.tokeniser = tokeniser
        self.value = value


class DummyKind:
    """A second kind that "trains" by counting, to show the socket takes a new kind."""

    id = "dummy"
    name = "Counting dummy"
    capabilities = ["count"]
    explore_panels = ["tokens"]

    def settings(self) -> dict:
        return {"presets": {}, "fields": [{"name": "steps", "label": "Steps", "type": "int", "default": 3,
                                            "min": 1, "max": 10, "help": "How far to count.",
                                            "too_low": "Nothing happens.", "too_high": "It takes longer."}]}

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        if config["steps"] < 1:
            raise LabError("bad_config", "steps must be at least 1.")

    def train(self, ctx: TrainContext) -> None:
        for step in range(1, ctx.run.config["steps"] + 1):
            ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": 1 / step})
        torch.save({"value": float(len(ctx.train_ids))}, ctx.store.checkpoint_path(ctx.run.id, step))

    def load(self, checkpoint: Path, tokeniser: Tokeniser, device: str) -> DummyAdapter:
        return DummyAdapter(tokeniser, torch.load(checkpoint, weights_only=True)["value"])


@pytest.fixture
def dummy_kind():
    kind = DummyKind()
    registry.register(kind)
    yield kind
    registry.unregister(kind.id)


def test_a_second_kind_plugs_into_the_socket(lab, ctx_factory, dummy_kind):
    kinds = {kind["id"]: kind for kind in lab.client.get("/api/kinds").json()}
    assert {"gpt", "dummy"} <= set(kinds)
    assert kinds["dummy"]["capabilities"] == ["count"]
    assert kinds["dummy"]["settings"]["fields"][0]["name"] == "steps"

    dataset = create_dataset(lab.data_dir, "Sample", None)
    info = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
    run = RunStore(lab.data_dir).create("dummy", {"steps": 3, "tokeniser_id": info.id})
    kind = registry.get(run.kind)
    ctx, rows = ctx_factory(run=run)
    kind.validate(run.config, len(ctx.train_ids), len(ctx.val_ids))
    kind.train(ctx)

    assert [row["step"] for row in rows] == [1, 2, 3]
    assert RunStore(lab.data_dir).get(run.id).checkpoints == [3]
    adapter = load_adapter(lab.data_dir, run.id, None)
    assert isinstance(adapter, DummyAdapter) and adapter.value == len(ctx.train_ids)


def test_unregistered_kind_is_gone(lab, dummy_kind):
    registry.unregister("dummy")
    assert "dummy" not in {kind["id"] for kind in lab.client.get("/api/kinds").json()}
    registry.register(dummy_kind)  # the fixture removes it again
