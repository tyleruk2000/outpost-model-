"""Rebuilding a saved GPT without a second copy of its weights (lab-xtv phase 1).

`gpt_kind._rebuild` builds the model's shape on PyTorch's meta device and adopts the
tensors read from the file (`load_state_dict(assign=True)`), where it used to draw random
starting weights and copy the saved ones over them. Every caller of `GPTKind.load` and
`load_verified_gpt` goes through it, so the model must be the ordinary one to the bit:
the same scores and replies, float32, the same `requires_grad`, evaluation mode, and the
tied output layer still the embedding table itself. A file the new path cannot adopt as it
is (a float16 tensor, a tied file whose two tables differ, a tensor that is a view into a
larger buffer) is rebuilt the ordinary way, so it behaves exactly as before.

`_ordinary` below is a copy of the code `_rebuild` ran before this change, kept here so the
comparison is not of the new code with itself.
"""

import copy
import hashlib
import io
import json
from itertools import chain
from pathlib import Path

import pytest
import torch
from prerequisites import needs_mps

from modellab.errors import LabError
from modellab.kinds import gpt_kind
from modellab.model.gpt import GPT, PRESETS
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import make_optimiser, model_config, read_checkpoint, training_step

TEXT = "the quick brown fox jumps over the lazy dog. THE END!"
PROMPT = list(range(1, 17))


def tokeniser() -> CharTokeniser:
    return CharTokeniser.train(TEXT)


def run_config(preset: str = "tiny", **switches) -> dict:
    """A run's saved settings, as `save_checkpoint` stores them under "config"."""
    return {**PRESETS[preset], "dropout": 0.0, "vocab_size": tokeniser().vocab_size, **switches}


def _saved(config: dict, *, full: bool = False, seed: int = 0) -> dict:
    """What a snapshot (or, with `full`, a full checkpoint) of a model trained one step holds,
    read back from bytes as the lab reads a step file (`torch.load`, `weights_only`)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(model_config(config, config["vocab_size"]))
    optimiser = make_optimiser(model, 1e-3, 0.1)
    ids = torch.randint(0, config["vocab_size"], (2, 17), generator=generator)
    training_step(model, optimiser, ids[:, :-1], ids[:, 1:], 1e-3, 1.0)
    payload = {"model": model.state_dict(), "step": 1, "config": config}
    if full:
        payload |= {"optimiser": optimiser.state_dict(), "batch_rng": generator.get_state()}
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    return torch.load(stream, map_location="cpu", weights_only=True)


def _ordinary(saved: dict, device: str = "cpu") -> GPT:
    """The rebuild as it was before lab-xtv: random starting weights, then a copy."""
    config = saved["config"]
    with gpt_kind.GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        model = GPT(model_config(config, config["vocab_size"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def _rebuilt(saved: dict, device: str = "cpu") -> GPT:
    return gpt_kind._rebuild(saved, tokeniser(), device, Path("step_1.pt")).model


def _scores(model: GPT) -> torch.Tensor:
    device = next(model.parameters()).device
    with torch.no_grad():
        logits, _ = model(torch.tensor([PROMPT], device=device))
    return logits[0].float().cpu()


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _reply(model: GPT, *, use_cache: bool) -> list[int]:
    steps = generate(model, tokeniser(), PROMPT[:5], max_new_tokens=12, seed=3, temperature=1.0, use_cache=use_cache)
    return [step["token"]["id"] for step in steps]


SHAPES = {
    "tied": {},
    "untied": {"tie_weights": False},
    "no position": {"use_position": False},
    "no layer norm": {"use_layer_norm": False},
    "no MLP": {"use_mlp": False},
    "no residual": {"use_residual": False},
}


@pytest.mark.parametrize("full", [False, True], ids=["snapshot", "full checkpoint"])
@pytest.mark.parametrize("switches", SHAPES.values(), ids=SHAPES.keys())
def test_adopted_model_scores_equal_the_ordinary_path_to_the_bit(switches, full):
    saved = _saved(run_config(**switches), full=full)
    adopted = gpt_kind._adopt(saved["model"], model_config(saved["config"], saved["config"]["vocab_size"]))
    assert adopted is not None, "a lab-saved float32 file must be adopted"
    rebuilt, ordinary = _rebuilt(saved), _ordinary(saved)
    assert torch.equal(_scores(rebuilt), _scores(ordinary))
    assert _digest(_scores(rebuilt)) == _digest(_scores(ordinary))
    for use_cache in (True, False):
        assert _reply(rebuilt, use_cache=use_cache) == _reply(ordinary, use_cache=use_cache)


@pytest.mark.parametrize("full", [False, True], ids=["snapshot", "full checkpoint"])
def test_medium_preset_scores_have_the_same_digest(full):
    # The Train form's Medium shape with the sample's characters: the lab's own saved layout.
    saved = _saved(run_config("medium"), full=full)
    assert _digest(_scores(_rebuilt(saved))) == _digest(_scores(_ordinary(saved)))


@pytest.mark.parametrize("switches", [{}, {"tie_weights": False}], ids=["tied", "untied"])
def test_adopted_model_matches_the_ordinary_flags(switches):
    saved = _saved(run_config(**switches))
    rebuilt, ordinary = _rebuilt(saved), _ordinary(saved)
    assert rebuilt.training is False and all(not module.training for module in rebuilt.modules())
    mine = dict(rebuilt.named_parameters(remove_duplicate=False))
    theirs = dict(ordinary.named_parameters(remove_duplicate=False))
    assert mine.keys() == theirs.keys()
    for name, parameter in mine.items():
        assert isinstance(parameter, torch.nn.Parameter), name
        assert parameter.dtype == theirs[name].dtype == torch.float32, name
        assert parameter.requires_grad == theirs[name].requires_grad is True, name
        assert parameter.device == theirs[name].device, name
        assert parameter.is_contiguous(), name
    assert rebuilt.parameter_count() == ordinary.parameter_count()


def test_tied_model_shares_one_parameter():
    saved = _saved(run_config())
    model = _rebuilt(saved)
    assert model.head.weight is model.tok_emb.weight
    assert len(list(model.parameters())) == len(list(_ordinary(saved).parameters()))


def test_untied_model_keeps_two_tables():
    model = _rebuilt(_saved(run_config(tie_weights=False)))
    assert model.head.weight is not model.tok_emb.weight
    assert model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr()


@pytest.mark.parametrize("full", [False, True], ids=["snapshot", "full checkpoint"])
@pytest.mark.parametrize("switches", [{}, {"tie_weights": False}], ids=["tied", "untied"])
def test_the_model_holds_the_saved_tensors_and_no_copy(switches, full):
    """Counted, not measured: every weight the model holds is a tensor that was read from
    the file, and it holds no storage of its own besides them."""
    saved = _saved(run_config(**switches), full=full)
    read = {tensor.untyped_storage().data_ptr() for tensor in saved["model"].values()}
    model = _rebuilt(saved)
    held = {tensor.untyped_storage().data_ptr() for tensor in chain(model.parameters(), model.buffers())}
    assert held == read
    # The ordinary path makes its own copy: none of its storages is one that was read.
    ordinary = _ordinary(saved)
    assert not {tensor.untyped_storage().data_ptr() for tensor in ordinary.parameters()} & read


def test_the_saved_dictionary_is_left_as_it_was_read():
    """PyTorch 2.15.0's `load_state_dict(assign=True)` writes "assign" into the
    dictionary's `_metadata`; on the saved dictionary itself, a later ordinary load of it
    (another model built from the same read) would assign too and untie the copy."""
    saved = _saved(run_config())
    metadata = {key: dict(value) for key, value in saved["model"]._metadata.items()}
    _rebuilt(saved)
    assert {key: dict(value) for key, value in saved["model"]._metadata.items()} == metadata
    again = _ordinary(saved)
    assert again.head.weight is again.tok_emb.weight
    assert not {t.untyped_storage().data_ptr() for t in again.parameters()} & {
        t.untyped_storage().data_ptr() for t in saved["model"].values()}


def test_no_meta_tensor_is_left():
    model = _rebuilt(_saved(run_config()))
    assert not [name for name, tensor in chain(model.named_parameters(), model.named_buffers()) if tensor.is_meta]


def test_a_buffer_the_file_cannot_fill_is_refused(monkeypatch):
    # An architecture change that adds a buffer the step file does not hold would leave it
    # on the meta device, to fail far from the cause; it is refused at the load instead.
    built = GPT.__init__

    def with_buffer(self, config):
        built(self, config)
        self.register_buffer("scale", torch.ones(1), persistent=False)

    monkeypatch.setattr(GPT, "__init__", with_buffer)
    with pytest.raises(LabError) as caught:
        _rebuilt(_saved(run_config()))
    assert caught.value.code == "checkpoint_unreadable" and "(RuntimeError)" in caught.value.message


def test_the_meta_device_is_used_by_the_loading_thread_alone():
    """The server trains in other threads while Explore loads: a tensor made in another
    thread during the meta-device build is an ordinary CPU tensor."""
    import threading

    entered, release = threading.Event(), threading.Event()
    made = {}

    def build_on_meta():
        with torch.device("meta"):
            entered.set()
            release.wait(10)
            made["inside"] = torch.zeros(2).device.type

    thread = threading.Thread(target=build_on_meta)
    thread.start()
    assert entered.wait(10)
    made["other thread"] = torch.zeros(2).device.type
    release.set()
    thread.join(10)
    assert made == {"inside": "meta", "other thread": "cpu"}


def test_every_saved_tensor_is_contiguous_and_the_whole_of_its_storage():
    for full in (False, True):
        for name, tensor in _saved(run_config(), full=full)["model"].items():
            assert tensor.is_contiguous() and tensor.storage_offset() == 0, name
            assert tensor.untyped_storage().nbytes() == tensor.nbytes, name


def _falls_back(saved: dict) -> None:
    shape = model_config(saved["config"], saved["config"]["vocab_size"])
    assert gpt_kind._adopt(saved["model"], shape) is None
    assert torch.equal(_scores(_rebuilt(saved)), _scores(_ordinary(saved)))


def test_tied_file_with_a_different_head_falls_back():
    saved = _saved(run_config())
    saved["model"]["head.weight"] = saved["model"]["head.weight"].clone() + 1
    _falls_back(saved)
    # The ordinary path lets the later key win; so does the fallback.
    model = _rebuilt(saved)
    assert model.head.weight is model.tok_emb.weight
    assert torch.equal(model.tok_emb.weight, saved["model"]["head.weight"])


def test_float16_weight_falls_back():
    saved = _saved(run_config())
    saved["model"]["blocks.0.attn.proj.weight"] = saved["model"]["blocks.0.attn.proj.weight"].half()
    _falls_back(saved)
    assert _rebuilt(saved).blocks[0].attn.proj.weight.dtype == torch.float32


def test_float64_weight_falls_back():
    saved = _saved(run_config())
    saved["model"]["ln_f.weight"] = saved["model"]["ln_f.weight"].double()
    _falls_back(saved)


def test_a_view_into_a_larger_buffer_falls_back():
    saved = _saved(run_config())
    weight = saved["model"]["blocks.0.attn.proj.weight"]
    saved["model"]["blocks.0.attn.proj.weight"] = torch.cat([weight.flatten(), weight.flatten()])[: weight.numel()].view_as(weight)
    _falls_back(saved)


def test_a_transposed_tensor_falls_back():
    saved = _saved(run_config())
    weight = saved["model"]["blocks.0.mlp.fc.weight"]
    saved["model"]["blocks.0.mlp.fc.weight"] = weight.t().contiguous().t()
    _falls_back(saved)


def test_untied_file_whose_tables_share_storage_falls_back():
    # An edited file: two separate tables saved as one. Adopting it would make the two
    # parameters one buffer, which a later in-place write (on a copy) would expose.
    saved = _saved(run_config(tie_weights=False))
    saved["model"]["head.weight"] = saved["model"]["tok_emb.weight"]
    _falls_back(saved)
    model = _rebuilt(saved)
    assert model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr()


@pytest.mark.parametrize("edit", ["missing key", "extra key", "wrong shape"])
def test_a_file_that_does_not_fit_the_shape_is_refused_as_before(edit):
    saved = _saved(run_config())
    if edit == "missing key":
        del saved["model"]["ln_f.bias"]
    elif edit == "extra key":
        saved["model"]["extra.weight"] = torch.zeros(2)
    else:
        saved["model"]["ln_f.bias"] = torch.zeros(3)
    with pytest.raises(LabError) as caught:
        _rebuilt(saved)
    assert caught.value.code == "checkpoint_unreadable"
    assert "(RuntimeError)" in caught.value.message
    with pytest.raises(RuntimeError):
        _ordinary(saved)


def test_rebuild_does_not_advance_the_global_generator():
    saved = _saved(run_config())
    before = torch.get_rng_state()
    _rebuilt(saved)
    assert torch.equal(torch.get_rng_state(), before)


def test_the_rebuilt_weights_equal_the_file_after_use():
    """No adapter method writes the weights it was given: a cached adapter (Explore,
    Chat, the inspection lessons) must answer every later request from the file's numbers,
    and with no second copy its weights are the very tensors that were read."""
    saved = _saved(run_config())
    expected = {name: tensor.clone() for name, tensor in saved["model"].items()}
    adapter = gpt_kind._rebuild(saved, tokeniser(), "cpu", Path("step_1.pt"))
    adapter.forward(PROMPT, {"tok_emb", "pos_emb", "attn", "resid"})
    adapter.forward_logits_batch([PROMPT, PROMPT[:4]], bounded_cpu=True)
    adapter.components(PROMPT)
    adapter.mlp_activations(PROMPT)
    adapter.neuron_readout(0)
    adapter.embedding_table()
    adapter.unembed(torch.zeros(3, adapter.model.config.n_embd))
    list(adapter.generate(PROMPT[:5], max_new_tokens=4, seed=1))
    list(adapter.generate(PROMPT[:5], max_new_tokens=4, seed=1, use_cache=False))
    for name, tensor in adapter.model.state_dict().items():
        assert torch.equal(tensor, expected[name]), f"{name} was written in place"


def test_the_ordinary_load_path_is_unchanged_for_full_checkpoints_on_disk(tmp_path):
    # The reader is not touched by phase 1: a full checkpoint written to disk reads back
    # with its moments, and the rebuild adopts its weights.
    saved = _saved(run_config(), full=True)
    path = tmp_path / "step_1.pt"
    torch.save(saved, path)
    read = read_checkpoint(path)
    assert set(read["optimiser"]["state"]) == set(saved["optimiser"]["state"])
    assert torch.equal(_scores(_rebuilt(read)), _scores(_ordinary(saved)))


@needs_mps
@pytest.mark.parametrize("full", [False, True], ids=["snapshot", "full checkpoint"])
def test_mps_rebuild_scores_have_the_same_digest(full):
    saved = _saved(run_config("small"), full=full)
    rebuilt, ordinary = _rebuilt(saved, "mps"), _ordinary(saved, "mps")
    assert next(rebuilt.parameters()).device.type == "mps"
    assert rebuilt.head.weight is rebuilt.tok_emb.weight
    assert _digest(_scores(rebuilt)) == _digest(_scores(ordinary))
    assert _reply(rebuilt, use_cache=True) == _reply(ordinary, use_cache=True)


def test_a_trained_runs_step_loads_through_explore_and_the_verified_reader(trained_lab, trained_run):
    """A step the lab trained and saved, opened as Explore, Chat and the lessons open it
    (`registry.read_step`) and as the comparisons do (`load_verified_gpt`)."""
    from modellab.kinds import registry
    from modellab.training.runs import RunStore

    store = RunStore(trained_lab.data_dir)
    run = store.get(trained_run["id"])
    step = run.steps_available[-1]
    saved = read_checkpoint(store.checkpoint_path(run.id, step))
    ordinary = _ordinary(saved)
    explore = registry.read_step(store, run, step, "cpu")
    verified = gpt_kind.load_verified_gpt(store, run, step, expected_evidence=run.config["input_evidence"],
                                          max_checkpoint_bytes=100_000_000)
    for adapter in (explore, verified):
        model = adapter.model
        assert model.head.weight is model.tok_emb.weight
        assert not model.training and model.parameter_count() == ordinary.parameter_count()
        assert _digest(_scores(model)) == _digest(_scores(ordinary))


# Review (second agent): the cases below compare the adopted path with the ordinary one
# through the callers, the HTTP routes and the saved bytes. "The ordinary path" is
# `_adopt` replaced by one that adopts nothing, which runs main's `_rebuild` unchanged.


def _never_adopt(monkeypatch):
    monkeypatch.setattr(gpt_kind, "_adopt", lambda saved_model, shape: None)


def _saved_bytes(model: GPT) -> bytes:
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.getvalue()


@pytest.mark.parametrize("switches", [{}, {"tie_weights": False}], ids=["tied", "untied"])
def test_a_copy_and_a_save_of_an_adopted_model_are_the_ordinary_ones(switches):
    saved = _saved(run_config(**switches))
    rebuilt, ordinary = _rebuilt(saved), _ordinary(saved)
    assert _saved_bytes(rebuilt) == _saved_bytes(ordinary)
    copied = copy.deepcopy(rebuilt)
    assert (copied.head.weight is copied.tok_emb.weight) == ("tie_weights" not in switches)
    assert not {t.untyped_storage().data_ptr() for t in copied.parameters()} & {
        t.untyped_storage().data_ptr() for t in rebuilt.parameters()}
    assert _saved_bytes(copied) == _saved_bytes(ordinary)
    assert [name for name, _ in rebuilt.named_parameters()] == [name for name, _ in ordinary.named_parameters()]


def test_the_callers_dictionary_is_left_exactly_as_given():
    saved = _saved(run_config())
    model_dict = saved["model"]
    objects = dict(model_dict)
    values = {name: tensor.clone() for name, tensor in model_dict.items()}
    flags = {name: tensor.requires_grad for name, tensor in model_dict.items()}
    metadata = copy.deepcopy(model_dict._metadata)
    _rebuilt(saved)
    assert saved["model"] is model_dict and list(model_dict) == list(objects)
    assert all(model_dict[name] is tensor for name, tensor in objects.items())
    assert all(torch.equal(model_dict[name], values[name]) for name in values)
    assert {name: tensor.requires_grad for name, tensor in model_dict.items()} == flags
    assert model_dict._metadata == metadata


def test_a_saved_tensor_that_requires_grad_is_adopted_as_an_ordinary_parameter():
    saved = _saved(run_config())
    saved["model"] = type(saved["model"])((name, tensor.requires_grad_(True)) for name, tensor in saved["model"].items())
    rebuilt, ordinary = _rebuilt(saved), _ordinary(saved)
    assert all(parameter.is_leaf and parameter.requires_grad for parameter in rebuilt.parameters())
    assert rebuilt.head.weight is rebuilt.tok_emb.weight
    assert torch.equal(_scores(rebuilt), _scores(ordinary))


@pytest.mark.parametrize("edit", ["missing key", "extra key", "wrong shape", "not a tensor"])
def test_a_damaged_file_gives_the_same_error_on_both_paths(edit, monkeypatch):
    def damaged():
        saved = _saved(run_config())
        if edit == "missing key":
            del saved["model"]["ln_f.bias"]
        elif edit == "extra key":
            saved["model"]["extra.weight"] = torch.zeros(2)
        elif edit == "wrong shape":
            saved["model"]["ln_f.bias"] = torch.zeros(3)
        else:
            saved["model"]["ln_f.bias"] = [0.0] * 64
        return saved

    def failure():
        with pytest.raises(LabError) as caught:
            _rebuilt(damaged())
        return caught.value.code, caught.value.message, caught.value.status, type(caught.value.__cause__), str(
            caught.value.__cause__)

    adopted = failure()
    _never_adopt(monkeypatch)
    assert adopted == failure()


def test_training_an_adopted_model_writes_nothing_another_load_holds(trained_lab, trained_run):
    """Two loads of one step (Explore's cached adapter, a copy someone tunes) hold separate
    tensors: a step of training on one leaves the other, and the file, as they were."""
    from modellab.kinds import registry
    from modellab.training.runs import RunStore

    store = RunStore(trained_lab.data_dir)
    run = store.get(trained_run["id"])
    step = run.steps_available[-1]
    kept = registry.read_step(store, run, step, "cpu")
    trained = gpt_kind.load_verified_gpt(store, run, step, expected_evidence=run.config["input_evidence"],
                                         max_checkpoint_bytes=100_000_000).model
    before = {name: tensor.clone() for name, tensor in kept.model.state_dict().items()}
    assert not {t.untyped_storage().data_ptr() for t in trained.parameters()} & {
        t.untyped_storage().data_ptr() for t in kept.model.parameters()}
    trained.train()
    optimiser = make_optimiser(trained, 1e-2, 0.1)
    ids = torch.tensor([PROMPT, PROMPT]) % trained.config.vocab_size
    training_step(trained, optimiser, ids[:, :-1], ids[:, 1:], 1e-2, 1.0)
    assert trained.head.weight is trained.tok_emb.weight
    assert not torch.equal(trained.tok_emb.weight, before["tok_emb.weight"])
    assert all(torch.equal(tensor, before[name]) for name, tensor in kept.model.state_dict().items())
    again = read_checkpoint(store.checkpoint_path(run.id, step))["model"]
    assert all(torch.equal(again[name], before[name]) for name in before)


def _answers(lab, run) -> str:
    from modellab.kinds import registry

    registry.forget_adapters(run["id"])
    inspected = lab.client.post("/api/inspect", json={"run_id": run["id"], "text": "the quick brown"})
    assert inspected.status_code == 200, inspected.text
    replied = lab.client.post("/api/chat", json={"run_id": run["id"], "messages": [{"role": "you", "text": "the "}],
                                                 "seed": 1, "max_new_tokens": 12, "temperature": 1.0})
    assert replied.status_code == 200, replied.text
    registry.forget_adapters(run["id"])
    # Every field of the reply except how long each token took ("ms", "total_ms").
    events = [_untimed(json.loads(line[6:])) for line in replied.text.splitlines() if line.startswith("data: ")]
    assert events and events[-1]["done"] is True
    # Where the weights are read from differs between the paths on a Mac (phase 2, lab-xtv):
    # with `_adopt` turned off a mapped read is copied into memory, and the reply says why.
    body = inspected.json()
    body.get("arch", {}).pop("weights_backing", None)
    return hashlib.sha256(json.dumps(body).encode() + b"\0" + json.dumps(events).encode()).hexdigest()


def _untimed(value):
    if isinstance(value, dict):
        return {key: _untimed(item) for key, item in value.items() if key not in ("ms", "total_ms")}
    if isinstance(value, list):
        return [_untimed(item) for item in value]
    return value


def test_explore_and_chat_answer_alike_on_both_paths(trained_lab, trained_run, monkeypatch):
    counted = []
    adopt = gpt_kind._adopt
    monkeypatch.setattr(gpt_kind, "_adopt", lambda *args: counted.append(model := adopt(*args)) or model)
    adopted = _answers(trained_lab, trained_run)
    assert counted and all(model is not None for model in counted), "the trained run's step must be adopted"
    _never_adopt(monkeypatch)
    assert _answers(trained_lab, trained_run) == adopted


TRAINED_SHAPES = {
    "tiny": {},
    "small": PRESETS["small"],
    "medium": PRESETS["medium"],
    "untied": {"tie_weights": False},
    "no position": {"use_position": False},
    "no layer norm, MLP or residual": {"use_layer_norm": False, "use_mlp": False, "use_residual": False},
    "dropout": {"dropout": 0.1},
}


@pytest.mark.parametrize("change", TRAINED_SHAPES.values(), ids=TRAINED_SHAPES.keys())
def test_every_step_the_lab_saves_is_adopted(trained_lab, change, monkeypatch):
    """Trained through the lab and saved by its own loop, every snapshot and full checkpoint
    of each preset and switch takes the adopted path, through both readers."""
    from conftest import train_to_completion
    from test_runs_api import sample_config

    from modellab.kinds import registry
    from modellab.training.runs import RunStore

    config = sample_config(trained_lab, steps=4, batch_size=2, warmup_steps=1, eval_interval=2,
                           checkpoint_interval=4, snapshot_interval=2, **change)
    run_id = train_to_completion(trained_lab, config, timeout=300)
    store = RunStore(trained_lab.data_dir)
    run = store.get(run_id)
    assert run.steps_available == [2, 4]  # a snapshot, then the full checkpoint the run ends with
    counted = []
    adopt = gpt_kind._adopt
    monkeypatch.setattr(gpt_kind, "_adopt", lambda *args: counted.append(model := adopt(*args)) or model)
    for step in run.steps_available:
        explore = registry.read_step(store, run, step, "cpu")
        verified = gpt_kind.load_verified_gpt(store, run, step, expected_evidence=run.config["input_evidence"],
                                              max_checkpoint_bytes=200_000_000)
        with store.open_step(run, step) as entry, entry.for_kind() as path:
            ordinary = _ordinary(read_checkpoint(path))
        for adapter in (explore, verified):
            assert _digest(_scores(adapter.model)) == _digest(_scores(ordinary))
    assert len(counted) == 2 * len(run.steps_available) and all(model is not None for model in counted)


def test_the_exact_readers_materialise_leaves_the_weights_dictionary_as_given():
    """`materialise_eval` (the exact reader's own assign) had the same quirk: it wrote
    "assign" into the weights' `_metadata`, so a later ordinary load of the same weights
    shared their storage and untied the copy. No caller loads them twice today."""
    from modellab.inspect.model_prompt_forward import materialise_eval

    weights = _saved(run_config())["model"]
    metadata = copy.deepcopy(weights._metadata)
    with torch.device("meta"):
        schema = GPT(model_config(run_config(), run_config()["vocab_size"]))
    model = materialise_eval(schema, weights)
    assert model.head.weight is model.tok_emb.weight
    assert weights._metadata == metadata
    again = GPT(model_config(run_config(), run_config()["vocab_size"]))
    again.load_state_dict(weights)
    assert again.head.weight is again.tok_emb.weight
    assert not {t.untyped_storage().data_ptr() for t in again.parameters()} & {
        t.untyped_storage().data_ptr() for t in weights.values()}
