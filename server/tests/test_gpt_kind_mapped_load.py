"""Explore and Chat read a saved GPT's weights straight from its step file (lab-xtv phase 2b).

`GPTKind.load` asks `mapped_weights.Decider` whether to map the verified descriptor; where
it may, the model's tensors are the file's pages and the adapter checks the file's version
before and after every module call and at every direct read of its weights
(`GPTAdapter.check_backing`), because a hole punched in the file reaches a private mapping
on this Mac (measured by the design review). These tests turn the platform, disk and probe
rules on where a test is about the kind rather than about those rules, so the mechanism is
tested on Linux too; the hole-punch tests need macOS's `F_PUNCHHOLE`.
"""

import gc
import hashlib
import json
import os
import struct
import sys
import weakref
from pathlib import Path

import pytest
import torch

from conftest import copy_trained_run, running_lab
from modellab.kinds import gpt_kind, mapped_weights, registry
from modellab.kinds.mapped_weights import REASONS
from modellab.training.runs import RunStore
from prerequisites import needs_hdiutil, needs_mapped_weights, needs_mps

pytestmark = needs_mapped_weights
PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]
needs_punch = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS's F_PUNCHHOLE")


@pytest.fixture
def mapping_on(monkeypatch):
    """The platform, disk and probe rules pass, whatever this machine is."""
    def turn_on(data_dir: Path):
        monkeypatch.delenv(mapped_weights.ENVIRONMENT_VARIABLE, raising=False)
        monkeypatch.setattr(mapped_weights, "_platform", lambda: "darwin")
        monkeypatch.setattr(mapped_weights, "_library_device", lambda: os.stat(data_dir).st_dev)
        monkeypatch.setattr(mapped_weights, "internal_disk", lambda st_dev: True)
        monkeypatch.setattr(mapped_weights, "volume_probe", lambda folder: True)
    return turn_on


@pytest.fixture
def lab(tmp_path, trained_files, mapping_on):
    """A lab of its own (some tests reset or delete), with the trained tiny GPT."""
    with running_lab(tmp_path / "data") as running:
        run = copy_trained_run(trained_files, running)
        mapping_on(running.data_dir)
        running.run = run
        yield running
        registry.forget_adapters(run["id"])


def _store(lab) -> RunStore:
    return RunStore(lab.data_dir)


def _open(lab, *, cached=True):
    store = _store(lab)
    run = store.get(lab.run["id"])
    step = run.steps_available[-1]
    return registry.read_step(store, run, step, "cpu", cached=cached)


def _step_path(lab) -> Path:
    store = _store(lab)
    run = store.get(lab.run["id"])
    with store.open_step(run, run.steps_available[-1]) as entry:
        return entry.path


def _scores(adapter) -> torch.Tensor:
    return adapter.forward(PROMPT, set())["logits"]


def _reply(adapter, *, use_cache=True) -> list[int]:
    steps = adapter.generate(PROMPT[:4], max_new_tokens=10, seed=3, temperature=1.0, use_cache=use_cache)
    return [step["token"]["id"] for step in steps]


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def _in_memory(lab, monkeypatch):
    registry.forget_adapters(lab.run["id"])
    monkeypatch.setenv("MODELLAB_MAPPED_WEIGHTS", "0")
    adapter = _open(lab, cached=False)
    monkeypatch.delenv("MODELLAB_MAPPED_WEIGHTS")
    return adapter


def _file_mapped_at(address: int) -> str | None:
    """The file the memory at `address` of this process is a mapping of, if any: macOS's
    `proc_regionfilename`, or Linux's `/proc/self/maps`."""
    if sys.platform == "darwin":
        import ctypes

        # `struct proc_regionwithpathinfo` (PROC_PIDREGIONPATHINFO, 8): the region's address
        # and size at bytes 80 and 88, its file's path at 248 (empty for ordinary memory).
        # `proc_regionfilename` was not used: for ordinary memory it names the next mapped
        # file above the address (measured by the review: a malloc region was reported as
        # libtorch_cpu.dylib, or as a mapped step file just above it).
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        info = ctypes.create_string_buffer(1272)
        if libproc.proc_pidinfo(os.getpid(), 8, ctypes.c_uint64(address), info, 1272) != 1272:
            return None
        start, size = struct.unpack_from("QQ", info.raw, 80)
        name = info.raw[248:].split(b"\0", 1)[0].decode()
        return os.path.realpath(name) if name and start <= address < start + size else None
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        start, end = (int(value, 16) for value in fields[0].split("-"))
        if start <= address < end:
            return os.path.realpath(fields[5]) if len(fields) == 6 and fields[5].startswith("/") else None
    return None


def _punch(path: Path) -> None:
    length = path.stat().st_size // 4096 * 4096
    with open(path, "r+b") as stream:
        mapped_weights._punch(stream.fileno(), length)


def _open_descriptors() -> int:
    return len(os.listdir("/dev/fd"))


# --- mapped, and the same to the bit ------------------------------------------------


def test_explore_load_is_mapped_and_identical(lab, monkeypatch):
    mapped = _open(lab)
    assert mapped.weights_backing == {"mapped": True, "reason": None, "file_bytes": _step_path(lab).stat().st_size}
    ordinary = _in_memory(lab, monkeypatch)
    assert ordinary.weights_backing["mapped"] is False and ordinary.weights_backing["reason"] == REASONS["off"]
    assert torch.equal(_scores(mapped), _scores(ordinary))
    assert _digest(_scores(mapped)) == _digest(_scores(ordinary))
    for use_cache in (True, False):
        assert _reply(mapped, use_cache=use_cache) == _reply(ordinary, use_cache=use_cache)
    assert json.dumps(mapped.tokeniser.to_json(), sort_keys=True) == json.dumps(ordinary.tokeniser.to_json(), sort_keys=True)
    model = mapped.model
    assert model.head.weight is model.tok_emb.weight, "the tied output layer is the embedding table itself"
    assert not model.training and all(p.dtype == torch.float32 for p in model.parameters())
    for method in ("embedding_table",):
        assert torch.equal(getattr(mapped, method)(), getattr(ordinary, method)())
    readout, again = mapped.neuron_readout(0), ordinary.neuron_readout(0)
    assert all(torch.equal(readout[key], again[key]) for key in ("output_weights", "norm_weight", "unembedding"))
    parts, theirs = mapped.components(PROMPT), ordinary.components(PROMPT)
    for key in ("embed", "heads", "attn_bias", "mlps", "final_bias_logits", "unembedding"):
        assert torch.equal(parts[key], theirs[key]), key
    resid = torch.randn(3, model.config.n_embd, generator=torch.Generator().manual_seed(0))
    assert torch.equal(mapped.unembed(resid), ordinary.unembed(resid))


def test_the_mapped_model_holds_the_files_pages(lab):
    """Its tensors are a mapping of the step file itself (psutil lists the process's mapped
    files), and nothing of the file is mapped by the in-memory path."""
    step = os.path.realpath(_step_path(lab))
    adapter = _open(lab)
    for name, parameter in adapter.model.named_parameters():
        assert _file_mapped_at(parameter.data_ptr()) == step, name
    ordinary = gpt_kind.load_verified_gpt(_store(lab), _store(lab).get(lab.run["id"]), adapter.checkpoint_step,
                                          expected_evidence=lab.run["config"]["input_evidence"],
                                          max_checkpoint_bytes=100_000_000)
    assert _file_mapped_at(ordinary.model.tok_emb.weight.data_ptr()) != step


def test_an_in_place_write_into_a_mapped_weight_leaves_the_file_unchanged(lab):
    adapter = _open(lab)
    path = _step_path(lab)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with torch.no_grad():
        adapter.model.tok_emb.weight.add_(1.0)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    registry.forget_adapters(lab.run["id"])


def test_explore_and_chat_routes_answer_alike_mapped_and_not(lab, monkeypatch):
    def answers() -> str:
        registry.forget_adapters(lab.run["id"])
        inspected = lab.client.post("/api/inspect", json={"run_id": lab.run["id"], "text": "the quick brown"})
        assert inspected.status_code == 200, inspected.text
        replied = lab.client.post("/api/chat", json={"run_id": lab.run["id"], "messages": [{"role": "you", "text": "the "}],
                                                     "seed": 1, "max_new_tokens": 12, "temperature": 1.0})
        assert replied.status_code == 200 and '"error"' not in replied.text, replied.text
        events = [json.loads(line[6:]) for line in replied.text.splitlines() if line.startswith("data: ")]
        reply = [{key: value for key, value in event.items() if key not in ("ms", "total_ms")} for event in events]
        body = inspected.json()
        body.get("arch", {}).pop("weights_backing", None)
        return hashlib.sha256(json.dumps([body, reply], sort_keys=True).encode()).hexdigest()

    mapped = answers()
    monkeypatch.setenv("MODELLAB_MAPPED_WEIGHTS", "0")
    assert answers() == mapped


def test_reason_is_in_describe(lab, monkeypatch):
    adapter = _in_memory(lab, monkeypatch)
    size = _step_path(lab).stat().st_size
    assert adapter.describe()["weights_backing"] == {"mapped": False, "reason": REASONS["off"], "file_bytes": size}
    assert _open(lab).describe()["weights_backing"] == {"mapped": True, "reason": None, "file_bytes": size}


def test_the_verified_reader_for_comparisons_is_never_mapped(lab):
    store = _store(lab)
    run = store.get(lab.run["id"])
    adapter = gpt_kind.load_verified_gpt(store, run, run.steps_available[-1], expected_evidence=run.config["input_evidence"],
                                         max_checkpoint_bytes=100_000_000)
    assert adapter._backing is None and "weights_backing" not in adapter.describe()


@pytest.mark.parametrize("device, key", [("mps", "mps"), ("cuda", "cuda")])
def test_mps_and_cuda_loads_are_not_mapped(lab, monkeypatch, device, key):
    decided = []
    real = mapped_weights.Decider.__call__

    def on_device(self, node, fd):
        self.device = device
        answer = real(self, node, fd)
        decided.append(self.decision)
        self.device = "cpu"
        return answer

    monkeypatch.setattr(mapped_weights.Decider, "__call__", on_device)
    adapter = _open(lab, cached=False)
    assert decided == [mapped_weights.Eligibility(False, REASONS[key])]
    assert adapter.weights_backing["reason"] == REASONS[key] and adapter._backing is None


@needs_mps
def test_a_real_mps_load_is_not_mapped(lab):
    store = _store(lab)
    run = store.get(lab.run["id"])
    adapter = registry.read_step(store, run, run.steps_available[-1], "mps")
    assert adapter.weights_backing == {"mapped": False, "reason": REASONS["mps"],
                                       "file_bytes": _step_path(lab).stat().st_size}
    assert next(adapter.model.parameters()).device.type == "mps"


def test_a_mapped_read_that_fails_is_copied_into_memory(lab, monkeypatch):
    from modellab.training import loop

    real = torch.load

    def failing(source, *args, **kwargs):
        if kwargs.get("mmap"):
            raise RuntimeError("no mapping")
        return real(source, *args, **kwargs)

    monkeypatch.setattr(loop.torch, "load", failing)
    before = _open_descriptors()
    adapter = _open(lab, cached=False)
    assert adapter.weights_backing["mapped"] is False
    assert adapter.weights_backing["reason"] == "The mapped read failed (RuntimeError); the weights were copied into memory."
    assert _open_descriptors() == before


def test_weights_that_cannot_be_adopted_are_copied_into_memory(lab, monkeypatch):
    monkeypatch.setattr(gpt_kind, "_adopt", lambda saved_model, shape: None)
    ordinary = _scores(_in_memory(lab, monkeypatch))
    before = _open_descriptors()
    adapter = _open(lab, cached=False)
    assert adapter.weights_backing == {"mapped": False, "reason": REASONS["adopt"],
                                       "file_bytes": _step_path(lab).stat().st_size}
    assert adapter._backing is None and torch.equal(_scores(adapter), ordinary)
    assert _open_descriptors() == before


def test_pytorchs_option_changed_during_the_load_is_copied_into_memory(lab, monkeypatch):
    real = mapped_weights.private_mappings
    asked = []

    def changed_after_the_decision():
        asked.append(1)
        return len(asked) == 1

    monkeypatch.setattr(mapped_weights, "private_mappings", changed_after_the_decision)
    adapter = _open(lab, cached=False)
    assert adapter.weights_backing["reason"] == REASONS["mmap_option"] and adapter._backing is None
    monkeypatch.setattr(mapped_weights, "private_mappings", real)


# --- lifetime -------------------------------------------------------------------------


def test_a_file_replaced_by_name_never_answers_with_the_new_files_numbers(lab):
    """The mapping follows the verified file, not the name: replacing the step by name is
    a change of the verified file's change time (the reader's standard), so the model in
    use refuses rather than answer, and the next request reads the new file."""
    adapter = _open(lab)
    _scores(adapter)
    path = _step_path(lab)
    copy = path.with_name("copy.pt")
    copy.write_bytes(b"PK\x03\x04" + b"\0" * 1024)
    os.replace(copy, path)
    with pytest.raises(gpt_kind.LabError) as caught:
        _scores(adapter)
    assert caught.value.code == "checkpoint_changed"


def _deleted(lab, path_name: str):
    run_id = lab.run["id"]
    worker = lab.app.state.worker
    if path_name == "run deletion":
        worker.delete(run_id)
    elif path_name == "snapshot deletion":
        worker.delete_snapshots(run_id)
    elif path_name == "retention apply":
        from modellab.training.retention import apply as retention_apply

        run = _store(lab).get(run_id)
        retention_apply.announce(worker, run_id, [("checkpoint", run.steps_available[-1])])
    elif path_name == "reset":
        preview = lab.client.get("/api/settings/reset-preview").json()
        done = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA",
                                                             "token": preview["token"]})
        assert done.status_code == 200, done.text
    elif path_name == "retrain":
        registry.forget_adapters(run_id)  # what the worker calls when a run is carried on or rewound
    else:
        raise AssertionError(path_name)


@pytest.mark.parametrize("path_name", ["run deletion", "snapshot deletion", "retention apply", "reset", "retrain"])
def test_each_deletion_path_releases_the_mapping(lab, path_name):
    before = _open_descriptors()
    adapter = _open(lab)
    assert adapter._backing is not None
    model = weakref.ref(adapter.model)
    assert _open_descriptors() == before + 1, "the kept descriptor"
    del adapter
    _deleted(lab, path_name)
    gc.collect()
    assert model() is None, f"{path_name} must forget the mapped adapter"
    assert _open_descriptors() == before


def test_an_archive_move_releases_the_mapping(lab, tmp_path):
    from test_storage_runs import transfer

    archive = tmp_path / "archive"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    before = _open_descriptors()
    adapter = _open(lab)
    model = weakref.ref(adapter.model)
    del adapter
    transfer(lab, lab.run["id"], "archive")
    gc.collect()
    assert model() is None, "moving the run to the archive must forget the mapped adapter"
    assert _open_descriptors() == before


def test_many_loads_and_forgets_leak_no_descriptor(lab):
    before = _open_descriptors()
    for _ in range(12):
        adapter = _open(lab)
        _scores(adapter)
        del adapter
        registry.forget_adapters(lab.run["id"])
    gc.collect()
    assert _open_descriptors() == before


def test_a_load_that_fails_after_the_decision_keeps_no_descriptor(lab, monkeypatch):
    def refuse(*args):
        raise gpt_kind.LabError("checkpoint_unreadable", "x", "y")

    monkeypatch.setattr(gpt_kind, "verify_step_inputs", refuse)
    before = _open_descriptors()
    for _ in range(3):
        with pytest.raises(gpt_kind.LabError):
            _open(lab, cached=False)
    gc.collect()
    assert _open_descriptors() == before


@needs_hdiutil
def test_archived_step_on_another_disk_is_not_mapped(lab, tmp_path, monkeypatch):
    """The archive on a disposable disk image (its own `st_dev`): the archived step is read
    into memory with the other-disk reason, and answers as before."""
    from test_retention_full_disk import _attached
    from test_storage_runs import transfer

    # The data folder's disk passes; the image is another disk, refused by the real rule
    # (`_library_device` is the data folder's here).
    scores = _scores(_open(lab))
    registry.forget_adapters(lab.run["id"])
    image, mount = tmp_path / "archive.dmg", tmp_path / "volume"
    mount.mkdir()
    attached = _attached(image, mount)
    volume = next(attached)
    try:
        archive = volume / "archive"
        archive.mkdir()
        assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
        transfer(lab, lab.run["id"], "archive")
        adapter = _open(lab, cached=False)
        assert adapter.weights_backing["mapped"] is False
        assert adapter.weights_backing["reason"] == REASONS["other_disk"]
        assert torch.equal(_scores(adapter), scores)
        del adapter
        registry.forget_adapters(lab.run["id"])
        gc.collect()
    finally:
        attached.close()


# --- the in-use check -----------------------------------------------------------------


def _assert_forgotten(lab, model_ref) -> None:
    gc.collect()
    assert model_ref() is None, "a changed file's adapter is forgotten"


@needs_punch
def test_hole_punch_is_caught_in_use(lab):
    adapter = _open(lab)
    scores = _scores(adapter)
    model = weakref.ref(adapter.model)
    stream = adapter.generate(PROMPT[:4], max_new_tokens=6, seed=3, temperature=1.0, use_cache=True)
    first = next(stream)
    _punch(_step_path(lab))
    with pytest.raises(gpt_kind.LabError) as caught:
        next(stream)
    assert caught.value.code == "checkpoint_changed" and caught.value.status == 409
    assert caught.value.message == "The saved step changed while the lab was using it."
    assert caught.value.hint == "Try again: the lab reads the saved step afresh."
    assert first["token"]["id"] >= 0
    for read in (lambda: _scores(adapter), adapter.embedding_table, lambda: adapter.neuron_readout(0),
                 lambda: adapter.components(PROMPT), lambda: adapter.unembed(torch.zeros(2, adapter.model.config.n_embd)),
                 adapter.check_backing):
        with pytest.raises(gpt_kind.LabError) as again:
            read()
        assert again.value.code == "checkpoint_changed"
    del adapter, stream, read, caught, again
    _assert_forgotten(lab, model)
    # The next request loads the new version afresh, through the ordinary checks.
    with pytest.raises(gpt_kind.LabError) as reloaded:
        _open(lab)
    assert reloaded.value.code in ("checkpoint_unreadable", "input_evidence_mismatch"), reloaded.value.code
    assert torch.isfinite(scores).all()


@needs_punch
def test_a_streamed_reply_ends_with_the_error_through_the_route(lab, monkeypatch):
    """Chat's stream: a token is sent only after the forward pass that chose it was checked."""
    path = _step_path(lab)
    sent = []
    original = gpt_kind.GPTAdapter.generate

    def punching(self, ids, ablation=None, **options):
        for number, step in enumerate(original(self, ids, ablation, **options)):
            sent.append(step["token"]["id"])
            if number == 2:
                _punch(path)
            yield step

    monkeypatch.setattr(gpt_kind.GPTAdapter, "generate", punching)
    replied = lab.client.post("/api/chat", json={"run_id": lab.run["id"], "messages": [{"role": "you", "text": "the "}],
                                                 "seed": 1, "max_new_tokens": 12, "temperature": 1.0})
    events = [json.loads(line[6:]) for line in replied.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == {"error": {"code": "checkpoint_changed", "message": "The saved step changed while the lab was using it.",
                                    "hint": "Try again: the lab reads the saved step afresh."}}
    tokens = [event for event in events if "token" in event]
    assert [event["token"]["id"] for event in tokens] == sent and len(sent) == 3, "no token chosen after the punch is sent"


@needs_punch
def test_a_punch_during_a_forward_pass_is_caught_after_it(lab):
    adapter = _open(lab)
    path = _step_path(lab)
    block = adapter.model.blocks[0]
    handle = block.register_forward_hook(lambda module, args, output: _punch(path))
    try:
        with pytest.raises(gpt_kind.LabError) as caught:
            _scores(adapter)
    finally:
        handle.remove()
    assert caught.value.code == "checkpoint_changed"


def test_times_changed_by_hand_are_refused(lab):
    before = _open_descriptors()
    adapter = _open(lab)
    model = weakref.ref(adapter.model)
    path = _step_path(lab)
    links = path.stat().st_nlink
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert path.stat().st_nlink == links
    with pytest.raises(gpt_kind.LabError) as caught:
        _scores(adapter)
    assert caught.value.code == "checkpoint_changed"
    assert _open_descriptors() == before, "the kept descriptor is closed as soon as the change is seen"
    os.utime(path, ns=(path.stat().st_atime_ns, adapter._backing._mtime))
    with pytest.raises(gpt_kind.LabError):
        adapter.check_backing()  # a change seen once is refused for good, even with the time set back
    del adapter, caught
    _assert_forgotten(lab, model)


def test_a_write_over_the_file_is_refused_in_use(lab):
    """A write does not reach the private mapping (measured), but the version changed, so
    the result is refused and the next request reads the new file."""
    adapter = _open(lab)
    path = _step_path(lab)
    data = bytearray(path.read_bytes())
    with open(path, "r+b") as stream:
        stream.seek(len(data) // 2)
        stream.write(bytes(data[len(data) // 2:len(data) // 2 + 8]))
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    with pytest.raises(gpt_kind.LabError):
        adapter.embedding_table()


def test_a_change_during_the_load_is_refused(lab, monkeypatch):
    path = _step_path(lab)
    real = gpt_kind.verify_step_inputs

    def touched(*args, **kwargs):
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
        return real(*args, **kwargs)

    monkeypatch.setattr(gpt_kind, "verify_step_inputs", touched)
    before = _open_descriptors()
    with pytest.raises(gpt_kind.LabError) as caught:
        _open(lab, cached=False)
    assert caught.value.code == "checkpoint_changed"
    gc.collect()
    assert _open_descriptors() == before


def test_in_memory_check_makes_no_system_call(lab, monkeypatch):
    adapter = _in_memory(lab, monkeypatch)
    assert adapter._backing is None
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in adapter.model.modules())

    def no_stat(*args, **kwargs):
        raise AssertionError("an in-memory adapter asked the file system")

    monkeypatch.setattr(mapped_weights.os, "fstat", no_stat)
    adapter.check_backing()
    monkeypatch.undo()
    monkeypatch.setattr(mapped_weights.Backing, "check", no_stat)
    assert _scores(adapter).shape[0] == len(PROMPT)
    adapter.embedding_table()
    adapter.neuron_readout(0)
    _reply(adapter)


def test_the_hooks_cannot_be_skipped_by_a_caller(lab):
    """Every module of a mapped model carries the check before and after its call."""
    adapter = _open(lab)
    for module in adapter.model.modules():
        assert module._forward_pre_hooks and module._forward_hooks, type(module).__name__


def test_a_copy_of_a_mapped_model_holds_its_own_weights(lab):
    import copy

    adapter = _open(lab)
    copied = copy.deepcopy(adapter.model)
    assert not {t.untyped_storage().data_ptr() for t in copied.parameters()} & {
        t.untyped_storage().data_ptr() for t in adapter.model.parameters()}
    with torch.no_grad():
        assert torch.equal(copied(torch.tensor([PROMPT]))[0][0], _scores(adapter))
    # An ordinary model: without the file checks, so the lessons' own hooks accept it.
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in copied.modules())
    from modellab.interventions.hooks import capture

    capture(copied.eval(), PROMPT)
    # Hooks a person adds to the mapped model itself are kept by a copy; the checks are not.
    handle = adapter.model.blocks[0].register_forward_hook(lambda module, args, output: None)
    again = copy.deepcopy(adapter.model)
    assert len(again.blocks[0]._forward_hooks) == 1 and not again.ln_f._forward_hooks
    handle.remove()
    assert len(adapter.model.ln_f._forward_hooks) == 1, "the original keeps its checks"


# --- every direct read of `adapter.model` ---------------------------------------------


def _changed(adapter, monkeypatch):
    def refuse():
        raise mapped_weights.changed_error()

    monkeypatch.setattr(adapter._backing, "check", refuse)


DIRECT_SITES = {
    "trace": lambda lab: lab.client.post("/api/inspect/trace", json={"run_id": lab.run["id"], "text": "the quick", "head": 0}),
    "neuron calculation": lambda lab: lab.client.post(f"/api/runs/{lab.run['id']}/neurons/calculation", json={
        "text": "the quick", "layer": 0, "neuron": 0}),
    "generation's work estimate": lambda lab: lab.client.post("/api/generate", json={
        "run_id": lab.run["id"], "text": "the ", "max_new_tokens": 2}),
    "snippets": lambda lab: lab.client.post("/api/snippets/tokens", json={"run_id": lab.run["id"], "text": "the"}),
    # The adapter's own methods that read weights without a module call.
    "embedding_table": lambda lab: _open(lab).embedding_table(),
    "neuron_readout": lambda lab: _open(lab).neuron_readout(0),
    "components": lambda lab: _open(lab).components(PROMPT),
    "unembed": lambda lab: _open(lab).unembed(torch.zeros(2, _open(lab).model.config.n_embd)),
    "Explore's vocabulary map": lambda lab: lab.client.get(f"/api/runs/{lab.run['id']}/vocab-map"),
}


@pytest.mark.parametrize("site", DIRECT_SITES, ids=DIRECT_SITES.keys())
def test_every_direct_weight_read_is_checked(lab, monkeypatch, site):
    """For each call site that reads `adapter.model` directly (the as-built list), a mapped
    adapter whose check refuses makes it refuse with `checkpoint_changed`, with no module
    call needed to catch it (module hooks are removed here)."""
    adapter = _open(lab)
    assert adapter._backing is not None
    for module in adapter.model.modules():
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
    calls = []
    real = gpt_kind.GPTAdapter.check_backing

    def counted(self):
        calls.append(self)
        return real(self)

    monkeypatch.setattr(gpt_kind.GPTAdapter, "check_backing", counted)
    # The cache would otherwise see the refusal first and load the step again.
    monkeypatch.setattr(registry, "_backing_current", lambda adapter: True)
    _changed(adapter, monkeypatch)
    try:
        answer = DIRECT_SITES[site](lab)
    except gpt_kind.LabError as error:
        assert error.code == "checkpoint_changed"
    else:
        assert answer.status_code == 409 and answer.json()["error"]["code"] == "checkpoint_changed", answer.text
    assert calls, "the site called check_backing"


# --- review of phase 2 (29 December 2026) ----------------------------------------------


def test_lab_load_hands_the_persons_code_a_model_in_memory(lab):
    """`Lab.load` gives the model itself to code the lab does not control, which may read
    its tensors without a module call: it is never mapped, even when Explore holds the same
    step mapped, and Explore keeps its own."""
    from modellab.lab import Lab

    step = os.path.realpath(_step_path(lab))
    explore = _open(lab)
    assert explore._backing is not None
    loaded = Lab(lab.data_dir).load(lab.run["id"])
    assert loaded.adapter is not explore and loaded.adapter._backing is None
    assert loaded.adapter.weights_backing == {"mapped": False, "reason": REASONS["lab_load"],
                                              "file_bytes": _step_path(lab).stat().st_size}
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in loaded.model.modules())
    for name, parameter in loaded.model.named_parameters():
        assert _file_mapped_at(parameter.data_ptr()) != step, name
    assert torch.equal(loaded.forward(PROMPT)[0][0], _scores(explore))
    assert _open(lab) is explore, "Explore's mapped adapter is still the cached one"
    # Opened first by Lab.load, then by Explore: each gets its own.
    registry.forget_adapters(lab.run["id"])
    first = Lab(lab.data_dir).load(lab.run["id"])
    assert first.adapter._backing is None and _open(lab)._backing is not None


def _bump(path: Path) -> None:
    """A change the version sees on every platform (the hole punch needs macOS)."""
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))


@needs_punch
def test_a_punch_with_its_times_set_back_then_a_delete_is_refused(lab):
    """The reader's standard: any change of the change time is a change. A hole punched,
    the modification time set back and the file then deleted changes the numbers (measured
    by the review) with size and modification time as verified; only the change time and
    the link count say so."""
    adapter = _open(lab)
    path = _step_path(lab)
    node = path.stat()
    with open(path, "r+b") as stream:
        mapped_weights._punch(stream.fileno(), node.st_size // 4096 * 4096)
        os.utime(stream.fileno(), ns=(node.st_atime_ns, node.st_mtime_ns))
    path.unlink()
    with pytest.raises(gpt_kind.LabError) as caught:
        _scores(adapter)
    assert caught.value.code == "checkpoint_changed"


def test_a_deleted_step_in_use_is_refused_and_the_next_request_says_it_is_gone(lab):
    """Deleting the file changes its change time: the reader's standard refuses that, so a
    mapped model refuses too (an in-flight request ends with checkpoint_changed)."""
    adapter = _open(lab)
    _step_path(lab).unlink()
    with pytest.raises(gpt_kind.LabError) as caught:
        _scores(adapter)
    assert caught.value.code == "checkpoint_changed"


def test_a_false_alarm_is_answered_afresh_by_the_next_request(lab):
    """An ordinary event that changes only the file's times or metadata (touch, an extended
    attribute, a rename) is refused as a change; the next request reads the file again
    by its new version and answers."""
    body = {"run_id": lab.run["id"], "text": "the quick brown"}
    first = lab.client.post("/api/inspect", json=body)
    assert first.status_code == 200, first.text
    path = _step_path(lab)
    _bump(path)
    # A new request never starts on a cached model whose file changed: it reads it again.
    again = lab.client.post("/api/inspect", json=body)
    assert again.status_code == 200, again.text
    assert again.json()["arch"]["weights_backing"]["mapped"] is True
    assert {k: v for k, v in again.json().items() if k != "arch"} == {k: v for k, v in first.json().items() if k != "arch"}


def test_a_cached_adapter_whose_file_changed_is_refused_before_it_answers(lab):
    """The cache kept the adapter under the old version; a request in flight that already
    holds it is refused, and the next request answers from the file read again."""
    adapter = _open(lab)
    _bump(_step_path(lab))
    with pytest.raises(gpt_kind.LabError) as caught:
        adapter.generate(PROMPT[:4], max_new_tokens=2, seed=3).__next__()
    assert caught.value.code == "checkpoint_changed"
    fresh = _open(lab)
    assert fresh is not adapter and fresh._backing is not None
    assert len(_reply(fresh)) == 10


def _version_changes_during(monkeypatch, target, name, path, *, after=True):
    """Make the step's version change inside `target.name`, after (or before) it runs."""
    real = getattr(target, name)

    def changing(*args, **kwargs):
        if not after:
            _bump(path)
        result = real(*args, **kwargs)
        if after:
            _bump(path)
        return result

    monkeypatch.setattr(target, name, changing)


@pytest.mark.parametrize("method", ["embedding_table", "neuron_readout", "components", "unembed"])
def test_each_direct_read_is_checked_after_it_read(lab, monkeypatch, method):
    """The check of each adapter method that reads weights without a module call comes
    after the read: a change of the file just after the weights were copied is refused.
    (The module hooks are removed so only the method's own check can see it.)"""
    adapter = _open(lab)
    for module in adapter.model.modules():
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
    _version_changes_during(monkeypatch, gpt_kind.GPTAdapter, "_own", _step_path(lab))
    if method == "unembed":
        _version_changes_during(monkeypatch, type(adapter.model), "unembed", _step_path(lab))
    calls = {"embedding_table": lambda: adapter.embedding_table(), "neuron_readout": lambda: adapter.neuron_readout(0),
             "components": lambda: adapter.components(PROMPT),
             "unembed": lambda: adapter.unembed(torch.zeros(2, adapter.model.config.n_embd))}
    with pytest.raises(gpt_kind.LabError) as caught:
        calls[method]()
    assert caught.value.code == "checkpoint_changed"


ROUTE_SITES = {
    # route, body, a module whose call happens before the site's own direct reads
    "trace": ("/api/inspect/trace", {"text": "the quick", "head": 0}, lambda model: model.head),
    "neuron calculation": ("/api/runs/{run}/neurons/calculation", {"text": "the quick", "layer": 0, "neuron": 0},
                           lambda model: model),
}


@pytest.mark.parametrize("site", ROUTE_SITES, ids=ROUTE_SITES.keys())
def test_each_direct_route_read_is_checked_after_its_last_module_call(lab, site):
    """The site's own check comes after its last read: the version changes after the
    site's last module call (with the module checks removed), and the route refuses."""
    route, body, module_of = ROUTE_SITES[site]
    adapter = _open(lab)
    for module in adapter.model.modules():
        module._forward_pre_hooks.clear()
        module._forward_hooks.clear()
    path = _step_path(lab)
    module_of(adapter.model).register_forward_hook(lambda module, args, output: _bump(path))
    answer = lab.client.post(route.format(run=lab.run["id"]), json={"run_id": lab.run["id"], **body})
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "checkpoint_changed", answer.text


def test_a_deep_copy_made_while_the_file_changed_is_refused(lab, monkeypatch):
    """A copy of a mapped model holds numbers read from the mapping during the copy and no
    checks of its own: the file's version is checked once the copy is made."""
    import copy

    adapter = _open(lab)
    path = _step_path(lab)
    real = torch.nn.Parameter.__deepcopy__
    seen = []

    def copying(self, memo):
        copied = real(self, memo)
        if not seen:
            seen.append(1)
            _bump(path)  # while the copy is being made, after a weight was read
        return copied

    monkeypatch.setattr(torch.nn.Parameter, "__deepcopy__", copying)
    with pytest.raises(gpt_kind.LabError) as caught:
        copy.deepcopy(adapter.model)
    assert caught.value.code == "checkpoint_changed"


def test_a_deep_copy_of_one_block_is_checked_too(lab, monkeypatch):
    import copy

    adapter = _open(lab)
    good = copy.deepcopy(adapter.model.blocks[0])
    assert not any(module._forward_hooks for module in good.modules())
    _bump(_step_path(lab))
    with pytest.raises(gpt_kind.LabError):
        copy.deepcopy(adapter.model.blocks[0])


def test_a_mapped_model_is_not_pickled(lab):
    """A pickle (or `torch.save` of the model) writes the weights after any check the
    pickle could make, so a mapped model refuses; `copy.deepcopy` it first."""
    import io
    import pickle

    adapter = _open(lab)
    with pytest.raises(TypeError, match="deepcopy"):
        pickle.dumps(adapter.model)
    with pytest.raises(TypeError, match="deepcopy"):
        torch.save(adapter.model, io.BytesIO())
    import copy

    restored = pickle.loads(pickle.dumps(copy.deepcopy(adapter.model)))
    with torch.no_grad():
        assert torch.equal(restored(torch.tensor([PROMPT]))[0][0], _scores(adapter))


def _descriptors_of(path: Path) -> int:
    """How many of this process's descriptors are open on `path`'s file (another test's
    leftovers, freed meanwhile, do not count)."""
    node = path.stat()
    count = 0
    for name in os.listdir("/dev/fd"):
        try:
            opened = os.fstat(int(name))
        except (OSError, ValueError):
            continue
        count += (opened.st_dev, opened.st_ino) == (node.st_dev, node.st_ino)
    return count


def test_two_hundred_loads_failures_and_forgets_leak_no_descriptor(lab, monkeypatch):
    path = _step_path(lab)
    before = _descriptors_of(path)
    for number in range(200):
        adapter = _open(lab, cached=number % 2 == 0)
        if number % 5 == 0:
            stream = adapter.generate(PROMPT[:4], max_new_tokens=4, seed=3)
            next(stream)
            stream.close()  # a cancelled stream
        if number % 7 == 0:
            os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000))
            with pytest.raises(gpt_kind.LabError):
                adapter.check_backing()
        del adapter
        if number % 3 == 0:
            registry.forget_adapters(lab.run["id"])
    registry.forget_adapters(lab.run["id"])
    gc.collect()
    assert _descriptors_of(path) == before == 0


def test_two_requests_on_one_adapter_while_a_third_forgets_it(lab):
    import threading

    adapter = _open(lab)
    expected = _reply(adapter)
    model = weakref.ref(adapter.model)
    replies, errors = [], []

    def ask():
        try:
            for _ in range(5):
                replies.append(_reply(adapter))
        except Exception as error:  # noqa: BLE001 - reported below
            errors.append(error)

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for thread in threads:
        thread.start()
    for _ in range(20):
        registry.forget_adapters(lab.run["id"])
    for thread in threads:
        thread.join(60)
    assert not errors and replies == [expected] * 10
    del adapter
    gc.collect()
    assert model() is None


def test_a_new_request_reads_a_replaced_step_afresh_rather_than_refuse(lab):
    """The cache may hold an adapter under a key without the file's version (no catalogue):
    a new request checks a cached mapped model's file before it is used, and loads the step
    again if it changed, so only a request already in flight is refused."""
    adapter = _open(lab)
    path = _step_path(lab)
    copy = path.with_name("copy.pt")
    copy.write_bytes(path.read_bytes())
    os.replace(copy, path)
    fresh = _open(lab)
    assert fresh is not adapter and fresh._backing is not None
    assert torch.equal(_scores(fresh), _scores(_in_memory_now(lab)))
    with pytest.raises(gpt_kind.LabError):
        _scores(adapter)


def _in_memory_now(lab):
    os.environ["MODELLAB_MAPPED_WEIGHTS"] = "0"
    try:
        return _open(lab, cached=False)
    finally:
        del os.environ["MODELLAB_MAPPED_WEIGHTS"]


# --- every route: nothing computed after the last check leaves ---------------------------

TIMING = {"ms", "total_ms", "wall_ms", "elapsed_ms", "seconds", "created", "id", "measurement", "load_ms"}


def _calm(value):
    """A reply without its timings, which differ from run to run."""
    if isinstance(value, dict):
        return {key: _calm(item) for key, item in value.items() if key not in TIMING}
    if isinstance(value, list):
        return [_calm(item) for item in value]
    return value


def _events(text: str) -> list:
    return [_calm(json.loads(line[6:])) for line in text.splitlines() if line.startswith("data: {")]


ROUTES = {
    "inspect, every panel": ("post", "/api/inspect", {"run_id": "{run}", "text": "the quick brown",
                                                      "parts": ["embeddings", "attention_row", "layers", "odds"]}),
    "inspect, a part switched off": ("post", "/api/inspect", {"run_id": "{run}", "text": "the quick brown",
                                                              "parts": ["odds"],
                                                              "ablation": {"mode": "mean",
                                                                           "components": [{"kind": "mlp", "layer": 0}]}}),
    "generate, a part switched off": ("post", "/api/generate", {"run_id": "{run}", "text": "the ", "max_new_tokens": 4,
                                                                "seed": 1, "ablation": {"mode": "zero", "components": [
                                                                    {"kind": "head", "layer": 0, "head": 0}]}}),
    "attribution": ("post", "/api/inspect/attribution", {"run_id": "{run}", "text": "the quick brown"}),
    "trace": ("post", "/api/inspect/trace", {"run_id": "{run}", "text": "the quick", "head": 0}),
    "surprise": ("post", "/api/inspect/surprise", {"run_id": "{run}", "text": "the quick brown fox"}),
    "neuron calculation": ("post", "/api/runs/{run}/neurons/calculation", {"text": "the quick", "layer": 0, "neuron": 0}),
    "active neurons": ("post", "/api/runs/{run}/neurons/active", {"text": "the quick", "layer": 0}),
    "vocabulary map": ("get", "/api/runs/{run}/vocab-map", None),
    "neighbours": ("post", "/api/runs/{run}/neighbours", {"token_id": 3}),
    "timeline attention": ("post", "/api/runs/{run}/timeline/attention", {"text": "the quick"}),
    "timeline vocabulary map": ("get", "/api/runs/{run}/timeline/vocab-map", None),
    "generate": ("post", "/api/generate", {"run_id": "{run}", "text": "the ", "max_new_tokens": 8, "seed": 1}),
    "chat": ("post", "/api/chat", {"run_id": "{run}", "messages": [{"role": "you", "text": "the "}], "seed": 1,
                                   "max_new_tokens": 8, "temperature": 1.0}),
    "OpenAI chat, streamed": ("post", "/v1/chat/completions", {"model": "lab-{run}", "seed": 1, "max_tokens": 8, "stream": True,
                                                               "messages": [{"role": "user", "content": "the "}]}),
    "OpenAI chat, whole": ("post", "/v1/chat/completions", {"model": "lab-{run}", "seed": 1, "max_tokens": 8,
                                                            "messages": [{"role": "user", "content": "the "}]}),
    "snippet": ("post", "/api/snippets/tokens", {"run_id": "{run}", "text": "the"}),
}


def _filled(value, run_id):
    if isinstance(value, str):
        return value.replace("{run}", run_id)
    if isinstance(value, dict):
        return {key: _filled(item, run_id) for key, item in value.items()}
    if isinstance(value, list):
        return [_filled(item, run_id) for item in value]
    return value


@pytest.mark.parametrize("route", ROUTES, ids=ROUTES.keys())
def test_no_route_returns_numbers_read_after_its_last_check(lab, monkeypatch, route):
    """For each route that can use a mapped model: the weights are changed (and the file's
    version with them) just after the Nth check the request makes, for the last, the one
    before it, the middle and the first. The reply is then either refused with
    checkpoint_changed or the same as without the change: nothing read after a check
    leaves unchecked. A stream sends only what came before the change, then the error."""
    method, url, body = ROUTES[route]
    run_id = lab.run["id"]
    url, body = _filled(url, run_id), _filled(body, run_id)
    path = _step_path(lab)
    state = {"calls": 0, "at": None}
    real_watch, real_check = mapped_weights.Backing.watch, mapped_weights.Backing.check

    def watch(self, model):
        self._review_model = weakref.ref(model)
        return real_watch(self, model)

    def check(self):
        real_check(self)
        state["calls"] += 1
        if state["calls"] == state["at"]:
            model = self._review_model()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()  # what a hole punched in the file would make them
            _bump(path)

    monkeypatch.setattr(mapped_weights.Backing, "watch", watch)
    monkeypatch.setattr(mapped_weights.Backing, "check", check)

    def ask():
        answer = getattr(lab.client, method)(url, **({"json": body} if body is not None else {}))
        streamed = answer.headers.get("content-type", "").startswith("text/event-stream")
        return answer.status_code, (_events(answer.text) if streamed else _calm(answer.json())), streamed

    lab.client.put("/api/settings", json={"openai_api": True})
    registry.forget_adapters(run_id)
    status, expected, streamed = ask()  # loads the step
    assert status == 200, expected
    state["calls"] = 0
    status, again, _ = ask()
    assert status == 200 and again == expected, "the reply is the same twice"
    checks = state["calls"]
    assert checks > 0, "the route checked the file at least once"
    for at in sorted({checks, max(1, checks - 1), max(1, checks // 2), 1}, reverse=True):
        registry.forget_adapters(run_id)
        _open(lab)  # cached, unchanged, so the request below uses it and makes the same checks
        state["calls"], state["at"] = 0, at
        status, reply, _ = ask()
        state["at"] = None
        label = f"{route}: weights changed after check {at} of {checks}"
        if streamed and status == 200:
            if reply == expected:
                continue
            assert reply[-1].get("error", {}).get("code") == "checkpoint_changed", (label, reply[-1])
            assert reply[:-1] == expected[:len(reply) - 1], f"{label}: what was sent before the error is unchanged"
        elif status == 200:
            assert reply == expected, f"{label}: a reply that differs was returned"
        else:
            assert status == 409, (label, reply)
            assert reply["error"]["code"] == "checkpoint_changed", (label, reply)


def test_a_change_is_refused_before_a_module_computes(lab, monkeypatch):
    """The check before each module call: a model whose file changed does no work."""
    adapter = _open(lab)
    ran = []
    real = type(adapter.model.blocks[0]).forward
    monkeypatch.setattr(type(adapter.model.blocks[0]), "forward", lambda self, *a, **k: ran.append(1) or real(self, *a, **k))
    _bump(_step_path(lab))
    with pytest.raises(gpt_kind.LabError):
        adapter.model.blocks[0](torch.zeros(1, 2, adapter.model.config.n_embd))
    assert ran == []
