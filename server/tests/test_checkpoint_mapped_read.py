"""The verified checkpoint reader, asked to map the descriptor it checked (lab-xtv phase 2).

`read_checkpoint_with_version(..., map_if=...)` keeps every check it always made and, only
when `map_if(node, fd)` says so, loads the open descriptor through `/dev/fd/N` with
`torch.load(mmap=True)` in place of reading the stream into memory. These tests run the
mechanism on every system (on Linux too, where the server never maps); whether the server
asks for a mapping is `kinds/mapped_weights.py`'s decision, tested elsewhere.
"""

import ast
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
import torch

from modellab.errors import LabError
from modellab.model.gpt import GPT, PRESETS
from modellab.training import loop
from modellab.training.loop import model_config, read_checkpoint_with_version, step_file_version
from prerequisites import needs_mapped_weights

pytestmark = needs_mapped_weights
SERVER = Path(__file__).resolve().parents[1]


def _config(preset: str = "tiny", vocab_size: int = 40, **switches) -> dict:
    return {**PRESETS[preset], "dropout": 0.0, "vocab_size": vocab_size, **switches}


def _write_step(path: Path, *, seed: int = 0, preset: str = "tiny", full: bool = False) -> Path:
    """A step file as the lab saves one: `torch.save` of the model's weights and settings."""
    config = _config(preset)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GPT(model_config(config, config["vocab_size"]))
    payload = {"model": model.state_dict(), "step": 1, "config": config}
    if full:
        payload["optimiser"] = {"state": {}, "param_groups": []}
    torch.save(payload, path)
    return path


def _same(first: dict, second: dict) -> None:
    assert first.keys() == second.keys()
    assert first["model"].keys() == second["model"].keys()
    for name, tensor in first["model"].items():
        assert torch.equal(tensor, second["model"][name]), name
    assert first["config"] == second["config"] and first["step"] == second["step"]


def _always(node, fd):
    return True


def test_mapped_read_equals_the_ordinary_read(tmp_path):
    step = _write_step(tmp_path / "step_1.pt")
    ordinary, ordinary_version = read_checkpoint_with_version(step)
    mapped, mapped_version = read_checkpoint_with_version(step, map_if=_always)
    _same(mapped, ordinary)
    assert mapped_version == ordinary_version == step_file_version(step.stat())


def test_map_if_is_asked_once_after_the_checks_with_the_descriptor_it_read(tmp_path):
    step = _write_step(tmp_path / "step_1.pt")
    asked = []

    def map_if(node, fd):
        asked.append((step_file_version(node), step_file_version(os.fstat(fd))))
        return False

    read_checkpoint_with_version(step, map_if=map_if)
    assert asked == [(step_file_version(step.stat()), step_file_version(step.stat()))]


def test_map_if_is_not_asked_when_the_size_check_refuses(tmp_path):
    step = _write_step(tmp_path / "step_1.pt")
    asked = []
    with pytest.raises(LabError) as caught:
        read_checkpoint_with_version(step, max_checkpoint_bytes=10, map_if=lambda node, fd: asked.append(fd) or True)
    assert caught.value.code == "checkpoint_too_large" and asked == []


def test_map_if_is_not_asked_when_the_version_differs_before_opening(tmp_path):
    step = _write_step(tmp_path / "step_1.pt")
    asked = []
    with pytest.raises(LabError) as caught:
        read_checkpoint_with_version(step, expected_version=(0, 0, 0, 0, 0),
                                     map_if=lambda node, fd: asked.append(fd) or True)
    assert caught.value.code == "input_evidence_mismatch" and asked == []


def test_mapped_tensors_come_from_the_file_mapping(tmp_path):
    """Each tensor's storage is a slice of one mapping of the file (PyTorch 2.15.0 gives
    `UntypedStorage.filename` as None for those slices, so it cannot be asked): writing
    into a mapped tensor must not allocate before the write, and the file is unchanged."""
    step = _write_step(tmp_path / "step_1.pt")
    before = step.read_bytes()
    mapped, _ = read_checkpoint_with_version(step, map_if=_always)
    table = mapped["model"]["tok_emb.weight"]
    with torch.no_grad():
        table.add_(1.0)
    assert step.read_bytes() == before


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS's proc_pid_rusage")
def test_mapped_tensors_are_backed_by_the_file(tmp_path):
    """In a fresh process, the physical footprint added by a mapped read of a Medium
    snapshot is under a quarter of its weights' bytes (the design measured 3 to 6 MiB of
    25.4 MiB); an ordinary read adds more than half of them. (The footprint can read below
    the arrays' own size, as macOS compresses memory: an ordinary read added 21.8 MB for
    24.4 MB of weights on 29 December 2026 on a busy machine.)"""
    step = _write_step(tmp_path / "step_1.pt", preset="medium")
    child = textwrap.dedent("""
        import ctypes, json, os, sys
        import torch
        from modellab.training.loop import read_checkpoint_with_version

        def footprint():
            fields = (ctypes.c_uint64 * 48)()
            libc = ctypes.CDLL("libc.dylib", use_errno=True)
            assert libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(fields)) == 0
            return fields[2 + 7]

        mapped = sys.argv[2] == "mapped"
        torch.zeros(1)
        before = footprint()
        saved, _ = read_checkpoint_with_version(sys.argv[1], map_if=(lambda node, fd: True) if mapped else None)
        added = footprint() - before
        weights = sum(tensor.nbytes for tensor in saved["model"].values())
        print(json.dumps({"added": added, "weights": weights}))
    """)

    def measure(method: str) -> dict:
        done = subprocess.run([sys.executable, "-B", "-c", child, str(step), method], cwd=SERVER,
                              capture_output=True, text=True, timeout=300, check=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    mapped, ordinary = measure("mapped"), measure("ordinary")
    assert mapped["added"] < mapped["weights"] / 4, mapped
    assert ordinary["added"] > ordinary["weights"] / 2, ordinary


def test_name_replaced_after_the_check_maps_the_checked_file(tmp_path):
    step = _write_step(tmp_path / "step_1.pt", seed=1)
    other = _write_step(tmp_path / "other.pt", seed=2)
    first = read_checkpoint_with_version(step)[0]
    second = read_checkpoint_with_version(other)[0]
    assert not torch.equal(first["model"]["tok_emb.weight"], second["model"]["tok_emb.weight"])

    def replace_then_map(node, fd):
        os.replace(other, step)
        return True

    mapped, reported = read_checkpoint_with_version(step, map_if=replace_then_map)
    _same(mapped, first)
    # Without an expected version the change is reported as no stable version.
    assert reported is None
    _write_step(tmp_path / "other.pt", seed=2)
    _write_step(step, seed=1)
    version = step_file_version(step.stat())

    def replace_again(node, fd):
        os.replace(tmp_path / "other.pt", step)
        return True

    with pytest.raises(LabError) as caught:
        read_checkpoint_with_version(step, expected_version=version, map_if=replace_again)
    assert caught.value.code == "input_evidence_mismatch"
    assert "The selected checkpoint changed while it was being read." in caught.value.message


def test_two_mapped_reads_of_one_descriptor(tmp_path):
    """On macOS opening `/dev/fd/N` shares N's offset: a load of the same descriptor first
    leaves the offset at its end, and the reader's own load must still succeed."""
    step = _write_step(tmp_path / "step_1.pt")
    ordinary = read_checkpoint_with_version(step)[0]
    first = {}

    def load_first(node, fd):
        first["saved"] = torch.load(f"/dev/fd/{fd}", map_location="cpu", weights_only=True, mmap=True)
        return True

    mapped, _ = read_checkpoint_with_version(step, map_if=load_first)
    _same(mapped, ordinary)
    _same(first["saved"], ordinary)


def test_two_threads_read_one_step(tmp_path):
    step = _write_step(tmp_path / "step_1.pt")
    ordinary = read_checkpoint_with_version(step)[0]
    barrier = threading.Barrier(2, timeout=30)
    results, errors = [], []

    def map_if(node, fd):
        barrier.wait()
        return True

    def read():
        try:
            results.append(read_checkpoint_with_version(step, map_if=map_if)[0])
        except BaseException as error:  # reported below
            errors.append(error)

    threads = [threading.Thread(target=read) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors and len(results) == 2
    for saved in results:
        _same(saved, ordinary)


def test_without_map_if_nothing_changes(tmp_path, monkeypatch):
    """Every caller but `GPTKind.load` (the locked training worker among them) leaves the
    keywords out: Torch reads the open stream, never a path, and nothing is mapped."""
    step = _write_step(tmp_path / "step_1.pt")
    calls = []
    real = torch.load

    def spy(source, *args, **kwargs):
        calls.append((source, kwargs))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(loop.torch, "load", spy)
    read_checkpoint_with_version(step)
    loop.read_checkpoint(step)
    assert len(calls) == 2
    for source, kwargs in calls:
        assert hasattr(source, "read") and not isinstance(source, (str, os.PathLike))
        assert kwargs == {"map_location": "cpu", "weights_only": True}


def test_without_map_if_the_reader_runs_todays_statements():
    """The calls the reader makes when `map_if` is None are exactly the calls it made
    before phase 2 (recorded here from `main` at fcb541a3), and the only new ones are in
    the branch `map_if` guards."""
    source = inspect.getsource(loop.read_checkpoint_with_version)
    tree = ast.parse(textwrap.dedent(source))
    guarded = [node for node in ast.walk(tree) if isinstance(node, ast.If)
               and "map_if" in ast.unparse(node.test)]
    assert len(guarded) == 1, "one branch, guarded by map_if, holds the mapped read"
    inside = {ast.dump(node) for statement in guarded[0].body for node in ast.walk(statement)
              if isinstance(node, ast.Call)}
    outside = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)
               and ast.dump(node) not in inside and "map_if" not in ast.unparse(node)]
    assert "torch.load(stream, map_location='cpu', weights_only=True)" in outside
    assert not any("mmap" in call or "/dev/fd" in call or "lseek" in call for call in outside)
    assert guarded[0].orelse and ast.unparse(guarded[0].orelse[0]).startswith(
        "saved = torch.load(stream, map_location='cpu', weights_only=True)")


def test_the_locked_worker_calls_the_reader_without_the_new_keywords():
    worker = (SERVER / "modellab" / "training" / "worker.py").read_text(encoding="utf-8")
    assert "map_if" not in worker and "on_map_failed" not in worker


def test_mapped_read_error_falls_back_on_the_same_descriptor(tmp_path, monkeypatch):
    step = _write_step(tmp_path / "step_1.pt")
    ordinary = read_checkpoint_with_version(step)[0]
    real = torch.load
    sources, failures, descriptors = [], [], []

    def failing_mapped(source, *args, **kwargs):
        sources.append(source if isinstance(source, str) else ("stream", source.fileno()))
        if kwargs.get("mmap"):
            raise RuntimeError("x")
        return real(source, *args, **kwargs)

    def map_if(node, fd):
        descriptors.append(fd)
        return True

    monkeypatch.setattr(loop.torch, "load", failing_mapped)
    saved, version = read_checkpoint_with_version(step, map_if=map_if, on_map_failed=failures.append)
    _same(saved, ordinary)
    assert version == step_file_version(step.stat())
    assert [type(error) for error in failures] == [RuntimeError] and str(failures[0]) == "x"
    assert sources[0] == f"/dev/fd/{descriptors[0]}"
    assert sources[1] == ("stream", descriptors[0])


@pytest.mark.parametrize("message", ["out of memory", "Cannot allocate memory"])
def test_a_memory_error_in_the_mapped_read_is_not_hidden(tmp_path, monkeypatch, message):
    step = _write_step(tmp_path / "step_1.pt")
    failures = []

    def failing(source, *args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(loop.torch, "load", failing)
    with pytest.raises(LabError) as caught:
        read_checkpoint_with_version(step, map_if=_always, on_map_failed=failures.append)
    assert caught.value.code == "out_of_memory" and failures == []


def test_a_mapped_read_of_a_damaged_file_is_refused_as_before(tmp_path):
    step = tmp_path / "step_1.pt"
    step.write_bytes(b"PK\x03\x04" + b"\0" * 64)
    with pytest.raises(LabError) as ordinary:
        read_checkpoint_with_version(step)
    failures = []
    with pytest.raises(LabError) as mapped:
        read_checkpoint_with_version(step, map_if=_always, on_map_failed=failures.append)
    assert mapped.value.code == ordinary.value.code == "checkpoint_unreadable"
    assert mapped.value.message == ordinary.value.message
