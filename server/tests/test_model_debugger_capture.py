"""Compare immutable captured operations with independently restored native CPU steps."""

import hashlib
import io
import math
import subprocess

import pytest
import torch
from torch.nn import functional as F

from conftest import TINY_RUN_CONFIG, running_lab, train_to_completion
from modellab.datasets import encoded
from modellab.errors import LabError
from modellab.inspect.model_debugger_capture import capture_cpu
from modellab.inspect.model_debugger_frames import MAX_ARCHIVE_BYTES, CapturePacket, CapturedStep
from modellab.inspect.model_debugger_process import capture_in_child
from modellab.kinds.base import TrainContext
from modellab.model.gpt import GPT, GPTConfig
from modellab.ngram.store import checked_tokeniser
from modellab.training import loop
from modellab.training.runs import RunStore


@pytest.fixture(scope="module")
def native_runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("native-debugger")
    with running_lab(folder) as lab:
        text = "".join(f"Estuary reading {i}: two brass gauges and three green reeds.\n" for i in range(32))
        dataset = lab.client.post("/api/datasets", json={
            "name": "Authored private estuary", "private": True,
            "sources": [{"type": "text", "title": "Authored estuary readings", "text": text}],
        }).json()
        assert dataset["status"] == "ready", dataset
        tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
        assert tokeniser["status"] == "ready", tokeniser
        settings = {
            **TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"],
            "n_layer": 1, "n_head": 2, "n_embd": 32, "block_size": 16, "batch_size": 2,
            "steps": 4, "checkpoint_interval": 1, "eval_interval": 4, "warmup_steps": 2,
            "grad_clip": 0.07, "save_initial": True, "seed": 71,
        }
        dropout = train_to_completion(lab, {**settings, "dropout": 0.35})
        no_mlp = train_to_completion(lab, {**settings, "use_mlp": False, "use_position": False})
    # The public guided recipe fixes its settings. A trusted fixture can exercise
    # the native guided writer with dropout active using the actual same trainer.
    store = RunStore(folder)
    initial = torch.load(store.checkpoint_path(dropout, 0), weights_only=True, map_location="cpu")
    config = initial["config"]
    guided_config = {**config, "training_lesson": 1, "trained_on": {**config["trained_on"], "training_lesson": 1}}
    guided = store.create("gpt", guided_config)
    train, validation = (encoded.token_source(folder, config["dataset_id"], config["tokeniser_id"], split)
                         for split in ("train", "val"))
    context = TrainContext(
        run=guided, store=store, data_dir=folder, tokeniser=checked_tokeniser(initial["tokeniser_bytes"]),
        train_ids=train, val_ids=validation, device="cpu", report=lambda _: None, wait_if_paused=lambda: None,
        should_stop=lambda: False, resume_step=None, tokeniser_bytes=initial["tokeniser_bytes"],
        input_evidence=initial["input_evidence"], _worker_prepared_inputs=True,
    )
    try:
        with torch.random.fork_rng(devices=[]):
            loop.train_gpt(context)
    finally:
        train.close()
        validation.close()
    return folder, dropout, no_mlp, guided.id


def fixture(native_runs, arm, step, name):
    folder, *runs = native_runs
    run_id = runs[arm]
    path = RunStore(folder).checkpoint_path(run_id, step)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    config = saved["config"]
    ids = encoded.token_source(folder, config["dataset_id"], config["tokeniser_id"], "train")
    try:
        starts = torch.randint(len(ids) - config["block_size"], (config["batch_size"],),
                               generator=torch.Generator(device="cpu").set_state(saved["batch_rng"])).tolist()
        rows = [ids[start:start + config["block_size"] + 1].tolist() for start in starts]
        stream_tokens = len(ids)
    finally:
        ids.close()
    blob = path.read_bytes()
    packet = CapturePacket.model_validate({
        # The reader's actual descriptor revision comes from the future parent seam.
        # This independent packet uses a reproducible stand-in tied to its saved bytes.
        "source": {"run_id": run_id, "step": step, "revision": hashlib.sha256(blob).hexdigest(), "format": "checkpoint"},
        "vocabulary": {"id": config["tokeniser_id"], "type": "char",
                       "sha256": hashlib.sha256(saved["tokeniser_bytes"]).hexdigest()},
        "batch": {
            "sampling": "random", "epoch": None, "stream_tokens": stream_tokens,
            "ids_sha256": saved["input_evidence"]["splits"]["train"]["ids_sha256"],
            "starts": tuple(starts), "inputs": tuple(tuple(row[:-1]) for row in rows),
            "targets": tuple(tuple(row[1:]) for row in rows)
        },
        "probe": {"name": name, "row": 0, "column": 1, "rows": 1, "columns": 3,
                  "batch_row": 1, "position": 5, "layer": 0, "head": 1},
    })
    return path, blob, packet


def scheduled_reference(config, step):
    base, warmup, total = (config[name] for name in ("learning_rate", "warmup_steps", "steps"))
    if step < warmup:
        return base * step / warmup
    fraction = min(1, (step - warmup) / max(1, total - warmup))
    floor = base * 0.1
    return floor + (base - floor) * (1 + math.cos(math.pi * fraction)) / 2


def reference(path, packet):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    config = saved["config"]
    build = {key: config[key] for key in ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "dropout")}
    build.update({key: config.get(key, True) for key in (
        "use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp", "tie_weights"
    )})
    x, y = (torch.tensor(rows, dtype=torch.long) for rows in (packet.batch.inputs, packet.batch.targets))
    probe = packet.probe
    with torch.random.fork_rng(devices=[]):
        model = GPT(GPTConfig(**build))
        model.load_state_dict(saved["model"])
        decayed = [p for p in model.parameters() if p.ndim == 2]
        not_decayed = [p for p in model.parameters() if p.ndim < 2]
        adamw = torch.optim.AdamW([{"params": decayed, "weight_decay": config["weight_decay"]},
                                  {"params": not_decayed, "weight_decay": 0.0}], lr=config["learning_rate"])
        adamw.load_state_dict(saved["optimiser"])
        parameters = dict(model.named_parameters(remove_duplicate=False))
        parameter = parameters[probe.name]
        group = next(group for group in adamw.param_groups if any(parameter is p for p in group["params"]))
        adamw.zero_grad(set_to_none=True)
        if "cpu_rng" in saved:
            torch.set_rng_state(saved["cpu_rng"])
        actual = {}

        def remember(name):
            def hook(_module, args, result):
                actual[name] = (args[0].detach().clone(), result.detach().clone())
            return hook

        with torch.no_grad():
            token = model.tok_emb(x)[probe.batch_row, probe.position, :16].tolist()
            position = (model.pos_emb(torch.arange(x.shape[1]))[probe.position, :16].tolist()
                        if model.pos_emb is not None else None)
        handles = [
            model.dropout.register_forward_hook(remember("embedding")),
            model.blocks[0].attn.attn_dropout.register_forward_hook(remember("attention")),
        ]
        model.train()
        train_logits, loss = model(x, y)
        for handle in handles:
            handle.remove()
        loss.backward()
        grad = None if parameter.grad is None else parameter.grad.detach().clone()
        before = parameter.detach().clone()
        moments_before = {name: tensor.detach().clone() for name, tensor in adamw.state.get(parameter, {}).items()}
        norm_squared = torch.zeros(())
        for value in model.parameters():
            if value.grad is not None:
                norm_squared += value.grad.square().sum()
        norm = math.sqrt(norm_squared.item())
        bound = config["grad_clip"]
        factor = bound / (norm + 1e-6) if bound > 0 and norm > bound else 1.0
        for value in model.parameters():
            if value.grad is not None:
                value.grad.mul_(factor)
        lr = scheduled_reference(config, packet.source.step + 1)
        for each in adamw.param_groups:
            each["lr"] = lr
        adamw.step()
        model.eval()
        with torch.no_grad():
            eval_logits, eval_loss = model(x, y)
        return {
            "x": x, "y": y, "before": before, "after": parameter.detach(), "grad": grad,
            "clipped": parameter.grad, "norm": norm, "factor": factor, "loss": loss.item(),
            "positions": -train_logits.detach().log_softmax(dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1),
            "m_before": moments_before, "m_after": adamw.state.get(parameter), "group": group, "lr": lr,
            "train_logits": train_logits.detach(), "eval_logits": eval_logits, "eval_loss": eval_loss.item(),
            "embedding": actual["embedding"], "attention": actual["attention"], "lookup": token, "position": position,
        }


def selected(tensor, probe):
    if tensor is None:
        return None
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tuple(tensor[probe.row:probe.row + probe.rows, probe.column:probe.column + probe.columns].reshape(-1).tolist())


@pytest.mark.parametrize(
    ("arm", "step", "name"), [
        (0, 0, "head.weight"), (1, 1, "ln_f.weight"), (1, 1, "blocks.0.ln_2.weight"),
        (2, 1, "tok_emb.weight"), (1, 3, "ln_f.weight"),
    ]
)
def test_child_matches_the_real_native_update_and_evaluation(native_runs, arm, step, name):
    path, blob, packet = fixture(native_runs, arm, step, name)
    expected = reference(path, packet)
    prior = torch.get_rng_state().clone()
    result = capture_in_child(packet, blob)
    assert torch.equal(torch.get_rng_state(), prior)
    assert path.read_bytes() == blob
    assert isinstance(result, CapturedStep)
    record, probe = result.record, packet.probe
    assert record.source == packet.source
    assert record.update == step + 1
    assert record.prepare.batch == packet.batch
    assert record.prepare.tokens == (2, 16)
    assert record.embedding.token_values == pytest.approx(expected["lookup"])
    if expected["position"] is None:
        assert record.embedding.position_values is None
    else:
        assert record.embedding.position_values == pytest.approx(expected["position"])
    point = (probe.batch_row, probe.position, slice(None, 16))
    assert record.embedding.before_dropout == pytest.approx(expected["embedding"][0][point].tolist())
    assert record.embedding.after_dropout == pytest.approx(expected["embedding"][1][point].tolist())
    attn = (probe.batch_row, probe.head, probe.position, slice(None, 16))
    assert record.forward.attention_before_dropout == pytest.approx(expected["attention"][0][attn].tolist())
    assert record.forward.attention_after_dropout == pytest.approx(expected["attention"][1][attn].tolist())
    if arm != 1:
        assert record.forward.attention_before_dropout != record.forward.attention_after_dropout

    row, pos = probe.batch_row, probe.position
    assert record.prediction.logits == pytest.approx(expected["train_logits"][row, pos].tolist(), abs=1e-8)
    assert record.prediction.probabilities == pytest.approx(F.softmax(expected["train_logits"][row, pos], dim=0).tolist())
    assert record.prediction.target == expected["y"][row, pos].item()
    assert record.loss.mean_nats == pytest.approx(expected["loss"], abs=1e-6)
    assert record.loss.positions == 32
    for actual_row, expected_row in zip(record.loss.per_position, expected["positions"].tolist(), strict=True):
        assert actual_row == pytest.approx(expected_row, abs=1e-6)
    assert record.gradient.norm_before == pytest.approx(expected["norm"], rel=1e-6)
    assert record.gradient.scale == pytest.approx(expected["factor"], rel=1e-6)
    for measured, native in ((record.gradient.before, expected["grad"]), (record.gradient.after, expected["clipped"])):
        if native is None:
            assert measured is None
        else:
            assert measured == pytest.approx(selected(native, probe), abs=1e-8)
    assert record.optimiser.learning_rate == expected["lr"]
    assert record.optimiser.weight_decay == expected["group"]["weight_decay"]
    for measured, state in ((record.optimiser.before, expected["m_before"]), (record.optimiser.after, expected["m_after"])):
        if not state:
            assert measured is None
        else:
            assert measured.step == int(state["step"].item())
            assert measured.first == pytest.approx(selected(state["exp_avg"], probe), abs=1e-8)
            assert measured.second == pytest.approx(selected(state["exp_avg_sq"], probe), abs=1e-8)
    a, b = (selected(expected[side], probe) for side in ("before", "after"))
    assert record.weights.before == a
    assert record.weights.after == pytest.approx(b, abs=1e-8)
    assert record.weights.delta == pytest.approx(tuple(y - x for x, y in zip(a, b, strict=True)), abs=1e-8)
    assert record.evaluation.prediction.logits == pytest.approx(expected["eval_logits"][row, pos].tolist(), abs=1e-8)
    assert record.evaluation.mean_nats == pytest.approx(expected["eval_loss"], abs=1e-6)
    assert len(result.checksum) == 64
    assert record.state_policy == ("saved_cpu_dropout_rng" if arm != 1 else "dropout_disabled")


def test_one_train_forward_backward_update_and_one_eval_forward(native_runs, monkeypatch):
    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    calls = []
    forward, backward, step = GPT.forward, torch.Tensor.backward, torch.optim.AdamW.step

    def watched_forward(self, *args, **kwargs):
        calls.append("train" if self.training else "eval")
        return forward(self, *args, **kwargs)

    def watched_backward(self, *args, **kwargs):
        calls.append("backward")
        return backward(self, *args, **kwargs)

    def watched_step(self, *args, **kwargs):
        calls.append("adamw")
        return step(self, *args, **kwargs)

    monkeypatch.setattr(GPT, "forward", watched_forward)
    monkeypatch.setattr(torch.Tensor, "backward", watched_backward)
    monkeypatch.setattr(torch.optim.AdamW, "step", watched_step)
    with torch.random.fork_rng(devices=[]):
        record = capture_cpu(packet, blob)
    assert calls == ["train", "backward", "adamw", "eval"]
    with pytest.raises(ValueError, match="frozen"):
        record.update = 9


def test_missing_dropout_state_refuses_ordinary_mature_checkpoint(native_runs):
    path, _blob, packet = fixture(native_runs, 0, 1, "tok_emb.weight")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    del saved["training_rng"], saved["cpu_rng"]
    legacy = io.BytesIO()
    torch.save(saved, legacy)
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, legacy.getvalue())
    assert refused.value.code == "debugger_dropout_state_unavailable"


def test_mature_moment_completeness_rejects_missing_active_parameter(native_runs):
    path, _blob, packet = fixture(native_runs, 1, 1, "ln_f.weight")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    del saved["optimiser"]["state"][saved["optimiser"]["param_groups"][0]["params"][0]]
    altered = io.BytesIO()
    torch.save(saved, altered)
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, altered.getvalue())
    assert refused.value.code == "debugger_optimiser_state_unavailable"



def test_an_identical_packet_recaptures_the_same_frozen_bytes(native_runs):
    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    first = capture_in_child(packet, blob)
    second = capture_in_child(packet, blob)
    assert first.model_dump_json() == second.model_dump_json()
    assert "batch_rng" not in first.model_dump_json() and "cpu_rng" not in first.model_dump_json()


def test_cancellation_reaps_the_spawned_child(native_runs, monkeypatch):
    from modellab.inspect import model_debugger_process

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    children = []
    spawn = subprocess.Popen

    def watched_spawn(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    def request_cancel():
        if children:
            raise LabError("capture_cancelled_fixture", "Cancelled by fixture.", status=409)

    monkeypatch.setattr(model_debugger_process.subprocess, "Popen", watched_spawn)
    with pytest.raises(LabError) as cancelled:
        capture_in_child(packet, blob, check_stop=request_cancel)
    assert cancelled.value.code == "capture_cancelled_fixture"
    assert len(children) == 1 and children[0].returncode is not None
    assert children[0].stdin.closed and children[0].stdout.closed


def test_timeout_reaps_the_spawned_child(native_runs, monkeypatch):
    from modellab.inspect import model_debugger_process

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    children = []
    spawn = subprocess.Popen

    def watched_spawn(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(model_debugger_process.subprocess, "Popen", watched_spawn)
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, blob, timeout=0.0001)
    assert refused.value.code == "debugger_timeout"
    assert len(children) == 1 and children[0].returncode is not None


def test_oversized_archive_refuses_before_process_spawn(native_runs, monkeypatch):
    from modellab.inspect import model_debugger_process

    _path, _blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    monkeypatch.setattr(model_debugger_process.subprocess, "Popen",
                        lambda *args, **kwargs: pytest.fail("spawned worker for oversized archive"))
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, b" " * (MAX_ARCHIVE_BYTES + 1))
    assert refused.value.code == "debugger_budget"



def test_parent_random_draws_remain_in_order_during_child_capture(native_runs):
    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    with torch.random.fork_rng(devices=[]):
        starting = torch.get_rng_state()
        oracle = torch.Generator(device="cpu").set_state(starting)
        expected = [torch.rand(7, generator=oracle) for _ in range(3)]
        wanted_end = oracle.get_state()
        draws = []
        visits = 0

        def parent_draw():
            nonlocal visits
            visits += 1
            if visits > 1 and len(draws) < len(expected):
                draws.append(torch.rand(7))

        capture_in_child(packet, blob, check_stop=parent_draw)
        assert len(draws) == len(expected)
        assert all(torch.equal(actual, wanted) for actual, wanted in zip(draws, expected, strict=True))
        assert torch.equal(torch.get_rng_state(), wanted_end)


def test_cancel_after_worker_exit_discards_the_completed_capture(native_runs, monkeypatch):
    from modellab.inspect import model_debugger_process

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    children = []
    spawn = subprocess.Popen

    def watched_spawn(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    def accept_cancel():
        if children and children[0].poll() == 0:
            raise LabError("capture_cancelled_fixture", "Cancelled by fixture.", status=409)

    monkeypatch.setattr(model_debugger_process.subprocess, "Popen", watched_spawn)
    with pytest.raises(LabError) as cancelled:
        capture_in_child(packet, blob, check_stop=accept_cancel)
    assert cancelled.value.code == "capture_cancelled_fixture"
    assert children[0].returncode == 0
    assert children[0].stdin.closed and children[0].stdout.closed


def test_oversized_child_pipe_output_closes_and_reaps(native_runs, monkeypatch):
    import sys

    from modellab.inspect import model_debugger_process
    from modellab.inspect.model_debugger_frames import MAX_RECORD_BYTES

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    children = []
    spawn = subprocess.Popen

    def long_output(_program, **kwargs):
        command = [sys.executable, "-B", "-c",
                   "import sys; sys.stdout.buffer.write(b'R'); sys.stdout.buffer.flush(); "
                   f"sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x' * {MAX_RECORD_BYTES + 1})"]
        child = spawn(command, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(model_debugger_process.subprocess, "Popen", long_output)
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, blob)
    assert refused.value.code == "debugger_budget"
    assert children[0].returncode is not None
    assert children[0].stdin.closed and children[0].stdout.closed


@pytest.mark.parametrize("response", [b'{"record":', b'{"error":"private text sent by faulty worker"}'])
def test_bad_worker_reply_keeps_private_diagnostics_out_of_public_error(native_runs, monkeypatch, response):
    from modellab.inspect import model_debugger_process

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    monkeypatch.setattr(model_debugger_process, "_exchange", lambda *args, **options: response)
    with pytest.raises(LabError) as refused:
        capture_in_child(packet, blob)
    assert refused.value.code == "debugger_failed"
    assert "private text" not in refused.value.message



@pytest.mark.parametrize("arm,step", [(0, 0), (1, 1), (1, 3)])
@pytest.mark.parametrize("group_index", [0, 1])
def test_mismatching_saved_group_learning_rate_refuses_before_restore(native_runs, arm, step, group_index, monkeypatch):
    from modellab.inspect import model_debugger_capture

    path, _blob, packet = fixture(native_runs, arm, step, "tok_emb.weight")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    config = saved["config"]
    expected = config["learning_rate"] if step == 0 else scheduled_reference(config, step)
    group = saved["optimiser"]["param_groups"][group_index]
    assert group["lr"] == expected
    group["lr"] = 0.75
    changed = io.BytesIO()
    torch.save(saved, changed)

    def forbidden(*_args, **_kwargs):
        pytest.fail("A mismatching saved learning rate reached restoration.")

    monkeypatch.setattr(model_debugger_capture, "prepare_gpt_state", forbidden)
    with pytest.raises(LabError) as refused:
        capture_cpu(packet, changed.getvalue())
    assert refused.value.code == "debugger_optimiser_state_unavailable"


def test_worker_import_uses_the_lab_package_from_another_directory(native_runs, tmp_path, monkeypatch):
    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    other = tmp_path / "another-checkout" / "server"
    package = other / "modellab" / "inspect"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    (package / "__init__.py").touch()
    (package / "model_debugger_worker.py").write_text('raise AssertionError("Fixture worker from the wrong checkout.")')
    monkeypatch.chdir(other)

    captured = capture_in_child(packet, blob)
    assert captured.record.source == packet.source
    assert captured.record.update == 1


def test_cancel_during_result_checksum_discards_the_validated_record(native_runs, monkeypatch):
    from modellab.inspect import model_debugger_process

    _path, blob, packet = fixture(native_runs, 0, 0, "tok_emb.weight")
    checksum = model_debugger_process.checksum
    stop = False

    def accept_cancel_during_checksum(record):
        nonlocal stop
        stop = True
        return checksum(record)

    def check_stop():
        if stop:
            raise LabError("capture_cancelled_fixture", "Cancelled by fixture.", status=409)

    monkeypatch.setattr(model_debugger_process, "checksum", accept_cancel_during_checksum)
    with pytest.raises(LabError) as cancelled:
        capture_in_child(packet, blob, check_stop=check_stop)
    assert stop and cancelled.value.code == "capture_cancelled_fixture"
