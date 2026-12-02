"""One temporary CPU GPT update and its nine numerical frames.

The application must call this in the isolated capture child with the verified
archive and batch packet. It owns and discards the training objects and RNG.
"""

import hashlib
import io
import math
import zipfile
from dataclasses import asdict

import torch
from pydantic import ValidationError
from torch import Tensor
from torch.nn import functional as F

from modellab.inspect import checkpoint_decode as decode, checkpoint_metadata as meta, checkpoint_optimiser
from modellab.inspect.checkpoint_tensors import catalogue
from modellab.inspect.model_debugger_frames import (
    MAX_ARCHIVE_BYTES, MAX_AXIS, MAX_PARAMETERS, MAX_RNG_BYTES, AdamWArithmetic, ArrayWindow, Build, CapturePacket,
    CaptureRecord, Embedding, Evaluation, Forward, Gradient, Loss, MomentWindow, Optimiser,
    Prediction, Preparation, Training, Weights,
)
from modellab.inspect.model_debugger_protocol import failure
from modellab.model.gpt import Capture, GPT
from modellab.ngram.store import checked_tokeniser
from modellab.tokenisers.base import Tokeniser
from modellab.training.loop import compute_gradients, model_config, prepare_gpt_state, update_weights
from modellab.training.schedule import lr_at


def _checked_source(packet: CapturePacket, archive: bytes) -> tuple[decode.CheckedArchive, Build, Training, Tokeniser]:
    if not 1 <= len(archive) <= MAX_ARCHIVE_BYTES:
        raise failure("debugger_budget")
    checked = decode.metadata(archive)
    saved = checked.metadata
    config = saved["config"]
    source, vocab, batch = packet.source, packet.vocabulary, packet.batch
    raw = saved.get("tokeniser_bytes")
    evidence = saved.get("input_evidence")
    try:
        split = evidence["splits"]["train"]
        if (saved.get("run_id") != source.run_id or type(saved.get("step")) is not int or saved["step"] != source.step
                or config["tokeniser_id"] != vocab.id or not isinstance(raw, bytes)
                or hashlib.sha256(raw).hexdigest() != vocab.sha256 or evidence["tokeniser_sha256"] != vocab.sha256
                or split["ids_sha256"] != batch.ids_sha256 or split["tokens"] != batch.stream_tokens):
            raise failure("debugger_source_mismatch")
        if config.get("device", "auto") not in ("auto", "cpu"):
            raise failure("debugger_unsupported_device")
        shape = model_config(config, config["vocab_size"])
        build = Build(**asdict(shape))
        seed = config["seed"]
        if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
            raise decode.unreadable()
        training = Training(seed=str(seed), sampling=config.get("sampling", "random"),
                            **{key: config[key] for key in (
                                "batch_size", "steps", "learning_rate", "weight_decay", "warmup_steps", "grad_clip"
                            )})
        if source.step >= training.steps:
            raise failure("debugger_no_scheduled_update")
        tokeniser = checked_tokeniser(raw)
        if tokeniser.type != vocab.type or tokeniser.vocab_size != build.vocab_size:
            raise failure("debugger_source_mismatch")
    except ValidationError as error:
        raise failure("debugger_budget") from error
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError) as error:
        raise decode.unreadable() from error
    return checked, build, training, tokeniser


def _schema(checked: decode.CheckedArchive, build: Build) -> GPT:
    config = model_config(build.model_dump(), build.vocab_size)
    try:
        with torch.device("meta"):
            schema = GPT(config)
    except ValueError as error:
        raise decode.unreadable() from error
    if schema.parameter_count() > MAX_PARAMETERS:
        raise failure("debugger_budget")
    saved, expected = checked.metadata["model"], schema.state_dict()
    if saved.keys() != expected.keys() or any(
        not isinstance(saved[name], meta.Tensor) or saved[name].storage.item_bytes != 4
        or saved[name].shape != tensor.shape for name, tensor in expected.items()
    ):
        raise decode.unreadable()
    groups = {}
    for name, parameter in schema.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), set()).add(saved[name].storage.key)
    storage_count = len({tensor.storage.key for tensor in saved.values()})
    if any(len(group) != 1 for group in groups.values()) or storage_count != len(groups):
        raise decode.unreadable()
    return schema


def _generator_member(checked: decode.CheckedArchive, field: str, *, needed: bool, code: str) -> Tensor | None:
    record = checked.metadata.get(field)
    if field not in checked.metadata and not needed:
        return None
    invalid = failure(code)
    if (not isinstance(record, meta.Tensor) or record.storage.item_bytes != 1
            or record.shape != (record.storage.elements,) or not 1 <= record.storage.elements <= MAX_RNG_BYTES):
        raise invalid
    leaf = f"data/{record.storage.key}"
    member = next((name for name in checked.members if name.split("/", 1)[1] == leaf), None)
    if member is None:
        raise invalid
    try:
        with zipfile.ZipFile(io.BytesIO(checked.data)) as archive, archive.open(member) as stream:
            raw = stream.read(record.storage.elements + 1)
        if len(raw) != record.storage.elements:
            raise invalid
        state = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        torch.Generator(device="cpu").set_state(state)
        return state
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile) as error:
        raise invalid from error


def _check_batch(packet: CapturePacket, training: Training, build: Build) -> None:
    batch = packet.batch
    count, width = training.batch_size, build.block_size
    chosen = packet.chosen_window
    if chosen is not None:
        if chosen.width > build.block_size or batch.starts != (chosen.start,):
            raise failure("debugger_batch_mismatch")
        count, width = 1, chosen.width
    rows = (*batch.inputs, *batch.targets)
    if (batch.sampling != training.sampling or (chosen is None and (batch.epoch is None) != (batch.sampling == "random"))
            or len(batch.inputs) != count or len(batch.targets) != count or len(batch.starts) != count
            or any(len(row) != width or max(row) >= build.vocab_size for row in rows)
            or any(start + width >= batch.stream_tokens for start in batch.starts)
            or any(x[1:] != y[:-1] for x, y in zip(batch.inputs, batch.targets, strict=True))):
        raise failure("debugger_batch_mismatch")
    probe = packet.probe
    if probe.batch_row >= count or probe.position >= width or probe.layer >= build.n_layer or probe.head >= build.n_head:
        raise failure("debugger_probe_unavailable")


def _scheduled_learning_rate(step: int, training: Training) -> float:
    return lr_at(step, base_lr=training.learning_rate, warmup_steps=training.warmup_steps, total_steps=training.steps)


def _check_saved_optimiser(raw, schema: GPT, weights: dict[str, Tensor], step: int, training: Training) -> None:
    info, moments = checkpoint_optimiser.inspect(raw, schema, weights, step, training.learning_rate, training.weight_decay)
    names = {name for name, _ in schema.named_parameters() if schema.config.use_mlp or ".ln_2." not in name}
    expected = names if step else set()
    # The initial writer saves the optimiser's constructor rate. Each actual
    # update installs its scheduled rate in both groups before making the save.
    saved_rate = _scheduled_learning_rate(step, training) if step else training.learning_rate
    if (info.status == "unavailable" or moments.keys() != expected
            or any(moment.step != step for moment in moments.values())
            or any(rate != saved_rate for rate in info.group_learning_rates)):
        raise failure("debugger_optimiser_state_unavailable")
    # Keep read-only tensor inspection permissive. A real optimiser update needs
    # finite running values and a nonnegative squared average.
    if any(not bool(torch.isfinite(moment.first_moment).all() and torch.isfinite(moment.second_moment).all()
                    and (moment.second_moment >= 0).all()) for moment in moments.values()):
        raise failure("debugger_optimiser_state_unavailable")


def _window(packet: CapturePacket, weights: dict[str, Tensor]) -> ArrayWindow:
    probe = packet.probe
    info = next((item for item in catalogue(weights) if probe.name == item.name or probe.name in item.aliases), None)
    if info is None:
        raise failure("debugger_probe_unavailable")
    rows, columns = info.shape if len(info.shape) == 2 else (1, info.shape[0])
    if probe.row + probe.rows > rows or probe.column + probe.columns > columns:
        raise failure("debugger_probe_unavailable")
    return ArrayWindow(name=probe.name, canonical_name=info.name, aliases=info.aliases, shape=info.shape,
                       row=probe.row, column=probe.column, rows=probe.rows, columns=probe.columns)


def _values(tensor: Tensor) -> tuple[float, ...]:
    values = tuple(tensor.detach().reshape(-1).tolist())
    if any(not math.isfinite(value) for value in values):
        raise failure("debugger_nonfinite")
    return values


def _window_values(tensor: Tensor, window: ArrayWindow) -> tuple[float, ...]:
    matrix = tensor if tensor.ndim == 2 else tensor.unsqueeze(0)
    return _values(matrix[window.row:window.row + window.rows, window.column:window.column + window.columns])


def _moments(optimiser, parameter, window: ArrayWindow) -> MomentWindow | None:
    state = optimiser.state.get(parameter)
    if not state:
        return None
    return MomentWindow(step=int(state["step"].item()), first=_window_values(state["exp_avg"], window),
                        second=_window_values(state["exp_avg_sq"], window))


def _prediction(logits: Tensor, target: int) -> Prediction:
    probabilities = _values(logits.detach().softmax(dim=-1))
    return Prediction(logits=_values(logits), probabilities=probabilities, target=target,
                      target_probability=probabilities[target])


def _training_forward(model, optimiser, x: Tensor, y: Tensor, packet: CapturePacket):
    trace = Capture(detailed=packet.include_arithmetic)
    from modellab.inspect.model_debugger_arithmetic import ArithmeticHooks
    arithmetic_hooks = ArithmeticHooks(model, packet.probe) if packet.include_arithmetic else None
    samples = {}
    probe = packet.probe
    key_start = max(0, min(probe.position - MAX_AXIS // 2, x.shape[1] - MAX_AXIS))
    feature = (probe.batch_row, probe.position, slice(0, MAX_AXIS))
    keys = (probe.batch_row, probe.head, probe.position, slice(key_start, key_start + MAX_AXIS))

    def record(name, axes):
        def hook(_module, args, result):
            samples[name] = (_values(args[0][axes]), _values(result[axes]))
        return hook

    def receive_capture(_model, args, kwargs):
        return args, {**kwargs, "capture": trace}

    # These hooks belong only to this temporary model and capture the one
    # production training forward, including the tensors actually fed to dropout.
    handles = [
        model.register_forward_pre_hook(receive_capture, with_kwargs=True),
        model.dropout.register_forward_hook(record("embedding", feature)),
        model.blocks[probe.layer].attn.attn_dropout.register_forward_hook(record("attention", keys)),
    ]
    try:
        logits, loss = compute_gradients(model, optimiser, x, y)
    finally:
        for handle in handles:
            handle.remove()
        if arithmetic_hooks is not None:
            arithmetic_hooks.close()
    assert trace.tok_emb is not None
    embedding = Embedding(token_id=x[probe.batch_row, probe.position].item(), token_values=_values(trace.tok_emb[feature]),
                          position_values=None if trace.pos_emb is None else _values(trace.pos_emb[probe.position, :MAX_AXIS]),
                          before_dropout=samples["embedding"][0], after_dropout=samples["embedding"][1])
    forward = Forward(key_start=key_start, residual_in=_values(trace.resid[probe.layer][feature]),
                      residual_out=_values(trace.resid[probe.layer + 1][feature]),
                      attention_before_dropout=samples["attention"][0], attention_after_dropout=samples["attention"][1])
    arithmetic = arithmetic_hooks.finish(trace) if arithmetic_hooks is not None else None
    return logits, loss, embedding, forward, arithmetic


def _arithmetic(group, lr, before: float, after: float, moments: MomentWindow | None) -> AdamWArithmetic | None:
    if moments is None:
        return None
    beta1, beta2 = group["betas"]
    m_hat = moments.first[0] / (1 - beta1**moments.step)
    v_hat = moments.second[0] / (1 - beta2**moments.step)
    decay = before * lr * group["weight_decay"]
    adaptive = lr * m_hat / (math.sqrt(v_hat) + group["eps"])
    return AdamWArithmetic(first_bias_corrected=m_hat, second_bias_corrected=v_hat, decayed_term=decay,
                           adaptive_term=adaptive, formula_value=before - decay - adaptive, actual_value=after)


def capture_cpu(packet: CapturePacket, archive: bytes) -> CaptureRecord:
    """Calculate once inside the child, then return values with no live tensors."""
    checked, build, training, tokeniser = _checked_source(packet, archive)
    _check_batch(packet, training, build)
    schema = _schema(checked, build)
    batch_rng = _generator_member(checked, "batch_rng", needed=True, code="debugger_batch_state_unavailable")
    cpu_rng = _generator_member(checked, "cpu_rng", needed=bool(build.dropout), code="debugger_dropout_state_unavailable")
    weights, raw_optimiser = decode.cpu_weights_and_optimiser(checked)
    if (weights.keys() != schema.state_dict().keys() or any(
            t.device.type != "cpu" or t.dtype != torch.float32 or t.shape != checked.metadata["model"][name].shape
            for name, t in weights.items())):
        raise decode.unreadable()
    if any(not bool(torch.isfinite(tensor).all()) for tensor in weights.values()):
        raise failure("debugger_nonfinite")
    window = _window(packet, weights)
    step = packet.source.step
    _check_saved_optimiser(raw_optimiser, schema, weights, step, training)
    safe = {"step": step, "model": weights, "optimiser": raw_optimiser, "batch_rng": batch_rng}
    if cpu_rng is not None:
        safe["cpu_rng"] = cpu_rng
    state = prepare_gpt_state(checked.metadata["config"], build.vocab_size, "cpu", saved=safe)
    del checked, weights, raw_optimiser, schema, safe
    model, optimiser = state.model, state.optimiser
    del state
    model.train()
    x, y = (torch.tensor(rows, dtype=torch.long, device="cpu") for rows in (packet.batch.inputs, packet.batch.targets))
    row, position = packet.probe.batch_row, packet.probe.position
    actual_ids = (*packet.batch.inputs[row], packet.batch.targets[row][-1])
    prepare = Preparation(batch=packet.batch, tokens=(x.shape[0], x.shape[1]), displayed_row=row,
                          piece_ids=actual_ids, pieces=tuple(tokeniser.token_text(t) for t in actual_ids),
                          decoded_input_and_final_target=tokeniser.decode(list(actual_ids)))
    parameter = dict(model.named_parameters())[window.canonical_name]
    group = next(group for group in optimiser.param_groups if any(parameter is p for p in group["params"]))
    before = _window_values(parameter, window)
    moments_before = _moments(optimiser, parameter, window)
    if cpu_rng is not None:
        torch.set_rng_state(cpu_rng)
    logits, loss, embedding, forward, arithmetic = _training_forward(model, optimiser, x, y, packet)
    target = y[row, position].item()
    prediction = _prediction(logits[row, position], target)
    position_loss = F.cross_entropy(logits.detach().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    mean = loss.item()
    if not math.isfinite(mean):
        raise failure("debugger_nonfinite")
    loss_frame = Loss(mean_nats=mean, positions=y.numel(), per_position=tuple(_values(row) for row in position_loss))
    del logits, loss, position_loss
    grad_before = None if parameter.grad is None else _window_values(parameter.grad, window)
    update = step + 1
    lr = _scheduled_learning_rate(update, training)
    norm = update_weights(model, optimiser, lr, training.grad_clip)
    if not math.isfinite(norm) or any(not bool(torch.isfinite(param).all()) for param in model.parameters()):
        raise failure("debugger_nonfinite")
    if any(not bool(torch.isfinite(moment).all()) for state in optimiser.state.values() for moment in state.values()):
        raise failure("debugger_nonfinite")
    grad_after = None if parameter.grad is None else _window_values(parameter.grad, window)
    clipped = training.grad_clip > 0 and norm > training.grad_clip
    gradient = Gradient(norm_before=norm, limit=training.grad_clip, clipped=clipped,
                        scale=training.grad_clip / (norm + 1e-6) if clipped else 1.0,
                        before=grad_before, after=grad_after)
    after = _window_values(parameter, window)
    moments_after = _moments(optimiser, parameter, window)
    adamw = Optimiser(betas=group["betas"], epsilon=group["eps"], weight_decay=group["weight_decay"],
                     learning_rate=group["lr"], before=moments_before, after=moments_after,
                     arithmetic=_arithmetic(group, lr, before[0], after[0], moments_after))
    delta = tuple(b - a for a, b in zip(before, after, strict=True))
    weight_frame = Weights(before=before, after=after, delta=delta, changed_cells=sum(value != 0 for value in delta),
                           maximum_absolute_change=max(map(abs, delta)))
    model.eval()
    with torch.no_grad():
        eval_logits, eval_loss = model(x, y)
    eval_mean = eval_loss.item()
    if not math.isfinite(eval_mean):
        raise failure("debugger_nonfinite")
    evaluation = Evaluation(prediction=_prediction(eval_logits[row, position], target), mean_nats=eval_mean)
    return CaptureRecord(
        source=packet.source, vocabulary=packet.vocabulary, build=build, training=training, update=update,
        torch_version=str(torch.__version__), intraop_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        state_policy="saved_cpu_dropout_rng" if build.dropout else "dropout_disabled",
        probe=packet.probe, window=window, prepare=prepare, embedding=embedding, forward=forward,
        prediction=prediction, loss=loss_frame, gradient=gradient, optimiser=adamw, weights=weight_frame, evaluation=evaluation,
        arithmetic=arithmetic, chosen_window=packet.chosen_window,
    )
