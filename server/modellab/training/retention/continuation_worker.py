"""Bounded isolated worker for a native full checkpoint continuation proof."""
import hashlib
import io
import struct
import sys
from zipfile import ZipFile

import torch

from modellab.inspect import checkpoint, checkpoint_decode as decode, checkpoint_optimiser
from modellab.inspect.model_debugger_protocol import LENGTHS
from modellab.model.gpt import GPT
from modellab.training.gpt_rng import checked_cpu_rng_state, training_rng_device
from modellab.training.loop import check_finite, compute_gradients, prepare_gpt_state, update_weights
from modellab.training.retention.continuation import (
    MAX_ARCHIVE_BYTES, MAX_PACKET_BYTES, READY, ProofPacket, Result, config_digest, require_shape, unavailable,
)
from modellab.training.schedule import lr_at


def _learning_rate(config, step):
    return lr_at(step, base_lr=config["learning_rate"], warmup_steps=config["warmup_steps"], total_steps=config["steps"])


def _check_optimiser(info, moments, schema, step, config):
    expected = {name for name, _ in schema.named_parameters() if schema.config.use_mlp or ".ln_2." not in name} if step else set()
    if (info.status == "unavailable" or moments.keys() != expected
            or any(moment.step != step for moment in moments.values())
            or any(rate != (_learning_rate(config, step) if step else config["learning_rate"])
                   for rate in info.group_learning_rates)):
        raise unavailable()
    if any(not bool(torch.isfinite(moment.first_moment).all() and torch.isfinite(moment.second_moment).all()
                    and (moment.second_moment >= 0).all()) for moment in moments.values()):
        raise unavailable()


def _require_native_container(data):
    # Compare the original envelope as interpreted by the native loader with the
    # bounded preflight. Tensor decoding still uses only the normalised archive.
    with io.BytesIO(data) as stream, ZipFile(io.BytesIO(data)) as source:
        reader = torch._C.PyTorchFileReader(stream)
        entries = {entry.orig_filename.split("/", 1)[1]: entry for entry in source.infolist()}
        names = reader.get_all_records()
        if len(names) != len(entries) or set(names) != entries.keys():
            raise unavailable()
        for name, entry in entries.items():
            header_offset = entry.header_offset
            name_size, extra_size = struct.unpack_from("<HH", data, header_offset + 26)
            data_offset = header_offset + 30 + name_size + extra_size
            if (reader.get_record_size(name) != entry.file_size
                    or reader.get_record_header_offset(name) != header_offset
                    or reader.get_record_offset(name) != data_offset):
                raise unavailable()
        # Continue interprets these fields from the original envelope. Accept
        # older saves without them and the current supported writer settings.
        for name, expected in ((".format_version", b"1"), (".storage_alignment", b"64")):
            if name in entries and reader.get_record(name) != expected:
                raise unavailable()


def _run(packet, archive) -> Result:
    checked = decode.metadata(archive)
    if hashlib.sha256(archive).hexdigest() != packet.archive_sha256:
        raise unavailable()
    _require_native_container(checked.data)
    saved = checked.metadata
    source, config = packet.source, saved["config"]
    if (source.format != "checkpoint" or saved.get("run_id") != source.run_id
            or type(saved.get("step")) is not int or saved["step"] != source.step
            or config_digest(config) != packet.config_sha256
            or config.get("device", "auto") not in (None, "auto", "cpu")):
        raise unavailable()
    arch = checkpoint._architecture(config, config["vocab_size"])
    with torch.device("meta"):
        schema = GPT(arch)
    scheduled = source.step < config["steps"]
    if source.step > config["steps"] or scheduled != (packet.next_batch is not None):
        raise unavailable()
    require_shape(arch, config["batch_size"], schema.parameter_count(), scheduled=scheduled)
    if training_rng_device(saved, arch.dropout) not in (None, "cpu"):
        raise unavailable()
    weights, raw = checkpoint._checked_cpu_weights(checked, include_optimiser=True)
    reference = schema.state_dict()
    if (weights.keys() != reference.keys() or any(weights[name].shape != ref.shape for name, ref in reference.items())
            or any(tensor.storage.device != "cpu" for tensor in saved["model"].values())
            or any(not bool(torch.isfinite(tensor).all()) for tensor in weights.values())):
        raise unavailable()
    info, moments = checkpoint_optimiser.inspect(raw, schema, weights, source.step,
                                                config["learning_rate"], config["weight_decay"])
    _check_optimiser(info, moments, schema, source.step, config)
    batch_rng = decode.cpu_batch_rng(checked)
    if batch_rng is None:
        raise unavailable()
    saved_state = {"step": source.step, "model": weights, "optimiser": raw,
                   "batch_rng": checked_cpu_rng_state(torch.frombuffer(bytearray(batch_rng), dtype=torch.uint8))}
    if "training_rng" in saved:
        saved_state["training_rng"] = saved["training_rng"]
    if "cpu_rng" in saved or arch.dropout:
        rng = decode.cpu_generator_state(checked, "cpu_rng")
        if rng is None:
            raise unavailable()
        saved_state["cpu_rng"] = checked_cpu_rng_state(torch.frombuffer(bytearray(rng), dtype=torch.uint8))
    state = prepare_gpt_state(config, arch.vocab_size, "cpu", saved=saved_state)
    if state.completed != source.step:
        raise unavailable()
    if packet.next_batch is not None:
        batch = packet.next_batch
        if (len(batch.inputs) != config["batch_size"] or len(batch.targets) != config["batch_size"]
                or any(len(x) != arch.block_size or len(y) != arch.block_size or max(x + y) >= arch.vocab_size
                       or x[1:] != y[:-1] for x, y in zip(batch.inputs, batch.targets, strict=True))):
            raise unavailable()
        x, y = (torch.tensor(rows, dtype=torch.long) for rows in (batch.inputs, batch.targets))
        generator = torch.Generator(device="cpu").set_state(state.cpu_rng_at_start) if arch.dropout else None
        logits, loss = compute_gradients(state.model, state.optimiser, x, y, dropout_rng=generator)
        if not bool(torch.isfinite(logits).all()):
            raise unavailable()
        step = source.step + 1
        norm = update_weights(state.model, state.optimiser, _learning_rate(config, step), config["grad_clip"])
        check_finite(loss.item(), norm, step)
        if (any(not bool(torch.isfinite(tensor).all()) for tensor in state.model.parameters())
                or any(not bool(torch.isfinite(tensor).all()) for row in state.optimiser.state.values()
                       for tensor in row.values())):
            raise unavailable()
        return Result(archive_sha256=packet.archive_sha256, revision=packet.revision, status="next_update", next_update=step)
    return Result(archive_sha256=packet.archive_sha256, revision=packet.revision, status="final_state", next_update=None)


def main():
    """Say it has started, then read a bounded packet and archive from stdin and return a fixed proof shape."""
    # Everything it needs is imported by now: the host's deadline for the work starts here.
    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    try:
        stream = sys.stdin.buffer
        header = stream.read(LENGTHS.size)
        packet_size, archive_size = LENGTHS.unpack(header)
        if not 1 <= packet_size <= MAX_PACKET_BYTES or not 1 <= archive_size <= MAX_ARCHIVE_BYTES:
            raise unavailable()
        packet = ProofPacket.model_validate_json(stream.read(packet_size))
        archive = stream.read(archive_size)
        if len(archive) != archive_size or stream.read(1):
            raise unavailable()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        output = _run(packet, archive).model_dump_json().encode()
    except Exception:
        output = b'{"error":"retention_continuation_unverified"}'
    sys.stdout.buffer.write(output)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
