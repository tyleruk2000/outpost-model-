"""The edge bench's child: measure one variant of one model, then exit (`python -B -P -m modellab.edge.worker`).

It imports PyTorch and the lab's model code, writes `protocol.READY`, and only then reads
its request and the files from standard input (the parent sends nothing before the
ready byte). It never opens the data folder: every byte it uses arrives on the pipe.

Mode `quality` (phase 1 of the lesson): rebuild the 32-bit model and the variant in its
own number format on the CPU, run both over the same held-back windows, and report the
variant's held-back loss, how often its most likely next token is the 32-bit model's
(top-token agreement), the largest difference between their scores, and its greedy reply.
The loss is `estimate_loss`'s (`training/loop.py`): the mean over the windows' batches
of each batch's mean next-token loss, computed from the variant's scores in 32 bits.
"""

import json
import math
import os
import sys
import threading
import time

import numpy as np
import torch

from modellab.edge import variants
from modellab.edge.protocol import (
    ERRORS, LENGTHS, MAX_FILE_BYTES, MAX_REPLY_BYTES, MAX_REQUEST_BYTES, MAX_WINDOW_BYTES, READY,
)
from modellab.model.gpt import GPTConfig, next_token_loss
from modellab.model.sampling import generate

# The scores of one chunk of a batch, (rows, T, V) 32-bit floats, for both models at once,
# stay under this; a batch whose scores fit is computed whole, as `estimate_loss` does.
CHUNK_SCORE_BYTES = 32 * 1024**2
MAX_NEW_TOKENS = 256
MAX_THREADS = 8
# How often the child checks that the bench that started it is still its parent.
WATCH_SECONDS = 0.25
ORPHANED = 75
CONFIG_FIELDS = ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "use_position", "use_causal_mask",
                 "use_residual", "use_layer_norm", "use_mlp", "tie_weights")


class Failure(Exception):
    """A fixed error code for the parent."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code if code in ERRORS else "edge_failed"


class _NoText:
    """`generate` names each token through a tokeniser; the child has none and needs only the ids."""

    def token_text(self, _id: int) -> str:
        return ""


def _read(stream, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise Failure("edge_request")
    return data


def _config(fields: dict) -> GPTConfig:
    if not isinstance(fields, dict) or set(fields) != set(CONFIG_FIELDS):
        raise Failure("edge_request")
    for name in ("vocab_size", "n_layer", "n_head", "n_embd", "block_size"):
        if type(fields[name]) is not int or fields[name] < 1:
            raise Failure("edge_request")
    if any(type(fields[name]) is not bool for name in CONFIG_FIELDS[5:]):
        raise Failure("edge_request")
    if fields["n_embd"] % fields["n_head"] or 4 * fields["vocab_size"] * fields["n_embd"] > MAX_FILE_BYTES:
        raise Failure("edge_request")
    return GPTConfig(dropout=0.0, **fields)


def _windows(raw: memoryview, shape: dict, vocab_size: int, block_size: int) -> torch.Tensor:
    """`batches` x `batch_size` windows of `context` + 1 ids, (N, B, T + 1), from the pipe."""
    if not isinstance(shape, dict) or set(shape) != {"batches", "batch_size", "context"}:
        raise Failure("edge_request")
    batches, batch_size, context = shape["batches"], shape["batch_size"], shape["context"]
    if any(type(value) is not int or value < 1 for value in (batches, batch_size, context)) or context > block_size:
        raise Failure("edge_request")
    count = batches * batch_size * (context + 1)
    if 4 * count != len(raw):
        raise Failure("edge_request")
    ids = np.frombuffer(raw, dtype="<i4").reshape(batches, batch_size, context + 1)
    if ids.min() < 0 or ids.max() >= vocab_size:
        raise Failure("edge_request")
    return torch.from_numpy(ids.astype(np.int64))


def _scores(model, inputs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(inputs)[0].float()  # (rows, T, V)


def _measure(reference, variant, windows: torch.Tensor, vocab_size: int) -> dict:
    """Loss, agreement and largest score difference of `variant` against `reference` over `windows`."""
    batches, batch_size, width = windows.shape
    context = width - 1
    rows = max(1, min(batch_size, CHUNK_SCORE_BYTES // (2 * 4 * context * vocab_size)))
    losses, agreeing, positions, largest = [], 0, 0, 0.0
    for batch in windows:
        inputs, targets = batch[:, :-1], batch[:, 1:]  # (B, T) each, as get_batch cuts them
        total = 0.0
        for start in range(0, batch_size, rows):
            chunk_inputs, chunk_targets = inputs[start:start + rows], targets[start:start + rows]
            scores = _scores(variant, chunk_inputs)  # (rows, T, V)
            expected = scores if reference is variant else _scores(reference, chunk_inputs)
            if not bool(scores.isfinite().all()):
                raise Failure("edge_nonfinite")
            loss = next_token_loss(scores, chunk_targets).item()
            total += loss * chunk_inputs.shape[0]
            agreeing += int((scores.argmax(-1) == expected.argmax(-1)).sum())
            positions += chunk_inputs.numel()
            largest = max(largest, float((scores - expected).abs().max()))
        # One chunk is the whole batch: its loss is exactly the loss `estimate_loss` takes.
        losses.append(total / batch_size if rows < batch_size else loss)
    held_back = sum(losses) / len(losses)
    if not math.isfinite(held_back):
        raise Failure("edge_nonfinite")
    return {"held_back_loss": held_back, "agreeing": agreeing, "positions": positions,
            "top_token_agreement": agreeing / positions, "max_score_difference": largest,
            "chunked": rows < batch_size}


def _quality(request: dict, reference_raw: bytes, variant_raw: bytes, window_raw: memoryview) -> dict:
    variant_id, engine = request.get("variant"), request.get("engine")
    if variant_id not in variants.BY_ID or (engine is not None and not isinstance(engine, str)):
        raise Failure("edge_request")
    config = _config(request.get("config"))
    prompt, new_tokens, threads = request.get("prompt"), request.get("max_new_tokens"), request.get("threads")
    if (not isinstance(prompt, list) or not 1 <= len(prompt) <= config.block_size
            or any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt)
            or type(new_tokens) is not int or not 1 <= new_tokens <= MAX_NEW_TOKENS
            or type(threads) is not int or not 1 <= threads <= MAX_THREADS):
        raise Failure("edge_request")
    own, shared = request.get("windows"), request.get("shared_windows")
    own_bytes = 4 * own["batches"] * own["batch_size"] * (own["context"] + 1) if isinstance(own, dict) and all(
        type(own.get(key)) is int for key in ("batches", "batch_size", "context")) else -1
    if not 0 < own_bytes <= len(window_raw):
        raise Failure("edge_request")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    started, cpu = time.perf_counter(), time.process_time()
    try:
        model = variants.build_model(variant_raw, variant_id, config, chosen_engine=engine)
        if variant_id == "f32":
            if reference_raw:
                raise Failure("edge_request")
            reference = model
        else:
            reference = variants.build_model(reference_raw, "f32", config)
    except variants.VariantError as error:
        raise Failure("edge_no_engine" if str(error) == variants.NO_ENGINE else "edge_variant_unreadable") from error
    report = _measure(reference, model, _windows(window_raw[:own_bytes], own, config.vocab_size, config.block_size),
                      config.vocab_size)
    if shared is not None:
        shared_windows = _windows(window_raw[own_bytes:], shared, config.vocab_size, config.block_size)
        report["shared_loss"] = _measure(model, model, shared_windows, config.vocab_size)["held_back_loss"]
    elif len(window_raw) != own_bytes:
        raise Failure("edge_request")
    greedy = [step["token"]["id"] for step in generate(model, _NoText(), prompt, max_new_tokens=new_tokens,
                                                       temperature=0.0)]
    return {"mode": "quality", "variant": variant_id, **report, "greedy_ids": greedy,
            "seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu,
            "threads": torch.get_num_threads(), "torch": torch.__version__}


def _run() -> bytes:
    stream = sys.stdin.buffer
    request_size, reference_size, variant_size, window_size = LENGTHS.unpack(_read(stream, LENGTHS.size))
    if (not 1 <= request_size <= MAX_REQUEST_BYTES or reference_size > MAX_FILE_BYTES
            or not 1 <= variant_size <= MAX_FILE_BYTES or window_size > MAX_WINDOW_BYTES):
        raise Failure("edge_request")
    try:
        request = json.loads(_read(stream, request_size))
    except ValueError as error:
        raise Failure("edge_request") from error
    reference_raw = _read(stream, reference_size)
    variant_raw = _read(stream, variant_size)
    window_raw = memoryview(_read(stream, window_size))
    if stream.read(1) or not isinstance(request, dict) or request.get("mode") != "quality":
        raise Failure("edge_request")
    data = json.dumps(_quality(request, reference_raw, variant_raw, window_raw), allow_nan=False).encode()
    if len(data) > MAX_REPLY_BYTES:
        raise Failure("edge_failed")
    return data


def watch_parent(parent: int) -> None:
    """End this process at once if the bench that started it is no longer its parent.

    The parent kills the child's group on every path it lives through; if the lab itself
    is killed, nothing else would stop a pass that can take many minutes (as
    `agents/actor_worker.py` does for the agent that sleeps).
    """
    def watch():
        while True:
            if os.getppid() != parent:
                os._exit(ORPHANED)
            time.sleep(WATCH_SECONDS)

    threading.Thread(target=watch, name="edge-parent-watch", daemon=True).start()


def main() -> None:
    watch_parent(os.getppid())
    # Everything it needs is imported by now: the parent's limit for the work starts here.
    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    try:
        result = _run()
    except Failure as error:
        result = json.dumps({"error": error.code}).encode()
    except Exception:
        # Only a fixed code crosses the process boundary on failure.
        result = b'{"error":"edge_failed"}'
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
