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

Mode `timing` (phase 2): the cold-start ladder of one variant on the CPU or MPS, in this
process that has just started. After the ready byte it times receiving the request and
the file (`bytes_received_ms`), building the model from those bytes on the device
(`model_built_ms`), and making a first token from it (`first_token_ms`); then it drops
the model, builds it again from the bytes it still holds (`rebuilt_ms`) and makes a first
token again (`first_token_again_ms`); then it makes `warm_replies` greedy replies from
the built model. Each rung has its wall and processor milliseconds; `marks` gives each
rung's end in milliseconds from the ready byte, so their order can be checked. Memory:
resident memory after the imports, after receiving the bytes and after the first build
(psutil; what the model added is the last less the one before, so the file's bytes the
process holds are not counted as the model), the peak over the process's life from
`getrusage` with its unit (bytes on macOS, KiB on Linux), and on MPS PyTorch's own
figures after the first build.
"""

import gc
import json
import math
import os
import resource
import sys
import threading
import time

import numpy as np
import psutil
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
MAX_WARM_REPLIES = 10
DEVICES = ("cpu", "mps")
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


class _Clock:
    """Wall and processor time together, from one starting point."""

    def __init__(self):
        self.wall, self.cpu = time.perf_counter(), time.process_time()

    def lap(self) -> tuple[float, float]:
        """Milliseconds of wall and processor time since the last lap (or the start)."""
        wall, cpu = time.perf_counter(), time.process_time()
        spent = ((wall - self.wall) * 1000, (cpu - self.cpu) * 1000)
        self.wall, self.cpu = wall, cpu
        return spent


def _rss() -> int | None:
    try:
        return psutil.Process().memory_info().rss
    except psutil.Error:
        return None


def max_rss() -> dict:
    """The process's peak resident memory as `getrusage` reports it: bytes on macOS, KiB on Linux."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = "bytes" if sys.platform == "darwin" else "KiB"
    return {"ru_maxrss": raw, "unit": unit, "bytes": raw if unit == "bytes" else raw * 1024}


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _mps_memory() -> dict:
    return {"current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory())}


def _first_token(model, prompt: list[int]) -> float:
    """Milliseconds from calling `generate` to its first step (the first token), greedy."""
    started = time.perf_counter()
    steps = generate(model, _NoText(), prompt, max_new_tokens=1, temperature=0.0)
    next(steps)
    return (time.perf_counter() - started) * 1000


def _reply(model, prompt: list[int], new_tokens: int) -> dict:
    """One warm reply: its first token and the later tokens' rate, from the steps' own arrival times."""
    started = time.perf_counter()
    arrivals = []
    for _step in generate(model, _NoText(), prompt, max_new_tokens=new_tokens, temperature=0.0):
        arrivals.append(time.perf_counter())
    later = arrivals[-1] - arrivals[0]
    return {"first_token_ms": (arrivals[0] - started) * 1000, "tokens": len(arrivals),
            "later_tokens_ms": later * 1000,
            # (tokens - 1) over the time from the first to the last, as `generationSpeed.ts` defines it.
            "later_tokens_per_second": (len(arrivals) - 1) / later if len(arrivals) > 1 and later > 0 else None}


def _build(variant_raw: bytes, variant_id: str, config: GPTConfig, engine, device: str):
    try:
        model = variants.build_model(variant_raw, variant_id, config, chosen_engine=engine)
    except variants.VariantError as error:
        raise Failure("edge_no_engine" if str(error) == variants.NO_ENGINE else "edge_variant_unreadable") from error
    model = model.to(device)
    _sync(device)
    return model


# [excerpt: edge_ladder]
def _timing(request: dict, variant_raw: bytes, origin: float, received: tuple[float, float], at_imports: int | None,
            at_receiving: int | None = None) -> dict:
    """The cold-start ladder of one variant in this new process, then its warm replies.

    `origin` is the wall clock just after the ready byte was written; `received` is the
    wall and processor milliseconds from then to holding the whole request and file.
    Every mark is milliseconds from `origin`, so a test can check the rungs' order.
    """
    variant_id, engine, device = request.get("variant"), request.get("engine"), request.get("device")
    if variant_id not in variants.BY_ID or (engine is not None and not isinstance(engine, str)):
        raise Failure("edge_request")
    if device not in DEVICES:
        raise Failure("edge_request")
    if device == "mps" and (variant_id == "int8-dynamic" or not torch.backends.mps.is_available()):
        raise Failure("edge_no_device")
    config = _config(request.get("config"))
    prompt, new_tokens, threads = request.get("prompt"), request.get("max_new_tokens"), request.get("threads")
    warm = request.get("warm_replies")
    if (not isinstance(prompt, list) or not 1 <= len(prompt) <= config.block_size
            or any(type(token) is not int or not 0 <= token < config.vocab_size for token in prompt)
            or type(new_tokens) is not int or not 2 <= new_tokens <= MAX_NEW_TOKENS
            or type(threads) is not int or not 1 <= threads <= MAX_THREADS
            or type(warm) is not int or not 1 <= warm <= MAX_WARM_REPLIES):
        raise Failure("edge_request")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    clock, rungs, cpu = _Clock(), {}, {}
    marks = {"ready": 0.0}

    def mark(name: str, wall: float, spent: float) -> None:
        rungs[name], cpu[name] = wall, spent
        marks[name] = (time.perf_counter() - origin) * 1000

    rungs["bytes_received_ms"], cpu["bytes_received_ms"] = received
    marks["bytes_received_ms"] = received[0]
    model = _build(variant_raw, variant_id, config, engine, device)
    mark("model_built_ms", *clock.lap())
    after_build = _rss()
    mps = _mps_memory() if device == "mps" else None
    clock.lap()  # the memory readings above are in no rung
    first = _first_token(model, prompt)
    mark("first_token_ms", first, clock.lap()[1])
    # The loaded process: drop the model, then build it again from the bytes this
    # process still holds, and make a first token from it.
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    clock.lap()
    # The same instant the rebuild's own rung starts from, so the span is never shorter than its parts.
    rebuilding = clock.wall
    model = _build(variant_raw, variant_id, config, engine, device)
    mark("rebuilt_ms", *clock.lap())
    again = _first_token(model, prompt)
    mark("first_token_again_ms", again, clock.lap()[1])
    # One clock across both, so the loaded process is this one measurement plus the
    # parent's file read: a sum of two measurements.
    rungs["rebuild_and_first_token_ms"] = (time.perf_counter() - rebuilding) * 1000
    cpu["rebuild_and_first_token_ms"] = cpu["rebuilt_ms"] + cpu["first_token_again_ms"]
    replies = []
    for _ in range(warm):
        replies.append(_reply(model, prompt, new_tokens) | {"cpu_ms": clock.lap()[1]})
    marks["warm_replies_ms"] = (time.perf_counter() - origin) * 1000
    peak = max_rss()
    return {"mode": "timing", "variant": variant_id, "device": device, "rungs": rungs, "cpu_ms": cpu,
            "marks": marks, "warm": replies,
            "memory": {"rss_after_imports_bytes": at_imports, "rss_after_receiving_bytes": at_receiving,
                       "rss_after_build_bytes": after_build,
                       "model_added_bytes": (after_build - at_receiving) if None not in (after_build, at_receiving)
                       else None,
                       "max_rss": peak, "mps": mps},
            "threads": torch.get_num_threads(), "torch": torch.__version__}
# [/excerpt: edge_ladder]


def _run(ready: _Clock | None = None, at_imports: int | None = None) -> bytes:
    ready = ready or _Clock()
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
    if stream.read(1) or not isinstance(request, dict) or request.get("mode") not in ("quality", "timing"):
        raise Failure("edge_request")
    origin = ready.wall
    received = ready.lap()
    if request["mode"] == "timing":
        if reference_size or window_size:
            raise Failure("edge_request")
        report = _timing(request, variant_raw, origin, received, at_imports, _rss())
    else:
        report = _quality(request, reference_raw, variant_raw, window_raw)
    data = json.dumps(report, allow_nan=False).encode()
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
    at_imports = _rss()
    # Everything it needs is imported by now: the parent's limit for the work starts here.
    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    ready = _Clock()
    try:
        result = _run(ready, at_imports)
    except Failure as error:
        result = json.dumps({"error": error.code}).encode()
    except Exception:
        # Only a fixed code crosses the process boundary on failure.
        result = b'{"error":"edge_failed"}'
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
