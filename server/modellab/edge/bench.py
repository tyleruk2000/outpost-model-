"""Make one bench: the variants of one to three saved GPT steps, their files and sizes, their quality and their speed.

For the first chosen run (the model the lesson follows) every variant in
`variants.VARIANTS` is made; for the others, only the 32-bit file, for the size
comparison. Each file is written to the bench's folder and measured with `stat`; each
variant is then measured in a new child process (`host.py`, `worker.py`) against the
32-bit model on the run's own held-back windows. With more than one run, every run's
32-bit model is also measured on shared windows (`quality.SHARED_BATCH_SIZE` windows a
batch at the shortest chosen context, from the first run's held-back split). Nothing
already saved is changed: the runs, their data and their tokenisers are only read.

Then the cold-start ladder: for each of the first run's variants, `REPETITIONS` new
processes on the chosen device, each with its rungs (`host.run_timing`,
`worker._timing`) and `WARM_REPLIES` warm replies. Every raw repetition is kept in
`bench.json`; medians are left to the page, so they can be recomputed from the rows.
The machine's load average is recorded before and after each repetition, and whether
a training run or the knowledge-base lab was working at any point of the bench.

Before anything is made, what the bench will write is worked out from the shapes
(`plan`), and a bench that would keep more than `store.MAX_BENCHES` benches or
`store.MAX_BYTES` bytes of them, or more than the disk has free, is refused.
"""

import os
import platform
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch

from modellab.edge import host, quality, store, variants
from modellab.edge.protocol import MAX_FILE_BYTES, MAX_WEIGHT_BYTES
from modellab.errors import LabError
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.model.gpt import GPTConfig
from modellab.training.lesson import EVAL_BATCHES
from modellab.training.runs import RunStore

VERSION = 1
MAX_RUNS = 3
THREADS = (1, 4)
DEVICES = ("cpu", "mps")
MAX_NEW_TOKENS = 64
MAX_PROMPT_CHARACTERS = 2000
# The design's decision 9: three new processes and five warm replies per variant.
REPETITIONS = 3
WARM_REPLIES = 5
# A whole saved run file is read into memory, as the Model tree reads one.
MAX_CHECKPOINT_BYTES = 128 * 1024**2
CONFIG_FIELDS = ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "use_position", "use_causal_mask",
                 "use_residual", "use_layer_norm", "use_mlp", "tie_weights")

# The quality child's work limit, counted from its ready byte, grows with its work. Every
# window position runs through the variant and, but for the 32-bit variant itself,
# through the 32-bit model too. Each position costs, in processor seconds,
#     a x parameters + b x (layers x heads x context) + c x vocabulary + d x (layers x context x width):
# the matrix products of the weights; the attention scores, a context-long row per head
# and layer, each scaled, masked and softmaxed; the scores over the vocabulary (the loss,
# the most likely token, the comparison); and the attention's own products. The rates
# (a, b, c, d) per variant were fitted to processor time measured at one thread on the
# owner's Mac on 26 December 2026 (PyTorch 2.15.0, load average 10 to 13 on 12 cores
# while other agents worked) on ten shapes: a narrow model with a long context (width 32,
# context 1,024, 1, 4 and 8 heads), a width of 128 at a context of 1,024, Tiny, Small,
# Medium and a wide model with a short context (4 x 384, context 64), at vocabularies of
# 58 and 4,096 (randomly initialised; the work does not depend on the weights). Each
# variant's rates were then raised until none of the ten was under-predicted, and rounded
# up: see the design document's "Limits, measured, phase 2". The phase 1 rate counted
# parameters only and gave a narrow model with a long context about 3.5 times its
# processor time instead of 8. The limit is BASE plus the work times MARGIN: wall time
# was up to 2.9 times processor time at a load of 50 to 97 (phase 1), and MARGIN 8 allows
# about 2.75 times more. BASE covers building both models and the 64-token greedy reply
# (at most 5.8 s measured).
QUALITY_BASE_SECONDS = 60.0
QUALITY_MARGIN = 8.0
QUALITY_RATE = {  # (per parameter, per attention score, per vocabulary entry, per attention product)
    "f32": (1.1e-11, 4.7e-09, 7.2e-09, 1.7e-11),
    "f16": (7.2e-11, 5.7e-09, 7.9e-09, 4.4e-10),
    "bf16": (9.7e-11, 5.3e-09, 8.3e-09, 4.5e-10),
    "int8-storage": (9.1e-12, 4.0e-09, 6.3e-09, 2.9e-11),
    "int4-storage": (1.1e-11, 4.2e-09, 6.5e-09, 1.0e-11),
    "int8-dynamic": (3.4e-11, 4.0e-09, 6.8e-09, 7.5e-12),
}
# Above this a variant's quality is not measured; the reason is recorded instead.
QUALITY_MAX_SECONDS = 30 * 60.0
TOO_SLOW = ("Not measured: at the rate measured on the owner's Mac, this variant's pass over the held-back "
            "windows would take longer than the bench allows one child ({limit:.0f} s against {most:.0f} s).")

# The timing child's work limit, counted from its ready byte. It builds the model twice,
# makes two first tokens and `WARM_REPLIES` replies of `MAX_NEW_TOKENS` tokens. Each token
# is one step of `generate`: at most a window of the prompt and the tokens so far (never
# more than the context) through the model, at the quality rates above, plus the step's
# own fixed cost, which on MPS is mostly waiting for the device. Measured on the owner's
# Mac (26 December 2026, load average 24 to 56 while other agents worked), with a
# 32-token prompt: a small model's steps took up to 2.1 ms each on the CPU (width 32,
# context 1,024, 8-bit compute, 322 steps in 0.69 s) and up to 26 ms on MPS (Tiny, F16,
# 322 steps in 8.3 s); STEP_SECONDS rounds these up. BASE covers the two builds (at most
# 0.3 s each measured, Medium) and the device's first use (0.8 s measured on MPS). Of 39
# children measured on five shapes (CPU and MPS), each finished its work in under a
# eleventh of its limit (the closest: 4 x 384, context 64, BF16 on the CPU, 16.7 s
# against 191 s, at a load of 30).
TIMING_BASE_SECONDS = 60.0
TIMING_MARGIN = 8.0
STEP_SECONDS = {"cpu": 0.003, "mps": 0.03}
TIMING_MAX_SECONDS = 15 * 60.0
TIMING_TOO_SLOW = ("Not timed: at the rate measured on the owner's Mac, this variant's replies would take longer "
                   "than the bench allows one child ({limit:.0f} s against {most:.0f} s).")
NOT_ON_MPS = "Not timed on MPS: PyTorch's dynamic 8-bit layers run on the CPU only."
LOADED = ("A sum of two measurements: the parent's read of the file, and this process building the model again "
          "from bytes it already held and making a first token.")

# What a planned file may hold beyond its numbers: a safetensors header (a Medium
# file's is a few kilobytes), and PyTorch's own layout for the 8-bit compute file
# (measured 17 KB to 48 KB on five shapes, 26 December 2026). The disk total before
# Start is "at most" by these amounts; a test holds every file under its plan.
HEADER_ALLOWANCE = 64 * 1024
DYNAMIC_ALLOWANCE = 128 * 1024
# Free disk the bench leaves after its own files, so it never fills the disk.
DISK_RESERVE_BYTES = 256 * 1024**2


def _refuse(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status=status)


def devices() -> list[str]:
    """The devices a bench can time its variants on here: the CPU, and MPS where PyTorch has it."""
    return ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def check_body(body: dict) -> dict:
    """The bench request, checked: `run_ids` (1 to 3), `step`, `device`, `threads`, `prompt`, `confirm_private`."""
    run_ids = body.get("run_ids")
    if (not isinstance(run_ids, list) or not 1 <= len(run_ids) <= MAX_RUNS
            or any(not isinstance(run_id, str) for run_id in run_ids) or len(set(run_ids)) != len(run_ids)):
        raise _refuse("edge_bad_request", f"Choose one to {MAX_RUNS} different runs.", "Choose the runs again.", 422)
    step = body.get("step")
    if step is not None and (type(step) is not int or step < 0):
        raise _refuse("edge_bad_request", "The step must be a whole number.", "Choose a saved step.", 422)
    threads = body.get("threads", 1)
    if type(threads) is not int or threads not in THREADS:
        raise _refuse("edge_bad_request", "Threads must be 1 or 4.", "Choose 1 or 4 threads.", 422)
    device = body.get("device", "cpu")
    if device not in DEVICES:
        raise _refuse("edge_bad_request", "The device must be the CPU or MPS.", "Choose a device.", 422)
    if device not in devices():
        raise _refuse("edge_device_unavailable", "MPS is not available on this computer.", "Choose the CPU.", 409)
    prompt = body.get("prompt")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARACTERS):
        raise _refuse("edge_bad_request", f"The prompt must be text of at most {MAX_PROMPT_CHARACTERS} characters.",
                      "Shorten the prompt.", 422)
    return {"run_ids": run_ids, "step": step, "threads": threads, "device": device, "prompt": prompt or None,
            "confirm_private": body.get("confirm_private") is True}


def is_private(run) -> bool:
    """Whether a run was trained on private data (or does not say), so it needs the person's confirmation."""
    return run.config.get("trained_on", {}).get("dataset_private") is not False


def _run_for(runs: RunStore, run_id: str):
    try:
        run = runs.get(run_id, measure=False, recover_placed=False)
    except LabError as error:
        raise _refuse("edge_run_unavailable", "That run is not in the lab.", "Choose a saved GPT run.", 404) from error
    if run.kind != "gpt" or not run.steps_available:
        raise _refuse("edge_not_gpt", "This run is not a saved lab GPT.", "Train a GPT on Train, then bench it here.")
    return run


def _open(runs: RunStore, run_id: str, step: int | None, confirm_private: bool):
    """The run, the step, the loaded model and the run's row of `bench.json`."""
    run = _run_for(runs, run_id)
    step = run.steps_available[-1] if step is None else step
    if step not in run.steps_available:
        raise _refuse("edge_step_unavailable", f"Step {step} of this run is not saved.", "Choose a saved step.", 404)
    if is_private(run) and not confirm_private:
        raise _refuse("private_training_data", "This run was trained on private data.",
                      "Confirm that you want to use its private data for the bench.", 403)
    adapter = load_verified_gpt(runs, run, step, expected_evidence=run.config["input_evidence"],
                                max_checkpoint_bytes=MAX_CHECKPOINT_BYTES)
    model = adapter.model.eval()
    if 4 * model.parameter_count() > MAX_WEIGHT_BYTES:
        raise _refuse("edge_model_too_large", "This model's 32-bit weights are larger than the bench's 32 MiB limit.",
                      "Choose a smaller model.", 413)
    if step in run.checkpoints:
        original, kind = runs.checkpoint_path(run.id, step), "checkpoint"
    else:
        original, kind = runs.snapshot_path(run.id, step), "snapshot"
    row = {"run_id": run.id, "step": step, "private": is_private(run),
           "architecture": {field: getattr(model.config, field) for field in CONFIG_FIELDS},
           "parameters": model.parameter_count(), "dataset_id": run.config["dataset_id"],
           "tokeniser_id": run.config["tokeniser_id"], "original_kind": kind,
           "original_file_bytes": original.stat().st_size}
    return run, step, adapter, row


def planned_bytes(config: GPTConfig, variant_id: str) -> int:
    """At most how many bytes `variant_id`'s file takes for a model of `config`, from the shapes."""
    if variant_id == "int8-dynamic":
        return variants.dynamic_numbers_bytes(config) + DYNAMIC_ALLOWANCE
    return 8 + variants.worked_out_bytes(config, variant_id) + HEADER_ALLOWANCE


def _wanted(index: int):
    return variants.VARIANTS if index == 0 else (variants.BY_ID["f32"],)


def plan_configs(configs: list[GPTConfig]) -> dict:
    """What a bench of models `configs` (the first followed, the others at 32 bits) writes: each file's bound."""
    rows, total = [], 0
    for index, config in enumerate(configs):
        files = []
        for variant in _wanted(index):
            if variants.unavailable_reason(variant.id):
                files.append({"id": variant.id, "available": False, "reason": variants.unavailable_reason(variant.id)})
                continue
            bound = planned_bytes(config, variant.id)
            total += bound
            files.append({"id": variant.id, "available": True, "worked_out_bytes": variants.worked_out_bytes(
                config, variant.id), "at_most_bytes": bound})
        rows.append(files)
    return {"files": rows, "at_most_bytes": total}


def _vocab_size(data_dir: Path, run) -> int | None:
    from modellab.tokenisers.store import get_tokeniser

    try:
        return get_tokeniser(data_dir, run.config["tokeniser_id"]).vocab_size
    except (LabError, KeyError, OSError):
        return None


def run_config(data_dir: Path, run) -> GPTConfig | None:
    """The model a run's settings describe, without opening its save, or None when its tokeniser is gone."""
    from modellab.training.loop import model_config

    vocab = _vocab_size(data_dir, run)
    return None if vocab is None else model_config(run.config, vocab)


def plan(data_dir: Path, run_ids: list[str]) -> dict:
    """The disk a bench of `run_ids` would write, worked out before Start, against what is kept and free."""
    if not isinstance(run_ids, list) or not 1 <= len(run_ids) <= MAX_RUNS or len(set(run_ids)) != len(run_ids):
        raise _refuse("edge_bad_request", f"Choose one to {MAX_RUNS} different runs.", "Choose the runs again.", 422)
    runs = RunStore(data_dir)
    configs = []
    for run_id in run_ids:
        config = run_config(data_dir, _run_for(runs, run_id))
        if config is None:
            raise _refuse("edge_size_unknown", "This run's tokeniser is no longer in the lab, so its size cannot be "
                                               "worked out before the bench opens its save.",
                          "Start the bench: its sizes are measured from the save itself.", 409)
        configs.append(config)
    planned = plan_configs(configs)
    kept = store.kept(data_dir)
    free = shutil.disk_usage(data_dir).free
    reason = room_problem(kept, planned["at_most_bytes"], free)
    return {"runs": [{"run_id": run_id, "files": files} for run_id, files in zip(run_ids, planned["files"])],
            "at_most_bytes": planned["at_most_bytes"], "kept": kept, "free_disk_bytes": free,
            "disk_reserve_bytes": DISK_RESERVE_BYTES, "fits": reason is None, "reason": reason}


def room_problem(kept: dict, planned: int, free: int) -> str | None:
    """Why a bench of `planned` bytes would not fit, in words, or None."""
    if kept["benches"] + kept["unfinished"] >= kept["max_benches"]:
        return f"The lab already keeps {kept['max_benches']} benches, the most it keeps. Delete one in Storage."
    if kept["bytes"] + planned > kept["max_bytes"]:
        return (f"The benches kept would pass {kept['max_bytes'] // 1024**2} MiB. Delete one in Storage, "
                f"or choose a smaller model.")
    if planned + DISK_RESERVE_BYTES > free:
        return "The disk does not have room for this bench and the space the lab leaves free."
    return None


def per_position_seconds(variant_id: str, config: GPTConfig, parameters: int, context: int) -> float:
    """Processor seconds one position of `context` costs `variant_id` at one thread (rates measured, above)."""
    a, b, c, d = QUALITY_RATE[variant_id]
    return (a * parameters + b * config.n_layer * config.n_head * context + c * config.vocab_size
            + d * config.n_layer * context * config.n_embd)


def quality_limit(variant_id: str, config: GPTConfig, parameters: int, positions: int, context: int,
                  shared_positions: int = 0, shared_context: int = 0) -> float:
    """The quality child's work limit in seconds.

    `positions` own-window positions of `context` run through the variant and (unless it is
    the 32-bit model) the 32-bit model; `shared_positions` of `shared_context` run through
    the variant alone.
    """
    own = per_position_seconds(variant_id, config, parameters, context)
    if variant_id != "f32":
        own += per_position_seconds("f32", config, parameters, context)
    work = positions * own
    if shared_positions:
        work += shared_positions * per_position_seconds(variant_id, config, parameters, shared_context)
    return QUALITY_BASE_SECONDS + work * QUALITY_MARGIN


def timing_limit(variant_id: str, config: GPTConfig, parameters: int, prompt_tokens: int, device: str) -> float:
    """The timing child's work limit in seconds: two first tokens and the warm replies, step by step."""
    window = min(config.block_size, prompt_tokens + MAX_NEW_TOKENS)
    steps = 2 + WARM_REPLIES * MAX_NEW_TOKENS
    step = STEP_SECONDS[device] + window * per_position_seconds(variant_id, config, parameters, window)
    return TIMING_BASE_SECONDS + steps * step * TIMING_MARGIN


def first_difference(ids: list[int], reference: list[int]) -> int | None:
    """The first position where two greedy replies differ, or None when they are the same."""
    for index, (a, b) in enumerate(zip(ids, reference)):
        if a != b:
            return index
    return None if len(ids) == len(reference) else min(len(ids), len(reference))


def _shape(windows) -> dict:
    return {"batches": int(windows.shape[0]), "batch_size": int(windows.shape[1]), "context": int(windows.shape[2] - 1)}


def make_bench(data_dir: Path, body: dict, job, *, observe=None) -> dict:
    """Make and measure every variant of the chosen runs; save `bench.json`, complete `job` with it, and return it.

    `observe`, if given, returns `{"training": bool, "knowledge": bool}`: whether a training
    run or the knowledge-base lab is working now. It is read at every stage, and the bench
    records whether either was seen at any point.
    """
    request = check_body(body)
    data_dir = Path(data_dir)
    overlap = {"training": False, "knowledge": False}

    def look() -> dict:
        """What else is working now; also added to the bench's record of what was seen at any point."""
        seen = {key: bool(value) for key, value in observe().items()} if observe is not None else {
            "training": False, "knowledge": False}
        for key, value in seen.items():
            overlap[key] = overlap.get(key, False) or value
        return seen

    def stage(name, done=0, total=0):
        job.check_stop()
        look()
        job.progress(name, done, total)

    stage("opening")
    runs = RunStore(data_dir)
    opened = [_open(runs, run_id, request["step"] if index == 0 else None, request["confirm_private"])
              for index, run_id in enumerate(request["run_ids"])]
    if len({(run.config["dataset_id"], run.config["tokeniser_id"]) for run, *_ in opened}) > 1:
        raise _refuse("edge_runs_differ", "The runs compared must share one dataset and one tokeniser.",
                      "Choose runs trained on the same dataset with the same tokeniser.", 422)
    planned = plan_configs([adapter.model.config for _run, _step, adapter, _row in opened])
    problem = room_problem(store.kept(data_dir), planned["at_most_bytes"], shutil.disk_usage(data_dir).free)
    if problem:
        raise _refuse("edge_no_room", problem, "Delete a bench in Storage, or choose a smaller model.", 409)
    shared_context = min(run.config["block_size"] for run, *_ in opened) if len(opened) > 1 else None

    stage("reading held-back text")
    held = [quality.open_held_back(data_dir, run, shared_context=shared_context if index == 0 else None,
                                   should_stop=job.stop.is_set)
            for index, (run, *_rest) in enumerate(opened)]
    shared = held[0][1]
    first_run, _, first_adapter, _ = opened[0]
    if request["prompt"]:
        prompt = first_adapter.tokeniser.encode(request["prompt"])
    elif held[0][0] is not None:
        prompt = held[0][0].default_prompt
    else:
        prompt = first_adapter.tokeniser.encode(first_run.config.get("sample_prompt") or "\n")
    prompt = [int(token) for token in prompt][-first_adapter.model.config.block_size:]
    if not prompt:
        raise _refuse("edge_bad_request", "The prompt has no tokens this run's tokeniser knows.",
                      "Type another prompt, or leave it empty for the held-back text.", 422)
    chosen_engine = variants.engine()
    load_before = host.load_average()

    bench_id = uuid.uuid4().hex
    with store.staging(data_dir, bench_id) as making:
        rows, quality_rows = [], {}
        for index, (run, step, adapter, run_row) in enumerate(opened):
            made = _make_files(making, index, run, step, adapter.model, _wanted(index), chosen_engine, stage)
            if index == 0:
                rows = [entry for entry, _ in made]
                first_made = made
            run_row["variants"] = [{key: entry[key] for key in ("id", "file", "file_bytes", "worked_out_bytes",
                                                                 "at_most_bytes") if key in entry}
                                   for entry, _ in made]
            windows, _, reason = held[index]
            if windows is None:
                quality_rows[run.id] = {"unavailable": reason}
                continue
            quality_rows[run.id] = _measure(runs, run, step, adapter.model, made, windows, shared,
                                            prompt if index == 0 else windows.default_prompt, request["threads"],
                                            stage, job)
        _ladder(making, first_adapter.model, first_made, prompt, request, stage, job, look)
        bench = {
            "version": VERSION, "id": bench_id, "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "runs": [row for *_rest, row in opened],
            "settings": {"device": request["device"], "threads": request["threads"], "prompt_ids": prompt,
                         "prompt_source": "typed" if request["prompt"] else "held-back text",
                         "max_new_tokens": MAX_NEW_TOKENS, "temperature": 0, "evaluation_batches": EVAL_BATCHES,
                         "quality_device": "cpu", "repetitions": REPETITIONS, "warm_replies": WARM_REPLIES},
            "conditions": {"load_before": load_before, "load_after": host.load_average(),
                           "python": platform.python_version(), "torch": torch.__version__,
                           "machine": platform.machine(), "platform": sys.platform, "engine": chosen_engine,
                           "cpu_count": os.cpu_count(), "overlap": overlap},
            "variants": rows,
            "planned_bytes": planned["at_most_bytes"],
            "quality": quality_rows,
            "size_comparison": _size_comparison(opened, quality_rows, shared),
        }
        stage("saving")
        # Saving and Stop have one winner: the job's lock is held while `bench.json` is
        # written and renamed into place, so a Stop either comes first (nothing is kept)
        # or finds the job completed.
        job.complete(bench, publish=lambda: store.publish(making, bench))
    return bench


def _make_files(making, index: int, run, step: int, model, wanted, chosen_engine, stage) -> list:
    """Each wanted variant's row and file bytes (None where it cannot be made here), its file written."""
    made = []
    for number, variant in enumerate(wanted):
        stage("making variants", number, len(wanted))
        entry = {"id": variant.id, "label": variant.label, "stores": variant.stores,
                 "computes_in": variant.computes_in, "deprecated": variant.deprecated,
                 "worked_out_bytes": variants.worked_out_bytes(model.config, variant.id)}
        reason = variants.unavailable_reason(variant.id)
        if reason:
            made.append(({**entry, "available": False, "reason": reason}, None))
            continue
        metadata = {"made_by": "Model lab", "run": run.id, "step": str(step)}
        raw, note = variants.make_file(model, variant.id, metadata, chosen_engine=chosen_engine)
        if len(raw) > MAX_FILE_BYTES:
            raise _refuse("edge_model_too_large", "A variant's file is larger than the bench's limit.",
                          "Choose a smaller model.", 413)
        name = variant.file if index == 0 else f"run-{index + 1}-{variant.file}"
        entry.update(available=True, file=name, file_bytes=making.write(name, raw),
                     at_most_bytes=planned_bytes(model.config, variant.id),
                     engine=chosen_engine if variant.id == "int8-dynamic" else None, note=note)
        made.append((entry, raw))
    return made


def _measure(runs, run, step, model, made, windows, shared, prompt, threads, stage, job) -> dict:
    """Every made variant of one run measured in its own child: its quality rows for `bench.json`."""
    config, parameters = model.config, model.parameter_count()
    reference = next(raw for entry, raw in made if entry["id"] == "f32")
    available = [(entry, raw) for entry, raw in made if raw is not None]
    own_positions = windows.windows.shape[0] * windows.batch_size * windows.context
    measured = {}
    for number, (entry, raw) in enumerate(available):
        stage("measuring quality", number, len(available))
        with_shared = shared is not None and entry["id"] == "f32"
        shared_positions = shared.shape[0] * shared.shape[1] * (shared.shape[2] - 1) if with_shared else 0
        limit = quality_limit(entry["id"], config, parameters, own_positions, windows.context, shared_positions,
                              int(shared.shape[2] - 1) if with_shared else 0)
        if limit > QUALITY_MAX_SECONDS:
            measured[entry["id"]] = {"unavailable": TOO_SLOW.format(limit=limit, most=QUALITY_MAX_SECONDS)}
            continue
        child_request = {
            "mode": "quality", "variant": entry["id"], "engine": entry.get("engine"),
            "config": {field: getattr(config, field) for field in CONFIG_FIELDS}, "windows": windows.shape(),
            "shared_windows": _shape(shared) if with_shared else None, "prompt": prompt,
            "max_new_tokens": MAX_NEW_TOKENS, "threads": threads,
        }
        window_raw = windows.windows.tobytes() + (shared.tobytes() if with_shared else b"")
        try:
            result = host.run_child(child_request, b"" if entry["id"] == "f32" else reference, raw, window_raw,
                                    check_stop=job.check_stop, timeout=limit)
        except LabError as error:
            if error.code == "edge_not_started":
                raise
            # One variant failing (its limit, a non-finite score) leaves the others measured.
            measured[entry["id"]] = {"unavailable": error.message, "code": error.code, "work_limit_seconds": limit,
                                     "request": child_request}
            continue
        report = result.report
        measured[entry["id"]] = {key: report[key] for key in (
            "held_back_loss", "top_token_agreement", "agreeing", "positions", "max_score_difference", "greedy_ids",
            "chunked", "seconds", "cpu_seconds", "threads", "shared_loss") if key in report} | {
            "work_limit_seconds": limit, "started_to_ready_ms": result.started_to_ready_ms,
            # The request exactly as the child received it (the page's "Read it" shows it).
            "request": child_request}
    reference_ids = measured.get("f32", {}).get("greedy_ids")
    if reference_ids is not None:
        for row in measured.values():
            if "greedy_ids" in row:
                row["first_difference"] = first_difference(row["greedy_ids"], reference_ids)
    f32 = measured.get("f32", {})
    check = (quality.recorded_check(runs, run, step, f32["held_back_loss"], chunked=f32.get("chunked", False),
                                    threads=threads)
             if "held_back_loss" in f32 else None)
    return {"windows": {**windows.shape(), "seed": windows.seed}, "variants": measured, "recorded_check": check}


def _repetition(number: int, measured: dict) -> dict:
    """One repetition's row: the parent's two rungs, the child's, and the loaded process as their sum."""
    child = measured["child"]
    rungs = child["rungs"]
    return {"repetition": number, "file_read_ms": measured["file_read_ms"],
            "new_process_ms": measured["new_process_ms"], **rungs,
            "loaded_process_ms": {"value": measured["file_read_ms"] + rungs["rebuild_and_first_token_ms"],
                                  "sum_of": ["file_read_ms", "rebuild_and_first_token_ms"], "label": LOADED},
            "cpu_ms": child["cpu_ms"], "marks": child["marks"], "warm": child["warm"], "memory": child["memory"],
            "threads": child["threads"], "load_before": measured["load_before"],
            "load_after": measured["load_after"]}


def _ladder(making, model, made, prompt, request, stage, job, look) -> None:
    """The cold-start ladder of each made variant of the followed run, added to its row as `timing`.

    `look()` says whether a training run or the knowledge-base lab is working now; it is
    read just before and just after each repetition and kept with it (`overlap`).
    """
    config, parameters, device = model.config, model.parameter_count(), request["device"]
    available = [entry for entry, raw in made if raw is not None]
    total = len(available) * REPETITIONS
    for number, entry in enumerate(available):
        if device == "mps" and entry["id"] == "int8-dynamic":
            entry["timing"] = {"device": device, "unavailable": NOT_ON_MPS}
            continue
        limit = timing_limit(entry["id"], config, parameters, len(prompt), device)
        if limit > TIMING_MAX_SECONDS:
            entry["timing"] = {"device": device, "unavailable": TIMING_TOO_SLOW.format(
                limit=limit, most=TIMING_MAX_SECONDS)}
            continue
        child_request = {"mode": "timing", "variant": entry["id"], "engine": entry.get("engine"),
                         "config": {field: getattr(config, field) for field in CONFIG_FIELDS}, "prompt": prompt,
                         "max_new_tokens": MAX_NEW_TOKENS, "threads": request["threads"], "device": device,
                         "warm_replies": WARM_REPLIES}
        repetitions = []
        try:
            for repetition in range(REPETITIONS):
                stage("timing", number * REPETITIONS + repetition, total)
                before = look()
                measured = host.run_timing(child_request, making, entry["file"], check_stop=job.check_stop,
                                           timeout=limit)
                repetitions.append(_repetition(repetition + 1, measured) | {"overlap": {"before": before,
                                                                                         "after": look()}})
        except LabError as error:
            if error.code == "edge_not_started":
                raise
            entry["timing"] = {"device": device, "unavailable": error.message, "code": error.code,
                               "work_limit_seconds": limit, "repetitions": repetitions, "request": child_request}
            continue
        # The request exactly as each repetition's child received it (the page's "Read it" shows it).
        entry["timing"] = {"device": device, "work_limit_seconds": limit, "repetitions": repetitions,
                           "request": child_request}


def _size_comparison(opened, quality_rows, shared) -> dict | None:
    """With two or three runs: each one's size and its 32-bit loss on its own and on the shared windows."""
    if shared is None:
        return None
    rows = []
    for run, _step, _adapter, run_row in opened:
        f32 = quality_rows.get(run.id, {}).get("variants", {}).get("f32", {})
        rows.append({"run_id": run.id, "parameters": run_row["parameters"],
                     "file_bytes": next(v.get("file_bytes") for v in run_row["variants"] if v["id"] == "f32"),
                     "own_windows_loss": f32.get("held_back_loss"), "shared_windows_loss": f32.get("shared_loss")})
    return {"windows": {**_shape(shared), "from": "the first run's held-back split",
                        "label": "shared windows, not the runs' own"}, "runs": rows}
