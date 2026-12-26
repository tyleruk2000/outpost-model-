"""Make one bench: the variants of one to three saved GPT steps, their files and sizes, and their quality.

For the first chosen run (the model the lesson follows) every variant in
`variants.VARIANTS` is made; for the others, only the 32-bit file, for the size
comparison. Each file is written to the bench's folder and measured with `stat`; each
variant is then measured in a new child process (`host.py`, `worker.py`) against the
32-bit model on the run's own held-back windows. With more than one run, every run's
32-bit model is also measured on shared windows (`quality.SHARED_BATCH_SIZE` windows a
batch at the shortest chosen context, from the first run's held-back split). Nothing
already saved is changed: the runs, their data and their tokenisers are only read.

The timing ladder (phase 2 of the lesson) adds its rows to the same `bench.json`.
"""

import platform
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch

from modellab.edge import host, quality, store, variants
from modellab.edge.protocol import MAX_FILE_BYTES, MAX_WEIGHT_BYTES
from modellab.errors import LabError
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.training.lesson import EVAL_BATCHES
from modellab.training.runs import RunStore

VERSION = 1
MAX_RUNS = 3
THREADS = (1, 4)
MAX_NEW_TOKENS = 64
MAX_PROMPT_CHARACTERS = 2000
# A whole saved run file is read into memory, as the Model tree reads one.
MAX_CHECKPOINT_BYTES = 128 * 1024**2
CONFIG_FIELDS = ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "use_position", "use_causal_mask",
                 "use_residual", "use_layer_norm", "use_mlp", "tie_weights")

# The quality child's work limit, counted from its ready byte, grows with its work: every
# window position runs through the variant and, but for the 32-bit variant itself,
# through the 32-bit model too. The limit is BASE plus positions x parameters x (the
# variant's RATE + the 32-bit RATE) x MARGIN. RATE is processor seconds per position per
# parameter, measured at one thread on the owner's Mac on 26 December 2026 (PyTorch
# 2.15.0, a Medium GPT trained 20 steps in a scratch folder, 20 windows of 32 x 256,
# load average 50 to 97), rounded up: see the design document's "Limits, measured".
# Wall time was up to 2.9 times processor time at that load; MARGIN 8 allows about
# 2.75 times more. BASE covers building both models and the 64-token greedy reply
# (at most 5.8 s measured).
QUALITY_BASE_SECONDS = 60.0
QUALITY_MARGIN = 8.0
QUALITY_RATE = {"f32": 2.0e-11, "f16": 1.3e-10, "bf16": 1.6e-10, "int8-storage": 2.0e-11, "int4-storage": 2.1e-11,
                "int8-dynamic": 4.5e-11}
# Above this a variant's quality is not measured; the reason is recorded instead.
QUALITY_MAX_SECONDS = 30 * 60.0
TOO_SLOW = ("Not measured: at the rate measured on the owner's Mac, this variant's pass over the held-back "
            "windows would take longer than the bench allows one child ({limit:.0f} s against {most:.0f} s).")


def _refuse(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status=status)


def check_body(body: dict) -> dict:
    """The bench request, checked: `run_ids` (1 to 3), `step`, `threads`, `prompt`, `confirm_private`."""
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
    prompt = body.get("prompt")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARACTERS):
        raise _refuse("edge_bad_request", f"The prompt must be text of at most {MAX_PROMPT_CHARACTERS} characters.",
                      "Shorten the prompt.", 422)
    return {"run_ids": run_ids, "step": step, "threads": threads, "prompt": prompt or None,
            "confirm_private": body.get("confirm_private") is True}


def _private(run) -> bool:
    return run.config.get("trained_on", {}).get("dataset_private") is not False


def _open(runs: RunStore, run_id: str, step: int | None, confirm_private: bool):
    """The run, the step, the loaded model and the run's row of `bench.json`."""
    try:
        run = runs.get(run_id, measure=False, recover_placed=False)
    except LabError as error:
        raise _refuse("edge_run_unavailable", "That run is not in the lab.", "Choose a saved GPT run.", 404) from error
    if run.kind != "gpt" or not run.steps_available:
        raise _refuse("edge_not_gpt", "This run is not a saved lab GPT.", "Train a GPT on Train, then bench it here.")
    step = run.steps_available[-1] if step is None else step
    if step not in run.steps_available:
        raise _refuse("edge_step_unavailable", f"Step {step} of this run is not saved.", "Choose a saved step.", 404)
    if _private(run) and not confirm_private:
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
    row = {"run_id": run.id, "step": step, "private": _private(run),
           "architecture": {field: getattr(model.config, field) for field in CONFIG_FIELDS},
           "parameters": model.parameter_count(), "dataset_id": run.config["dataset_id"],
           "tokeniser_id": run.config["tokeniser_id"], "original_kind": kind,
           "original_file_bytes": original.stat().st_size}
    return run, step, adapter, row


def quality_limit(variant_id: str, parameters: int, positions: int, shared_positions: int = 0) -> float:
    """The quality child's work limit in seconds, for a model of `parameters` numbers.

    `positions` own-window positions run through the variant and (unless it is the 32-bit
    model) the 32-bit model; `shared_positions` run through the variant alone.
    """
    rate = QUALITY_RATE[variant_id] + (QUALITY_RATE["f32"] if variant_id != "f32" else 0.0)
    work = positions * rate + shared_positions * QUALITY_RATE[variant_id]
    return QUALITY_BASE_SECONDS + parameters * work * QUALITY_MARGIN


def first_difference(ids: list[int], reference: list[int]) -> int | None:
    """The first position where two greedy replies differ, or None when they are the same."""
    for index, (a, b) in enumerate(zip(ids, reference)):
        if a != b:
            return index
    return None if len(ids) == len(reference) else min(len(ids), len(reference))


def _shape(windows) -> dict:
    return {"batches": int(windows.shape[0]), "batch_size": int(windows.shape[1]), "context": int(windows.shape[2] - 1)}


def make_bench(data_dir: Path, body: dict, job) -> dict:
    """Make and measure every variant of the chosen runs; save `bench.json`, complete `job` with it, and return it."""
    request = check_body(body)
    data_dir = Path(data_dir)

    def stage(name, done=0, total=0):
        job.check_stop()
        job.progress(name, done, total)

    stage("opening")
    runs = RunStore(data_dir)
    opened = [_open(runs, run_id, request["step"] if index == 0 else None, request["confirm_private"])
              for index, run_id in enumerate(request["run_ids"])]
    if len({(run.config["dataset_id"], run.config["tokeniser_id"]) for run, *_ in opened}) > 1:
        raise _refuse("edge_runs_differ", "The runs compared must share one dataset and one tokeniser.",
                      "Choose runs trained on the same dataset with the same tokeniser.", 422)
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
            wanted = variants.VARIANTS if index == 0 else (variants.BY_ID["f32"],)
            made = _make_files(making, index, run, step, adapter.model, wanted, chosen_engine, stage)
            if index == 0:
                rows = [entry for entry, _ in made]
            run_row["variants"] = [{key: entry[key] for key in ("id", "file", "file_bytes", "worked_out_bytes")
                                    if key in entry} for entry, _ in made]
            windows, _, reason = held[index]
            if windows is None:
                quality_rows[run.id] = {"unavailable": reason}
                continue
            quality_rows[run.id] = _measure(runs, run, step, adapter.model, made, windows, shared,
                                            prompt if index == 0 else windows.default_prompt, request["threads"],
                                            stage, job)
        bench = {
            "version": VERSION, "id": bench_id, "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "runs": [row for *_rest, row in opened],
            "settings": {"device": "cpu", "threads": request["threads"], "prompt_ids": prompt,
                         "prompt_source": "typed" if request["prompt"] else "held-back text",
                         "max_new_tokens": MAX_NEW_TOKENS, "temperature": 0, "evaluation_batches": EVAL_BATCHES},
            "conditions": {"load_before": load_before, "load_after": host.load_average(),
                           "python": platform.python_version(), "torch": torch.__version__,
                           "machine": platform.machine(), "platform": sys.platform, "engine": chosen_engine},
            "variants": rows,
            "quality": quality_rows,
            "size_comparison": _size_comparison(opened, quality_rows, shared),
        }
        stage("saving")
        # Saving and Stop have one winner: the job's lock is held while `bench.json` is
        # written and renamed into place, so a Stop either comes first (nothing is kept)
        # or finds the job completed.
        job.complete(bench, publish=lambda: store.publish(making, bench))
    return bench


def _make_files(making: Path, index: int, run, step: int, model, wanted, chosen_engine, stage) -> list:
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
        entry.update(available=True, file=name, file_bytes=store.write_new(making / name, raw),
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
        limit = quality_limit(entry["id"], parameters, own_positions, shared_positions)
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
            measured[entry["id"]] = {"unavailable": error.message, "code": error.code, "work_limit_seconds": limit}
            continue
        report = result.report
        measured[entry["id"]] = {key: report[key] for key in (
            "held_back_loss", "top_token_agreement", "agreeing", "positions", "max_score_difference", "greedy_ids",
            "chunked", "seconds", "cpu_seconds", "threads", "shared_loss") if key in report} | {
            "work_limit_seconds": limit, "started_to_ready_ms": result.started_to_ready_ms}
    reference_ids = measured.get("f32", {}).get("greedy_ids")
    if reference_ids is not None:
        for row in measured.values():
            if "greedy_ids" in row:
                row["first_difference"] = first_difference(row["greedy_ids"], reference_ids)
    f32 = measured.get("f32", {})
    check = (quality.recorded_check(runs, run, step, f32["held_back_loss"]) if "held_back_loss" in f32 else None)
    return {"windows": {**windows.shape(), "seed": windows.seed}, "variants": measured, "recorded_check": check}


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
