"""Grow a model tree from one finished native fine-tune: every branch made and measured here.

A native fine-tune (`fine_tuning/native.py`) is a run whose step 0 holds its parent's
exact weights and whose `native_fine_tuning` record names that parent. So one run
already holds a base (step 0) and its full fine-tune (the last step), trained on a
dataset with its own held-back split. From those, this module makes:

1. the adapter (LoRA, `model/lora.py`): the base frozen, two thin matrices per adapted
   layer trained on the same batches, in the same order, with the same schedule;
2. the merge of that adapter into the base (W0 + B @ A), checked against the unmerged
   model on held-back text;
3. a second kind of merge: the average of two fine-tunes of the same base (the full
   fine-tune and the merged adapter model);
4. 8-bit and 4-bit copies of the merged model (`model/quantise.py`).

Every model is saved as a safetensors file (`files.py`) in a new folder
`model_tree/<tree id>/`, with `tree.json`: each node's parent, how it was made, its file
size, how many numbers it learned or changed, and its held-back loss, all measured
here. Nothing already saved is changed: the run, its data and its tokeniser are only read.
"""

import copy
import json
import os
import re
import shutil
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from modellab.errors import LabError
from modellab.fine_tuning import NATIVE_MARKER, native
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.model import lora, quantise
from modellab.model.gpt import GPT
from modellab.model_tree import files
from modellab.training.lesson import EVAL_BATCHES
from modellab.training.loop import EVAL_SEED_OFFSET, estimate_loss, get_batch, make_optimiser, training_step
from modellab.training.runs import RunStore
from modellab.training.schedule import lr_at

FOLDER = "model_tree"
RANKS = (1, 2, 4, 8)
DEFAULT_RANK = 4
# The same bounds the native fine-tune accepts for its own learning rate (native.py).
MIN_RATE, MAX_RATE = native.MIN_RATE, native.MAX_RATE
# A whole saved run file is read into memory: full checkpoints hold the weights and two
# optimiser averages, so three times the 32 MiB model limit, plus room for the rest.
MAX_CHECKPOINT_BYTES = 128 * 1024**2
# The merged model and the base-plus-adapter model compute the same sums in a different
# order, so their logits can differ by rounding only. Declared before measuring: a
# difference above this means the merge is wrong.
MERGE_TOLERANCE = 1e-4
# The layer whose change is drawn: the first block's attention output projection,
# a square (C, C) matrix. Wider models are drawn from its top-left corner.
SHOWN_LAYER = "blocks.0.attn.proj"
MAX_SHOWN = 96
ID_PATTERN = r"^[0-9a-f]{32}$"


class Stopped(Exception):
    """The person stopped the job; nothing was kept."""


def _refuse(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status=status)


def _child(data_dir: Path, run_id: str, confirm_private: bool):
    """The finished native fine-tune `run_id`, with its first and last saved steps."""
    store = RunStore(data_dir)
    try:
        run = store.get(run_id, measure=False, recover_placed=False)
    except LabError as error:
        raise _refuse("model_tree_run_unavailable", "That run is not in the lab.",
                      "Choose a finished fine-tuning run from the list.", 404) from error
    record = run.config.get(NATIVE_MARKER)
    if run.kind != "gpt" or not isinstance(record, dict):
        raise _refuse("model_tree_not_fine_tune", "This run is not a fine-tune of a saved lab GPT.",
                      "Fine-tune a saved GPT on Train, then grow its tree here.")
    if run.status != "finished":
        raise _refuse("model_tree_not_finished", "This fine-tune has not finished.",
                      "Wait for it to finish, or continue it from Runs.")
    if 0 not in run.checkpoints or not run.steps_available or run.steps_available[-1] == 0:
        raise _refuse("model_tree_saves_missing", "This fine-tune does not have its starting save and a later save.",
                      "Choose another finished fine-tune.")
    if run.config.get("trained_on", {}).get("dataset_private") is not False and not confirm_private:
        raise _refuse("private_training_data", "This fine-tune or its parent used private data.",
                      "Confirm that you want to use its private data to grow the tree.", 403)
    return store, run, record


def _state(model: GPT) -> dict[str, torch.Tensor]:
    """A detached copy of every weight, by name (the tied embedding appears under both names)."""
    return {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}


def _unique_arrays(model: GPT) -> dict[str, np.ndarray]:
    """Each learned tensor once (a tied table is saved once, as a file would hold it)."""
    return {name: parameter.detach().numpy().astype("<f4", copy=True) for name, parameter in model.named_parameters()}


def _like(model: GPT, state: dict[str, torch.Tensor]) -> GPT:
    """A new GPT of `model`'s shape holding `state`."""
    fresh = copy.deepcopy(model)
    fresh.load_state_dict(state)
    return fresh.eval()


def _changed(first: GPT, second: GPT) -> int:
    """How many of the model's numbers differ at all between two models of one shape."""
    second_parameters = dict(second.named_parameters())
    return sum(int((parameter != second_parameters[name]).sum()) for name, parameter in first.named_parameters())


def _quantised_model(model: GPT, bits: int) -> tuple[GPT, dict[str, np.ndarray], dict[str, quantise.Quantised]]:
    """A copy of `model` whose matrices went through `bits`-bit storage and back, and what the file stores."""
    stored: dict[str, np.ndarray] = {}
    kept: dict[str, quantise.Quantised] = {}
    state = {}
    for name, parameter in model.named_parameters():
        values = parameter.detach().numpy()
        if values.ndim == 2:
            # Matrices and embedding tables: the codes, and each row's scale and zero point.
            small = quantise.quantise(values, bits)
            kept[name] = small
            stored[f"{name}.codes"] = quantise.pack(small)
            stored[f"{name}.scale"] = small.scale
            stored[f"{name}.zero"] = small.zero
            state[name] = torch.from_numpy(quantise.dequantise(small))
        else:
            # Biases and layer-norm numbers are few; they stay 32-bit floats.
            stored[name] = values.astype("<f4", copy=True)
            state[name] = parameter.detach().clone()
    rebuilt = copy.deepcopy(model)
    with torch.no_grad():
        for name, parameter in rebuilt.named_parameters():
            parameter.copy_(state[name])
    return rebuilt.eval(), stored, kept


def _max_logit_difference(first, second, ids, batch_size: int, block_size: int, seed: int) -> tuple[float, int]:
    """The largest difference between two models' next-token scores on the held-back windows."""
    generator = torch.Generator().manual_seed(seed)
    largest, positions = 0.0, 0
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            inputs, _ = get_batch(ids, batch_size, block_size, generator)  # (B, T)
            difference = (first(inputs)[0] - second(inputs)[0]).abs().max().item()
            largest = max(largest, difference)
            positions += inputs.numel()
    return largest, positions


def _corner(matrix: torch.Tensor) -> list[list[float]]:
    rows, columns = min(matrix.shape[0], MAX_SHOWN), min(matrix.shape[1], MAX_SHOWN)
    return [[float(value) for value in row] for row in matrix[:rows, :columns].tolist()]


def _singular_values(matrix: torch.Tensor) -> list[float]:
    """The matrix's singular values, largest first: how many independent directions it has."""
    return [float(value) for value in torch.linalg.svdvals(matrix.double())]


def grow(data_dir: Path, body: dict, job) -> dict:
    """Make and measure every branch of the tree for one finished native fine-tune; return tree.json."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    def stage(name, done=0, total=0):
        job.check_stop()
        job.progress(name, done, total)

    stage("opening")
    store, run, record = _child(Path(data_dir), body["run_id"], body.get("confirm_private", False))
    config = run.config
    last = run.steps_available[-1]
    evidence = config["input_evidence"]
    base_adapter = load_verified_gpt(store, run, 0, expected_evidence=evidence, max_checkpoint_bytes=MAX_CHECKPOINT_BYTES)
    tuned_adapter = load_verified_gpt(store, run, last, expected_evidence=evidence,
                                      max_checkpoint_bytes=MAX_CHECKPOINT_BYTES)
    base, tuned = base_adapter.model.eval(), tuned_adapter.model.eval()
    steps, seed = config["steps"], config["seed"]
    # The run's own evaluations draw their windows from this seed (loop.evaluate).
    eval_seed = seed + EVAL_SEED_OFFSET
    batch_size, block_size = config["batch_size"], config["block_size"]
    rank = body.get("rank", DEFAULT_RANK)
    rate = body.get("learning_rate") or config["learning_rate"]
    if rank > min(base.config.n_embd, 3 * base.config.n_embd):
        raise _refuse("model_tree_rank", f"Rank {rank} is wider than this model's {base.config.n_embd}-wide layers.",
                      "Choose a smaller rank.", 422)

    inputs = native.open_recorded_inputs(Path(data_dir), config, job.stop.is_set)
    try:
        train_ids, val_ids = inputs.train_ids, inputs.val_ids

        def held_back(model):
            job.check_stop()
            # The same windows the run's own evaluations used (`estimate_loss` reseeds).
            loss = estimate_loss(model, val_ids, batch_size, block_size, eval_seed, "cpu")
            # `estimate_loss` leaves the model in training mode; every model here is
            # only measured or compared, so dropout stays off.
            model.eval()
            return loss

        stage("measuring")
        losses = {"base": held_back(base), "fine_tune": held_back(tuned)}

        # The adapter: the same batches in the same order as the fine-tune, the same
        # learning-rate schedule (no warm-up, cosine decay), the same clipping. Dropout
        # is off (evaluation mode) so the run is repeatable; the fine-tune had the
        # parent's dropout setting.
        adapted = copy.deepcopy(base)
        base_state = _state(base)
        adapters = lora.add_adapters(adapted, rank, seed)
        adapted.eval()
        optimiser = make_optimiser(torch.nn.ModuleList(adapters.values()), rate, config["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        clock = time.perf_counter()
        adapter_losses = []
        for step in range(1, steps + 1):
            if step % 10 == 1:
                stage("adapter", step - 1, steps)
            batch, targets = get_batch(train_ids, batch_size, block_size, generator)  # (B, T) each
            lr = lr_at(step, base_lr=rate, warmup_steps=0, total_steps=steps)
            loss, _ = training_step(adapted, optimiser, batch, targets, lr, config["grad_clip"])
            adapter_losses.append(loss)
        timings["adapter_training"] = time.perf_counter() - clock
        losses["adapter"] = held_back(adapted)

        stage("merging")
        merged = _like(base, lora.merge_adapters(base_state, adapters))
        losses["merged"] = held_back(merged)
        merge_difference, merge_positions = _max_logit_difference(merged, adapted, val_ids, batch_size, block_size, eval_seed)
        averaged = _like(base, lora.average_weights(_state(tuned), _state(merged)))
        losses["average"] = held_back(averaged)

        stage("quantising")
        quantised = {bits: _quantised_model(merged, bits) for bits in (8, 4)}
        for bits, (model, _, _) in quantised.items():
            losses[f"int{bits}"] = held_back(model)
    finally:
        inputs.close()

    stage("saving")
    tree_id = uuid.uuid4().hex
    root = Path(data_dir) / FOLDER
    root.mkdir(exist_ok=True)
    staging = root / f".growing-{tree_id}"
    staging.mkdir()
    try:
        metadata = {"made_by": "Model lab", "base_run": run.id}
        sizes = {
            "base": files.write(staging / "base.safetensors", _unique_arrays(base), {**metadata, "kind": "base"}),
            "fine_tune": files.write(staging / "fine-tune.safetensors", _unique_arrays(tuned),
                                     {**metadata, "kind": "finetune"}),
            "adapter": files.write(staging / "adapter.safetensors",
                                   {name: tensor.numpy() for name, tensor in lora.adapter_tensors(adapters).items()},
                                   {**metadata, "kind": "adapter", "rank": str(rank), "alpha": str(rank),
                                    "layers": ",".join(lora.ADAPTED_LAYERS)}),
            "merged": files.write(staging / "merged.safetensors", _unique_arrays(merged), {**metadata, "kind": "merge"}),
            "average": files.write(staging / "average.safetensors", _unique_arrays(averaged),
                                   {**metadata, "kind": "merge"}),
        }
        for bits, (_, stored, _) in quantised.items():
            sizes[f"int{bits}"] = files.write(staging / f"merged-int{bits}.safetensors", stored,
                                              {**metadata, "kind": "quantized", "bits": str(bits),
                                               "layout": "Model lab teaching layout: per-row affine codes"})
        job.check_stop()
        result = _record(tree_id, run, record, last, rank, rate, base, tuned, adapted, adapters, merged, averaged,
                         quantised, losses, sizes, merge_difference, merge_positions, adapter_losses, timings)
        result["seconds"] = time.perf_counter() - started
        raw = json.dumps(result, allow_nan=False).encode()
        with open(staging / "tree.json", "xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        job.check_stop()
        os.rename(staging, root / tree_id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return result


def _record(tree_id, run, record, last, rank, rate, base, tuned, adapted, adapters, merged, averaged, quantised,
            losses, sizes, merge_difference, merge_positions, adapter_losses, timings) -> dict:
    """tree.json: the nodes, each with its parent, how it was made and its measurements, and the evidence."""
    total = base.parameter_count()
    learned = lora.trainable_count(adapters)
    weight_bytes = 4 * total
    source = record["source"]
    files_needed = {
        "base": ["base.safetensors"], "fine_tune": ["fine-tune.safetensors"],
        "adapter": ["base.safetensors", "adapter.safetensors"], "merged": ["merged.safetensors"],
        "average": ["average.safetensors"], "int8": ["merged-int8.safetensors"], "int4": ["merged-int4.safetensors"],
    }
    nodes = [
        {"id": "base", "kind": "base", "parents": [], "label": "Base",
         "how": f"Run {source['run_id']} at step {source['step']}, copied unchanged as step 0 of fine-tune {run.id}.",
         "learned": 0, "changed": 0},
        {"id": "fine_tune", "kind": "finetune", "parents": ["base"], "label": "Full fine-tune",
         "how": f"Every weight trained for {run.config['steps']} updates on the new dataset (run {run.id}, step {last}).",
         "learned": total, "changed": _changed(base, tuned)},
        {"id": "adapter", "kind": "adapter", "parents": ["base"], "label": f"Adapter (LoRA, rank {rank})",
         "how": f"Base frozen; A and B learned for {len(adapters)} attention layers on the same "
                f"{run.config['steps']} batches, learning rate {format(Decimal(f'{rate:.3g}'), 'f')}.",
         "learned": learned, "changed": 0},
        {"id": "merged", "kind": "merge", "parents": ["base", "adapter"], "label": "Adapter merged into base",
         "how": "Each adapted weight replaced by W0 + B @ A; nothing trained.",
         "learned": 0, "changed": _changed(base, merged)},
        {"id": "average", "kind": "merge", "parents": ["fine_tune", "merged"], "label": "Average of two fine-tunes",
         "how": "Every number is the mean of the full fine-tune's and the merged adapter model's.",
         "learned": 0, "changed": _changed(base, averaged)},
    ]
    for bits, (model, _, _) in quantised.items():
        nodes.append({"id": f"int{bits}", "kind": "quantized", "parents": ["merged"], "label": f"{bits}-bit copy",
                      "how": f"The merged model's matrices stored as {bits}-bit whole numbers with a scale and zero "
                             "point per row; biases and layer-norm numbers kept as 32-bit floats.",
                      "learned": 0, "changed": _changed(merged, model)})
    for node in nodes:
        node.update(file_bytes=sizes[node["id"]], held_back_loss=losses[node["id"]], files=files_needed[node["id"]],
                    parameters=total)

    layer = f"{SHOWN_LAYER}.weight"
    base_weight = dict(base.named_parameters())[layer].detach()
    full_change = dict(tuned.named_parameters())[layer].detach() - base_weight  # (C, C)
    adapter = adapters[SHOWN_LAYER]
    adapter_change = adapter.delta().detach()  # (C, C)
    merged_row = dict(merged.named_parameters())[layer].detach()[0].numpy()  # (C,)
    rows = {}
    for bits, (_, _, kept) in quantised.items():
        small = kept[layer]
        rows[f"int{bits}"] = {
            "values": [float(v) for v in quantise.dequantise(small)[0]], "codes": [int(v) for v in small.codes[0]],
            "scale": float(small.scale[0]), "zero": int(small.zero[0]),
        }
    return {
        "version": 1, "id": tree_id, "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "fine_tune_run": run.id, "private": run.config.get("trained_on", {}).get("dataset_private") is not False,
        # The parent the native fine-tune recorded, copied unchanged: this tree extends that lineage.
        NATIVE_MARKER: {"source": {key: source[key] for key in ("run_id", "step", "revision", "format")}},
        "dataset": record.get("dataset", {}).get("name"),
        "architecture": {key: getattr(base.config, key) for key in ("n_layer", "n_head", "n_embd", "block_size",
                                                                     "vocab_size")},
        "weight_bytes": weight_bytes, "parameters": total,
        "recipe": {"steps": run.config["steps"], "batch_size": run.config["batch_size"], "seed": run.config["seed"],
                   "fine_tune_learning_rate": run.config["learning_rate"], "adapter_learning_rate": rate,
                   "rank": rank, "alpha": rank, "adapted_layers": list(lora.ADAPTED_LAYERS),
                   "evaluation_batches": EVAL_BATCHES},
        "nodes": nodes,
        "adapter_losses": adapter_losses,
        "merge_check": {"max_logit_difference": merge_difference, "tolerance": MERGE_TOLERANCE,
                        "positions": merge_positions, "within": merge_difference <= MERGE_TOLERANCE},
        "layer": {
            "name": layer, "shape": list(base_weight.shape), "shown": [min(s, MAX_SHOWN) for s in base_weight.shape],
            "a_shape": list(adapter.A.shape), "b_shape": list(adapter.B.shape),
            "full_change": _corner(full_change), "adapter_change": _corner(adapter_change),
            "full_singular_values": _singular_values(full_change),
            "adapter_singular_values": _singular_values(adapter_change),
        },
        "row": {"layer": layer, "row": 0, "original": [float(v) for v in merged_row], **rows},
        "timings": timings,
    }


def list_trees(data_dir: Path) -> list[dict]:
    """Every saved tree's summary, newest first."""
    root = Path(data_dir) / FOLDER
    trees = []
    if root.is_dir():
        for folder in root.iterdir():
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            try:
                tree = json.loads((folder / "tree.json").read_text())
                summary = ({key: tree[key] for key in ("id", "made_at", "fine_tune_run", "private", "dataset")}
                           | {"rank": tree["recipe"]["rank"]})
            except (OSError, ValueError, KeyError, TypeError):
                # A folder that is not a whole tree (damaged or hand-edited) is left out, not fatal to the list.
                continue
            trees.append(summary)
    return sorted(trees, key=lambda tree: tree["made_at"], reverse=True)


def read_tree(data_dir: Path, tree_id: str, confirm_private: bool) -> dict:
    """One saved tree; a private one only with the person's confirmation."""
    if not re.fullmatch(ID_PATTERN[1:-1], tree_id):
        raise _refuse("model_tree_not_found", "That tree is not saved.", "Grow it again.", 404)
    path = Path(data_dir) / FOLDER / tree_id / "tree.json"
    try:
        tree = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise _refuse("model_tree_not_found", "That tree is not saved.", "Grow it again.", 404) from error
    if tree.get("private") and not confirm_private:
        raise _refuse("private_training_data", "This tree was grown from private data.",
                      "Confirm that you want to open it.", 403)
    return tree
