"""The saved Mistral adapter runs, read for the page and for export (lab-4gh.10, phase 4).

A run is made by the Mistral runner, `examples/standard_tools/mistral_lora/run.py train`,
which writes one folder: `report.json` (what was measured) and `step-<n>.safetensors` at
each of the recipe's saving steps, in the lab's own adapter format (float32 tensors named
`adapter.<PEFT's in-memory name>`, the manifest in the header). The lab reads the folders
under `<data>/remote-run/mistral-runs/<id>/`. It does not start the runner itself yet: the
page shows the commands, with this computer's paths, for a person to run (`commands`).

A run is listed only when its report says it finished, with the recipe the lab knows
(`runtime/mistral_lora/policy.json`) on the pinned files' revision. A step is exported
only when its file still has the size and SHA-256 the report recorded and its header names
the same recipe and step. Nothing here loads PyTorch, opens the model or connects out.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
import secrets
import shlex

from modellab.config import REPO_ROOT
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

from . import export, mistral_assets, peft_format

log = logging.getLogger(__name__)

ROOT = ("remote-run", "mistral-runs")
ID = re.compile(r"[0-9a-f]{32}")
# The probe command's folder is the run id with this suffix: never listed as a run, but
# Storage deletes it as one.
PROBE_SUFFIX = "-probe"
REPORT = "report.json"
MAX_REPORT_BYTES = 1024 * 1024
# A step file holds the adapter's 3,407,872 float32 numbers (13,631,488 bytes) and a header;
# this bound leaves room for the header and refuses anything far larger.
MAX_STEP_BYTES = 32 * 1024 * 1024
MAX_LISTED = 50
POLICY = json.loads((REPO_ROOT / "runtime" / "mistral_lora" / "policy.json").read_bytes())
RECIPE = POLICY["recipe"]
BASE_NAME = "Mistral 7B Instruct v0.2"
RUNNER = Path("examples") / "standard_tools" / "mistral_lora" / "run.py"
# The base's attention shapes, read from the pinned files' headers (`lab_adapters.MISTRAL_PATH`):
# 32 layers, inputs of 4,096, and outputs of 4,096 for `q_proj` and 1,024 for `v_proj`. A step
# is exported as a Mistral adapter only when its tensors are exactly these, at the recipe's rank:
# the export's own checks ask only that the shapes agree with each other.
SHAPES = dict(layers=32, inputs=4096, outputs={"q_proj": 4096, "v_proj": 1024})


def _root(data_dir) -> Folder:
    root = Folder.at(Path(data_dir).resolve())
    try:
        for name in ROOT:
            child = root.folder(name)
            root.close()
            root = child
        return root
    except BaseException:
        root.close()
        raise


def _read(folder: Folder, name: str, limit: int) -> bytes:
    with folder.open(name, "rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{name} is larger than {limit} bytes")
    return raw


def _report(folder: Folder, run_id: str) -> dict:
    raw = _read(folder, REPORT, MAX_REPORT_BYTES)
    try:
        report = json.loads(raw)
    except RecursionError:
        raise ValueError(f"run {run_id}'s report is nested too deep to read") from None
    if (not isinstance(report, dict) or report.get("mode") != "train" or report.get("finished") is not True
            or report.get("recipe_version") != RECIPE["version"]
            or (report.get("model") or {}).get("revision") != mistral_assets.REVISION):
        raise ValueError(f"run {run_id} is not a finished run of this recipe")
    # The list sorts on it: a start time that is not text is damage, and hides no other run.
    if not isinstance(report.get("started_at"), (str, type(None))):
        raise ValueError(f"run {run_id}'s start time is not text")
    return report


def _summary(run_id: str, report: dict, present: set[str]) -> dict:
    saves = [save for save in report.get("saves", []) if save.get("file") in present]
    updates = report.get("updates", [])
    return dict(id=run_id, started_at=report.get("started_at"), steps=[save["step"] for save in saves],
                device=report.get("device"), load_seconds=report.get("load_seconds"), seconds=report.get("seconds"),
                losses=[update.get("loss") for update in updates],
                update_seconds=[update.get("seconds") for update in updates],
                held_back_loss_before=report.get("held_back_loss_before"),
                held_back_loss_after=report.get("held_back_loss_after"), memory=report.get("memory"),
                machine=report.get("machine"))


def list_runs(data_dir) -> dict:
    """The finished runs, newest first, at most `MAX_LISTED`; a folder that cannot be read is
    counted, not listed, and hides no other."""
    found, unreadable = [], 0
    try:
        with _root(data_dir) as root:
            for name in root.names():
                if not ID.fullmatch(name):
                    continue
                try:
                    with root.folder(name) as folder:
                        found.append(_summary(name, _report(folder, name), set(folder.names())))
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    unreadable += 1
    except FileNotFoundError:
        pass
    found.sort(key=lambda run: run["started_at"] or "", reverse=True)
    return dict(runs=found[:MAX_LISTED], total=len(found), unreadable=unreadable)


def run_steps(data_dir) -> list[dict]:
    """The saved runs as the page's list of saved adapters (`saved.py`)."""
    return [dict(id=run["id"], steps=run["steps"]) for run in list_runs(data_dir)["runs"] if run["steps"]]


def _unknown(run_id: str, step) -> LabError:
    return LabError("remote_run_mistral_step_not_found", f"There is no saved step {step} of the Mistral run {run_id!r}.",
                    "Refresh the page to see the runs saved now. Nothing was read or written.", status=404)


def lab_adapter(state, run_id: str, step: int | None) -> export.LabAdapter:
    """One saved step as an `export.LabAdapter`, checked against its run's report and the recipe."""
    if not ID.fullmatch(run_id) or type(step) is not int:
        raise _unknown(run_id, step)
    try:
        with _root(state.data_dir) as root, root.folder(run_id) as folder:
            report = _report(folder, run_id)
            save = next(save for save in report["saves"] if save["step"] == step)
            raw = _read(folder, save["file"], MAX_STEP_BYTES)
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        raise _unknown(run_id, step) from None
    if len(raw) != save["bytes"] or hashlib.sha256(raw).hexdigest() != save["sha256"]:
        raise LabError("remote_run_mistral_step_changed", f"Step {step} of the Mistral run is not the file its run recorded.",
                       "Train again. Nothing was read or written.", status=409)
    try:
        tensors = export.read_lab_save(raw)
        _, metadata = peft_format.read_safetensors(raw)
        manifest = json.loads(metadata["manifest"])
    except (ValueError, KeyError, TypeError):
        raise LabError("remote_run_mistral_step_changed", f"Step {step} of the Mistral run cannot be read as an adapter.",
                       "Train again. Nothing was read or written.", status=409) from None
    if (manifest.get("kind") != "mistral_lora" or manifest.get("step") != step or manifest.get("adapter") != RECIPE["adapter"]
            or manifest.get("recipe_version") != RECIPE["version"]):
        raise LabError("remote_run_mistral_step_changed", f"Step {step}'s header does not name this recipe and step.",
                       "Train again. Nothing was read or written.", status=409)
    adapter = RECIPE["adapter"]
    if {name: tuple(shape) for name, (_, shape, _) in tensors.items()} != _expected_shapes(adapter):
        raise LabError("remote_run_mistral_step_changed", f"Step {step}'s tensors are not the shapes of the recipe's adapter "
                       "on Mistral 7B.", "Train again. Nothing was read or written.", status=409)
    return export.LabAdapter(
        source=dict(kind="mistral_lora", id=run_id, step=step, sha256=save["sha256"],
                    source_revision=manifest.get("source_revision")),
        base=BASE_NAME, base_repository=mistral_assets.REPOSITORY, rank=adapter["r"], alpha=adapter["lora_alpha"],
        dropout=adapter["lora_dropout"], target_modules=tuple(adapter["target_modules"]), tensors=tensors)


def _expected_shapes(adapter: dict) -> dict[str, tuple[int, int]]:
    rank, inputs = adapter["r"], SHAPES["inputs"]
    found = {}
    for layer in range(SHAPES["layers"]):
        for module in adapter["target_modules"]:
            stem = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            found[f"{stem}.lora_A.default.weight"] = (rank, inputs)
            found[f"{stem}.lora_B.default.weight"] = (SHAPES["outputs"][module], rank)
    return found


def commands(data_dir) -> dict:
    """The commands that probe and train with the downloaded files, with this computer's paths
    (strings only: nothing is run, and no path is checked). A fresh run id each time."""
    model = mistral_assets.folder_path(data_dir)
    out = Path(data_dir).resolve().joinpath(*ROOT, secrets.token_hex(16))
    start = f"cd {shlex.quote(str(REPO_ROOT / 'examples' / 'standard_tools'))} && PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -I"
    return dict(
        probe=f"{start} mistral_lora/run.py probe --model {shlex.quote(str(model))} --out {shlex.quote(str(out) + PROBE_SUFFIX)}",
        train=f"{start} mistral_lora/run.py train --model {shlex.quote(str(model))} --out {shlex.quote(str(out))}",
        runner=str(RUNNER), recipe=dict(version=RECIPE["version"], updates=RECIPE["updates"], save_steps=RECIPE["save_steps"],
                                        dtype=RECIPE["dtype"], device=RECIPE["device"], adapter=RECIPE["adapter"]))
