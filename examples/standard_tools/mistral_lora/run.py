"""Probe or train the fixed Mistral adapter recipe on the pinned model files.

    python -I run.py probe --model <folder> --out <new folder>
    python -I run.py train --model <folder> --out <new folder>

`probe` loads the base, makes one update and reports its time and peak memory: the
design's first step of phase 4, which decides whether the run fits this machine. `train`
makes the recipe's updates, saves the adapter at the recipe's steps in the lab's own
format, and measures the held-back examples' loss before and after. Both write
`report.json` into `--out` and print one JSON line per stage. Nothing is downloaded and
nothing connects out: the Hugging Face libraries are told to stay offline before they
are imported.
"""
import argparse
import datetime
import os
from pathlib import Path
import platform
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mistral_lora.common import canonical, check_files, check_runtime, digest, event, policy, source_revision  # noqa: E402

DTYPES = {"bfloat16": "bfloat16", "float32": "float32"}


def _dtype(name):
    import torch
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def _machine() -> dict:
    import psutil
    import torch
    return dict(system=platform.system(), release=platform.release(), machine=platform.machine(),
                mac=platform.mac_ver()[0] or None, python=platform.python_version(), torch=torch.__version__,
                memory_bytes=psutil.virtual_memory().total, load_average=[round(x, 1) for x in os.getloadavg()])


def _write(out: Path, report: dict) -> None:
    temporary = out / ".report.json.part"
    temporary.write_bytes(canonical(report))
    os.replace(temporary, out / "report.json")


def execute(mode: str, model_dir: Path, out: Path, *, settings: dict, files: dict, examples: dict, device: str,
            check_weights: bool = True) -> dict:
    """The probe or the run, with every value it may vary on passed in (the CLI passes the policy's)."""
    import torch
    from transformers import AutoTokenizer

    from mistral_lora.recipe import Adapted, Watch, load_base, rows, shapes

    recipe, limits = settings["recipe"], settings["limits"]
    out.mkdir(parents=False, exist_ok=False)
    began = time.perf_counter()
    report = dict(version=1, mode=mode, started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                  recipe_version=recipe["version"], recipe_revision=digest(recipe), device=device, machine=_machine(),
                  model=dict(repository=settings["model"], revision=settings["revision"]))
    event("checking", files=len(files))
    checking = time.perf_counter()
    report["files_checked"] = check_files(model_dir, files, weights=check_weights)
    report["check_seconds"] = round(time.perf_counter() - checking, 1)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    train = rows(tokenizer, examples["train"], recipe["max_positions"])
    held = rows(tokenizer, examples["held_back"], recipe["max_positions"])
    report["examples"] = dict(train=len(train), held_back=len(held),
                              train_positions=[len(row["input_ids"]) for row in train],
                              held_back_positions=[len(row["input_ids"]) for row in held])
    with Watch(limits, mps=device == "mps") as watch:
        event("loading")
        base, load_seconds = load_base(model_dir, dtype=_dtype(recipe["dtype"]), device=device)
        report["load_seconds"] = round(load_seconds, 1)
        report["shapes"] = shapes(base)
        report["memory_after_load"] = watch.report()
        event("loaded", seconds=report["load_seconds"], **report["memory_after_load"])
        adapted = Adapted(base, recipe, device)
        report["adapter"] = adapted.inventory()
        updates = []
        if mode == "probe":
            updates.append(adapted.update(train[0]))
            event("update", **updates[-1])
        else:
            out_steps = []
            report["held_back_loss_before"] = adapted.loss(held)
            event("held_back", step=0, loss=report["held_back_loss_before"])
            for number in range(1, recipe["updates"] + 1):
                updates.append(adapted.update(train[(number - 1) % len(train)]))
                event("update", **updates[-1])
                if updates[-1]["seconds"] > limits["max_update_seconds"]:
                    raise SystemExit(f"update {number} took {updates[-1]['seconds']} s, over the limit of "
                                     f"{limits['max_update_seconds']} s")
                if number in recipe["save_steps"]:
                    manifest = dict(kind="mistral_lora", recipe_version=recipe["version"], recipe_revision=digest(recipe),
                                    source_revision=source_revision(), step=number, model=report["model"],
                                    adapter=recipe["adapter"], losses=[u["loss"] for u in updates])
                    out_steps.append(adapted.save(out / f"step-{number}.safetensors", manifest))
                    event("saved", **out_steps[-1])
            report["held_back_loss_after"] = adapted.loss(held)
            event("held_back", step=adapted.step, loss=report["held_back_loss_after"])
            report["saves"] = out_steps
        report["updates"] = updates
    report["memory"] = watch.report()
    report["seconds"] = round(time.perf_counter() - began, 1)
    report["finished"] = True
    _write(out, report)
    event("finished", seconds=report["seconds"], **report["memory"])
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("probe", "train"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    frozen = policy()
    check_runtime(frozen["runtime"])
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise SystemExit("PYTORCH_ENABLE_MPS_FALLBACK must be 0, so no operation leaves the GPU unnoticed")
    import torch
    device = frozen["recipe"]["device"]
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("PyTorch's MPS device is not available here")
    execute(arguments.mode, arguments.model, arguments.out, settings=frozen, files=frozen["asset_files"],
            examples=frozen["examples"], device=device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
