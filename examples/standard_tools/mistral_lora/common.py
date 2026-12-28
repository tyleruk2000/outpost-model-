"""The fixed policy of the Mistral runner, and the checks on its model files and runtime.

`runtime/mistral_lora/policy.json` holds everything the runner may vary on: the pinned
model files (name, size, SHA-256), the recipe, the memory limits and the authored
examples. It is source-locked with this folder (`runtime/mistral_lora/source-hashes.json`).
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[3]
POLICY_PATH = ROOT / "runtime" / "mistral_lora" / "policy.json"
WEIGHT_SUFFIX = ".safetensors"
BLOCK = 8 * 1024 * 1024


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def policy() -> dict:
    return json.loads(POLICY_PATH.read_bytes())


def source_revision() -> str:
    """The lock's identity, as `scripts/relock.py` works it out."""
    return digest(json.loads((POLICY_PATH.parent / "source-hashes.json").read_bytes()))


def event(stage: str, **details) -> None:
    """One line of progress, as JSON, on standard output."""
    print(json.dumps({"stage": stage, **details}, allow_nan=False), flush=True)


def check_files(folder: Path, files: dict, *, weights: bool = True, on_block=lambda: None) -> dict:
    """Refuse a model folder whose pinned files are missing, are not plain files, or differ in
    size or SHA-256 from `files` (name -> {bytes, sha256}). With `weights` False the
    `.safetensors` shards are only checked for size, which is how a quick check reads them.
    A file in the folder that `files` does not name is refused too, so nothing else is loaded."""
    present = {entry.name for entry in folder.iterdir()}
    if present != set(files):
        missing, extra = sorted(set(files) - present), sorted(present - set(files))
        raise ValueError(f"model folder differs from the pinned list: missing {missing[:3]}, not pinned {extra[:3]}")
    checked = {}
    for name, item in sorted(files.items()):
        descriptor = os.open(folder / name, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            found = os.fstat(stream.fileno())
            if not stat.S_ISREG(found.st_mode) or found.st_size != item["bytes"]:
                raise ValueError(f"{name}: not a plain file of {item['bytes']} bytes")
            if weights or not name.endswith(WEIGHT_SUFFIX):
                sha = hashlib.sha256()
                while block := stream.read(BLOCK):
                    sha.update(block)
                    on_block()
                if sha.hexdigest() != item["sha256"]:
                    raise ValueError(f"{name}: SHA-256 differs from the pinned one")
                checked[name] = "sha256"
            else:
                checked[name] = "size"
    return checked


def check_runtime(runtime: dict) -> None:
    observed = {name: importlib.metadata.version(name) for name in runtime if name != "python"}
    observed["python"] = f"{sys.version_info.major}.{sys.version_info.minor}"
    if observed != runtime:
        raise ValueError(f"runtime differs from the policy: {observed}")
