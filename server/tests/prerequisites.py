"""Skip markers for tests that need something only some machines have.

A test that needs one of these is skipped, with the reason, where it is missing, and
runs in full where it is present. Use the markers rather than repeating the checks:

    from prerequisites import needs_optional_runtime

    @needs_optional_runtime
    def test_...():

Prefer a stand-in over a skip when the test never uses the real thing (as
`test_gpt2_constructor_custody.configure_harmless_supervisor` does for the platform).
"""

import functools
import os
import platform
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# The optional standard-tools environment, at the path the chat-tuning workers read it
# from (`ROOT/'examples/standard_tools/.venv/bin/python'` in `modellab/tuning/`).
OPTIONAL_RUNTIME = REPO_ROOT / "examples" / "standard_tools" / ".venv" / "bin" / "python"

needs_optional_runtime = pytest.mark.skipif(
    not OPTIONAL_RUNTIME.is_file(),
    reason="needs the optional standard-tools runtime (examples/standard_tools/.venv); "
    "install it with: cd examples/standard_tools && uv sync --locked",
)

# The one machine the native chat-tuning device probe was measured on, as
# `modellab/tuning/chat_device_probe.py` (DeviceProbe, platform_fingerprint) requires it.
MEASURED_MAC = ("Darwin", "arm64", "15.6.1")

def _quantised_engine() -> str | None:
    from modellab.edge import variants
    return variants.engine()


# PyTorch's dynamic 8-bit layers need a quantised engine; which engines a build offers
# depends on the platform (the owner's Mac offers qnnpack; a Linux build was not checked).
needs_quantised_engine = pytest.mark.skipif(
    _quantised_engine() is None,
    reason="needs a PyTorch build with a quantised engine for 8-bit matrix products (none is offered here)",
)

def _mps() -> bool:
    import torch
    return torch.backends.mps.is_available()


# Apple's GPU through PyTorch: present on Apple silicon Macs only.
needs_mps = pytest.mark.skipif(not _mps(), reason="needs PyTorch's MPS device (Apple silicon); none is offered here")

needs_measured_mac = pytest.mark.skipif(
    (platform.system(), platform.machine(), platform.mac_ver()[0]) != MEASURED_MAC,
    reason="needs the measured Mac the device probe accepts (macOS 15.6.1 on Apple silicon)",
)


def _local_ollama_model(model: str) -> str | None:
    """Why the local Ollama cannot serve `model`, or None when it can. Loopback only."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as reply:
            names = {entry.get("name") for entry in json.load(reply).get("models", [])}
    except (OSError, ValueError):
        return "needs a running local Ollama at http://127.0.0.1:11434 (start it with: ollama serve)"
    if model not in names:
        return f"needs the local Ollama model {model} (installed: {', '.join(sorted(map(str, names))) or 'none'})"
    return None


# For an opt-in test that needs another local model (the distillation lesson's teacher, qwen3:1.7b).
local_ollama_model_reason = _local_ollama_model


# A test that makes the real local Ollama generate is opt-in: the suite is otherwise CPU
# only with no network, and collecting it contacts nothing. Only when the variable is 1
# does the test, as it starts, ask the local Ollama whether the model is installed.
REAL_OLLAMA_VARIABLE = "MODELLAB_TEST_REAL_OLLAMA"


def needs_local_ollama_qwen3(test):
    """Skip unless MODELLAB_TEST_REAL_OLLAMA=1; then skip, with the reason, if the local
    Ollama lacks the model the thinking lesson was checked with (`modellab/thinking/template.py`)."""
    @functools.wraps(test)
    def opted_in(*args, **kwargs):
        reason = _local_ollama_model("qwen3:0.6b")
        if reason is not None:
            pytest.skip(reason)
        return test(*args, **kwargs)

    return pytest.mark.skipif(
        os.environ.get(REAL_OLLAMA_VARIABLE) != "1",
        reason="real Ollama test; opt in with MODELLAB_TEST_REAL_OLLAMA=1",
    )(opted_in)


# The macOS Seatbelt wrapper every guarded native child runs under. Tests that start
# a real sandboxed child (with harmless code) need it and the optional runtime.
SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")

needs_macos_sandbox = pytest.mark.skipif(
    platform.system() != "Darwin" or not SANDBOX_EXEC.is_file() or not OPTIONAL_RUNTIME.is_file(),
    reason="needs macOS sandbox-exec and the optional standard-tools runtime "
    "(examples/standard_tools/.venv) to start a real sandboxed child",
)

# macOS's disk image tool, used to make a small disposable volume that a test can fill
# (a real "no space left" without touching any real drive).
HDIUTIL = Path("/usr/bin/hdiutil")

needs_hdiutil = pytest.mark.skipif(
    platform.system() != "Darwin" or not HDIUTIL.is_file(),
    reason="needs macOS hdiutil to make a small disposable disk image that can be filled",
)

# An already verified local copy of the approved Qwen3-0.6B tokeniser files, named by
# the same variable the chat-tuning example tests read. Tests open it read-only.
QWEN_BUNDLE_VARIABLE = "MODELLAB_TEST_QWEN_BUNDLE"

needs_qwen_tokeniser = pytest.mark.skipif(
    not __import__("os").environ.get(QWEN_BUNDLE_VARIABLE),
    reason="needs MODELLAB_TEST_QWEN_BUNDLE naming a verified local Qwen3-0.6B bundle "
    "(its tokeniser files are read, never changed)",
)

# The Hub lesson's optional environment, where the lab looks for it by default
# (`hub_lesson/catalogue.DEFAULT_PYTHON`). Not the standard-tools one.
HUB_MODELS_RUNTIME = REPO_ROOT / "examples" / "hub_models" / ".venv" / "bin" / "python"

needs_macos_sandbox_and_hub_runtime = pytest.mark.skipif(
    platform.system() != "Darwin" or not SANDBOX_EXEC.is_file() or not HUB_MODELS_RUNTIME.is_file(),
    reason="needs macOS sandbox-exec and the Hub lesson's optional environment (examples/hub_models/.venv) "
    "to start a real sandboxed child; install it with: cd examples/hub_models && uv sync --locked --python 3.13",
)

# The real CLIPSeg folder, as the lab downloaded and checked it (the examples suite reads
# the same variable). Tests only read it.
CLIPSEG_DIR_VARIABLE = "MODELLAB_TEST_CLIPSEG_DIR"

needs_clipseg_files = pytest.mark.skipif(
    not os.environ.get(CLIPSEG_DIR_VARIABLE),
    reason="needs MODELLAB_TEST_CLIPSEG_DIR naming the lab's checked CLIPSeg folder "
    "(hub-models/clipseg-rd64-refined-999e0328 in a data folder; its files are only read)",
)

QWEN_TRAIN_VARIABLE = "MODELLAB_TEST_QWEN_TRAIN"

needs_qwen_training = pytest.mark.skipif(
    __import__("os").environ.get(QWEN_TRAIN_VARIABLE) != "1",
    reason="needs MODELLAB_TEST_QWEN_TRAIN=1 and a verified local Qwen3-0.6B bundle: it trains the "
    "real model on the CPU for several minutes (the bundle is only read)",
)

# Re-measuring a training run's peak memory trains a real GPT for a few steps in a fresh
# process (`training_peak_memory.py`), which takes about 2.5 GB and a few seconds; on a
# Mac with MPS it measures the MPS run too.
MEASURE_MEMORY_VARIABLE = "MODELLAB_TEST_MEASURE_MEMORY"

needs_memory_measurement = pytest.mark.skipif(
    os.environ.get(MEASURE_MEMORY_VARIABLE) != "1",
    reason="needs MODELLAB_TEST_MEASURE_MEMORY=1: it trains a real GPT for a few steps in a fresh "
    "process to measure its peak memory (about 2.5 GB)",
)

# Reading a saved GPT's weights straight from their step file (lab-xtv). The mechanism's
# tests run everywhere, with the platform and disk rules turned on where a test is about the
# mechanism; `MODELLAB_MAPPED_WEIGHTS=0` for a run turns them all off (the lab then reads every
# step into memory, as before), so a run can show the rest of the suite does not depend on them.
MAPPED_WEIGHTS_OFF = os.environ.get("MODELLAB_MAPPED_WEIGHTS") == "0"
needs_mapped_weights = pytest.mark.skipif(
    MAPPED_WEIGHTS_OFF, reason="MODELLAB_MAPPED_WEIGHTS=0 turns reading weights from their file off for this run")
needs_macos_mapping = pytest.mark.skipif(
    platform.system() != "Darwin" or MAPPED_WEIGHTS_OFF,
    reason="needs macOS's private-mapping behaviour (the lab maps weights only on macOS), "
    "with MODELLAB_MAPPED_WEIGHTS not 0")
