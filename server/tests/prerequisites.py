"""Skip markers for tests that need something only some machines have.

A test that needs one of these is skipped, with the reason, where it is missing, and
runs in full where it is present. Use the markers rather than repeating the checks:

    from prerequisites import needs_optional_runtime

    @needs_optional_runtime
    def test_...():

Prefer a stand-in over a skip when the test never uses the real thing (as
`test_gpt2_constructor_custody.configure_harmless_supervisor` does for the platform).
"""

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


# The model the thinking lesson was checked with (`modellab/thinking/template.py`).
_OLLAMA_REASON = _local_ollama_model("qwen3:0.6b")
needs_local_ollama_qwen3 = pytest.mark.skipif(_OLLAMA_REASON is not None, reason=_OLLAMA_REASON or "")

# The macOS Seatbelt wrapper every guarded native child runs under. Tests that start
# a real sandboxed child (with harmless code) need it and the optional runtime.
SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")

needs_macos_sandbox = pytest.mark.skipif(
    platform.system() != "Darwin" or not SANDBOX_EXEC.is_file() or not OPTIONAL_RUNTIME.is_file(),
    reason="needs macOS sandbox-exec and the optional standard-tools runtime "
    "(examples/standard_tools/.venv) to start a real sandboxed child",
)

# An already verified local copy of the approved Qwen3-0.6B tokeniser files, named by
# the same variable the chat-tuning example tests read. Tests open it read-only.
QWEN_BUNDLE_VARIABLE = "MODELLAB_TEST_QWEN_BUNDLE"

needs_qwen_tokeniser = pytest.mark.skipif(
    not __import__("os").environ.get(QWEN_BUNDLE_VARIABLE),
    reason="needs MODELLAB_TEST_QWEN_BUNDLE naming a verified local Qwen3-0.6B bundle "
    "(its tokeniser files are read, never changed)",
)
