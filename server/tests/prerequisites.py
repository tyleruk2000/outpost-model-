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
