"""The GPT-2 tests' result must not depend on the machine's free disk space (lab-trd).

On 26 December 2026, with 4 to 7 GiB free on the owner's Mac, 67 GPT-2 tests failed with
"There is not enough space for the bounded descendant" and "Preparation disk safety bound"
and all passed with 12 GiB free: the product read the machine's real free space. The
tests now state it (conftest.py `stated_disk_free`). Here the machine's reading is
forced to 4 GiB free for a sample of those tests, which must still pass, and the test
of the product's own refusal must still see it refuse.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from conftest import MACHINE_DISK_FREE_ENV, STATED_DISK_FREE_BYTES, STATED_DISK_TOTAL_BYTES

TESTS = Path(__file__).resolve().parent
GIB = 1024**3

# One test for each place that refused on the nearly full machine, and the product's
# refusal when the space it reads really is too small.
SAMPLE = (
    # 'Preparation disk safety bound' (gpt2_prepare_jobs.py)
    "tests/test_gpt2_prepare_jobs.py::test_preparation_refuses_invalid_native_duration",
    # 'not enough space for the bounded descendant' (gpt2_training.py), in a fixture
    "tests/test_gpt2_failure_reasons.py::test_open_refusal_is_reported_as_not_started",
    # 'not enough free space for the checked segment' (gpt2_training.py)
    "tests/test_gpt2_attempt_storage.py::test_segment_overflow_refuses_before_native_constructor",
    # 'Preparation disk safety bound' from a module outside the test_gpt2_ pattern
    "tests/test_dataset_record_shape.py::test_a_pre_fleet_dataset_passes_gpt2_preparation_jobs",
    # The refusal itself: the run's work folder has 1 GiB free and the run says so.
    "tests/test_gpt2_failure_reasons.py::test_parent_free_space_refusal_carries_numbers",
)


def test_reading_under_the_test_folder_is_the_stated_figure(stated_disk_free, tmp_path):
    assert stated_disk_free == STATED_DISK_FREE_BYTES
    usage = shutil.disk_usage(tmp_path)
    assert (usage.total, usage.free) == (STATED_DISK_TOTAL_BYTES, STATED_DISK_FREE_BYTES)
    assert shutil.disk_usage(str(tmp_path)).free == STATED_DISK_FREE_BYTES


def test_reading_outside_the_test_folders_stays_the_machines(stated_disk_free):
    # `/` is never under pytest's temporary root, so it keeps the machine's own reading.
    machine = os.statvfs("/")
    assert shutil.disk_usage("/").total == machine.f_blocks * machine.f_frsize


def _nearly_full():
    return {**os.environ, MACHINE_DISK_FREE_ENV: str(4 * GIB)}


def test_the_forced_reading_reaches_the_products_own_refusal(tmp_path):
    """Without the stated figure, a nearly full machine stops a preparation: the check
    below can fail for the reason the ticket names."""
    probe = (
        "import sys\n"
        "sys.path.insert(0, 'tests')\n"
        "import conftest\n"
        "conftest.pytest_configure(type('Config', (), {})())\n"
        "from modellab.fine_tuning.gpt2_prepare_jobs import _staged_document\n"
        "try:\n"
        "    with _staged_document(sys.argv[1], 'operation', b'{}', None, lambda: None):\n"
        "        pass\n"
        "except ValueError as error:\n"
        "    print(error)\n"
    )
    result = subprocess.run([sys.executable, "-c", probe, str(tmp_path)], cwd=TESTS.parent, env=_nearly_full(),
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "Preparation disk safety bound"


def test_gpt2_tests_pass_with_the_machine_nearly_full(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0",
         "--basetemp", str(tmp_path / "inner"), *SAMPLE],
        cwd=TESTS.parent, env=_nearly_full(), capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    summary = result.stdout.strip().splitlines()[-1]
    assert "failed" not in summary and "error" not in summary and "skipped" not in summary, summary
