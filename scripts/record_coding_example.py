"""Run the Coding laboratory's bundled program once and record what it printed.

The Coding laboratory's runner is off unless the lab is started with
`MODELLAB_CODING_RUNNER=1` and Docker, so most people never see the program's output.
This script runs `examples/coding-laboratory/tiny_model.py` with the server's own Python,
on the CPU, outside the runner, and writes what it printed to
`examples/coding-laboratory/tiny_model.output.json`, with the date, the command, the
Python and PyTorch versions, the platform and a SHA-256 of the program. The screen shows
that record, labelled as such, and a test fails when the program changes without a new
recording.

Run it from the server folder, so it uses the server's environment:

    cd server
    uv run python ../scripts/record_coding_example.py

The program fixes its random seed and uses one thread, so a rerun with the same PyTorch
on the same machine prints the same numbers. Another PyTorch version or machine may
differ in the last digits.
"""

import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "examples" / "coding-laboratory" / "tiny_model.py"
RECORD = PROGRAM.with_name("tiny_model.output.json")
COMMAND = "cd server && uv run python ../scripts/record_coding_example.py"


def main() -> None:
    import torch

    source = PROGRAM.read_bytes()
    finished = subprocess.run([sys.executable, str(PROGRAM)], cwd=PROGRAM.parent, capture_output=True,
                              text=True, timeout=120, check=False)
    if finished.returncode != 0:
        sys.exit(f"The program failed with exit code {finished.returncode}:\n{finished.stderr}")
    record = {
        "program": "examples/coding-laboratory/tiny_model.py",
        "program_sha256": hashlib.sha256(source).hexdigest(),
        "recorded_on": datetime.date.today().isoformat(),
        "command": COMMAND,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "device": "cpu",
        "stdout": finished.stdout,
    }
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {RECORD.relative_to(ROOT)}:\n{finished.stdout}", end="")


if __name__ == "__main__":
    main()
