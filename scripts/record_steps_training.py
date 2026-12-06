"""Record the fixed result the Thinking lesson shows beside the person's own run.

Trains the three forms of `modellab/thinking/steps.py` (direct, steps, filler) for 4,000
updates each, seeds 0, 1 and 2, on the CPU, and writes
`server/modellab/thinking/steps_recorded.json` with the machine, versions and date.

    cd server && uv run python ../scripts/record_steps_training.py

Takes about fifteen minutes on an Apple Silicon Mac. Nothing is downloaded.
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))

import torch  # noqa: E402

from modellab.thinking import steps  # noqa: E402

STEPS, SEEDS = 4000, (0, 1, 2)


def main() -> None:
    arms = []
    for seed in SEEDS:
        for form in steps.FORMS:
            result = steps.train_arm(form, seed, STEPS)
            result["answers"] = result["answers"][:8]
            arms.append(result)
            final = result["final"]
            print(form, seed, f"{final['right']}/{final['checked']} right", f"{result['train_seconds']} s", flush=True)
    record = {
        "recorded_at": datetime.now(UTC).date().isoformat(),
        "machine": f"{platform.system()} {platform.release()}, {platform.machine()} ({platform.mac_ver()[0] or 'not macOS'})",
        "python": platform.python_version(), "torch": torch.__version__, "device": "cpu",
        "threads": torch.get_num_threads(),  # another thread count can give other numbers for the same seed
        "steps": STEPS, "seeds": list(SEEDS), "settings": steps.train_settings(), "arms": arms,
    }
    out = SERVER / "modellab" / "thinking" / "steps_recorded.json"
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
