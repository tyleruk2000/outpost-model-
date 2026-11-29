"""Every guided experiment's measured effect still happens (slow: real training).

Each kept catalogue entry records, in `measured["check"]`, the difference between its
two runs that was seen on all three seeds when the experiments were calibrated
(`scripts/calibrate_experiments.py`, numbers in `docs/experiments.md`), with a margin
chosen so that one seed passes reliably. This trains both runs of every entry with the
lab's own loop on the built-in sample, seed 0, and asserts that check. If it fails
after a change to the model or the loop, the wording the learner reads may no longer
be true: run the calibration again and rewrite it.

Excluded from the default suite; run with `uv run pytest -m slow tests/test_experiment_effects.py`.
"""

import sys
import tempfile
from pathlib import Path

import pytest

from modellab.kinds import registry
from modellab.training import experiments

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import calibrate_experiments as calibration  # noqa: E402

pytestmark = pytest.mark.slow

SEED = 0
KEPT = [entry for entry in experiments.CATALOGUE if (entry["measured"] or {}).get("check") is not None]


@pytest.fixture(scope="module")
def trained():
    """Train a run's settings once, however many experiments share them."""
    registry.register_builtin()
    calibration.apply_torch_threads(calibration.torch_threads())
    data = calibration.Data()
    done: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as workdir:

        def train(config: dict) -> dict:
            key = calibration.run_key(config)
            if key not in done:
                done[key] = calibration.train(config, data, Path(workdir))
            return done[key]

        yield train


def test_every_entry_has_a_check():
    # An entry whose effect did not hold in every seed would have a check of None and
    # wording that says so; at present every entry has one.
    assert [entry["id"] for entry in KEPT] == [entry["id"] for entry in experiments.CATALOGUE]


@pytest.mark.parametrize("entry", KEPT, ids=[entry["id"] for entry in KEPT])
def test_the_measured_effect_holds(entry, trained):
    base_config, variant_config = calibration.configs_for(entry, SEED)
    baseline, variant = trained(base_config), trained(variant_config)
    check = entry["measured"]["check"]
    checks = check if isinstance(check, list) else [check]
    seen = {c["metric"]: [calibration.metric(run, c["metric"]) for run in (baseline, variant)] for c in checks}
    assert calibration.check_holds(check, baseline, variant), (check, "baseline, variant:", seen)
