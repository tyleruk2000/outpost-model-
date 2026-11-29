### Task 13: Calibrate the experiments

**Files:** Create `scripts/calibrate_experiments.py`, `docs/experiments.md`, `server/tests/test_experiment_effects.py` (marked `slow`); modify `training/experiments.py`, `kinds/gpt_kind.py` (switch wording), `server/pyproject.toml` (register the `slow` marker, excluded by default).

- For every catalogue entry: run baseline and variant on the built-in sample text (and, where the effect needs more text, say so and use a documented synthetic text the script generates), at a size that trains in at most about two minutes each on a laptop CPU; choose the preset (size, steps, learning rate, depth) at which the stated effect appears in at least 3 of 3 seeds; record the numbers (final losses, the step of any spike, gradient norms by layer where relevant).
- Write what was observed into each entry's `measured` and reword `look_for` / `why` and the switch fields' `look_for` to match what actually happens. An effect that cannot be shown reliably is reworded to what does happen, or the entry is dropped; the report lists each such case and why.
- `docs/experiments.md`: one section per experiment with the settings, the measured numbers, a sentence on what they show, and how to rerun (`uv run python scripts/calibrate_experiments.py --only <id>`).
- The slow test asserts each kept effect in its calibrated form (for example `variant.val_loss > baseline.val_loss * 1.1`), one seed.

- [ ] **Step 1:** Write the script and the slow test first; run the calibration; record results.
- [ ] **Step 2:** Update catalogue and wording; `uv run pytest -m slow tests/test_experiment_effects.py` passes; default suite unchanged in time. Commit. The report must state, per experiment: kept as specified / reworded (old → new) / dropped (why).

