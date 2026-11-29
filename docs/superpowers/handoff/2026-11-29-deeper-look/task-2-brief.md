### Task 2: Snapshots, disk use and deleting runs

**Files:** Modify `training/loop.py`, `runs.py`, `worker.py`, `routes.py`, `kinds/registry.py`, `kinds/gpt_kind.py`; tests `test_snapshots.py`, extend `test_runs_api.py`.

**Interfaces — produces:**
- Run config `snapshot_interval: int` (0 = none, default 0). A snapshot is `snapshots/step_<N>.pt` holding `{"model", "step", "config"}` only. The loop saves one at each multiple and never at a step that has a full checkpoint.
- `RunInfo` gains `snapshots: list[int]`, `disk_bytes: int`. `load_adapter` accepts any step in `checkpoints ∪ snapshots`. `RunInfo.steps_available` is their sorted union.
- `GPTKind.disk_estimate(config, vocab_size) -> {"checkpoint_bytes", "snapshot_bytes", "total_bytes"}`, included in a new `POST /api/kinds/{id}/estimate {config}` → `{"parameters", "device", "disk"}`.
- `DELETE /api/runs/{id}` (refused with `run_in_progress` for the active or a queued run; clears the adapter memory for it) and `DELETE /api/runs/{id}/snapshots`. Deleting removes the folder under the data directory and nothing else.
- Continue and One step need a full checkpoint: asking for a snapshot step is `LabError("needs_full_checkpoint")`.

- [ ] **Step 1: Failing tests:** snapshots saved at their interval and are under 40% of a full checkpoint's size; explore-style `load_adapter` works from a snapshot; continue from a snapshot step is refused; `disk_bytes` matches the folder; delete removes the folder and a later GET is 404; deleting the active run is 409; the estimate is within 10% of what a tiny run actually wrote.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

