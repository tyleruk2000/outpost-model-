### Task 6: One training step, taken apart

**Files:** Create `training/one_step.py`; modify `training/loop.py` (only if a helper must be exposed), `training/routes.py`; tests `test_one_step.py`.

**Interfaces — produces:**
- `POST /api/runs/{id}/one-step {step: int | null, seed: int, steps: int (1–20), weight: "largest" | {"parameter": str, "index": list[int]}}`; `step: null` means fresh weights from the run's config and seed. Stateless: it rebuilds the model and optimiser from the checkpoint, takes `steps` steps on batches seeded `seed, seed+1, …` in memory, and reports the last one in full:
  - `batch`: up to 4 windows as `{"inputs": [Token], "targets": [Token]}`;
  - `forward`: `{"loss", "per_position": [[float]]}` for those windows;
  - `backward`: `[{"name", "grad_norm"}]` ordered from the output back to the embeddings, `total_norm`, `clip_at`, `clipped: bool`;
  - `update`: for the chosen weight `{"parameter", "index", "value", "grad", "grad_after_clip", "m", "v", "m_hat", "v_hat", "lr", "weight_decay", "decayed": bool, "step_size", "new_value"}` and `arithmetic`: the AdamW update written out as strings with the numbers in;
  - `after`: `{"loss_before", "loss_after"}` on the same batch;
  - `history`: `[{"loss_before", "loss_after"}]` for every step taken.
- Nothing is written to the run. Needs ability `one_step` and a full checkpoint.

- [ ] **Step 1: Failing tests:** one sandbox step from checkpoint N on the batch the loop would draw equals the real loop's step N+1 (loss and the chosen weight's new value, 1e-6); `new_value` equals `value − step_size − decay term` recomputed in the test from the reported numbers; `loss_after < loss_before` for a fresh model at a sane learning rate; `steps: 3` returns three history rows and is deterministic; the run's files are untouched (mtimes); a snapshot step is `needs_full_checkpoint`; 1-D parameters report `decayed: false`.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

