### Task 17: Runs — One step

**Files:** Create `web/src/features/runs/{OneStep,UpdateArithmetic}.tsx`; modify the run view and checkpoint list (an "Open one step" link per full checkpoint and "from fresh weights"); explain topics `one_step_batch`, `one_step_backward`, `one_step_update`; tests.

**Behaviour:** `/runs/:id/one-step?step=N&seed=S`: five stages down the page as in the spec — the batch (inputs above targets, shifted by one, as `TokenStrip`s); forward (loss, and per-position loss shaded over the text); backward (gradient norm per layer as bars ordered output → embeddings, total against the clipping threshold); the optimiser (a weight picker: "largest gradient" or a parameter name and index; `UpdateArithmetic` renders the reported arithmetic line by line with each number labelled); after (loss before and after, the fall). "Step again" increases `steps` by one and shows the history as a small chart; "New batch" changes the seed. Excerpts: `get_batch`, `training_step`, `lr_schedule`, and the optimiser's.

- [ ] **Step 1: Failing tests:** the request carries step, seed, steps and weight; "Step again" requests `steps + 1` and the history chart gains a point; choosing a weight re-requests; the arithmetic shows the reported numbers; a snapshot-only run explains it needs a full checkpoint; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

