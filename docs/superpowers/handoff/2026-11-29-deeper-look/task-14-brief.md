### Task 14: Train — switches, snapshots, disk, experiments, queue

**Files:** Modify `web/src/features/train/*`, `web/src/api/types.ts`, `web/src/content/explain.ts`; create `web/src/features/train/{Experiments,BreakIt}.tsx`; tests alongside.

**Behaviour:** The form renders the `"switch"` fields in a "Break it" group, each with its help, `look_for` and `why`; a model with any switch on is marked on the run page and list. The live estimate comes from `POST /api/kinds/{id}/estimate` (debounced; parameters, the device Auto will use, disk for checkpoints and snapshots). Snapshot interval field with an "about 20 across the run" button. Starting while a run is active says "This will queue behind run X" and queues. An **Experiments** tab lists the catalogue: the question, what to look for, the measured result if any, dataset and tokeniser pickers, and "Run both" (posts the experiment, opens its page). Explain topics: `break_it`, `experiments`, `snapshots`.

- [ ] **Step 1: Failing tests:** switches render with look-for text; the estimate request carries the current config and its disk figure shows; "about 20" sets `snapshot_interval = max(1, steps // 20)`; submitting while active shows the queue notice and posts; "Run both" posts `{catalogue_id, dataset_id, tokeniser_id}` and navigates; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; checked in the browser. Commit.

