### Task 15: Runs — compare, experiment page, delete, disk, queue

**Files:** Create `web/src/features/runs/{CompareRuns,ExperimentPage,DeleteRun}.tsx`, `compare.ts`; modify the runs list, run view and routes; tests.

**Behaviour:** The runs list shows queue position, experiment tag, switches-on marker, disk used, and checkboxes with "Compare selected" → `/runs/compare?ids=a,b,c`. Compare: one `LineChart` of training and validation loss for every run (x by step or by tokens seen), a table of only the settings that differ (`settingsDiff(runs) -> rows`, pure, in `compare.ts`), final losses, and samples at the nearest matching evaluation steps side by side. Experiment page (`/experiments/:id`): the question, what to look for, why, the two runs' status, then the compare view for them and a link to the panel named in `where`. Delete run and delete snapshots with a confirmation naming what is removed and how much disk; refused states shown. Uses `/losses`, never `/metrics`, for comparison.

- [ ] **Step 1: Failing tests:** `settingsDiff` returns only differing keys and is empty for identical configs; the chart gets one training and one validation series per run; x-by-tokens multiplies steps by `tokens_per_step`; delete asks, calls DELETE and leaves the page; a 409 on delete is shown; the experiment page shows both runs and the look-for text; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

