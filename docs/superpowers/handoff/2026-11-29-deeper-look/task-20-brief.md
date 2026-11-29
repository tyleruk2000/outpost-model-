### Task 20: Runs — Timeline

**Files:** Create `web/src/features/runs/{Timeline,Scrubber}.tsx`; explain topic `timeline`; tests.

**Behaviour:** `/runs/:id/timeline`: a `Scrubber` over the run's available steps (slider, play/pause, speed, keyboard) driving four views that share it: one head's attention over a fixed prompt (layer and head pickers; the strip animates), the aligned vocabulary map (points move between frames; a note says frames are rotated to match), the surprise shading of a fixed passage with its mean loss, and the sample text at the nearest evaluation. A run with fewer than three steps available explains how to get more (the snapshot setting) with a link to Train pre-filled from this run.

- [ ] **Step 1: Failing tests:** the scrubber steps through the steps and play advances on a fake timer; each view shows the frame for the scrubbed step; changing head re-requests the attention timeline; fewer than three steps shows the explanation and link; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check on a run with 20 snapshots. Commit.

