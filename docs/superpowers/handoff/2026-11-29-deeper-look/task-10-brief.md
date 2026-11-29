### Task 10: Timeline data

**Files:** Create `inspect/timeline.py`; modify `inspect/routes.py`; tests `test_timeline.py`.

**Interfaces — produces:**
- `POST /api/runs/{id}/timeline/attention {text | ids, position, layer, head}` → `{"steps": [int], "rows": [[float]]}`: that head's attention row at every available step (checkpoints and snapshots; at most 60, evenly thinned beyond that).
- `GET /api/runs/{id}/timeline/vocab-map` → `{"steps": [int], "frames": [[{"id","x","y"}]], "tokens": [Token]}`: each step's PCA map rotated (orthogonal Procrustes, reflection allowed) to best match the previous frame.
- `POST /api/runs/{id}/timeline/surprise {text | ids}` → per-step per-token losses and mean.
- Ability `timeline`.

- [ ] **Step 1: Failing tests:** rows sum to 1 at every step; the aligned map's frame-to-frame movement is no larger than the unaligned one's (and strictly smaller when a frame was mirrored on purpose in the test); mean surprise falls from the first to the last snapshot of a trained run; a run with one checkpoint returns one frame; more than 60 steps are thinned to 60 including first and last.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

