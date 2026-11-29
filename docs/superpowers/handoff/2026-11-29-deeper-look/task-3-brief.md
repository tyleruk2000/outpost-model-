### Task 3: Run queue and experiments

**Files:** Modify `training/worker.py`, `runs.py`, `routes.py`, `app.py`; create `training/experiments.py`; tests `test_queue.py`, `test_experiments.py`.

**Interfaces — produces:**
- `POST /api/runs` while a run is active now queues (status `queued`, position reported) instead of refusing; queue limit 10 (`queue_full`). The worker starts the next queued run when one ends, whatever its end state. `POST /api/runs/{id}/stop` on a queued run removes it from the queue (status `stopped`). The queue is the set of `queued` runs ordered by `created_at`, so it survives a restart; at start-up queued runs stay queued and the first starts.
- `RunInfo` gains `experiment: {"id", "name", "role": "baseline" | "variant"} | None`, `queue_position: int | None`.
- `experiments.CATALOGUE: list[Experiment]`: `{"id", "title", "question", "look_for", "why", "where": "<screen/panel to open>", "base": {...config overrides}, "variant": {...config overrides}, "measured": {...} | None}` covering the eight switches of the spec plus: learning rate too high; too low; one head against four; wide-shallow against narrow-deep; tiny context; character against byte-pair tokens; overfitting a tiny dataset. `measured` is filled by Task 13.
- `GET /api/experiments/catalogue`; `POST /api/experiments {catalogue_id, dataset_id, tokeniser_id, overrides?}` → creates both runs (tagged, queued in order) and returns `{"id", "runs": [RunInfo, RunInfo]}`; `GET /api/experiments` (those started), `GET /api/experiments/{id}`.
- `GET /api/runs/{id}/losses` → `{"steps": [{"step","loss"}], "evals": [{"step","train_loss","val_loss","sample"}], "tokens_per_step": int}` (light: no histograms), for comparison.

- [ ] **Step 1: Failing tests:** a second POST is queued and starts when the first finishes; three queued, stop the first active → the next starts; a queued run can be removed; the queue survives `create_app` being called again; the eleventh is `queue_full`; an experiment creates two tagged runs that both finish; the catalogue has an entry for every switch and each has non-empty `look_for` and `why`; `/losses` carries no histograms.
- [ ] **Step 2:** Run, fail, implement, pass. Update the one existing test that expected `run_in_progress` on a second POST. Commit.

