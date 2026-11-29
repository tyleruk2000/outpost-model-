### Task 22: "Reproduce this" snippets

**Files:** Create `server/modellab/snippets/{__init__,templates,routes}.py`, `server/tests/test_snippets.py`; `web/src/components/ReproduceThis.tsx`; add it to every Explore panel, One step, and the run view's loss chart; tests.

**Interfaces — produces:** `GET /api/snippets` → names; `POST /api/snippets/{name} {run_id, step, ids | text, position?, layer?, head?, temperature?, top_k?, candidate?, ablation?, seed?}` → `{"code": str, "expects": str}`: a Python snippet of at most about 25 lines using only `modellab.lab`, `torch` and the model's own modules, with the values filled in, that prints the same number(s) the panel shows; `expects` says what it prints. Names: `tokens`, `embeddings`, `attention_row`, `logit_lens`, `odds`, `attribution`, `ablation`, `surprise`, `neuron`, `trace_step`, `one_step`, `loss_curve`. `ReproduceThis` shows the code with copy and "how to run this" (from the repository: `cd server && uv run python`, then paste).

- [ ] **Step 1: Failing tests:** for every name, the rendered snippet is executed in a subprocess against a trained test run and its printed value matches the corresponding API's (parsed, 1e-3); snippets import nothing outside `modellab.lab`, `torch`, `math`, `json`; an unknown name is 404; the web button requests with the panel's current inputs and copies the code.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

