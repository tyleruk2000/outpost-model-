### Task 9: Neurons

**Files:** Create `inspect/neurons.py`; modify `inspect/routes.py`, `app.py`; tests `test_neurons.py`.

**Interfaces — produces:**
- A background task (thread; work is torch on CPU, bounded) that scans a fixed, seeded sample of the training split (at most 2,000 windows) and keeps, per layer and neuron, the top 12 activations with their context (token ids of the window, the position) and the firing rate (fraction of positions with activation > 0). Stored at `runs/<id>/neurons/step_<N>.pt`; progress as `neurons.progress` events; one build at a time.
- `POST /api/runs/{id}/neurons/build {step}`; `GET /api/runs/{id}/neurons/status?step=` → `{"state": "none" | "building" | "ready", "done", "total"}`; `GET /api/runs/{id}/neurons?step=&layer=&neuron=` → `{"firing_rate", "examples": [{"tokens": [Token], "position", "activations": [float]}], "raises": [Candidate-like top 10], "lowers": [...]}` where raises/lowers are the neuron's output weights through the unembedding; `POST /api/runs/{id}/neurons/active {step, text | ids, position, layer}` → the 20 most active neurons at that position.
- Ability `neurons`. A model with `use_mlp` off has none (`ability_unavailable`).

- [ ] **Step 1: Failing tests:** build reaches `ready` and reports progress; each example's stored activation equals a fresh forward pass's; examples are sorted and distinct; `raises[0]`'s logit effect is the largest; asking before building is `neurons_not_built`; deleting the run removes the index; building twice is idempotent.
- [ ] **Step 2:** Run, fail, implement, pass; the test build uses a tiny run and under 200 windows. Commit.

