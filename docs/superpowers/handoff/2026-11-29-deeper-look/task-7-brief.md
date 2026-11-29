### Task 7: Attribution and switching components off

**Files:** Create `inspect/attribution.py`; modify `inspect/service.py`, `inspect/routes.py`, `chat/routes.py`; tests `test_attribution.py`.

**Interfaces — produces:**
- `POST /api/inspect/attribution {run_id, step, text | ids, position, candidate: int | null}` → `{"candidate": Token, "logit", "contributions": [{"component": Component, "logit": float}], "bias": float, "approximation": "…"}`: each component's addition at `position`, scaled by the final layer norm's actual scale at that position (held fixed) and passed through the unembedding; contributions plus `bias` sum to `logit`.
- `/api/inspect` and `/api/generate` accept `ablation: Ablation | null`; the response of `/api/inspect` with `odds` and an ablation also carries `odds.baseline` (the raw odds without it).
- Ability `components` required.

- [ ] **Step 1: Failing tests:** contributions + bias equal the candidate's logit (1e-3); the top head by contribution, when zero-ablated, lowers the candidate's probability; ablating nothing gives identical odds; ablating every head and MLP of a block equals a model with that block removed; ablating everything still returns finite odds; `mean` and `zero` differ; generation with an ablation runs and differs from without; a model with `use_layer_norm` off still attributes (scale 1).
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

