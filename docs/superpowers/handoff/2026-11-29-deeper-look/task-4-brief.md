### Task 4: Abilities, component outputs and the public `lab` module

**Files:** Modify `kinds/base.py`, `gpt_kind.py`, `kinds/routes.py`; create `server/modellab/lab.py`; tests `test_abilities.py`, `test_lab.py`.

**Interfaces — produces:**
- `ModelKind.abilities: list[str]`; GPT: `["surprise", "components", "neurons", "timeline", "walkthrough", "one_step"]`. Exposed in `/api/kinds` and on `ArchInfo` as `abilities`.
- `ComponentAdapter(GeneratingAdapter, Protocol)`:
  - `components(ids) -> {"embed": Tensor (T, C), "heads": Tensor (L, H, T, C), "mlps": Tensor (L, T, C), "final_scale": Tensor (T, 1), "final_bias_logits": Tensor (V,)}`: each component's own addition to the residual stream (a head's is its mixed values passed through its slice of the output projection), such that `embed + heads.sum((0,1)) + mlps.sum(0)` equals the final residual stream (atol 1e-4) when residuals are on.
  - `forward(ids, want, ablation: Ablation | None = None)`; `generate(ids, ablation=None, **options)`.
  - `mlp_activations(ids) -> Tensor (L, T, 4C)` (after GELU).
  - `require_ability(adapter, name)` raises `LabError("ability_unavailable", …)`.
- `modellab.lab`: `open_lab(data_dir=None)`, `lab.runs()`, `lab.load(run_id, step=None) -> Loaded` with `.model` (the `GPT`), `.tokeniser`, `.adapter`, `.encode(text)`, `.decode(ids)`, `.forward(ids, capture=True) -> (logits, Capture)`, `.config`. Importing it starts no server.

- [ ] **Step 1: Failing tests:** components sum to the residual stream; `unembed`-ing the summed components equals the logits; a model with `use_mlp` off reports zero MLP contributions; `require_ability` refuses the test `DummyKind`; `lab.load` on a trained run reproduces `/api/inspect`'s top candidate; importing `modellab.lab` does not import `modellab.app`.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

