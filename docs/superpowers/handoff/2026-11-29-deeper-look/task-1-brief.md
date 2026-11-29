### Task 1: Break-it switches in the model and loop

**Files:** Modify `server/modellab/model/gpt.py`, `training/loop.py`, `kinds/gpt_kind.py`, `inspect/service.py`; create `server/modellab/model/edits.py`; tests in `server/tests/test_switches.py`, `test_edits.py`.

**Interfaces — produces:**
- `GPTConfig` gains `use_position: bool = True`, `use_causal_mask: bool = True`, `use_residual: bool = True`, `use_layer_norm: bool = True`, `use_mlp: bool = True`, `tie_weights: bool = True`. Run config gains the same keys (same defaults) plus `grad_clip` accepting `0` for "off" and `warmup_steps` `0` for "off" (already valid). A checkpoint without the keys loads with the defaults.
- `Edits` (in `model/edits.py`): built from an `Ablation`; `GPT.forward(..., edits: Edits | None = None)`. With `edits`, a named head's output (its slice of the per-head mixed values, before the output projection) or an MLP's output is replaced by zeros, or by its mean over positions. `Edits` and `cache` cannot be combined (`ValueError`).
- `GPTKind.settings()` lists the six switches as fields of a new type `"switch"` in a group `"Break it"`, each with `help` (what is removed), `look_for` (what the person should see) and `why`. `validate` accepts them. `parameter_count` accounts for `use_position`, `use_mlp`, `use_layer_norm`, `tie_weights`.
- `inspect` embeddings part returns `position: null` when `use_position` is false (already supported for adapters without a table).

- [ ] **Step 1: Failing tests**

```python
def test_defaults_change_nothing():            # same seed: logits with all-default switches equal a model built from the old config
def test_no_causal_mask_lets_early_positions_see_later_ones():   # change idx[:, 7] → logits[:, :7] change
def test_no_position_makes_output_order_blind(): # with a single block and no mask: permuting earlier tokens leaves the last logits unchanged (atol 1e-5)
def test_no_residual_no_layer_norm_no_mlp_untied_each_build_and_train_one_step(): ...   # finite loss, right parameter_count
def test_old_checkpoint_without_switch_keys_loads(): ...
def test_empty_edits_change_nothing():         # allclose to no edits
def test_zeroing_every_component_of_a_block_equals_skipping_it(): ...
def test_mean_edit_replaces_with_position_mean(): ...
def test_edits_with_cache_is_refused(): ...
def test_settings_list_switches_with_look_for_text(lab): ...
```

- [ ] **Step 2:** Run, fail, implement, pass; existing suite green; excerpt regions intact. Commit.

