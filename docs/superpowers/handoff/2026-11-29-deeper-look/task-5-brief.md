### Task 5: The forward pass as a trace

**Files:** Create `inspect/trace.py`; modify `model/gpt.py` (line anchors only), `inspect/routes.py`, `source/excerpts.py`; tests `test_trace.py`.

**Interfaces — produces:**
- Line anchors in `gpt.py`: a trailing comment `# [step: <id>]` on the line that performs each operation. `excerpts.py` exposes `step_line(step_id) -> {"excerpt", "file", "line"}`.
- `trace(adapter, ids, position, head) -> list[TraceStep]`, computed by calling the model's own modules in order (not by re-implementing them), in the spec's order. For each block: `ln1, qkv, scores, mask, softmax, mix, proj, add_attn, ln2, mlp_up, gelu, mlp_down, add_mlp`; before: `tok_emb, pos_emb, add_emb`; after: `ln_f, unembed, softmax_out`. Steps for a part switched off in the config are omitted. Attention steps are for the chosen head. `Value.values` for vectors are the chosen position's (length C or D, or V truncated to the top 50 with `labels`); matrices are capped at 64 × 64 around the row in use, with `row` set; numbers rounded to 4 places. `note` is a sentence built from the numbers ("the largest score, 3.12, is against 'm' (token 24)").
- `POST /api/inspect/trace {run_id, step, text | ids, position, head}` → `{"tokens", "position", "steps": [TraceStep], "truncated"}`. Needs ability `walkthrough`.

- [ ] **Step 1: Failing tests:**

```python
def test_trace_final_output_equals_the_forward_pass():   # softmax_out values match /api/inspect odds.raw (1e-3)
def test_every_operation_is_a_step_and_every_anchor_resolves():   # the set of step ids equals the set of `# [step: …]` anchors in gpt.py; each line contains real code
def test_residual_adds_are_consistent():                 # add_attn.output == its inputs' sum (1e-4)
def test_attention_step_rows_sum_to_one_and_respect_the_mask(): ...
def test_switched_off_parts_are_omitted():               # model with use_mlp False has no mlp_* steps; use_position False has no pos_emb
def test_single_token_prompt_and_truncated_prompt(): ...
def test_kind_without_walkthrough_is_refused(): ...
```

- [ ] **Step 2:** Run, fail, implement, pass. Commit.

