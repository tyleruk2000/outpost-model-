# Task 5 report: the forward pass as a trace

Commit: c82973b "The forward pass as a trace, for the Walkthrough" (base 7c669f8).

## What I implemented

- `server/modellab/inspect/trace.py` (new):
  - `trace(adapter, ids, position, head) -> list[TraceStep]`. It follows `GPT.forward` by calling the model's own modules and parameters: `model.tok_emb`, `model.pos_emb`, `model.dropout`, `block.ln_1`, `attn.qkv`, `attn.attn_dropout`, `attn.proj`, `block.dropout`, `block.ln_2`, `block.mlp.fc`, `block.mlp.proj`, `model.ln_f`, `model.head`. It repeats only the lines of arithmetic that `forward` writes out itself: the head split/view, the scores, the mask, the softmax, `F.gelu`, the weighted sum and the adds. `forward` is unchanged.
  - The model's config decides which steps exist (`use_position`, `use_causal_mask`, `use_layer_norm`, `use_mlp`, `use_residual`, `tie_weights`). Without residual connections the adds become `replace_attn` / `replace_mlp`, anchored to the same lines. With tying off, the unembed note says the output matrix is separate.
  - `Value`/`TraceStep` TypedDicts follow the plan's shared shapes:
    - `shape` is always the shape of the whole value.
    - Vectors are the chosen token's (C, D, T or 4C long). The unembed scores and softmax probabilities are the top 50, in the odds panel's order (`sampling.candidates`), with the token texts in `labels`.
    - Matrices keep at most 64 × 64 around the row in use; `row` is the index among the rows kept, and `labels` names the rows kept.
    - Numbers are rounded to 4 places. A score masked to −inf is `null`, because JSON has no minus infinity.
  - Value contents step by step:
    - `qkv`: output is a (3, D) matrix labelled `query`/`key`/`value` for the chosen head. This is because `TraceStep` has a single `output`; the same vectors appear by name as inputs of later steps (`query` and `keys` in `scores`).
    - `mix`: inputs are the attention row and the values matrix of the attended tokens (shape [attended, D], capped, `row` = the chosen token).
    - `mlp_up` / `gelu`: notes count the entries above 0.
    - Every step has a `formula` in the code's names and a `note` built from the rounded numbers. The largest-score, largest-weight and GELU-count claims are checked by a test.
  - `walkthrough(data_dir, run_id, step, text, ids, position, head)`: loads the adapter on the CPU and calls `require_ability(adapter, "walkthrough")`. It resolves the prompt with the shared helper (text or ids, cut to the context, `truncated`), validates `position` (`bad_position`) and `head` (`bad_layer`, as `/api/inspect` does), then traces.
- `inspect/service.py`: I moved the prompt resolution out of `inspect()` into `resolve_prompt(adapter, text, ids, position)`, and added `check_head`, so both routes share them. `inspect()` behaves as before.
- `inspect/routes.py`: `POST /api/inspect/trace {run_id, step, text | ids, position, head}` returns `{tokens, position, steps, truncated}`.
- `source/excerpts.py`:
  - Trailing `# [step: id]` markers (several ids allowed, separated by commas) are recorded on the innermost open excerpt, as `Excerpt.steps`.
  - Markers are stripped from served code. A marker alone in its comment is removed with its `#`; one after a shape comment leaves `# (B, T, C)`.
  - `step_line(step_id) -> {"excerpt", "file", "line"}` gives the line 1-based in the file, the same numbering as `start_line`. An unknown id raises KeyError.
  - The scan raises ValueError for a marker outside every excerpt or a step id marked twice, so a broken anchor stops the app starting.
  - Only a marker at the end of a comment counts, so the module's own docstring examples are ignored.
- Anchors:
  - `gpt.py`: `qkv`, `scores`, `mask`, `softmax`, `mix`, `proj`, `mlp_up`, `gelu`, `mlp_down`, `ln1`, `add_attn, replace_attn`, `ln2`, `add_mlp, replace_mlp`, `tok_emb`, `pos_emb`, `add_emb`, `ln_f`, `unembed`, each after the existing shape comment.
  - `model/sampling.py`: `softmax_out` (see concerns).
- Task 1 review notes:
  - `LayerEdits` is now `@dataclass(frozen=True)` with `heads: tuple[int, ...]`. `Edits` builds the tuple, and `NO_EDITS` uses `()`.
  - `_layer_norm` is back above `# [excerpt: block]`, with "a LayerNorm over C, or a pass-through with use_layer_norm off" at its three call sites.
  - The parentheses are restored: `x = (x + attn_out) if self.residual else attn_out`, and likewise for the MLP.
- `CONTRIBUTING.md`: one paragraph on step markers in the "Source excerpts" section.

## Tests

`server/tests/test_trace.py` (23 tests):
- final output equals the forward pass (via `/api/inspect` odds.raw probabilities and logits, at two positions, 1e-3);
- intermediate values equal `Capture` for 7 configs (every switch): attention pattern per layer and head at 3 positions, the residual stream after the embeddings and after each block, and the top-50 logits (1e-4);
- every operation is a step and every anchor resolves: the ids traced (full model plus no-residual) equal every `[step:]` marker in the package; each line is real code and is the line the excerpt shows at `line - start_line`, with no marker; an unknown step raises;
- every step's fields, the per-head and per-layer fields, and the qkv shape;
- residual adds are consistent (1.5e-4: each side is rounded to 4 places, so 1e-4 alone could fail on rounding);
- attention rows sum to 1 and respect the mask (masked scores null, visible scores unchanged, values matrix shape and row, no-mask attends ahead);
- switched-off parts are omitted, in order (5 configs);
- the untied note;
- notes match the numbers;
- a Medium-shaped model with 256 tokens is capped, rounded and under 3 s;
- a single-token prompt, a truncated prompt and an ids prompt with head 1;
- bad position, head (2 and −1), empty prompt, text and ids together, and a missing run are refused;
- a kind without walkthrough gets `ability_unavailable`.

Elsewhere:
- `test_edits.py`: `NO_EDITS` cannot be changed, its heads are a tuple, and `Edits` sorts and deduplicates heads into a tuple.
- `test_source.py`: served excerpts contain no `[step`; markers are stripped and resolve to their lines; a marker outside an excerpt, or one repeated, is an error.

Full suite: `cd server && uv run pytest -q` gives **510 passed in 87.20s**, with no warnings in the output. Ruff on the changed files is clean apart from findings that were already there (edits.py TRY004, excerpts.py RUF015 on an old line, test_source FLY002 on old tests).

### Timing (4-core container CPU, untrained random weights, last token)

| Model | trace + json.dumps | full HTTP route (TestClient) | response size |
|---|---|---|---|
| Tiny (2 layers, 2 heads, width 64, 64 tokens) | 5 ms | 7–26 ms | 121 KiB |
| Medium-shaped (6 layers, 6 heads, width 288, 256 tokens) | 42–47 ms | 51–67 ms | 831 KiB |

The route timings leave out loading the checkpoint, which `load_adapter` caches and every Explore route shares. Medium has 84 steps.

## TDD evidence

- RED (`uv run pytest tests/test_trace.py ...`): collection error `ModuleNotFoundError: No module named 'modellab.inspect.trace'`. This was expected, because the module did not exist yet.
- RED (`uv run pytest tests/test_source.py tests/test_edits.py -q`): `4 failed, 39 passed`. The failures were `test_step_markers_are_stripped_and_resolve_to_their_line` and both cases of `test_a_misplaced_or_repeated_step_is_an_error`, because there was no step scanning yet, and `test_the_shared_no_edits_cannot_be_changed`, because `LayerEdits` was still mutable.
- GREEN: `uv run pytest tests/test_trace.py tests/test_source.py tests/test_edits.py tests/test_docs.py tests/test_gpt.py tests/test_inspect.py -q` gives 117 passed. Then the full suite gives 510 passed.
- Two test bugs fixed on the way:
  - The char vocabulary in the test has 47 tokens, so "top 50" is `min(50, V)`.
  - The expected order for no-residual mapped the adds to replaces only after it had filtered them out.

## Files changed

- server/modellab/inspect/trace.py (new)
- server/modellab/inspect/routes.py
- server/modellab/inspect/service.py
- server/modellab/source/excerpts.py
- server/modellab/model/gpt.py
- server/modellab/model/sampling.py
- server/modellab/model/edits.py
- server/tests/test_trace.py (new)
- server/tests/test_source.py
- server/tests/test_edits.py
- CONTRIBUTING.md

## Self-review findings (fixed)

- The mask note used an implicit string concatenation inside a conditional expression. It is now an explicit `if`.
- Inputs were named "normalised" even with layer norm off. They are now "stream" in that case.

## Concerns and decisions to confirm

1. **`softmax_out` is anchored in `model/sampling.py`, not `gpt.py`.** `gpt.py` has no softmax over the next-token scores: the only one is inside `F.cross_entropy` in the loss, which does not run for a prompt. The real line is `probs = F.softmax(logits / temperature, dim=-1)` in the `temperature` excerpt. The step's formula says "with temperature 1". So the anchor test scans every `[step:]` marker in the package, not only `gpt.py`. If you would rather keep every anchor in `gpt.py`, the alternative is the `F.cross_entropy` line in the loss excerpt, which I think is less true to what happens.
2. **Multi-id markers.** `[step: add_attn, replace_attn]` and `[step: add_mlp, replace_mlp]`: one line serves both the add and the replacement, as the brief asks.
3. **`qkv` output.** It is one (3, D) matrix labelled query/key/value, because the plan's `TraceStep` has a single `output`. The web task can show it as three strips.
4. **Line numbering.** `line` uses the file's numbering, like `start_line`. None of the excerpts holding steps contain nested markers, so `line - start_line` indexes the served code, and a test checks this.
5. **Response size.** About 0.8 MiB for Medium at 256 tokens. That is fast locally, but the web may want to request it only when the panel is opened.

---

## Fix round 1 (commit bcc8565, on top of 4a69736)

### What changed

- **Important 1, the scores note.**
  - With the causal mask on, the note now reads "the largest score among the tokens it may see (this one and those before it), X, is against 'c' (token j)".
  - With the mask off, it reads "the largest score, X, is against …", and the whole row is searched.
  - A token that can see only itself gets "it may see only itself, and its score against its own key is X".
- **Edge cases in the notes.** No note says "1 scores", "1 tokens'" or "1 heads'" any more.
  - The mask note handles one masked score ("The score against the one later token becomes …"), "only its score against itself remains", and a one-token prompt ("this is the only token, so its one score remains").
  - The softmax note for a token that sees only itself: "It can see only itself, so all of its weight, 1.00, goes to itself."
  - The mix note for the same case: "It can see only itself, so its output is its own value."
  - The proj note for a model with one head.
- **Formula drift guard.** A new test checks that the call in each step's formula appears on the line its anchor marks. The call is the right-hand side of the formula, compared with whitespace normalised. The test also shows that swapping qkv/scores, proj/mlp_down, ln1/ln2 or softmax/softmax_out makes it fail.
  - To make this possible, the `softmax_out` formula is now exactly `probs = F.softmax(logits / temperature, dim=-1)`. "At temperature 1" moved into its note.
- **Displayed slices.** A new test recomputes the chosen head's score row at the chosen position from the step's own query and keys (dot product over √D). It also checks that the softmax of the step's masked scores equals `Capture`'s pattern, at two position/head pairs, in every layer.
- **Eval mode.** `trace` raises ValueError for a model in training mode, and a test covers it.
- **Step markers.**
  - `excerpts.py` now finds markers among the file's real comments with `tokenize`, so a docstring or string that mentions `[step: …]` is never taken for a marker.
  - One regex, `_STEP`, both reads the ids and strips the marker. Any comment containing `[step` that is not a well-formed marker at its end is a ValueError at scan time: `[step: a,b]` and `[step: a] and more` are both errors.
  - I reworded the module docstring.
  - New tests in `test_source.py`: the two malformed markers are refused, and a step mentioned in a string is not a marker.
- **`gpt.py` docstring.** Two sentences say what `# [excerpt: …]` and `[step: …]` markers are, and that `source/excerpts.py` reads them.

### Evidence

- RED: with the new tests and the trace.py from c82973b, `uv run pytest tests/test_trace.py -q` gave `5 failed, 24 passed`.
  - It failed: the largest-score test, both only-itself cases, the formula test (the old `softmax_out` formula carried ", with temperature 1"), and the training-mode test.
  - The slices test passed on the old code as well. That is expected: it guards against a future indexing mistake rather than reproducing a known bug.
- GREEN: `cd server && uv run pytest tests/test_trace.py tests/test_source.py tests/test_docs.py tests/test_gpt.py tests/test_edits.py -q` gave `106 passed in 3.44s`.
- Full suite: `uv run pytest -q` gave `547 passed in 87.58s`, with no warnings in the output.
- Ruff: the changed files are clean apart from an existing RUF015 in `excerpts.py`.

---

## Fix round 2 (commit e09481e; only `inspect/trace.py` and `tests/test_trace.py` touched)

- **Mask note.** The first clause now depends on the number of masked scores:
  - one masked: "The score against the one later token becomes minus infinity, so it gets no weight";
  - more than one: "The N scores against later tokens become minus infinity, so they get no weight".
  - The second clause depends on the number still visible: "only its score against itself remains" when one is left, otherwise "N scores remain".
  - The nothing-masked wording is unchanged.
  - New test `test_the_mask_note_counts_what_is_masked_and_what_remains` checks the whole note in five cases:
    - position 0 of a 19-token prompt;
    - position T−2;
    - the last position ("Nothing is masked: no token comes after token 18, so all 19 scores remain.");
    - position 0 of a 2-token prompt;
    - a 1-token prompt.
- **Formula guard.** `formula_in_its_line` now requires much more:
  - Each formula must equal the whole normalised code line, so its left-hand side is checked too.
  - On the shared lines `x = (x + out) if self.residual else out`, the add step's formula must equal `x = x + out` and the replace step's must equal `x = out`.
  - The only exceptions are listed in `FRAGMENTS = {"ln1", "ln2"}`, with a comment. Their formula is the call `self.ln_1(x)` / `self.ln_2(x)`, which sits inside another call's argument, so it only has to appear in the line.
  - The test also checks that the guard rejects:
    - swapped markers: qkv/scores, proj/mlp_down, ln1/ln2, softmax/softmax_out and add_attn/add_mlp;
    - false formulas on the right line: `x = attn_out` for the add step, `x = x + mlp_out` for the replace step, and `x = self.proj(out)` for proj.
- **RED.** Against the trace.py from bcc8565, `uv run pytest tests/test_trace.py -q` gave `2 failed, 32 passed`. The two failures were the 19-token position-0 and position-17 mask notes, both with the wrong pronoun.
- **GREEN.** `cd server && uv run pytest tests/test_trace.py tests/test_source.py -q` gave `52 passed in 2.77s`. Ruff is clean on both files.
- I did not re-run the full suite: only these two files changed, and another agent is editing `inspect/` in parallel.
