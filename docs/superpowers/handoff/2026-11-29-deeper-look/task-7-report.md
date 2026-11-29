# Task 7 report: Attribution and switching components off

Commit: `56786f5` "Attribution and switching parts off: which part produced this answer" (branch `claude/friendly-edison-ja2seg`, not pushed). I did not touch `inspect/trace.py` or `tests/test_trace.py`.

## What I implemented

### `POST /api/inspect/attribution` (`server/modellab/inspect/attribution.py`, route in `inspect/routes.py`)
Request: `{run_id, step, text | ids, position, candidate: int | null, compare: bool = false}`.
Response: `{tokens, truncated, position, candidate: Token, logit, prob, sum, bias, contributions: [{component, logit, logit_minus_mean}], runner_up: <same breakdown> | null, approximation}`.
- `component` is always `{kind, layer, head}`, with `null` where a field does not apply. Kinds are `embed`, `head`, `attn_bias` and `mlp`, listed in reading order: the embedding first, then for each layer its heads, its `attn_bias` and its MLP. MLPs are left out for a model built without them; the adapter reports those as zeros.
- The maths: take each part's vector at `position`, subtract its mean (only when `mean_removed`), divide by the actual `std[position]`, multiply by the norm's weight, then multiply by `unembedding.T`. This is an (N, C) by (C, V) product, so every part's score for every token is available. That gives `logit_minus_mean` (the push on the candidate minus that part's average push over all V tokens). The module docstring says that a part raising every token alike changes no probability.
- `logit` is the real score from a separate `adapter.forward`. `sum` is the contributions plus `bias`, added in double precision before rounding, so a screen can show that the two agree.
- `candidate` null means the top raw candidate, ranked by `sampling.candidates` exactly as the odds panel ranks it. An id outside the vocabulary gives `bad_token`. The runner-up is the likeliest token other than the candidate.
- `APPROXIMATION`: "These are direct effects only: each part's output is passed straight to the scores, with the final layer norm's scale held at the value it actually had. A part can also matter by changing what later parts do, which this does not show; switching it off shows its total effect."
- The route uses `require_ability(adapter, "components")`, so models without residual connections, and kinds without the ability, are refused with the model's own reason.

### Ablation (`service.switch_off`, `AblationRequest` in `inspect/routes.py`)
- Request components: `{"kind": "head", layer, head}`, `{"kind": "mlp", layer}`, `{"kind": "block", layer}`. `mode` is `"zero"` or `"mean"`. The list has `max_length=200`.
- Pydantic catches structural errors (an unknown kind or mode, more than 200 components) and returns `invalid_request` (422). `switch_off` catches errors that depend on the model and returns `bad_ablation`:
  - a layer or head out of range;
  - a head missing on a `head` component;
  - a head given on an `mlp` or `block`;
  - an MLP in a model without MLPs.
- A block expands to all its heads, its `attn_bias` and its MLP (if the model has one). Duplicates are removed, keeping the order in which components were first named.
- `/api/inspect` with `ablation`: every part comes from the edited forward pass. The response gains `"ablation": {mode, components (expanded), count}`, and `odds.baseline` holds the unedited raw odds (one extra forward pass, only when odds are asked for).
- `/api/generate` with `ablation`: it checks `require_ability` and `switch_off` before the stream starts, then passes the ablation to `adapter.generate`. The `done` event now always carries `"ablated": bool`, and the existing test was updated to expect the new key. `/api/chat` is unchanged.

### Small adapter addition (beyond the brief's file list)
`ComponentAdapter.components` had no way to reach the unembedding matrix: the protocol exposes only `unembed()`, which also applies the final norm, and the weights may be untied. I added `"unembedding": head.weight (V, C)` to `GPTAdapter.components` and documented it in `kinds/base.py`, in the `components` docstring and in `docs/adding-a-model-kind.md`, which also gains a "what each view needs" row. `test_abilities.py` now checks the key and uses it in its sum-to-logits test.

## Tests (`server/tests/test_attribution.py`, 26 tests)
- Contributions plus bias equal the logit (1e-3), and `sum` equals `logit`. The logit and prob match `/api/inspect`'s top raw candidate.
- Every component is listed once, in order. `logit_minus_mean` differences between candidate and runner-up equal the `logit` differences.
- A chosen candidate and position work, as do `runner_up` and the case with no comparison.
- Refusals: `bad_token`, `bad_position`, `empty_prompt`. A prompt sent as ids gives the same result as the same prompt sent as text.
- With `use_layer_norm` off, attribution still works and the bias is 0.
- With `use_residual` off, attribution, inspect with an ablation and generate with an ablation are all refused with `ability_unavailable` ("residual connections"). The dummy kind is refused the same way.
- Zero-ablating the top head by contribution lowers the candidate's probability. Ablating nothing gives identical odds, layers and attention, and baseline equals raw.
- Switching off block 0 leaves layer 0's attention unchanged, changes layer 1's and the odds, and leaves the embeddings alone. `odds.baseline` equals the unedited odds.
- The `ablation` summary expands blocks, removes duplicates and counts.
- Ablating everything, in either mode, still gives finite odds. `mean` and `zero` give different odds.
- Zeroing a whole block equals the model with that block removed from `model.blocks` (unit test, random-weight tiny GPT, each layer, atol 1e-5).
- In a model without MLPs, a block is its heads plus its bias, and an `mlp` component gives `bad_ablation`. Six messages for bad components are checked, plus three malformed requests that give 422; 200 components are allowed.
- Generation with an ablation runs, its text differs, `ablated` is true and every step reports `cache_used` false. A bad ablation is refused before the stream.

## TDD evidence
- RED: `cd server && uv run pytest tests/test_attribution.py -q` failed at collection with `ImportError: cannot import name 'switch_off' from 'modellab.inspect.service'` ("1 error during collection"). This was expected because nothing was implemented yet. Midway, after the inspect and attribution work, `test_a_model_without_residual_connections_is_refused_attribution_and_ablation` still failed because `/api/generate` was streaming and ignoring the ablation. That was also expected, since generation was not wired yet.
- GREEN: `uv run pytest tests/test_attribution.py tests/test_generate_api.py tests/test_abilities.py tests/test_inspect.py tests/test_docs.py -q` gave **123 passed**. The full suite, `cd server && uv run pytest -q`, gave **594 passed in 87.99s**, with clean output.

## Timing (Medium shape: 6 layers, 6 heads, width 288, 256 tokens, vocabulary 1,001, CPU, 4 threads, random weights, adapter already loaded)
- Attribution with `compare`: median 41 ms, max 45 ms.
- `/api/inspect` with all five parts and a mean ablation (one block plus one head): median 43 ms, max 46 ms.
- `/api/inspect` odds only, no ablation: median 20 ms.

## Files changed
- `server/modellab/inspect/attribution.py` (new)
- `server/modellab/inspect/service.py` (`switch_off`, `MAX_SWITCHED_OFF`, ablation in `inspect`)
- `server/modellab/inspect/routes.py` (`SwitchedOff`, `AblationRequest`, `AttributionRequest`, the route)
- `server/modellab/chat/routes.py` (ablation on `GenerateRequest`, `ablated` in `done`)
- `server/modellab/kinds/gpt_kind.py`, `server/modellab/kinds/base.py` (`unembedding`)
- `server/tests/test_attribution.py` (new), `server/tests/test_abilities.py`, `server/tests/test_generate_api.py`
- `docs/adding-a-model-kind.md`

## Self-review / concerns
- **How a model's MLPs are detected.** `switch_off` and the attribution listing decide whether a model has MLPs by checking `"neurons" not in arch["unavailable"]`. That holds for the GPT, which rules out neurons only when it has no MLPs, but it is a convention that a second kind would have to follow. `ArchInfo` has no MLP flag, and adding one felt out of scope. The rule is commented where it is used.
- **Mean mode and the attention bias.** Under `"mean"`, a switched-off block keeps its attention bias, because the mean of a constant is the constant (see `model/edits.py`). So a mean-ablated block is "the block's average output" rather than "no block". This is consistent with edits.py, but the screen text should say so.
- **Import between features.** `chat/routes.py` imports `AblationRequest` from `inspect/routes.py` and `switch_off` from `inspect/service.py`.
- **Formatting.** Ruff's default format and isort (88 columns) would rewrap some lines. The repo has no ruff config, and existing files do not follow it either, so I matched the existing style (lines of 120 or fewer).
- **Attribution scope.** Attribution itself takes no ablation (none was asked for).
