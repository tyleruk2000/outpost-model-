# Task 8 report: Surprise (server)

Commit: `9f73620` Surprise: every token of a text scored by how unexpected the model found it

## What I implemented

- `server/modellab/inspect/surprise.py` (new)
  - `windows(n, block_size)`: window starts 0, S, 2S, … (S = `max(1, block_size // 2)`) while a window ends before the text, then one more that ends at the text's end. If the text fits, one window from 0.
  - `assignments(n, block_size)`: `(start, lo, hi)` per window. Each token goes to the earliest window that holds it. That window shows it the most preceding tokens, and ties cannot happen. Together the windows cover every token once.
  - `surprise(adapter, ids) -> list[dict]`: the reusable scorer, with no route concerns in it. Per token it returns `token`, `loss` (−ln p, taken from `log_softmax`), `prob`, `rank` (1 = top guess), `expected` (Token) and `context`. Token 0 has `context` 0 and None for the rest. Floats are not rounded, so later tasks can round as they need.
    - Rank and top guess use the same order as `sampling.candidates`. Softmax keeps the order of the scores, so that order is "raw score descending, then lowest id" and needs only logit comparisons. This cut the ranking cost by about 3x at V=8192.
    - Windows go through the adapter in chunks of `BATCH = 8` (the fastest setting measured). The scorer uses `forward_logits_batch` when the adapter has it and falls back to `forward` one window at a time when it does not.
  - `mean_loss(scored)`: the mean over tokens that have a loss, else None.
  - `compare_tokenisers(config, V, config2, V2)`: returns `"tokeniser"` when both runs name the same lab `tokeniser_id`. When either run has no lab tokeniser id, it compares vocabulary size and returns `"vocab_size"`. Otherwise it raises `tokeniser_mismatch` with a hint; when the check was by size, the message says "a different size".
  - `score_text(...)`: the route's service.
    - Checks the `surprise` ability with `require_ability`, so a model built without the causal mask is refused with its own reason.
    - Takes the prompt as `text` or `ids` through `prompt_ids`.
    - Enforces the token limit.
    - Optionally scores a second checkpoint (`run2` defaults to the same run, `step2` to that run's latest) on the same ids.
- `routes.py`: `POST /api/inspect/surprise {run_id, step, text | ids, step2, run2}` with a `SurpriseRequest` model.
- `kinds/base.py`: an optional `BatchingAdapter` protocol with `forward_logits_batch(list[list[int]]) -> list[Tensor]`.
- `kinds/gpt_kind.py`: `GPTAdapter.forward_logits_batch`. It groups prompts by length, runs each group as one batch under `no_grad`, and checks every prompt with `_check_ids`.

### Response shape

- `tokens`: the per-token list.
- `unknown`: indexes of the tokeniser's unknown id. Those tokens are scored like any other.
- `mean_loss`, `perplexity` (exp of the mean loss), `uniform_loss` (ln V).
- `windows`, `stride`.
- `truncated`: **kept, always `false`**. The whole text is read in windows, and a text over the limit is refused instead.
- `second`, `second_mean_loss`, `second_windows`, `second_stride`, `second_compared_by` (`"tokeniser"` | `"vocab_size"`), `difference_mean` (second's mean minus first's). All are null without a second checkpoint.
  - I added `second_windows` and `second_stride` because a second checkpoint from another run may have a different context.
- Floats are rounded to `DECIMALS` (4 places).

### Limit decision (please confirm)

- `MAX_TOKENS = 20,000` for one checkpoint.
- **`MAX_TOKENS_COMPARED = 10,000` when a second checkpoint is given.** Comparing reads the text once per model, which doubles the time.
- Over the limit, the request is refused with `text_too_long`. The message names the limit and how many tokens were sent, e.g. "The text is 20,001 tokens; Surprise reads at most 20,000."; when comparing it also says the text is read once for each checkpoint.
- No background task was added.

### Timing

Measured on this machine (4 CPU threads) with a randomly initialised Medium preset (6 layers, 6 heads, width 288, context 256), 20,000 tokens, which is 156 windows:

| Vocabulary | Batched, BATCH=8 | One window at a time |
|---|---|---|
| V=65 (char) | 1.85–2.3 s | 2.35–2.8 s |
| V=4096 | about 2.6 s | – |
| V=8192 (largest byte-pair vocabulary) | 3.3–3.8 s | 4.0–4.6 s |

Other measurements:

- Batch sizes 1, 8, 16 and 32 were tried; 8 was the fastest.
- JSON encoding of 20,000 tokens takes about 0.2 s (`jsonable_encoder`), and the response is about 2.7 MB.
- For a character vocabulary, Medium answers 20,000 tokens in about 2–2.5 s end to end, and a comparison of 10,000 tokens in about the same.

## Tests

`server/tests/test_surprise.py`, 21 tests:

- Windows and assignments: exact window starts, and every token after the first window gets at least `block_size // 2` tokens of context.
- `mean_loss` of a validation passage shorter than the context equals `F.cross_entropy` on it, within 1e-4. `perplexity` and `uniform_loss` are also checked.
- Per token: `prob`, `loss`, `rank`, `expected` and `context` match a direct softmax.
- A 300-token text: contexts are 0..63, then at least 32, and always below 64. One spot-check confirms a token's prob equals its window's forward pass.
- An unseen character (☃) is listed in `unknown`, scored with a finite loss, and that loss is above the mean.
- `ids` give the same result as `text`.
- One token gives a null loss and a null mean. An empty text gets `empty_prompt`.
- 20,001 tokens is refused (`text_too_long`, naming 20,000 and 20,001) and 20,000 tokens is read. When comparing, 10,001 is refused and 10,000 is read.
- Second checkpoint, from a 3-step run with the same tokeniser:
  - it scores the same tokens and its losses are finite;
  - `difference_mean` is finite, positive, and equals `second_mean_loss` minus `mean_loss`;
  - with the same run's latest step it is 0;
  - a byte-pair run is refused with `tokeniser_mismatch` and a hint;
  - a missing step gives 404 `checkpoint_not_found`.
- The vocabulary-size fallback is unit-tested on `compare_tokenisers`.
- A model trained without the causal mask is refused with `ability_unavailable`, and the message names the causal mask.
- The model's own greedy continuation has a lower mean loss than the same tokens shuffled.
- The batched path gives the same ranks and losses (within 1e-4) as a one-at-a-time adapter.

Results:

- `cd server && uv run pytest tests/test_surprise.py -q`: 21 passed in 5.3 s.
- Full suite, `cd server && uv run pytest -q`: **615 passed in 98.6 s**. Output is clean apart from uv's own `UV_NATIVE_TLS` deprecation warning.

## TDD evidence

- **RED:** `uv run pytest tests/test_surprise.py -x -q` gave `ImportError: cannot import name 'surprise' from 'modellab.inspect'`, so collection failed. This was expected: the module did not exist yet. All 20 tests in the first version of the file were written before any implementation.
- **GREEN:** after implementing, the same command gave `20 passed in 4.38s`.
- **Exception:** the 10,000-token comparison-limit test was written after its implementation, because the lower comparison limit came out of the timing measurement. It has not been seen failing.

## Files changed

- `server/modellab/inspect/surprise.py` (new)
- `server/modellab/inspect/routes.py`
- `server/modellab/kinds/base.py`
- `server/modellab/kinds/gpt_kind.py`
- `server/tests/test_surprise.py` (new)

## Self-review findings, fixed before commit

- The first `surprise` appended entries, so a context of 1 would have dropped tokens. It now fills an entry per token and overwrites the scored ones.
- The `forward_logits_batch` docstring first claimed "several times faster". The measured gain is about a fifth, and the docstring now says so.
- I dropped a pointless test that only asserted run config storage.

## Concerns

1. **Large vocabularies are slow.** A Medium model with a byte-pair vocabulary of 8,192 takes about 3.3–3.8 s for 20,000 tokens, a little over "about 3 s".
   - About half of that cost is the unembedding computed for window positions that are not scored. Avoiding it would need `forward_logits_batch` to take which rows to keep, which differs from the signature in the brief.
   - The other way is to scale the limit with the vocabulary size.
   - I left 20,000 unchanged for one checkpoint; please decide.
2. **Window rule.** I followed the brief's rule: a token is scored only from inside a window, so the most context any token gets is `block_size - 1`, never the full `block_size`.
3. **Extra response fields.** `second_mean_loss`, `second_windows`, `second_stride` and `second_compared_by` are additions beyond the plan's interface.

## Fix round 1

Commit `611412a`: Task 8 fixes: check the second checkpoint before scoring, keep small probabilities, say when windows differ. Only `server/modellab/inspect/surprise.py` and `server/tests/test_surprise.py` were touched.

### Changes

- **Order of checks (Important 1).** `score_text` now loads the second adapter and runs all of its checks before the first `surprise(...)` call. The checks are `checkpoint_not_found`, `ability_unavailable` and `tokeniser_mismatch`. The text limit is checked before them, as before.
- **Same checkpoint scored once.** `_loaded` now also returns the resolved step (the latest when the step is None). When `(run2 or run_id, step2)` equals `(run_id, step)`, the first result is reused: `second` is the same rounded list and `surprise` is called once.
- **`surprise` docstring.** It now says no tokens give an empty list, which is what the function does.
- **`MAX_TOKENS` comment.** It now states the measured range: about 2 s with a character vocabulary, up to nearly 4 s at the 8,192-token byte-pair vocabulary, on a 4-thread CPU.
- **Probability precision.** `prob` is rounded to 6 significant figures (`PROB_FIGURES`); losses still use 4 decimal places.
- **Different context lengths.** The response has a new field, `same_windows: bool` (null without a second checkpoint). The `score_text` docstring now says that with different context lengths each model reads the text in its own windows, so the difference is partly one of context. The per-token lists stay aligned and each token's `context` says what each model saw.

### New tests

There are 6 new tests, plus a fixture `short_context_run`: the same tokeniser, `block_size` 32, a snapshot at step 2 and a checkpoint at step 4.

- `test_a_refused_second_checkpoint_is_refused_before_anything_is_scored`: on a `tokeniser_mismatch` and on a missing `step2`, the scoring function is called zero times. It counts calls by monkeypatching `surprise.surprise`.
- `test_the_first_checkpoint_again_is_scored_once`: scoring is called once, `second == tokens`, the difference is 0 and `same_windows` is true.
- `test_a_second_run_with_another_context_stays_aligned_and_says_its_windows_differ`: the tokens are aligned, `same_windows` is false, the second's window count and stride of 16 are right, and its contexts are all below 32 while the first's reach 63.
- `test_the_second_checkpoint_can_be_a_snapshot_of_the_same_run`: `step2=2` is a weights-only snapshot.
- `test_a_tiny_probability_is_reported_without_rounding_to_zero`: 3.21987654e-6 is reported as 3.21988e-6.
- `test_every_scored_probability_is_above_zero`: every scored `prob` is above 0 and equals exp(−loss).

### RED

I put the previous commit's `surprise.py` back temporarily (copied aside, then restored) and ran `cd server && uv run pytest tests/test_surprise.py -q`: `6 failed, 21 passed`. The failures:

- the ordering test, because scoring ran before the refusal;
- the scored-once test;
- the different-context and snapshot tests, because `same_windows` was missing;
- the tiny-probability test;
- the probabilities-above-zero test, because real probabilities had been rounded to 0.0.

### GREEN

`cd server && uv run pytest tests/test_surprise.py -q`: `27 passed in 5.87s`.
