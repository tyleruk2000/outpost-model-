# Task 10 report: Timeline data

Commit: `7b14d2e` Timeline data: a head, the vocabulary map and a passage's surprise across a run's saved steps

## What I implemented

`server/modellab/inspect/timeline.py` (new), three routes in `inspect/routes.py`, and a
small extraction in `inspect/service.py`.

- `thin(steps, limit=60)`: all steps if they fit, else first, last and the rest evenly by
  index (integer rounding, deterministic).
- **Incremental design (chosen from the first measurement, see below).** Every route takes
  `steps: [int] | null`, at most `STEPS_PER_REQUEST = 12` (deduplicated, sorted; empty or
  more than 12 is `bad_steps`, 400). `null` means the thinned list's first 12. Each response
  carries `all_steps` (the thinned list), `steps` (answered) and `missing` (a step the run
  does not have, or whose file raised `FileNotFoundError` while being opened). If nothing at
  all could be opened: `checkpoint_not_found` 404. A run with nothing saved: 404
  `checkpoint_not_found`. A damaged file still raises `checkpoint_unreadable` (not treated as
  missing).
- **Sweep**: `_sweep` loads each step through `registry.get(run.kind).load(...)` directly
  (checkpoint path if the step has one, else snapshot, as `load_adapter` chooses), yields it,
  and drops it before the next, so at most two models are alive and `registry._adapters`
  (Explore's two kept adapters) is never touched. Each adapter is checked with
  `require_ability(adapter, "timeline")`.
- `POST /api/runs/{id}/timeline/attention {text | ids, position, layer, head, steps}` →
  `{tokens, position, truncated, unknown, layer, head, rows, entropy, uniform_entropy, steps,
  all_steps, missing}`. Prompt resolved once with `service.resolve_prompt` (Explore's
  rules), layer/head checked with `service._check_layer_and_head` (a private import, noted
  below). `entropy[k]` = −Σ p ln p in nats; `uniform_entropy` = ln(position+1).
  `capture_unavailable` if a kind does not report `attn`.
- `GET /api/runs/{id}/timeline/vocab-map?steps=..` → `{steps, frames: [[{id,x,y}]],
  explained, tokens, shown, of, chosen_by, reference_step, all_steps, missing}`.
  Each frame: that step's own PCA (now `service.pca_points`, shared with Explore's
  `vocab_map`, same fixed axis signs), then `align()` (orthogonal Procrustes, R = U Vᵀ of
  the SVD of Xᵀ·Ref, reflection allowed) over every token's point.
  **Alignment choice: every frame is aligned to the final step's map (the last of
  `all_steps`), not chained.** That makes a frame's coordinates independent of which other
  steps were fetched with it (the test asserts pieces == together), and the last frame is
  exactly Explore's own vocab-map of that step. Cost: one extra step opened per request
  (the reference). Stated in the docstring. `explained` is the fraction of variance the two
  axes hold together (per axis is meaningless once the frame is rotated). Tokens: all for
  V ≤ 2,000 (`chosen_by: "all"`), else the first 2,000 ids (`"first"`): training-text
  frequency is not stored and would mean encoding the whole text, so it is not "cheaply
  known"; the docstring says why the first ids are a fair stand-in.
- `POST /api/runs/{id}/timeline/surprise {text | ids, steps}` → `{tokens, unknown,
  uniform_loss, mean_loss: [per step], losses: [[per token, first None]], steps, all_steps,
  missing}`, reusing `surprise.surprise` and `surprise.mean_loss` per step; requires both
  `timeline` and `surprise` abilities (a model without the causal mask has no meaningful
  surprise); passage capped at 512 tokens (`text_too_long`).
- `service.pca_points(table) -> (points (V, 2), explained)`: the PCA code that was inline in
  `service.vocab_map`, extracted so the timeline's frames use the identical computation;
  `vocab_map` output unchanged (its existing tests pass).

## Measurements (Medium-shaped run)

6 layers, 6 heads, width 288, context 256, 6,085,152 parameters, character vocabulary of
57, 60 snapshots of 24.4 MB each; this machine's 4 CPUs with the lab's default 2 PyTorch
threads; files in the page cache (warm). Attention prompt cut to 256 tokens; surprise
passage 512 tokens. Times are the service functions with the per-request cap lifted for
the 20 and 60 rows (scripts in the scratchpad, not committed).

| Steps | attention | vocab-map | surprise |
| --- | --- | --- | --- |
| 12 (one request as shipped) | 1.13 s | 0.90 s | 1.47 s |
| 20 | 1.70 s | 1.21 s | 2.28 s |
| 60 | 5.26 s | 3.56 s | 7.13 s |

Per step: about 0.06 s to open a snapshot, 0.02-0.03 s for the attention forward pass,
0.002 s for the SVD, 0.06 s for surprise of 512 tokens. 20 steps was under 3 s but close
for surprise (2.3 s warm; a cold disk or an 8,192-token vocabulary would push it over), and
60 steps broke the 3-second rule for every route, so I chose the incremental design from
the start for all three routes, at 12 steps per request (under 1.5 s each here).

## Tests

`server/tests/test_timeline.py`, 17 tests, about 3 s (one module-scoped 30-step run with a
snapshot every 5; other runs are copies of one tiny snapshot file, and one 4-step run
trained by hand):

- thinning unit test; >60 steps (70 copied snapshots) gives 60 with first and last, default
  piece is the first 12, explicit steps answered, 13 or 0 steps refused (`bad_steps`);
- one checkpoint gives one frame on all three routes; nothing saved gives 404;
- a step whose load raises `FileNotFoundError` is skipped and listed in `missing`, and a
  step the run lacks is missing too;
- `ability_unavailable` on all three routes when the model does not list `timeline`;
- the sweep leaves `registry._adapters` unchanged and Explore's adapter still cached;
- attention rows sum to 1, are zero after the position, entropy matches −Σ p ln p and lies
  in [0, ln(position+1)], last row equals Explore's `attention_row`, rows change over
  training; ids and text give the same rows; bad head and bad position refused;
- vocab map: a frame per step, `explained` in (0, 1], all tokens shown, last frame equals
  Explore's `/vocab-map` at that step; **pieces give identical coordinates to one request**;
  aligned frame-to-frame movement ≤ unaligned (Explore's per-step maps) on the trained run;
  a deliberately mirrored snapshot (embedding reflected across its second principal
  direction) is upside down when drawn alone, back where it was once aligned, and the
  aligned movement into and out of it is strictly smaller; `align` unit test (rotation plus
  reflection recovered exactly); `shown_ids` for 300 and 8,192;
- surprise: mean falls from step 5 to step 30, per-step means match the per-token losses,
  last step's losses equal Explore's Surprise; 513 tokens refused, 512 accepted.

Full suite: `cd server && uv run pytest -q` → `668 passed in 101.34s` (was about 95 s).

## TDD evidence

- RED: `cd server && uv run pytest tests/test_timeline.py -q` before the module existed →
  `ImportError: cannot import name 'timeline' from 'modellab.inspect'`, 1 error during
  collection. Expected: the tests import the module the task creates.
- GREEN: same command after implementing → `17 passed in 3.09s` (after one test fix: the
  `copied_run` helper's `mkdir` needed `exist_ok`, since `RunStore.create` already makes
  `checkpoints/`).

## Files changed

- `server/modellab/inspect/timeline.py` (new)
- `server/modellab/inspect/routes.py` (two request models, three routes)
- `server/modellab/inspect/service.py` (`pca_points` extracted from `vocab_map`)
- `server/tests/test_timeline.py` (new)

## Self-review findings and concerns

- With a fixed reference, "aligned movement ≤ unaligned movement" is not a mathematical
  guarantee (only chaining guarantees it frame by frame); it holds on the test run and in
  the mirrored case. This was the trade for identical coordinates across pieces, as the
  controller allowed.
- `timeline.py` imports `service._check_layer_and_head` (private). I did not add a public
  wrapper, to keep `service.py` changes to the PCA extraction.
- `ruff check` reports problems that were already in the tree (19 before my change, mostly
  import wrapping under ruff's default 88-column width, which the code does not follow);
  I fixed the ones in my new code (B008 via `Annotated[..., Query()]`, `pairwise`) and kept
  the repository's one-line import style.
- `docs/architecture.md`'s Explore route table does not list the timeline routes (nor
  Surprise's or Neurons' from earlier tasks); left for the docs or screen task.
- Timings were taken on warm files; a cold disk adds read time (12 × 25 MB per request).

## Fix round 1

Commit: `15119c9` Task 10 fixes: skip unreadable steps, fall back to the latest readable map reference, report each frame's fit. Only `server/modellab/inspect/timeline.py` and `server/tests/test_timeline.py` changed, and only those two paths were committed (the other agent's work in progress was not staged).

### What changed

- **Important 1:** `_sweep` now records skipped steps in a `_Skipped` holder. If the file is missing, or raises `FileNotFoundError`, the step goes into `missing`. If the file exists but `kind.load` raises anything else (`checkpoint_unreadable`, an incompatible old checkpoint and so on), the step goes into both `missing` and `unreadable`. All three responses now include `unreadable`. The "nothing could be opened" 404 says which steps could not be read.
- **Map reference (`_reference`)**
  - By default the reference is the final step of the timeline.
  - If the final step's file is there but unreadable, the map falls back to the latest readable step before it. `reference_step` reports that step, and the skipped step is listed as missing and unreadable.
  - If the final step is gone (removed mid-request), the map gives a 404. The message names the step and says that every frame is turned to match it.
- **`reference_step` argument:** `timeline.vocab_map(..., reference_step=None)` takes an optional reference.
  - A step the run does not have gives `bad_reference_step` (400).
  - A step the run has but that is gone or unreadable gives a 404 that names it as "the step asked for", with no fallback.
  - The docstring tells the screen to send back the `reference_step` from its first response with every later piece of a run that is still training.
  - **Not exposed over HTTP:** the GET route in `routes.py` does not take this argument yet, because `routes.py` was out of bounds this round. It needs one line: `reference_step: int | None = None` on `timeline_vocab_map`, passed through. The tests call the service function directly.
- **Map honesty**
  - The docstring now says frames are turned or reflected, never scaled.
  - It also says early, nearly random frames span a different plane, so their best-fit turn means little.
  - Each frame has a new `fit` value: |XR − Ref|² / |Ref|² over every token, rounded to 4 places. It is 0 for the reference.
- **Reference frame not aligned:** `align` is skipped for the reference step, so that frame is Explore's map by construction.
- **One model at a time:** `del adapter` after the yield in `_sweep`, and every caller drops its reference before the next step loads. In attention this happens straight after the forward pass; in surprise, after scoring; in the map, after `pca_points`.
- **Checks before loading:** layer and head are checked against `run.config` (`n_layer` and `n_head`, when the config has them) before anything is opened. The adapter check is kept for kinds whose config does not name its shape. Surprise `ids` longer than 512 are refused before loading.

### New and changed tests (`test_timeline.py`, 22 tests)

- A middle step that raises `checkpoint_unreadable` is skipped, with `missing == unreadable == [15]`, on all three routes. When nothing at all is readable, the 404 message says "could not be read".
- An unreadable final step makes step 25 the reference. Step 30 is listed as missing and unreadable, `fit[-1] == 0`, and the last frame equals Explore's map of step 25.
- An unknown `reference_step` gives `bad_reference_step`. An unreadable `reference_step` that was asked for gives a clear `checkpoint_not_found`.
- Pieces fetched with a `reference_step` sent back match one request with all the steps. They also differ from the frames aligned to the default final step.
- Bad layer, bad head and 513 `ids` are refused while `GPTKind.load` is patched to fail if it is ever called.
- The vocab-map test now checks `fit` (0 for the reference, never negative) and `unreadable == []`.
- The missing-file test now also checks `unreadable == []`.

### RED

I put the commit `7b14d2e` version of `timeline.py` back temporarily and ran `cd server && uv run pytest tests/test_timeline.py -q`. The result was `7 failed, 15 passed`. The 7 failures are the new and changed tests, as expected: no `unreadable` key, no `fit`, no `reference_step` argument, and no checks before loading. I then restored the new file.

### GREEN

Command: `cd server && uv run pytest tests/test_timeline.py tests/test_inspect.py tests/test_surprise.py tests/test_snapshots.py -q`

Result: `103 passed in 20.01s`.

As instructed, I did not run the full suite. `ruff check` on the test file is clean. In `timeline.py` the only finding is I001, which comes from the repository's one-line import style.

### Concern

`reference_step` cannot be sent over HTTP until `routes.py` gets the one-line change described above.

Follow-up, commit `03a5e79`: `GET /api/runs/{id}/timeline/vocab-map` now takes `reference_step` as a query parameter and passes it through. The new test `test_the_map_route_takes_a_reference_step` checks that a valid value is honoured and gives the same frames as the service, and that an unknown step gives `bad_reference_step`. Earlier HTTP tests already check that `unreadable` and `fit` reach the responses.
Tests: `cd server && uv run pytest tests/test_timeline.py tests/test_inspect.py -q` gave `43 passed in 6.74s`.

## Fix round 2

Commit: `e30bea4` Task 10 fixes: skip a step only for its own file, bound the map's reference fallback. Only `timeline.py` and `test_timeline.py` changed, and only those two paths were committed.

### What changed

- **`_sweep` (Important):** the broad `except Exception` is gone. A step is skipped in only three cases, and everything else propagates with its own code:
  - **File gone before loading:** the step's own file is checked with `path.is_file()` before loading. If it is gone, the step goes into `missing`.
  - **File gone during loading:** a `FileNotFoundError` from inside `load` counts as this step's only if the step's file no longer exists afterwards. Otherwise it propagates, so a deleted tokeniser is not reported as a missing step.
  - **Unreadable file:** a `LabError` whose code is in `STEP_FILE_ERRORS` puts the step in `missing` and `unreadable`. That set is `{"checkpoint_unreadable"}`. I checked every kind and training error code: it is the only per-file code. `GPTKind.load` and `read_checkpoint` already wrap damaged files and incompatible configs or weights in it. The tokeniser's own `tokeniser_unreadable` is a different code, so it propagates.
- **Fallback scan:** the search for a readable reference now tries at most `REFERENCE_TRIES = 5` steps, latest first. When all fail, the error names them, for example "steps 7, 6, 5, 4 and 3".
- **Fallback wording:** a step reached by fallback is now called "the latest step that could be read, since step N could not", not "the run's final step".
- **`fit`:** it is `null` (`None`) when the reference has no spread, and the docstring says so.
- **Test helper:** it now keeps `reference_step=0` (`is not None` instead of `if value`).

### Tests (28 in `test_timeline.py`)

- **Run-wide error:** `load` raising `LabError("tokeniser_not_ready", status=409)` fails all three routes with that code.
- **Errors that must not be swallowed:** a `FileNotFoundError` for a shared file, while the step's own file is still there, propagates. So does an `AttributeError` from `load`.
- **Removed mid-load:** the missing-step test now really deletes the file during the load, on a copied run, so it is listed as missing.
- **Fallback wording and limit:** with an unreadable final step and the next file removed, the message says "the latest step that could be read, since step 3 could not (2)" and does not say "final step". With all 7 steps unreadable, the scan gives up after five and names steps 7, 6, 5, 4 and 3.
- **Pieces with the fallback reference:** with step 30 unreadable, fetching in pieces gives one `reference_step` (25) and the same frames and `fit` as one request.
- **`fit` pinned:** step 1 is replaced by step 2's embeddings, turned and mirrored in all C dimensions. Its `fit` is about 0, the reference's `fit` is 0, and the two frames have the same coordinates to within 1e-3.

**RED:** I put commit `03a5e79`'s `timeline.py` back temporarily and ran `uv run pytest tests/test_timeline.py -q`: 3 failed, 25 passed. The failures were the run-wide-error test, the not-swallowed test and the fallback test. The `fit` and pieces tests pass on the old code as well: they pin behaviour that already worked.

**GREEN:** `cd server && uv run pytest tests/test_timeline.py tests/test_inspect.py -q` gave `48 passed in 5.69s`.
