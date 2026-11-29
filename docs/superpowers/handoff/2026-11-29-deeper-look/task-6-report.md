# Task 6 report: One training step, taken apart

Status: DONE_WITH_CONCERNS (the main concern is request time on a Medium model; see Concerns)

BASE c82973b. Commits:
- 583daa1 Queue hand-over: keep a claim's place honest (the Task 3 review minors)
- 4a69736 One training step, taken apart, for the One step view

## What I implemented

### `POST /api/runs/{id}/one-step` (`server/modellab/training/one_step.py`, route in `training/routes.py`)

Body: `{step: int | null, seed: int | null (default null), steps: 1–20 (default 1), weight: "largest" | {"parameter", "index"}}`.
`steps` out of range is a 422 from pydantic. `seed` is 0 to 2^62.

Order of checks: `run_not_found`; `ability_unavailable` (the run's kind must list `one_step`;
the message is "A Counting dummy model cannot show one training step in slow motion.");
for a `step`, `require_full_checkpoint` (`needs_full_checkpoint` 409 for a snapshot,
`checkpoint_not_found` 404); the inputs; then the model is built and
`require_ability(GPTAdapter(model, tokeniser), "one_step")` runs, so a build rule can rule
the view out later; then `bad_weight` (400) for an unknown parameter, the wrong number of
indices, or an index out of range (negative ones too).

Building is what `train_gpt` does: the CPU generator seeded with the run's seed, then
`GPT(model_config(config, vocab))`, `make_optimiser`, and a batch generator seeded with the
seed; for a step, `restore_checkpoint` loads the model, the optimiser and the saved batch
generator. This all runs inside `torch.random.fork_rng(devices=[])` and a module lock, so the
global random state is put back afterwards (tested) and two requests do not mix their dropout.
Only the CPU generator is seeded (`torch.default_generator.manual_seed`), not
`torch.manual_seed`, which would also reseed CUDA under a training run on a GPU. The model is
made on the CPU, so the weights are the same.

Batches: `seed: null`, the default, draws the batches the run itself would draw next: from the
checkpoint's saved batch generator, or from a generator seeded as a new run seeds it. A `seed`
draws step k's batch (k from 0) with `get_batch` from a fresh generator seeded `seed + k`. The
docstring says this is not the run's own stream of batches.

Each step: `compute_gradients`, then a look at the gradients before clipping (the norm of
every tensor, the chosen or largest weight, its value, AdamW's `exp_avg`/`exp_avg_sq` before
the step, or 0 for a fresh optimiser), then `update_weights`, then `check_finite`, then AdamW's
state after the step read from the optimiser (`betas`, `eps` and `weight_decay` from the
weight's param group; `t` from `state["step"]`). `lr` is `lr_at(completed + k + 1, …)`, as in
the loop.

Response:
`{run_id, from_step, step, seed, steps, dropout, batch_size, parameters, batch, forward, backward, update, after, history}`
- `parameters`: `[{"name", "shape", "decayed"}]`. `decayed` means the param group's weight decay is above 0.
- `batch`: up to 4 windows as `{"inputs": [Token], "targets": [Token]}`.
- `forward`: `{"loss", "per_position"}`, where `per_position` is (≤4, T), the unaveraged cross-entropy from the step's own logits.
- `backward`: `{"layers": [{"name", "grad_norm", "note"}], "total_norm", "clip_at", "clipped"}`.
  The layers run in reverse of registration order, which is forward order. The tied
  `tok_emb.weight` is moved to the front (the output end) with a note saying it is shared.
- `update`: `parameter, index, value, grad, grad_after_clip, m_before, v_before, m, v, m_hat,
  v_hat, beta1, beta2, eps, t, lr, weight_decay, decayed, step_size, new_value, arithmetic`.
  `new_value` is the weight's actual value after `optimiser.step()`. `step_size` is
  `lr·m̂/(√v̂+ε)`. `arithmetic` is 8 `{label, expression, value}` lines: gradient after
  clipping, first moment, second moment, both bias-corrected, step, weight decay, new value.
  Numbers are shown to 4 significant figures with a true minus sign, and negative operands
  after a minus are bracketed. The values are exact.
- `after`: `{"loss_before", "loss_after"}` on the same batch. `history` is every step's `after`.

Dropout: the step runs in training mode, as the loop does, and `dropout` is in the response.
For `after`/`history`, `loss_after` is always measured with dropout off (eval mode, no_grad),
and `loss_before` is the step's own loss when dropout is 0. With dropout above 0 there is one
plain `if`, and `loss_before` is measured again with dropout off, so the fall compares like
with like. A dropout run's sandbox step equals the step a run carried on from that checkpoint
would take (tested). An uninterrupted run differs a little, because by then it has drawn more
global random numbers; the module docstring says so.

Inputs: loaded with `prepare_inputs`, as the worker loads them. One entry is kept, keyed by
(data_dir, dataset_id, tokeniser_id). On every request, kept or not, `get_dataset` and
`get_tokeniser` check the inputs still exist. A missing one is reworded: "The run X needs the
dataset it trained on (id), which is no longer in the lab, so its batches cannot be drawn."
The code stays `dataset_not_found` or `tokeniser_not_found`, with status 404.

### Loop change (`training/loop.py`)
`training_step` is now three lines that call its two halves, which sit in the same
`training_step` excerpt:
- `compute_gradients(model, optimiser, inputs, targets) -> (logits, loss)` holds zero_grad,
  forward and backward, with the original comments.
- `update_weights(model, optimiser, lr, grad_clip) -> grad_norm` holds clip, set lr and step.

The lines and comments are the originals, moved; the forward now keeps the logits instead of
`_`. `docs/concepts/loss-and-gradients.md`'s pseudocode now names the two halves.

### Task 3 review minors (`training/worker.py`, `training/runs.py`)
- `_claim_next` records the claiming thread (`_starting_thread`) and returns `(run_id, queued_at)`.
  `_release_claim()` clears both. `_hand_over_safely` clears the claim only if
  `_starting_thread` is this thread.
- After loading inputs, `_hand_over` returns without launching if `_run_id is not None`.
- `_still_queued` is replaced by `_still_claimed(run_id, queued_at)`, which uses the new
  `RunStore.queued_since(run_id)`: the queued_at stamp, or created_at for old runs, or None if
  not queued. A run stopped and continued while its inputs loaded is therefore skipped, and the
  loop claims the run now at the front.
- `test_both_runs_on_one_tokeniser_encode_the_text_once` counts only calls made on threads other
  than `run-*` and `queue-hand-over`, which means the request's own calls.

## Tests
New `server/tests/test_one_step.py` has 25 tests. A module fixture trains a run with the loop
itself, on `prepare_inputs` inputs (the whole sample): batch 4, checkpoints at 2 and 4, a
snapshot at 3. The tests cover:
- From checkpoint 2, one step equals the loop's step 3: the loss, and `new_value` against the
  snapshot-3 weight, to 1e-6, for "largest" and for a named weight. Two steps equal steps 3
  and 4: the losses, and `new_value` against checkpoint 4.
- AdamW recomputed in the test from the reported numbers: m, v, m̂, v̂, step_size, and
  `new_value == value − step_size − value·lr·λ`. The arithmetic lines have their numbers in.
- `largest_gradient` picks the single largest absolute gradient across parameters (unit test).
  Clipping scales the chosen gradient by `clip_at/(total+1e-6)`.
- The batch: 4 windows, the targets shifted by one, per_position (4, T) with mean = loss; the
  backward order and the tied note; total_norm = √Σ norm²; `clipped`; after.loss_before = loss.
- 1-D parameters are `decayed: false` with weight decay 0, and matrices `true`; `parameters` list.
- Fresh weights: `loss_after < loss_before`, t = 1, m and v before are 0, and the loss equals the
  real run's step 1.
- Dropout 0.2: deterministic, and equal to the run carried on from that checkpoint; `after`
  measured with dropout off.
- `steps: 3`: three history rows, deterministic (two calls identical). The seed + k batch rule.
- The run's files are untouched: every file's mtime_ns and size are the same after requests.
- Refusals: snapshot step `needs_full_checkpoint` (409); missing step `checkpoint_not_found`;
  4× `bad_weight`; steps 0 and 21 give 422; unknown run; a dummy kind gives `ability_unavailable`;
  dataset gone (after the inputs were kept) and tokeniser gone.
- The global random state is put back.

3 new tests in `test_queue.py`: the stop-and-continue queue jump, no launch over an active
run, and a failed hand-over clearing only its own claim.

### TDD evidence
RED (worker): `uv run pytest tests/test_queue.py -q -k "jump or already_active or own_claim"`
gave `3 failed`:
- the jump test timed out, because the slow run launched ahead of `after`;
- `assert 'd6441ac3c494' == 'someone-else'`: the hand-over launched over an active run;
- `assert None == '70611d42eac3'`: the other thread's claim was cleared.

These are the three bugs. GREEN: `22 passed in 2.79s`.

RED (one step): `uv run pytest tests/test_one_step.py -q -x` failed with
`ImportError: cannot import name 'one_step' from 'modellab.training'`. That was expected,
since neither the module nor the route existed. My first GREEN run then failed one test,
`KeyError: 'step'`: for a fresh optimiser I read `state` before the first step. I fixed it by
re-reading `optimiser.state[parameter]` after the step. GREEN: `24 passed`, then 25 with the
dropout test. That test first failed as I expected: against the uninterrupted run, dropout gives
3.8504 vs 3.8418. I changed it to compare with the carried-on run, which is the honest claim,
and documented it.

Full suite: `cd server && uv run pytest -q` gave `538 passed in 92.02s`, with no warnings.
`ruff check` on the new and changed files is clean (the repo has 42 ruff findings from before,
none in these files).

## Files changed
- server/modellab/training/one_step.py (new)
- server/modellab/training/loop.py
- server/modellab/training/routes.py
- server/modellab/training/worker.py
- server/modellab/training/runs.py
- server/tests/test_one_step.py (new)
- server/tests/test_queue.py
- server/tests/test_experiments.py
- docs/concepts/loss-and-gradients.md

## Concerns
1. **Request time on Medium.** I measured `one_step` directly on this container's CPU with 2
   threads and the preset batch of 32: Tiny, 1 step, 0.09 s warm. Medium, 1 step, 2.8 s;
   Medium, 3 steps, 8.0 s. So 20 steps is about 55 s. A single Medium step is at the 3-second
   limit, and the brief's stateless `steps` re-run, which grows by one with every "Step again",
   breaks it after one or two steps. Options for the controller:
   - cap `steps` by model size;
   - make it a background job with progress events;
   - keep the stepped model in memory for one session, so "Step again" costs one step.

   I did not change the interface the brief fixes. The eval forward behind `loss_after` adds
   about 0.8 s per Medium step and is needed for `history`.
2. **The global random state.** The fresh build and dropout use PyTorch's global CPU
   generator, seeded inside `fork_rng` and put back afterwards. A CPU training run with
   dropout, going on in another thread at that moment, would draw from the sandbox's stream
   for that time. That run's own reproducibility suffers, but not its correctness. This cannot
   be avoided without giving dropout its own generator in `gpt.py`, which I did not change.
3. **Fields beyond the brief.**
   - `update` has `m_before`, `v_before`, `beta1`, `beta2`, `eps` and `t`, which the sums need,
     and holds `arithmetic`.
   - `backward.layers[*].note` carries the shared-matrix note.
   - The top level has `from_step`, `step`, `seed`, `steps`, `batch_size` and `dropout`.
   - `backward` is an object with `layers`, not a bare list.

   Task 17 should use these names.
4. A note for Task 17: the plan names "the optimiser's" excerpt, but `make_optimiser` has no
   excerpt marker. Adding one (and to `excerpts.REQUIRED` and the web's excerpt names) is left
   for that task.
5. `decayed` follows the group's actual decay. In a run with `weight_decay: 0`, matrices are
   `decayed: false` too, which is honest because no decay is applied.

---

# Fix round 1 (commit 9a0ea26, on bcc8565)

## Changes
- **Shared-generator lock.** `GLOBAL_RNG_LOCK` (an RLock) lives in `training/loop.py`, with a comment saying what it protects. Three places take it:
  - `train_gpt`, around `torch.manual_seed` and building the model and optimiser (one `with` and a one-line comment);
  - `GPTKind.load`, around `GPT(...)`;
  - One step, for its whole window. On entry it saves the outer generator state, then seeds and builds a new session or restores the session's own saved state. On leaving it saves the session state and restores the outer state in `finally`. `fork_rng` is gone.

  Checking the request beforehand (the weight, the size) uses a model built on the "meta" device, which draws no random numbers.
- **The `deterministic` flag.** `TrainingWorker.shares_cpu_generator()` is true while the active run's device is "cpu" and its config has dropout above 0. One step checks it at the start and at the end of its window. If either is true and the sandbox model has dropout above 0, the session is marked `deterministic: false` (and stays so). Responses now carry `deterministic` and `note`: None, or "A training run with dropout is using the same random generator on the CPU, so this step's dropout may not repeat exactly." The route passes the check in as `worker.shares_cpu_generator`.
- **The kept session.** `_Session` holds:
  - key: (data dir, run id, from step, seed);
  - the model, the optimiser, its param groups (built once), the tokeniser and train ids;
  - the run's batch generator, its own saved `torch.get_rng_state()`, the step it started from, the steps taken, the history, `deterministic`, and `last: _Taken`.

  `_Taken` keeps everything the report needs for the last step: the batch rows, the loss, the per-position loss, the layers, the total norm and clipped flag, the largest weight, and clones of every weight, gradient before clipping and AdamW average before the step. The gradient after clipping and the state after the step are read live; nothing touches them until the next step. On a Medium model this costs about 4× the weights, roughly 100 MB.

  How a request is served:
  - same key, with k ≤ n steps already taken: only steps k+1..n run;
  - n = k: no step runs, so another weight at the same step is free;
  - a different key or fewer steps: a cold start.

  The session is taken out while it is being worked on and put back only if no forget happened meanwhile (a counter). A failure drops it.
- **Forgetting.** `registry.on_forget(hook)` is called from `forget_adapters`, which covers delete, delete snapshots, a continue's rewind and a hand-over's rewind. `app.py`'s lifespan calls `one_step.forget_session()` at shutdown. Nothing is written to disk.
- **`too_many_steps`.** Over 2,000,000 parameters (counted on the meta model), more than 5 steps in one request is refused; the hint says to step up one at a time. **Deviation from the ruling:** the limit counts the steps this request must compute, which covers more than a cold start (for example a jump from a kept session at step 1 to step 20). A "Step again" is never refused.
- **The rest.**
  - New `optimiser` excerpt around `make_optimiser`: title "The optimiser, AdamW", in `REQUIRED`, and added to the web's excerpt-name union (`web/src/api/types.ts`; `pnpm typecheck` passes).
  - With clipping off, the arithmetic reads "(clipping is switched off, so the gradient is used as it is)". Otherwise it reads "is within the limit of …".
  - `_claim_next` skips a run whose `queued_since` raises (LabError, OSError, ValueError, KeyError, TypeError), as `queue()` does.
  - The concepts doc's code block now marks "# first half: compute_gradients" and "# second half: update_weights".

## Tests (test_one_step.py now 40; test_queue.py +1)
- The `new_value` checks:
  - on `tok_emb.weight` at its largest |value| (from checkpoint 2), the decay term is more than 0.5% of the step;
  - `value − new_value ≈ step_size + decay` at rel 1e-5, and not ≈ `step_size` alone;
  - the general AdamW test also uses `value − new_value` (rel 1e-4).
- Whole state: after 1 step from checkpoint 2, every tensor of the session model matches snapshot 3. After 2 steps (a continued session), every model tensor and every optimiser `exp_avg`, `exp_avg_sq` and `step` matches checkpoint 4 (atol 1e-6 / 1e-7).
- Sessions:
  - continued (1→2→3) equals cold at 3, with dropout 0 and with dropout 0.2, and takes exactly one step each time;
  - another weight at the same step takes 0 steps and equals cold;
  - fewer steps, another seed or another start each begin afresh (step counts checked);
  - `too_many_steps` on a 3.2M-parameter run;
  - the session is forgotten on continue (through the route), on delete, through `forget_adapters` (and kept for another run's), and at app shutdown.
- Generator:
  - a run started while One step holds its window gets exactly the first-step loss and the checkpoint-1 weights it gets alone. The run is held after building and before its first batch, so unfenced it would draw dropout after the restore;
  - `load_adapter` during the window leaves the answer unchanged (dropout run, cold);
  - the flag is false with a note for a dropout model when a run shares the generator, true for a model without dropout, and true when nothing trains;
  - the worker's `shares_cpu_generator` is true only for a CPU run with dropout.
- The "repeats exactly" tests now forget the session between the two calls, so the second really is recomputed.
- RED evidence: with `train_gpt`'s and `load`'s `with GLOBAL_RNG_LOCK` swapped for private locks, the two generator tests fail (`assert 4.063325881958008 == 4.063454627990723`, and the answers differ). With the lock back they pass. The queued_since test fails without the worker change and passes with it.

## Commands and output
- `cd server && uv run pytest tests/test_one_step.py tests/test_loop.py tests/test_queue.py tests/test_source.py tests/test_docs.py -q` gives `110 passed in 29.35s`
- `cd server && uv run pytest -q` gives `563 passed in 88.38s`, with no warnings
- `cd web && pnpm typecheck` is clean; `ruff check` on the changed files is clean

## Medium "Step again" (6 layers, width 288, context 256, batch 32, CPU, 2 threads)
- Before (recompute everything): about 2.7 s × n; 1 step 2.8 s, 3 steps 8.0 s, 20 steps about 55 s.
- After (kept session): step again to 2: 2.57 s; to 3: 2.73 s; to 4: 2.88 s. Another weight at the same step: 0.01 s.
- A single Medium step is still about 2.6–2.9 s on this container, close to the 3-second budget. About 0.8 s of that is the dropout-off forward pass for `loss_after`.

## Remaining concerns
- Dropout during CPU training cannot be fenced (by the ruling): the sandbox's restore can still rewind a concurrent run's dropout stream. The response flags it, but that run's reproducibility can still suffer.
- The memory for a kept Medium session is about 200 MB with the model and optimiser.
