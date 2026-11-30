# Phase 4B scratch arithmetic

Frozen for independent numerical review. Changes are confined to
`server/modellab/model/encoder.py`, `server/modellab/training/embedding.py`,
the two new `test_embedding_{model,math}.py` modules and
`examples/embeddings/embedding_numpy.py`. The review patch is
`/private/tmp/modellab-embedding-scratch-math.patch`.

## Integration API

- `EncoderConfig(vocab_size, pad_id, dropout=0.0)` has strict fixed architecture
  fields. `asdict(config)` includes architecture `version=1`, one layer, two heads,
  width 32, context 64 and MLP width 128. `ScratchEncoder(config, seed=7)` uses
  FP32 CPU parameters. State dict parameter names are the named modules (for
  example, `tok_emb.weight`, `pos_emb.weight`, `query.weight`, `final_norm.weight`).
- `EncoderTokeniser.fit(text)`, `.to_json()` and `.from_json(record)` use the existing
  sorted character rule, with version 1, `chars`, `unknown_id=0`, `pad_id` and
  `sha256`. `.vocab_size` includes PAD. `.encode(text)` returns `EncodedText`
  with `ids`, token `texts`, `unknown_positions`, `original_count` and
  `.omitted_count`. Use `.token_text(id)` for display. Unseen characters are
  content. PAD is a separate ID and is never inserted by `.encode`.
- `pack_encodings(rows, pad_id, *, pad_to=None)` returns CPU IDs and bool mask
  shaped B×T. `encode_rows(model, rows, *, pad_to=None, trace=False, head=None,
  position=None)` uses the current model mode and grad context. In evaluation
  use `.eval()` and no-grad. Encoder forwards support at most 32 rows, so
  bulk eval should encode each unique passage in blocks of up to 32. For
  tracing, at most four rows. Exposed tensors are `vectors[B,32]`,
  `valid[B]`, `norm[B]`, `count[B]` and optional `trace`. Call
  `output.reason(row)` for `empty` or `near_zero_norm`. A nonfinite
  computation raises `embedding_unreadable`; it is not represented by a
  zero-vector row. Norm validity cutoff is `1e-12`.
- `EncoderTrace.to_json()` emits explicit `shapes` plus IDs, mask,
  `token_embeddings`, `position_embeddings`, `block_input`, `attention`,
  `attention_residual`, `block_output`, `hidden`, `summed`, `count`,
  `mean`, `norm`, `vectors` and `valid`. Both attention axes retain their
  dimension when narrowed: `attention[B,H_SELECTED,QUERY_SELECTED,T]` and
  `head_indices` / `query_positions` identify indices. The other hidden
  arrays are B×T×32. Sums/means/vectors are B×32. `measure_padding(model,
  tokeniser, text, *, pad_to, head=None, position=None)` runs both evaluation
  forwards and returns their outputs, measured maximum absolute difference,
  tolerance `1e-6` and whether it is within tolerance. It restores the previous
  model mode. Where a real trace is needed, use a model loaded for inspection.
- `compare_vectors(first, second, *, coordinate=0)` returns `.cosine` and
  `.contribution`, each nullable. `rank_cosines(query, {passage_id: v, ...})`
  returns `PassageScore(passage_id, cosine, rank, reason)` sorted by descending
  FP32 dot, exact ties by ascending ID, then unranked IDs. Supply a model's
  32-wide FP32 unit tensor or `None` for invalid rows. Rank reasons
  `invalid_passage` / `invalid_query` indicate which side was unavailable.
  For exact empty/near-zero wording use the original `EncoderOutput.reason`.
- `prepare_embedding_data(bundle, *, should_stop=None)` takes an already
  verified frozen `PairBundle`, filters train examples through
  `eligible_candidates`, removes rows without a positive and reviewed zero,
  and raises `embedding_training_ineligible` on empty selection. It checks the
  callback between candidate resolution, fitting and each encoding phase and
  raises the existing `EncodeStopped`. The result has bundle/corpus IDs,
  tokeniser, sorted selected queries and sorted used passages. `train_manifest()`
  returns primitive versioned `fit` (rule, source IDs/versions, SHA of their
  exact original texts), `tokeniser_sha256`, `candidates_sha256`,
  `encodings_sha256`, `pad_id`, fixed `context`, queries with ID/version and
  all eligible positive/negative IDs, retained IDs and actual original,
  kept, omitted and unknown-position evidence, passages with identical
  retained encoding fields, and aggregate `sha256`. The fit uses whole
  original texts of all train passages and the selected train questions in ID
  order within each source type. It excludes held-back and evaluation questions.
  The manifest freezes sufficient evidence to reconstruct exact right-padding
  masks, both independent label masks and sorted candidate columns.
- `EmbeddingUpdateConfig(batch_queries=2, temperature=0.2, learning_rate=0.003,
  seed=7, dropout=0.0)`. Temperature range 0.05–1, dropout 0–0.2 and 1–4
  questions. Chosen LR and seed bounds mirror existing GPT controls,
  respectively 1e-5–0.1 and 0–2**62 inclusive. Saved arithmetic has a 120-update
  ceiling. Scheduled limit (default 24), checkpoint interval (default 12) and
  CPU preset admission are integration-owned. AdamW is the shared optimiser
  with weight decay 0.01 on matrices, betas (0.9, 0.999), epsilon 1e-8 and no
  AMSGrad/foreach/fused. The norm is measured before shared clipping at 1.
- `create_embedding_state(data, config)` returns `EmbeddingTrainingState`.
  `run_embedding_update(state, data, *, trace=False)` updates it and returns
  `EmbeddingUpdate(step, loss, input_tokens, grad_norm, learning_rate,
  duration_seconds, trace)`. The data argument is that state's exact bound
  object. Input tokens count both sides' content IDs, with each distinct
  candidate encoded once. A failed vector check occurs before the optimiser
  and leaves completed step, sampler, dropout generator and weights intact.
  `state.last_metrics` is the actual most recent update's small metrics object.
- `state.snapshot()` returns independent tensors/primitives under keys
  `version`, `completed`, `architecture`, `update_config`, `tokeniser`,
  `train_manifest`, `model`, `optimiser_parameter_names`, `optimiser`, `sampler`,
  `dropout_rng`, `seen_passage_ids` and `last_metrics`. The sampler stores
  epoch, next cursor, permutation and private CPU RNG. The separate CPU
  dropout stream is installed only inside the existing global RNG lock and
  fork. `restore_embedding_state(data, config, snapshot)` rebuilds a fresh
  state and verifies its exact input manifest, settings, architecture/table,
  finite weights and zero PAD row, named and accurately shaped AdamW slots,
  step/cursor/permutation with deterministic sampler state and seen IDs, and
  random-state type/format. Scheduler is absent. The operation accepts own
  versioned snapshots. `load_embedding_encoder(architecture, tokeniser,
  weights)` uses the same saved-weight validation and returns an evaluation
  `(model, tokeniser)` usable for manual text without resolving a live corpus.
- `replay_embedding_update(state, data, *, alternate_temperature=None)`
  returns `(standard, alternate_or_None)` as actual update results using the
  same function as the live trainer and independent clones of the complete
  saved state. Outer integration checks the actual final scheduled step.
  Supply an autograd context for these updates. `UpdateTrace.to_json()` includes
  version, exact batch padded IDs and content masks, independent allowed and
  positive masks, cosine matrix, temperature, both sides' vectors and
  objective (both logsumexp terms, probabilities, positive mass, per-query
  loss and mean). Its coordinate includes the first sampled question's final
  retained token ID at column 0, true gradients before/after clipping, weights
  before/after and signed change. Separate replay clones use identical
  masks, candidate order and dropout draws even when temperature changes.
- The NumPy CLI expects a JSON envelope
  `{"version":1,"pooling": encoder_trace.to_json(), "update": update_trace.to_json()}`.
  It independently verifies row-count/mean/norm/vector, raw summed values,
  full-space cosine, both masked logsumexp terms, allowed probabilities,
  positive mass and loss. Ordinary absolute tolerance is 5e-6, while a raw
  sum uses 5e-6 per content row. There is an explicit separate `--hand-example`
  and no generated substitute for a missing/invalid measured file.

## What integration still owns

Verified frozen bundle resolution, split inventory, seal/privacy evidence,
outer checkpoint version/run/step and full settings, the approved self-contained
canonical corpus/labels, selected schedule and verified descriptor versions,
archive/Continue proof and rewind integration, shared worker queue, phases and
exit handling, API and Lab interfaces, read-only inspection slot, scheduled
evaluation/metrics and final-run restrictions and the public scratch CLI.
Evaluation needs the actual split/query inventory and grade joins from Phase 4A;
arithmetic ranks accept only vectors and IDs. No production queue/API, UI or
checkpoint storage changes were made here. No pinned Outpost material was read
for this arithmetic-only task.

## Verification

Environment prefix from the current checkout, before every server command:

```sh
export PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server
export UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1
cd /Users/tylerallen/Documents/projects/outpost-model-/server
uv run --offline pytest -n0 -q tests/test_embedding_model.py tests/test_embedding_math.py tests/test_embedding_corpus.py tests/test_gpt.py tests/test_docs.py
```

Final command passed **97 tests in 2.58 s**, including 17 scratch tests.
Initial 13 failed on the missing arithmetic modules (red log
`/private/tmp/modellab-embedding-math-red.log`). Additional red tests exercised
missing NumPy CLI, missing independent model loading, wrong corrupt-tokeniser
error type, and an actual valid 64-token trace whose FP32 raw sum crossed the
original absolute tolerance. The focused suite verifies bidirectional padded
attention, empty/near-zero norms, UNK and U+FFFD separation, held-back Unicode,
per-query grades, allowed and excluded gradients, exact ties and negative
scores, genuine clipped AdamW coordinates, dropout replay and corrupt saved
state refusal. A 40-candidate test compares bounded chunks against independently
scored single passages with dropout off. With dropout on the chunk recipe is
fixed and the same draws replay from saved state. Full phase gates belong to
the controller.

Disposable subprocess evidence is in
`/private/tmp/modellab-embedding-scratch-evidence.AW8sTr/`. It used verified
authored bundle publication and reload in a newly created offline data directory.
Three separate Python processes invoked the same `control`, `resume` and
`maximum` modes of `/private/tmp/modellab-embedding-scratch-probe.py` through
`uv run --offline python`, with separate NumPy CLI invocations on the observed
trace and on `--hand-example`. Darwin arm64 CPU, Python 3.15.2, PyTorch 2.15.0,
NumPy 2.5.5, one intra-op thread. Evidence files are `control.json`,
`resume.json`, `maximum.json`, `trace.json`, `numpy.json`, `hand-example.json`.
The public integration CLI is still to be built. No claim is made about its
run lifecycle or the eventual retrieval results.

- Authored data had 3 training questions, 7 used passages and 51 IDs. Dropout
  was 0.15. Update 1 used 561 content tokens, loss 1.3323581218719482 and
  gradient norm 0.5786490256298421. The completed checkpoint file was
  **236,845 bytes**, SHA-256
  `f78bc36102c87ae5b4763597d83af7d4ab5e9a640a8df6db60d341ca7d67afb4`.
- Standard replay, live update and the separate resumed process took the
  short tail `replay-observations` batch with 6 distinct candidates and 436
  tokens, loss 1.7539188861846924 and pre-clip gradient norm 1.6889820654929295
  at step 2. Coordinate gradient went from -0.0011450196616351604 to
  -0.0006779343821108341 after clipping. Its real weight moved from
  0.4980852007865906 to 0.49796345829963684. Both processes produced bitwise
  equal weights, AdamW moments/steps, and both RNG states. The step-1 file
  hash did not change. Temperature 0.7 replay used the same initial coordinate
  and cosine with loss 1.7747514247894287.
- A real padding comparison added pads up to width 64 and measured maximum
  absolute vector difference 4.470348358154297e-08. The NumPy trace's measured
  retained counts were 55 and zero, the coordinate-31 mean of the first row was
  -0.032550300454551526, first nonempty norm 1.1422081831855069, and first
  update cosine 0.7752968018574573. NumPy independently reproduced the two
  logsumexp terms 5.578332935535075 and 3.8244139985862717 and loss
  1.753918936948803. Maximum absolute deviations were 1.978594809770584e-06
  in raw hidden sums, 3.5559589162126315e-08 in other pooling values and
  5.5077741367703936e-08 in objective values.
- The synthetic sizing probe used exactly 8,192 token IDs with authored-size
  row metadata and a real AdamW update. It measured **1,107,840 model tensor
  bytes**, **2,215,760 AdamW tensor bytes**, **3,323,600 combined tensor bytes**
  and a **3,471,325-byte numerical snapshot file**. This sizes numerical
  allocation only. Volume of full corpus rows and prepared labels grows
  separately. Combined maximum measured model/optimiser storage plus an 8 MiB
  canonical corpus is already 11,712,208 bytes before mirrors/metadata.
  Controller's 32 MiB outer read cap ruling covers that arithmetic boundary.

No changes after writing this report before independent review.

## Independent review correction 1

Both review findings reproduced on unchanged sources. The real finite extreme
first moment passed restoration and the next update initially returned success.
The FP64-default environment initially wrote its own FP64 step slots, then
rejected them on restore. The two regression tests failed for those reasons
in `/private/tmp/modellab-embedding-scratch-math-fix1-red.log` before the patch.

The scratch update now copies its previous weights and AdamW slots, runs real
AdamW, and checks the resulting weights and all slot tensors for finiteness
before committing any update counters, sampler, dropout bytes, metrics or
seen IDs. A failed proposal restores the previous weights and AdamW state
and raises `embedding_unreadable`; gradients and caller's model mode are also
preserved. The extreme-moment regression compared the complete recovered
weights and moments bitwise with its prior snapshot, compared all sampler
fields, both RNG byte tensors and metadata, and re-opened that same step.
The saved state at the failed boundary remains available even if choosing
that specific extreme optimizer state again would produce the same refusal.

The first real AdamW update now creates FP32 CPU step slots explicitly along
with its FP32 moments. The shared AdamW implementation still computes the
actual update. Step-zero snapshots still have empty AdamW state. The code
does not change the caller's default dtype and the canonical snapshot
schema, public API and size remain unchanged. The shared clipping helper
sums scalar norms in the ambient default's dtype, so cross-default norm
values can differ at floating-point rounding scale. The restart comparisons
hold the environment fixed for each control/resume pair.

Final affected suite rerun passed **99 tests in 3.07 s**, including the two
new regressions (same 97 prior checks). Log:
`/private/tmp/modellab-embedding-scratch-math-fix1-check.log`. The patch
reverse-applies in check mode to the two scoped working files. The original
five-file patch remains the pre-correction candidate at
`/private/tmp/modellab-embedding-scratch-math-fix0.diff`. The scoped
correction patch is `/private/tmp/modellab-embedding-scratch-math-fix1.diff`.

Real fresh-process control and resume reran independently under FP32 and
FP64 defaults, each with dropout 0.15, in two new temporary offline roots
under `/private/tmp/modellab-embedding-scratch-fix1-evidence.rcxvvr`.
Both pairs reproduced the same next batch, coordinate, loss
(1.7539188861846924), bitwise weights and AdamW slots, and both RNG states
with unchanged step-1 files. Both saved canonical FP32 AdamW step scalars.
The observed pre-clip norm was 1.6889820654929295 under FP32 default and
1.6889820235857254 under FP64 default, each reproduced exactly by its
resumed process. Both authored files were 236,845 bytes. The 8,192-ID
maximum probe again measured 3,323,600 model/AdamW tensor bytes and a
3,471,325-byte numerical snapshot. Both exports passed the NumPy CLI with
the same reported maximum deviations as the original evidence.

`float32/` and `float64/` each hold the generated control, resume, NumPy
and trace evidence. The environment prefix and locked runtime are the same
as above. The launcher `/private/tmp/modellab-embedding-scratch-dtype-probe.py`
invoked the same underlying probe in separate processes with explicit
`float32 control`, `float32 resume`, `float64 control` and `float64 resume`
arguments plus the respective offline directory. It asserted that each
caller's global dtype was preserved and independently reloaded the saved
AdamW scalars to check FP32.

The correction is frozen for scoped review. No integration edits or commit.
