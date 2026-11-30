# Scratch encoder backend integration

Frozen on main at base `d62495b` for independent rereview. The scoped patch is
`/private/tmp/modellab-embedding-scratch-integration.diff`. It reverse-applies
in check mode to the 17 candidate files, listed with their content hashes in
`/private/tmp/modellab-embedding-scratch-integration.sha256`. The frozen
HTTP contract is `/private/tmp/modellab-embedding-scratch-integration-api.md`.
The original 16-file candidate is retained as
`/private/tmp/modellab-embedding-scratch-integration.prefixed.diff`. Reviewed
arithmetic, corpus code and the owner app were untouched.

## Implementation

- The registry exposes the CPU scratch embedding kind and its actual settings,
  token table and pooled-text adapter. Its ordinary forward supplies genuine
  token/position, attention and residual captures without logits. Old GPT calls
  retain their dataset/tokeniser settings and reader path. The embedding
  estimates use the verified bundle, measured fitted vocabulary, fixed
  parameter count and per-file estimate. The GPT losses and training-provenance
  routes refuse the encoder with a destination in Embeddings.
- HTTP and app-owned Python admission use the same normal worker admission and
  capacity checks. The existing queue resolves a separate typed immutable
  embedding input before the legacy GPT input lookup. Queued handover and
  Continue re-read the saved catalogue bundle. The fit and retained IDs come
  from the reviewed numerical code. The compact run record binds the original
  bundle, corpus, privacy, tokeniser, candidate/split evidence and placement
  label.
- Full version-1 files contain the canonical checked bundle including all
  labels, the exact prepared training manifest, model and AdamW state,
  schedule, both private random states, sampler cursor/order, seen passage IDs
  and last measured update. Step zero is a real file. Scheduled and stop saves
  use the ordinary checkpoint publication and storage journals. The exact
  train/validation observation is stored with the weights and its checksum
  covers the observation and all saved model tensors. The rank refresh event
  follows checkpoint publication and contains only safe counts. Missing or
  damaged observations are unavailable. Final rank data is computed only on
  explicit request with the two steps already fixed and the run finished or
  stopped. Its results are separate from the automatic observations.
- Continue restores the full typed state through the 32 MiB weights-only
  descriptor reader before rewinding. While holding the worker lock it
  rechecks the admitted configuration, inputs, selected saved step and
  descriptor version, then passes the prepared state once to the training
  loop. Missing or damaged inputs and replaced files leave history intact.
  Read-only inspection in a connected archive uses the existing descriptor
  paths. Resume requires the ordinary restore first.
- Inspect, replay and Evaluate share a bounded slot and strictly validate their
  requests. Each returned revision is verified against the current run and
  storage after computation. Evaluate captures both versions first and discards
  its first model before rebuilding the second. All three require saved
  private confirmation before loading. A bare manual embed may reopen the
  copied weights/tokeniser even if the catalogue bundle is gone. The manual
  HTTP trace then exposes no rank observation, and saved question/passage
  inspection, replay, comparison and Continue require the verified bundle.
- `Lab.train_embedding` and `Lab.resume_embedding` wait for ordinary
  worker settlement. The app-owned Lab receives the existing worker.
  Standalone training needs an explicit offline working directory and uses the
  same worker class there. The CLI offers standard train, resume, inspect,
  next-update and evaluate operations and writes the combined NumPy exercise
  input only to an explicit new file. Private file output additionally needs
  acknowledgement. Same-root cross-process concurrent training is outside
  the existing in-process worker contract.

## Verification

Initial twelve integration tests failed for the missing kind and admission
path. The initial three Lab tests caught missing methods and the GPT data-key
fallback. Later corrupt-state tests exposed the underlying numerical reader's
generic checkpoint error code. The integration reader now reports those
failures in the dedicated structured form without changing numerical code.

The final affected suite passed **244 tests in 52.60 seconds**. It includes
34 scratch integration tests, the math/model and corpus suites, GPT
admission/queue/kinds/Lab/lesson regressions, archive storage and teaching
documentation checks. The logs are
`/private/tmp/modellab-embedding-scratch-integration-red.log`,
`/private/tmp/modellab-embedding-scratch-integration-lab-red.log`,
`/private/tmp/modellab-embedding-scratch-integration-paths.log`, and
`/private/tmp/modellab-embedding-scratch-integration-final.log`.
The mixed GPT/encoder/GPT test ran both actual train functions, with one peak
active trainer and FIFO handover. Other checks cover abandoned queued scans,
offline placement, a missing bundle, a forged sampler cursor, PAD/manifest,
tokeniser/corpus edits, descriptor replacement before Continue and between
evaluation arms, private access, the size limit, absent observations, and
direct GPT-only refusals. The full product gates and independent review remain
with the phase controller.

The current checkout was selected explicitly using
`PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server`,
`UV_NO_SYNC=1`, `UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache`,
`MODELLAB_THREADS=1` and `uv run --offline`. The runtime was macOS 15.6.1 arm64,
CPU, Python 3.15.2, PyTorch 2.15.0 and NumPy 2.5.5.

## Real offline runs

The disposable evidence root is
`/private/tmp/modellab-embedding-integration.0N9C6s`. The probe is
`/private/tmp/modellab-embedding-integration-probe.py`. It used the real
TestClient application and the public CLI, with fresh Python processes.
Only generated lab fixtures and a copy of the already verified pinned stage
were used.

- Authored bundle `pair_7babd839245764c6fa2f41246e2b2d887073bd2942428b47a87436170b27164e`,
  source revision `authored-1`. There were three supervised train questions,
  seven used passages, 51 IDs and 16,448 parameters. Run `cf0b16d1940d` used
  four updates, save interval 1, dropout 0.15, seed 7, two questions per update,
  temperature 0.2 and fixed learning rate 0.003. The worker measured 0.5731 s,
  step 0 was 142,945 bytes and step 4 was 290,669 bytes. Train success@3 changed
  from 2/3 to 3/3 and validation from 1/2 to 0/2. The selected train question
  `replay-observations` moved from rank 5 to 2 on seven judged passages.
  Explicit held-back `mark-wet-arrivals` stayed rank 1. Both rank responses
  matched exactly between CLI and HTTP. Replay matched exactly except the
  measured execution time. The verified NumPy JSON trace reproduced the actual
  masked objective with maximum difference 5.51e-8 and raw hidden sums within
  3.58e-7 for this input.
- For the restart control, three independent actual stops at update 1 were
  followed by fresh CLI resumes in local storage, restored archive, and named
  storage. All matched all 20 weights, all 20 AdamW parameter slots, both RNG
  byte tensors, seen IDs and saved evaluation at update 4. Both earlier files
  retained their original SHA-256 in every placement. The first resumed update
  used `replay-observations`, six candidate passages and 436 input pieces.
  Loss was 1.7539188861846924 and the pre-clip norm 1.6889820654929295.
  A separate fresh worker probe recorded the actual first resumed update and
  matched its batch IDs, masks, cosines, objective, gradients and AdamW
  coordinate to both the control replay and the pre-stop-step replay.
  The connected archive served the same trace under a different descriptor
  revision, refused Continue while archived and resumed after restore. The
  named location kept its “Scratch weights” label and exact full checkpoints.
- Pinned bundle `pair_3a53f65b2a1f1cd23c0e2db69e940765668bd22bea35a90b49b9710cad708659`,
  pinned Outpost documentation revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`.
  The staged copy was verified offline. It contained 6 families, 10 sources,
  48 passages, 34 questions and 54 sparse grades. Nine eligible train
  questions with permitted reviewed zeros used 13 train passages. The 79-ID
  model had 17,344 parameters. Run `85108efb20b8` used the 24-update CPU
  defaults. The observed worker time was 0.7978 s for this run. Steps 0, 12 and
  24 measured 241,505, 397,229 and 397,229 bytes respectively. Train success@3
  changed from 1/9 to 5/9, while validation moved from 7/22 to 5/22. Automatic
  scoring omitted 5,916 train and 12,532 validation passage characters after
  the model prefix. Neither split recorded unknown pieces or invalid vectors
  in this specific run.
- After removing only the disposable staged source folder, both the public CLI
  and HTTP API explicitly compared the pinned final question
  `weak-messages-1` on steps 0 and 24, reopening the canonical lab bundle.
  One of three candidate passages was graded. The first known answer stayed
  rank 2, and the scores omitted 1,553 passage characters. Final was absent
  from the automatic observations at both steps. These weak heading labels
  are development evidence for the recorded selection.

The disposable subprocess harness emitted the existing Starlette TestClient
advisory about the httpx package. No additional package was installed.

## Independent review correction 1

Addressed all five findings in
`/private/tmp/modellab-embedding-scratch-integration-review.md`. The fix-only
patch is `/private/tmp/modellab-embedding-scratch-integration-fix1.diff`,
against the original frozen 16-file backend and unchanged base `RunStore`.
The combined patch and all 17 current hashes were verified against the
working tree. There are no production changes in the numerical or corpus files
already reviewed.

1. **Offline worker ownership.** A standalone Lab claims the resolved data
   directory's filesystem identity before starting any recovery or worker.
   The second call receives structured `embedding_offline_root_busy` with
   409 and leaves the first run active. This was reproduced and verified on
   the same Lab object and two separately opened Labs through a symlink
   alias. Sequential reuse works. Existing app-owned Lab calls still use the
   app's worker. The ownership claim protects this in-process worker
   contract. Standalone CLI use still requires an offline directory.
2. **Missing latest committed save.** The scratch loop records the latest
   checkpoint receipt in run status immediately after the shared publication
   returns and before either event or metrics announcement. RunStore reads
   that receipt independently of current checkpoint files. Immediate and
   queued Continue perform the same check before opening the saved state,
   and repeat it at handover before rewind. A missing recorded latest full
   save returns `embedding_checkpoint_missing` with 409 and retains
   history, even if an older save is still present. A queued Continue that
   loses the required file is marked failed with the same reason. A stopped
   run that never saved still starts at its initial state. The existing
   checkpoint announcement is used as fallback evidence for an earlier
   unshipped record without the status receipt. A published file remains
   readable even if its announcement were interrupted. As with the ordinary
   local store, loss of a newly published file before its independent
   receipt or announcement could be recorded leaves no durable record of
   that publication.
3. **Observation binding and shape.** The checkpoint checksum covers the
   observation, actual weights, kind, exact run and step, and complete run
   configuration with the verified bundle and training/split judgement
   evidence. The reader checks every measured question's real membership,
   version, fixed inventory and grade coverage. It checks known-answer
   eligibility, rank range, aggregate counts/rates and the saved prefix and
   unknown-piece counts against the frozen tokeniser and bundle. Invalid
   vector totals are bounded by the actual inventory. A genuine measurement
   and its unmodified checksum copied from an identically weighted relabelled
   run now yields an unavailable observation. Recomputing the checksum
   on invalid question/count data also leaves the observation unavailable.
4. **Held-back questions in Inspect.** Either explicitly identified final
   question requires a finished or stopped run before the model is opened
   and requires the same status before returning. Ordinary manual text
   remains available in an active run. The test suite pauses a real run,
   checks both sides and verifies the settled path, then forces a status
   change during a separate read to exercise return-time refusal.
5. **Publication revision.** The writer records the identity of its open
   temporary file. After normal publication and ordinary progress reporting,
   the refresh path verifies that the selected file is that file, reopens
   and validates the exact checkpoint and its bound observation, and
   rechecks the current descriptor version just before emitting counts from
   the verified record. A substituted or damaged file stops refresh and
   surfaces `checkpoint_changed` without replacing the saved step. Tests
   replace the file immediately after normal publication and again with
   identical bytes from a checkpoint-event subscriber.

The original 11-case focused correction invocation produced 10 expected
failures, with the genuinely unsaved control passing. The malformed
observation regression failed separately on the old observation reader. The
failing logs are
`/private/tmp/modellab-embedding-scratch-integration-fix1-red.log`,
`/private/tmp/modellab-embedding-scratch-integration-fix1-shape-red.log` and
`/private/tmp/modellab-embedding-scratch-integration-fix1-publication-red.log`.

With the current-checkout environment above, this focused gate passed **268
tests in 42.34 seconds** with exit 0. It covers 48 scratch integration cases
and the affected GPT, queue, lesson, storage, placement, model, corpus and
documentation suites.

```sh
cd /Users/tylerallen/Documents/projects/outpost-model-/server
env PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 \
  uv run --offline pytest -n0 -q \
    tests/test_embedding_training.py tests/test_embedding_math.py tests/test_embedding_model.py \
    tests/test_embedding_corpus.py tests/test_docs.py tests/test_runs_api.py tests/test_queue.py \
    tests/test_kinds.py tests/test_lab.py tests/test_training_lesson.py tests/test_storage_runs.py \
    tests/test_locations.py
```

The result is in `/private/tmp/modellab-embedding-scratch-integration-fix1-final.log`.
The phase controller ran the full pre-fix gate independently. The corrected
full gate and independent rereview remain with the controller.

Real authored and pinned acceptance was repeated in fresh processes at
`/private/tmp/modellab-embedding-integration-corrected.xXaapG` with the same
pinned runtime. The authored run `3df1494e9229` saved exact steps [0, 1, 2, 3,
4]. Local, archived/restored and registered named runs again reproduced all
20 model tensors and all 20 AdamW slots, both RNG states and the step-four
observation. First resumed loss was again 1.7539188861846924 and both
earlier checkpoint files retained their hashes. NumPy, authored next-update
and authored explicit final CLI/HTTP comparison agreed. The pinned run
`14707f701799` saved [0, 12, 24], reopened its immutable bundle after removal
of the disposable stage, and returned rank 2 at both steps for
`weak-messages-1` identically through CLI and HTTP. One of its three
final candidate passages was graded. No owner data, network access, Outpost
runtime or live app changes were used.
