# Phase 4B scratch integration — existing worker, verified saved steps and Lab

Start after Phase 4A gates and the scratch numerical model API is reviewed.
Use the inspected core environment. Paths include
`kinds/{base,registry,embedding_kind,routes}.py`, `training/{worker,routes,embedding}.py`,
the existing RunStore/event contracts, `lab.py`,
`embeddings/scratch_inspect.py` and a small route module for scratch endpoints.
Add `tests/test_embedding_training.py` and `examples/embeddings/scratch.py`.
No dependency on MiniLM, Outpost runtime, a second job queue or downloads.

## Admission and ownership

- Register `EmbeddingKind` with ID `embedding`, `capabilities=["embed"]`,
  its own Inspect/Evaluate destination, and no GPT-only abilities. Add an
  optional `EmbeddingAdapter(ModelAdapter)` protocol with
  `embed(text, *, trace=False)` and a small capability check. `forward` returns
  honest real embedding/attention/residual captures for supported parts and
  no logits. `embedding_table` is the token table, not the sentence vectors.
  Existing adapters do not have to implement embed. Use explicit kind choice
  on Train and advertise actual fields in `GET /api/kinds`.
- Continue using `POST /api/runs` with `{kind:"embedding",config}`. Settings
  are a required existing `pair_bundle_id`, CPU preset, bounded updates
  (default 24, 1–120), `batch_queries` (1–4, default 2),
  `checkpoint_interval` (default 12), temperature, dropout, learning rate,
  seed, and optional `checkpoint_location_id`. Fix width, heads and context
  to the model brief. Pin remaining AdamW constants and clip norm (default
  1), no scheduler necessary for the short preset. Strictly reject
  unsupported device/shape or caller-supplied evidence. Keep the ordinary
  GPT dictionary and catalogue lookup behaviour. The estimate branch uses
  the verified bundle when selected for actual tokeniser size, parameter
  count and per-checkpoint bytes, and no GPT token-window data estimate.
- Route all starts through existing queue capacity first, normal checks and
  the normal shared `TrainingWorker.create_runs` batch. Add bounded typed
  `EmbeddingInputs` to existing `TrainInputs`/ `TrainContext`; a small
  dispatcher resolves the embedding kind before falling back to today's GPT
  `prepare_inputs`. Use this same dispatcher in admission, queued handover
  and Continue. Keep GPT's tokeniser and dataset slots independent. Never
  call live dataset/tokeniser lookup or delete-reference logic on pair IDs.
  Passing an embedding input alongside ordinary GPT input fields is invalid.
  The existing queue rechecks capacity under its lock and stops an abandoned
  queued start. Check the existing cancellation callback between validation,
  fitting and encoding phases. Allow mixed queued GPT/embedding runs on that
  single worker and prove one active training thread.
- `resolve_embedding_inputs(data_dir, bundle_id, *, should_stop=None)` calls
  `load_pair_bundle`, uses `eligible_candidates` and the Phase 4A inventory
  resolver. Re-read/verify immutable contents at queued start and Continue.
  An eligible query needs ≥1 positive and ≥1 reviewed zero. Refuse an empty
  training selection before creating a run. A missing validation/final split
  stays absent in results. Keep model and optimiser creation separate from
  inputs. Capture a compact server-owned `embedding_input_evidence` in
  stored run settings, with schema version, bundle and corpus identity,
  corpus label/privacy, per-split membership and evidence digests,
  judgement digest and train-prefit tokeniser/encoding/candidate digests.
  Do not masquerade as a GPT dataset provenance record. Restrict privacy by
  the recorded bundle flag, even if the live bundle later becomes unavailable.
  All immutable identities are derived by the server. Preserve named
  checkpoint-placement labels in the run record.

## Checkpoint and evaluation evidence

- For every saved step use `RunStore.save_step(run.id,"checkpoints",step,writer)`
  and the shared tensor writer that supports local/descriptor placements.
  Fresh starts may save step 0 before the first update, unless stopped first.
  Save scheduled and final checkpoints, and the last completed weights on
  stop if that step was not already committed. Never replace a committed
  step merely to recover an event. Pause and stop at update boundaries.
  Save before publishing its `run.checkpoint`, scheduled `run.step` and
  embedding evaluation events. Other true intermediate `run.step` rows may
  show unsaved progress and are handled by existing rewind.
- Payload is a versioned tensor-and-primitive full file with kind, run ID,
  exact step, full recorded settings, model and AdamW state, fixed schedule
  metadata, encoder tokeniser/table/hash and pad ID. Freeze `train_manifest`
  with sorted query ID+version, exact positive/negative passage IDs, retained
  integer IDs for each training query/used passage, prefix counts, and digests.
  Store epoch/permutation/cursor/generator state, CPU dropout generator state,
  seen-in-update passage-ID set and last checkpoint update metrics if any.
  The entire immutable corpus/judgements and split digests bind later
  validation/final scoring; evaluation inputs are encoded with this frozen
  tokeniser. No held-back rows enter optimiser or sampler. Prepared tensors
  with different IDs, padding, labels or tokenizer bytes must fail verification.
- Save a small `embedding_evaluation` record atomically with the actual
  checkpoint's weights before announcing the measurement. It contains
  version, exact step, evaluation recipe and split inventory digests,
  finite examined-query counts, number with a known grade-2/3 answer in the
  measured inventory, success@3 numerator/denominator and per-query first
  known-answer rank as nullable. Evaluate train and validation only during
  training. Default candidate inventory is that split intersected with the
  query's declared inventory, in stable ID order. Rank all available candidates
  by cosine using current weights, frozen tokeniser, evaluation mode and
  no RNG consumption. Rank curves refer to the full fixed inventory even if
  the UI shows only top rows. With partial judgements report first **known**
  answer and actual judged coverage. With zero eligible queries return a
  zero denominator and null rate. Missing grades never become negatives.
  Explicit no-answer rows can be inspected but do not count towards
  success@3. No abstention/false-positive claim without a threshold.
- Bound automatic evaluation to Phase 4A maxima (≤512 passages, ≤200
  queries) and encode each unique passage once in blocks of at most 32
  rows. No full attention trace for bulk scoring. Record actual omitted
  suffix/unknown and invalid-vector counts in the evaluation recipe/evidence.
  Leave final out of automatic evaluation and tuning. An explicit post-run
  final query may be measured after the arm/checkpoints have been chosen,
  labelled held-back authored/development evidence; formal multi-run
  comparison belongs to Phase 4E.
- Add a small `run.embedding_eval` event only after the checkpoint commits.
  Its run ID, exact step, verified opaque revision and safe aggregate counts
  suffice to invalidate/refresh the relevant Embeddings view. No training
  text, prompts or large arrays in the event. Existing `run.step` reports
  actual contrastive loss, input-piece throughput, LR and before-clipping
  gradient norm. Do not publish a GPT `run.eval` for an encoder. The
  checkpoint stays authoritative if event publication is interrupted. Do not
  borrow a nearby evaluation from metrics.jsonl.

## Continue, read and compare verified files

- Extend the existing two-phase Continue proof minimally for this second
  built-in. `_prepare_continuation` verifies bundle/evidence and loads/validates
  the complete latest saved state before rewind, inside a verified
  `RunStore.open_step(full_checkpoint=True,require_settled=True)` read. Reuse
  `read_checkpoint_with_version`, weights-only load and size cap (32 MiB,
  including optimiser and training IDs). Check exact supported configuration,
  kind, run, step, tokeniser and manifest before rebuilding and restoring.
  Check LR, dimensions, mask, RNG and sampler state fit their defined ranges.
  Retain the prepared state, config and exact descriptor version. Under the
  worker lock recheck the same admitted config/step/evidence/file version before
  `RunStore.rewind`. Pass the already restored typed embedding state once to
  the train context. Keep GPT's existing verification intact. A refused or
  stale Continue consumes no history and does not start an update. Use the
  existing local requirement for archive resume and allow read-only
  inspection in a connected archive. The normal archive/restore and
  named-placement journals remain in charge. No new archive format.
- Use the same verified reader/rebuilder for `EmbeddingKind.load`,
  `Lab.load_embedding` and the embedding endpoints. Load on CPU; make this
  built-in use the pinned descriptor path for eagerly consumed weights as
  GPT does, leaving plugin copy semantics unchanged. For revision-sensitive
  responses, bypass the path-only adapter cache, obtain the actual descriptor
  version and recheck before returning. Open explicit full step numbers
  (including 0), no nearest substitute. For comparisons capture both versions
  before either tensor read, release first model before second, and recheck
  run, storage and both checkpoint versions at the end. A missing bundle
  prevents corpus results and resumption. A manual `embed(text)` can use
  saved tokenizer and weights when the corpus's source directory is offline.
- `Lab.train_embedding(pair_bundle_id,config) -> str` uses the same
  validated admission helper, worker and trainer, waits to settle and returns
  the actual run ID on finish or deliberate stop. An app-owned Lab must use
  the app's worker. A standalone call for an explicitly selected offline
  working data directory starts that directory's existing `TrainingWorker`,
  not a process-independent or embedding-specific scheduler. The core
  app's worker is in-process; CLI examples use a distinct offline directory
  and show that constraint explicitly. Never use a live root as a standalone
  fallback. A keyboard interrupt requests standard Stop before shutdown.
  On refusal/failure show structured reason and any created run ID. Add
  `Lab.load_embedding(run_id,step=None) -> EmbeddingAdapter` for the exact
  saved embedding step. Existing Python GPT `load/text/trainer` methods
  keep their contracts and refuse an embedding kind before GPT file/key
  assumptions. Existing `Lab.evaluation` can remain the GPT row reader.
- CLI in `examples/embeddings/scratch.py` takes explicit `--data-dir`. Use
  commands `train --bundle ID`, `resume --run ID`, `inspect --run ID --step N`,
  `next-update --run ID --step N`, and `evaluate --run ID --earlier N --later N
  --query ID`. Use the same Python helpers and RunStore. Support an explicit
  machine-readable trace output for the NumPy exercise. No installer or
  duplicate training loop. File outputs require an explicit destination and
  private-output acknowledgement when appropriate.

## HTTP messages for Phase 4B UI

Freeze exact fields in the integration report before UI implementation. Use
strict request shapes and `Cache-Control: no-store` for evidence. A shared
bounded inspection slot guards CPU time. Always check saved privacy before
returning text, model traces, corpus excerpts or derived results.

| Endpoint | Minimum request and result |
| --- | --- |
| `POST /api/runs/{id}/embedding/inspect` | `{step,input,against?,head?,position?,coordinate?,pad_to?,confirm_private?}`. `input` or `against` is a discriminated `{kind:"text",text}` (≤1,024 UTF-8 bytes), `{kind:"query",id}` or `{kind:"passage",id}` of the saved bundle. Return exact step/revision, input provenance, retained pieces/mask, requested real trace, vector status, coordinate contribution and full cosine if both vectors are valid. A padded rerun reports its actual difference. |
| `POST /api/runs/{id}/embedding/next-update` | `{step,alternate_temperature?,confirm_private?}`. Clone selected checkpoint state and run the same next update on that copy. Return actual query/candidate IDs and known masks, cosine matrix, temperature-adjusted probabilities/loss and one gradient/AdamW coordinate. Alternate replay uses a second clone. A final step has no next scheduled update. |
| `POST /api/runs/{id}/embedding/evaluate` | `{earlier_step,later_step,query_id,top_k,confirm_private?}`, exact ordered steps and `1≤top_k≤10`. Return both exact revisions, verified checkpoint observation summaries, fixed query/version, inventory digest and actual model-only ranks for that selected query. Recompute full-space scores for both phases on the same candidate inventory, show grade or null and actual seen-in-update flags. Include answer status/coverage and counts, labelled clipping/unknown/invalid reasons, and original Phase 4A source links. Read train/validation checkpoint observations at their exact steps. Explicit finals are separate post-run evidence. |

Review endpoint errors for wrong kind, changing/unavailable checkpoint,
busy, bad inputs and disconnected archive. Route storage and privacy
problems through normal LabError; no fallback sample/illustration. Existing
generation/Chat already uses `require_generating`; existing Surprise,
Timeline, attribution, walkthrough, one-step and snippets use abilities
or GPT checks. Test their direct embed-only rejection and exclude encoder
from generation model lists. An embedding run cannot supply the GPT
loss/sample comparison on `GET /api/runs/{id}/losses`. Refuse that
combination with the existing structured ability error and point to
the exact-run embedding evaluation. Preserve all other callers. GPT's general `/api/inspect` can use honest
supported tensor captures if retained, but cannot answer odds, logit lens,
perplexity or other generating parts. Keep existing errors and GPT callers.

## Red tests and acceptance

- Red `/api/kinds` and admission tests assert an embedding kind, viable
  immutable corpus admission with no ordinary datasets, and a real 0 and
  later full save. Queue with a GPT training/queued neighbour, stop or pause,
  and assert the normal queue order and one worker. Test invalid corpus,
  illegal masks/settings/IDs, offline placement, private confirmation
  before load, and emit `run.embedding_eval` only after the exact observation
  is visible. Missing or corrupt observation stays unavailable.
- Use distinct fresh processes to train a control, train/stop matching
  run at a deterministic real boundary, resume from the exact file, and
  load and compare. First resumed batch IDs, loss and model tensors must
  match in the controlled CPU environment. Include nonzero dropout,
  queue handover, checkpoint replacement after validation, bad tokeniser/
  corpus/cursor evidence and older checkpoint preservation. Repeat with
  archive/restore and a registered named checkpoint folder.
- Verify the identical next-update and held-back results through the
  command line and API. Use real authored and eligible pinned Outpost
  weak-supervision bundles, record actual training and scoring counts and
  byte/time/device/environment metadata. Report unavailable data honestly.
  Use explicit current-checkout `PYTHONPATH`, `UV_NO_SYNC=1` and the shared
  offline uv cache. Pin `MODELLAB_THREADS=1` for the bitwise restart control
  and report the real environment. Full gates and review belong to the
  phase controller.
