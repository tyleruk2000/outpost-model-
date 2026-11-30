# Phase 4B scratch encoder interface readiness

Read-only audit of the learner brief, provisional scratch API and approved math
at `d62495b`. Wait for the reviewed integration contract before building. The
owner app at `7c61940` and sibling Outpost were untouched. File paths below are
relative to the lab repository.

## Train and the Prepare evidence

- `web/src/features/train/TrainScreen.tsx:38–140` mounts kind, dataset and
  tokeniser reads together, selects `kinds.data[0]`, and hides all training UI on
  GPT data failure. Put the kind picker before kind-specific children. Use the
  `gpt` ID by default and on guided experiments. Keep `TrainingLesson.tsx` on
  its own route. An explicit unknown kind shows an unavailable selection.
- Mount the existing `TrainForm.tsx` and `Experiments.tsx` only for their GPT
  paths. The embedding form reads kinds and Phase 4A corpus catalogue/detail
  independently. Read an explicitly requested bundle ID directly so paging the
  catalogue cannot make it disappear or substitute another. Link Prepare to
  `/train?kind=embedding&bundle=<pair-id>`. Use actual counts and a selected
  question's returned eligible positive/negative IDs for the prediction.
- Reuse `SettingRow.tsx`, `form.ts`, `storage/locations.ts`,
  `locationsQuery` and the named placement control pattern in `TrainForm.tsx`.
  Use server field metadata and architecture. The GPT estimate view talks about
  snapshots and next-token datasets, so reuse units/formatting and give the
  encoder estimate its own explanation. The current `estimateQuery` uses
  indefinite caching. Bound scratch estimates to this view, abort obsolete
  requests and preserve the actual fitted vocabulary and train-only evidence.
  Seed input must reject lossy JavaScript integers rather than rounding the
  API's wire range up to 2**62.
- `TrainingLesson.tsx:50–84` has the start-receipt pattern. Guard rapid submit
  synchronously, validate admitted kind, bundle and Run ID, seed the ordinary
  run query with the actual queue receipt, and classify lost/malformed receipt
  as uncertain. An abandoned view cannot cancel a committed admission.
  `train/queries.ts` and `queue.ts` already supply the shared endpoint/helpers.

## Runs, generation and existing routes

- `web/src/api/types.ts` needs architecture/estimate input evidence, optional
  `RunMetrics.embedding_evals`, optional encoder input-token count and a typed
  `RunEmbeddingEvalRow` in `RunEvent`. `runs/metrics.ts:41` currently returns
  only steps/evals on merge and would drop additive checkpoint hints. Preserve
  those fields. `api/events.ts:184` would broadly invalidate all runs on an
  unknown `run.*`. Invalidate only the matching metrics key for this event.
  Treat it as a refresh hint. Never append event counts as verified evidence.
- `runs/RunList.tsx` has separate desktop/phone cards and still labels every
  run with GPT validation loss. Show encoder kind, saved corpus and an exact
  evaluation entry in both layouts. Repurpose its existing compare selection
  only for GPT runs or surface a clear reason before opening a mixed comparison.
- `runs/RunView.tsx:87–198` always renders GPT LossChart, samples and layer
  statistics. Branch there for encoder contrastive updates and checkpoint
  evidence. Keep shared `RunHeader`, `Hardware`, `WhereTimeGoes`,
  `DeleteRun` and storage controls. Reuse `LineChart`, `LearningRateChart`
  and speed/gradient inputs where labels still apply. `RunHeader.tsx` has a
  GPT loss retry link and warm-up copy, which need a kind guard. Use checkpoint
  arrays, including zero. `CheckpointList.tsx` currently unconditionally
  links Chat and Explore. Render exact Inspect/Evaluate links for the encoder.
- `runs/OneStep.tsx:96–110` already disables the endpoint using kind abilities.
  `runs/Timeline.tsx:512–564` mounts its analytic child only with the ability.
  Add the encoder-specific explanation/link and guard incidental GPT dataset
  or teaching displays before either mounts. `CompareRuns.tsx:289–306` starts
  `/losses` in parallel with run identity. Read metadata first and mount a
  GPT-only child after all selected runs qualify. This also protects
  `ExperimentPage.tsx`, which shares `CompareView`.
- `chat/ChatScreen.tsx` and `explore/ExploreScreen.tsx` both use the kind-blind
  `explore/state.ts` selectors. Handle explicit intent before filtering. Chat's
  default and `ChatView` picker should receive only advertised generators.
  A direct encoder link explains and links the same saved step. Explore sends
  an explicit encoder to the shared inspector before mounting `ExploreView`
  or GPT check-point/token requests. Preserve GPT default/picker/Compare/Surprise
  and Chat point behaviour. `CheckpointPicker.tsx` includes legacy snapshots,
  while encoder selectors must offer full checkpoints only and retain missing
  explicit steps. Learning path's GPT checkpoint lesson and N-gram scoring
  already check kind.

## Inspect, replay and evaluate in Embeddings

- Extend the Phase 4A `embeddings/CorpusScreen.tsx`, `Bundle.tsx`,
  `Grades.tsx` and `Passages.tsx` with ID-only links to the existing
  `SavedPassage` and selected question. The current bundle panels keep their
  IDs only in component state, so they need explicit deep-link entry points.
  Use one lazy Inspect/Evaluate route module for Runs and Explore. Register
  active utility route matching and guide link allowlist if the final route
  adds a path. Keep text/arrays/replay/evaluation out of URLs and cache state.
- Use `LearningFlow`, `TokenStrip` roving keys, `Heatmap` arrow/Enter and
  `TableScroll` for compact numeric alternatives. Give PAD and content UNK
  explicit names, using the returned mask. Hold attention's true [0,1] scale,
  identify dimension indices with `head_indices` and `query_positions`, and
  allow later visible positions. Use a diverging one/two-row Heatmap for all
  32 vector components with coordinate actions and a narrow numeric table.
  The server supplies sum/count/mean/norm/value, padding tolerance and full
  cosine. Keep invalid vectors visibly unavailable.
- Replay uses returned query/passage IDs, positive and allowed masks, measured
  probabilities/mass/loss, and the actual one-coordinate AdamW before/gradient/
  clipped gradient/after values. Slice by row and passage picker. Use the
  returned alternate clone if selected and verify revision with the same step.
  The math trace exposes the distribution for the replayed update. Avoid
  interpreting its mass as a post-update measurement unless final wire adds one.
- Adapt `TrainingLessonResult.tsx:45–156` for provisional later-step defaults,
  explicit missing selections, mounted request identity and storage/Continue
  invalidation. `components/PrivateModelConsent.tsx` scoping is reusable.
  Its existing warning checks GPT `trained_on`; supply encoder-specific warning
  from saved `embedding_input_evidence.private`. Only a deliberate POST gets
  consent. Mask late evidence on run status, relevant checkpoint events,
  transfer/reconnect or input/selection/consent changes. Commit focus updates
  after controls re-enable, as in the corrected Phase 4A flow.
- Default comparison to 0 and the latest measured eligible saved step until
  explicit selection. The metrics rows can suggest candidates; only the exact
  Inspect/Evaluate receipt verifies a revision and observation. Missing
  observation/rank, zero Success@3 denominator, ungraded and no-answer each
  need their own text. Deliberately request final ranking after stopped/finished.
  Data availability comes from the server. In the provisional implementation
  manual text can read saved weights without a live bundle, but query/passages,
  replay and evaluation need the verified live bundle. Keep that recovery clear.

## Implementation order and verification

1. After integration review, lock wire types/routes and write red tests.
   Add GPT guards plus Train/admission, then Runs/metrics with shared controls.
2. Add Inspect/replay and Evaluate with exact selection/invalidation. Verify
   missing fields and run-scoped privacy before browser work. Focus on
   `Train.test.tsx`, `Runs.test.tsx`, `CompareRuns.test.tsx`,
   `OneStep.test.tsx`, `Timeline.test.tsx`, `Chat.test.tsx`,
   `Explore.test.tsx`, `metrics.test.tsx` and `api/events.test.tsx`.
   Add a focused encoder UI suite for IDs, masks, receipts and stale results.
3. Run isolated authored and staged pinned CPU acceptance after focused tests
   and typecheck. Compare real step 0/later observations, two positives,
   padding, replay gradient and held-back ranks against actual API and
   fresh-process CLI/NumPy evidence. Include private consent, stop/continue,
   no-answer, missing observations and 390 px keyboard checks in both themes.
4. UI owns the surfaces above after dispatch. Controller owns
   `docs/embedding-training.md`, glossary, README, guide catalogue/assets,
   integration-wide verification and release. No implementation or execution
   was performed during this audit.
