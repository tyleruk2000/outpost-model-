# Whole-branch review preparation

Use after Task 28, as the original handoff requires. This is an index of the
ledger's deferred findings, not a conclusion that every old finding still
exists. Check current code/tests before filing a new bug; preserve exact evidence
and avoid reopening work already corrected. Parent ticket: lab-hny.30. The owner
asked to finish all actionable Deeper look work, including worthwhile minor fixes.

## Existing unreviewed follow-ups

- Task 13 wording: fd1b4a6, 2d28398, 94f9f2c and the later wording changes; ensure
  tiny_context's claims remain measured or explicitly conditional.
- Task 17 round 2 ccc98a4: conservative device/context wording.
- Task 34 final availability changes 2accb9e: FIFO/dangling folders, invalid URL
  records, filesystem guard and timing checks. Task 35 reviewed subsequent
  placement/download changes, not a substitute for checking these named paths.

## Data, ownership and lifecycle

- Task 2: runs-root symlink behaviour on deletion; snapshot_interval special case;
  compatibility of manually linked checkpoints versus the supported archive.
- Task 3: shutdown during checkpoint handover/load and failed-load state writes;
  launch failure response contract; overfitting override policy.
- Task 6: RNG lock duration delaying training/uncached loads, refusing a too-large
  One step request without discarding a usable session, peak kept-step memory.
- Task 9: Windows mmap/replace scope, largest-model memory, transient encoded-ID
  copies, publisher/failure map lifetime, cancellation reaching input preparation,
  progress during preparation versus encoding.
- Task 11: dataset delete races with new run/tokeniser references, Windows reserved
  filenames with intervening space, resolver cancellation/thread lifetime and
  supported macOS resource-limit behaviour. Recheck against Task 35's locks and
  receipt recovery before deciding which remain.
- Task 12: non-streaming /v1 latency is an explicit accepted API-shape ruling;
  body-size handling must be considered with network authentication, and actual
  client compatibility was not previously measured. Do not call an Ollama server
  test completed based on the Task 27 CPU llama.cpp experiment.

## Numeric meaning and returned data

- Task 15: step-1 blow-up largest_rise/early_rise infinity versus calibration's 0;
  per-character loss when tokenisers differ; speed data available to Compare.
- Task 17: actual per-session device versus preferred/default device. Task 35
  timing rows show the recorded device; verify other saved-run statements too.
- Task 18: attribution with ablation, complete baseline odds rather than only the
  top 20, and generation's completed response identifying applied ablations.
- Task 19: second comparison checkpoint survives run/step changes incorrectly;
  placeholder result can carry a mismatched legend or sign while loading.
- Task 19/lab-hny.42: validation-text sample for a fair comparison, cancelling a
  neuron-index build, complete per-layer firing-rate listing and MLP width in
  model description. Shutdown is already corrected: the actual entry point
  ended an open SSE connection after SIGTERM in 0.117 s on 30 November; check
  again through the network/container versions before closing that part.

## Interface, teaching and accessibility

- Task 4: kind-neutral capability hints, article before model kind, repeated kind
  metadata and mlp_activations evaluation wording.
- Task 5: repeated trace values/response size; normalisation excerpt markers and
  actual highlighted calculation; mask-step existence and robust formula tests.
- Task 7: chat-to-inspection dependency, readable ablation branching and the
  model-kind guide's long line. Avoid gratuitous refactoring without a benefit.
- Task 8: surplus blank lines in test_surprise.py.
- Task 9: effect wording when normalisation is off; review the large neurons
  lifecycle module at its actual risk boundaries rather than splitting blindly.
- Task 13/37: epochs/sampling UI, Hub document boundaries and Pipeline/cleaning
  guidance. Check what later datasets work already delivered.
- Task 15: paused status wording, focus on resize/deletion, epoch punctuation,
  table import order and excessive region landmarks.
- Task 18: empty off= handling, mid-sentence capitalisation and an over-limit grid
  showing changes that are not actually sent.
- Task 20: timeline alignment excerpt and durable Train field anchors.

## Owner checks and final evidence

- lab-xk9: actual scripts/start.sh under stock macOS bash and measured Tiny CPU
  versus MPS runs. Syntax-only checks are already green but not the full check.
- Real removable NAS and CUDA hardware were not available; local-folder and CPU
  evidence must not be labelled a physical NAS or GPU validation.
- Audit every screen against the eight learning outcomes and real values; use
  the Task 28 report and its new checkpoint/standard-tools evidence.
- Keep later project design decisions separate from completed Deeper look. No PR
  or merge. Explicit-path commits, verified push on the requested branch, local
  lab stopped and only disposable test data removed.

## Read-only current-code checks while Task 30 is reviewed

On 30 November, the bundled lab-hny.42 neuron gaps still have concrete entry
points: inspect/routes.py exposes build/status/one/active, but no user stop route.
neurons.stop_building already signals an event checked during preparation and
between scan batches; a user route must target the requested run/checkpoint and
must not stop a different global build. neurons.active returns only ACTIVE_SHOWN
units by current activation, not a complete layer sorted by indexed firing rate.
Surprise still uses DatasetInfo.preview and explicitly says validation text is
not available there. These observations are preparation, not completed fixes.
SurpriseBody still uses keepPreviousData with the currently selected comparison
for rendering; the final check should test a delayed response while changing
run/step/comparison rather than assuming a stale legend is already corrected.

Task28 beginner documentation pass should also define the new deployment terms
introduced by Tasks30/31: Docker, container, image, named volume, host, published
port, loopback and bind address. The Docker guide currently gives real verified
commands; the final teaching pass should add a conceptual host/container/data
box diagram and link those terms to the glossary without implying Mac GPU access
inside the container. This is a teaching follow-up, not a missing runtime feature.

## Additional ledger items found in the complete deferred-entry scan

These must receive a current-code ruling as well; the earlier grouped list was
not exhaustive. Fix an actionable issue or record concrete current evidence that
it is already corrected or intentionally retained.

- Task 10: kind-neutral layer/head checks; timeline cache reuse if useful;
  ensure unsupported open-model kinds do not advertise huge-vocabulary PCA;
  fallback wording (removed candidate/last one step); is_file versus exists;
  checkpoint reader should not convert memory/permission failures into corruption;
  missing fallback candidate should allow trying the next readable checkpoint.
- Task 33: Hub parquet revision recorded only when a URL is actually pinned;
  accept zero-padded Retry-After; conversion changing between commit lookup and
  listing should have an explicit recoverable result.
- Task 32 hardware: low-space message must distinguish inference from measured
  save failure; non-GPT checkpoint-size estimate unavailable until first save;
  probe failure must not silently assert a disk cause; sampler-start failure and
  crashed-session time need honest reporting; quota errors from torch.save.
- Task 14 Train: aria-busy around status may suppress announcements; the
  tokeniser experiment must not claim both runs use one tokeniser; do not say a
  character tokeniser was selected when none exists; mark stale debounce answers;
  small numeric formatting; sampling fields grouped appropriately.
- Task 37 pipeline: dataset deletion between completed encoding and waiter open
  should have a meaningful error; malformed stored cleaning entries must not
  silently disappear; one-time re-encoding of unreleased data is a compatibility
  note, not necessarily a current bug.
- Task 16 Flow: dashed lines are a design choice, not evidence of missing reads;
  explain what the line width represents; hide unavailable position/MLP keys;
  no implied positional order when both mask and positions are off; avoid a
  no-panels warning above a usable walkthrough; 390 px readability and honest
  unverified physical touch-device scope.
- Task 20 Timeline: stale 'the last' after adopting steps; first-request failure
  should not assume removed files; under-60-step wording; keyboard ownership must
  include descendants of data-own-arrows; keep view step lists in sync beyond
  60 saved steps when changing head/token; correct PCA docstring and stale
  missing entries after adopting new data.
- Task 29 Context: a generated final token can be read on a later turn; avoid
  'none, ever' and similar overclaims. Separate limit and unread labels; avoid
  clipped dropped-token label; guard generatedMarks offsets when truncation
  cuts into generated output.

## Readiness audit dispositions, 30 November

A second agent checked this list against the current code and per-part reports.
This is preparation for whole-branch review, not its approval.

| Original entries | Current disposition |
| --- | --- |
| Tasks 2, 3, 6 | Linked runs-root deletion has route coverage. Archives and explicit optional settings preserve compatibility. Lifecycle review covers shutdown persistence and direct POST failed launch. The overfitting override restriction remains deliberate. Reviewed One step refusal and narrow RNG fixes preserve its working session. Tiny memory evidence is not a Medium measurement. |
| Tasks 4, 5, 7, 8 | Controls covers kind-neutral hints, inspection wording, actual normalisation and mask/formula regressions. Repeated trace data and compound source anchors support per-step display/snippets. Matching duplicate kind metadata, Chat's inspection import, ablation branching and import order remain maintenance choices. Surplus test blank lines are gone. |
| Tasks 9, 11, 37 | Lifecycle review covers publication/deletion, independent encoded waiters and malformed cleaning retry. Existing tests cover empty BPE splits, cancellation/retry, TLS stop, JSON validation and portable filenames. Retain one-time re-encode, bounded token-ID conversions and OS resolver limitations. Simulated macOS address-limit refusal retains CPU limiting; this is not a physical memory-bound test. Publisher lifetime and abandoned preparation remain .28.73–74. |
| Tasks 10, 14, 15, 16, 20 | Controls report and .68–71 fixes cover actual controls. Non-regular saved files are .66. Keep adapter fallback for unknown shapes and Timeline isolation from Explore's adapter cache. Compare reports measured mean throughput and warns about different tokeniser scales; stored aggregate losses cannot supply per-character loss. Walkthrough is advertised through capabilities. |
| Task 12 | Authentication and disabled-API checks precede routing/body parsing. Enabled completion body bound remains .75. Accepted non-streaming latency stands. Actual OpenAI SDK/Ollama compatibility remains unverified; raw HTTP and Chromium checks are separate evidence. |
| Task 13 | Tiny-context comparison documents equal tokens per update and labels its proposed reasons unmeasured. Current sampling, assembled Hub document boundaries and cleaning explanations are present. |
| Tasks 17, 32, 33 | Reviewed runtime report covers actual session device/time, quota, inferred/confirmed disk failures, probe diagnostics, pinned Hub revision/checksum, padded retry delay and conversion retry. One step conservatively avoids extrapolating CPU determinism from an Auto run's last session. A kind without a size estimate learns its disk threshold from the first save. |
| Tasks 18, 19, 29 | Attribution and bounded odds are explicit; generation echoes applied edits. Explore and teaching reviews cover selected comparison identity, exact validation samples, stopping neuron builds, full layer listing, MLP width, later-turn context reads and labels. Network/Docker evidence includes open-stream shutdown. Multiple unchanged biases retain a mid-sentence capitalised Layer label, a remaining copy nit for final triage. |
| Task 34 | Tests cover FIFO records, live linked downloads root, unavailable startup, offline linked payload after restart, malformed URL, filesystem guard and checksum scheduler. A dangling records-root symlink takes the 503 fallback in code, but the exact filesystem condition lacks its own regression; include it in final review. |
| Task 28/hardware | Per-part reports cover eight outcomes, actual examples, local Guides, diagrams and screenshots. Native stock Bash/CPU/MPS evidence independently checked. Controls/lifecycle approvals, full gates and final wave remain pending. .25 is the owner licence decision. CUDA, Windows, physical touch, actual NAS, Ollama and larger-model peak memory remain unverified. |

The neuron direct-effect note still assumes final LayerNorm (.28.72). Its
conditional wording must also describe centring the output column when norm is
enabled. All .72–75 findings are reserved for the single whole-branch fix wave;
they are not waived.
