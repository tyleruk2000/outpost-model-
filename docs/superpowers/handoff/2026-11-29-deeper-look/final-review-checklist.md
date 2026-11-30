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
