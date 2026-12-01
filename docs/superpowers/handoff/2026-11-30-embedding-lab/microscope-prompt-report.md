# Follow an actual prediction
## Staged lab-g3c.10 implementation

The native calculation, cooperative provider and standalone panel are ready
for review. This stage uses the approved prompt contract. Shared endpoint,
application and microscope registration, the real routed browser proof and
the manual workflow are pending the shared-file handover.

Owned source is the 12-path list in
`/private/tmp/modellab-microscope-prompt-staged-owned.txt`. The staged patch
`/private/tmp/modellab-microscope-prompt-staged.patch` has SHA-256
`705f3d6801ab82885c00cf44f29ec3e5517d4c09e48fc233a6f6ab6310f07dfd`.
Per-file receipt `/private/tmp/modellab-microscope-prompt-staged-hashes.txt`.
Reverse apply check and `git diff --check` passed. The only tracked edit
in this list is the explicitly granted optional sampler observer. The
checkpoint reader, app/reset, route plumbing, microscope shell and
Chat files remain outside this stage's changes.

## Verified native seams

- `model_prompt_types.py` declares strict, frozen exact selection and prompt
  request types, discriminated scopes, and immutable evidence records.
  JSON list IDs become a tuple with strict element checks. Prediction,
  attention and activation scope, prompt/text limits, precise window
  offsets, explicit crop and full pair identities carry over from the
  approved contract. Activation histograms describe the same captured
  row/window as the displayed values. Independent A and B histogram
  endpoints are labelled; the signed maps share their value scale.
- `PromptCalculation(request).sources` provides the exact shared
  `tuple[checkpoint.Source, ...]`. `prepare(manifest, ReadyTokeniser)`
  validates the arm's pinned identity, dimensions, frozen vocabulary,
  scope and cumulative native work. Typed text is encoded once with
  the first checked tokeniser. Already retained IDs require the
  frozen hash and are used directly. Before B decode, B must have
  compatible dimensions and build switches and the same frozen
  vocabulary bytes. An incomplete pair can't produce an A-only result.
- `materialise_eval(meta_schema, validated_cpu_weights)` binds the
  checked weights without drawing initial model values and re-ties
  the native embedding/head if required. `evaluate(model, plan, check_stop)`
  returns a frozen bounded arm. It uses a single real uncached CPU
  `GPT.forward` under inference mode, local scoped hooks, and dropout
  inactive. It copies values after selecting the requested slices.
  Hooks collect actual embeddings, post-softmax attention, residual
  block outputs, final projection input, normalisation input/output
  and pre/post-GELU values where those operations are active. It
  releases hooks on success or error. Only the requested head's
  matrix is retained. The native forward still computes its full
  per-block head intermediates.
- `finish(tuple[EvidenceArm,...]) -> bytes` checks the completed source
  order, assembles the complete capped JSON, and does not expose a
  half pair. Prediction values cover every vocabulary ID. B supplies
  measured values even for displayed candidates absent from its top
  list. A/B candidates and omitted mass use the original full vectors.
- `model_prompt_provider.run_prompt_observation(admit, body, receive, *, timeout=15) -> bytes`
  admits before thread dispatch. The injected admission context yields
  `Observer(calculation, check_stop) -> bytes`. The same interface takes
  `PromptCalculation` or `GenerationCalculation`. The actual lease
  passes to the worker so an ASGI disconnect cannot free it mid-forward.
  A stop signal guards module boundaries and result handoff; an already
  running native kernel or OS read can take time to settle. The service
  suppresses its undeliverable result/error when the caller is disposed.
  The provider was tested with a real saved-model callback and an
  ASGI-style disconnect event. Actual HTTP disconnect, reset/shift races,
  and response no-store still need the registered route.

The shared adapter should reserve the existing reader, select both
descriptors and reject any archive above 32 MiB before reading it, then
perform one arm at a time. It validates the exact archive and CPU FP32
weights with the shared decoder. Run `prepare` before native weights
decode for that arm, `evaluate` on the temporary model, and `finish` under
the same lease before the final both-source check. Normalised public
source errors must cover shape, identity and private paths without
leaking host details. The reviewed run metadata limitation remains
tracked in lab-fg3.

## Explicit generation

`sampling.generate(..., observe_decision: Callable[[GenStep, tuple[int,...], Tensor, Tensor], None] | None = None)`
adds a synchronous observation of the exact pre-choice window, the real
`GenStep`, and the same native logits and adjusted probabilities used for
the choice. Only observer-enabled calls add the finite check before
sampling. The default yield shape, random draws, cache policy and scores
are preserved. The callback receives the native vectors while they
are in scope and copies the requested values. The microscope records the
full unmodified and adjusted distributions as well as the actual chosen
ID and native interval for a seeded draw. A greedy result displays the
selected maximum and lower-ID tie outcome. Its result omits interval
data because the one-hot choice is independent of the private point.

`GenerationCalculation` uses the same exact source and prompt planning.
It preflights the work and longest actual pre-choice window before
decode. At most eight new IDs come from one explicit action. Native
generation itself manages the rolling context, and each result records
which IDs and offsets it read. Another explicit action uses the exact
accumulated IDs and a new seed stream. It uses only native context
rolling and fails if a requested forward would exceed the inspector
cap. A deliberate suffix from the observation remains explicit. The
generation path uses one native sampler and a temporary uncached eval
model, with no prior Chat handoff claim.

The standalone panel's strict source-bound client has separate
observation and generation actions. It shows source/retained IDs,
lookup values, full-vocabulary probability previews and pageable raw
numbers, one-head attention matrix with linked query and weighted
connections, and scope-labelled activation sites/histograms. A/B
panels use the same candidates or attention coordinate and their
reported source identity. Local queries, plots and raw paging consume
the captured values. Generation is explicit, has its own stop action,
and is available for one exact saved selection after a prediction.
Selection, edit, consent/access or unmount disposes the prior view
and aborts pending work. The staged UI has passed type checking.

## Verification

Commands from repository root:

```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -n0 -q server/tests/test_model_prompt_forward.py server/tests/test_model_prompt_generation.py -s
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q server/tests/test_sampling.py server/tests/test_generate_api.py server/tests/test_chat_walkthrough.py
pnpm --dir web typecheck
git diff --check
```

- The **16 staged tests passed in 8.69 s**, receipt
  `/private/tmp/modellab-microscope-prompt-staged.log`. The initial
  staged groups and provider dependency were observed failing before
  their implementation. The true oracle directly opened authored
  native files and separately ran PyTorch. Whole-vocabulary raw
  logits/softmax, selected token/position lookup, native causal and
  unmasked matrices, row sums, block and actual GELU input/output
  matched. Tests covered a private step 0, later snapshot, all six
  optional flags switched off in another native run, frozen BPE
  partial byte IDs, explicit cropping, exact B preflight, strict
  parsed request IDs, malformed scopes, work/output bounds, non-finite
  values, and stop inside the native forward.
- The seeded oracle independently rebuilt the model, opens every
  pre-choice window, computes native top-k/temperature/softmax and
  advances an independent seeded CPU generator. It matched raw vectors,
  actual interval and chosen ID over three steps across rolling context.
  It used the largest permitted decimal seed without browser precision
  loss. Greedy tied scores chose ID 0. The observer-enabled path
  refused non-finite distributions before invoking the sampler. A
  direct cached generation regression compared observed and existing
  calls using recorded actual shapes and cached flags, excluding
  elapsed milliseconds.
- The **51 focused existing sampling/generation/Chat tests passed in
  6.76 s**, receipt `/private/tmp/modellab-microscope-prompt-legacy.log`.
  Web types passed.
- A cooperative eval thread paused at its first native block while
  a real live CPU-dropout training step ran. Compared with a control,
  native per-step loss/norm, RNG states, final parameters/AdamW moments,
  and batch RNG matched bitwise. The inspected saved file SHA-256,
  cached adapter object and its weight values stayed the same. The
  observed overlap fixture took 0.0098 s including the barrier;
  it proves interleaved execution and does not measure production
  contention or simultaneous native matrix kernels.
- Authored profile `/private/tmp/modellab-microscope-prompt-profile.json`
  used two compatible saves of a real 845,056-parameter model at
  B1×T128 with V276, L4, H4 and C128. A/B work estimate 243,924,992 MAC.
  Prediction whole read/assembly took 0.0389 s and 51,322 response
  bytes; attention 0.0480 s and 439,350 bytes; activations 0.0418 s
  and 108,568 bytes. Host peak Darwin RSS 463,159,296 bytes includes
  fixture training and Torch imports. These figures describe this
  real source/shape/harness, with larger accepted CPU shapes and
  full deployed cancellation still to verify. The 32 MiB archive,
  8 MiB FP32 payload, T128, V2048, L6, H8, C192, 600M MAC, 1 MiB
  observation and 2 MiB generation limits are enforced by the staged
  calculus or requested shared provider. They are not process RSS limits.

The next narrow step is connecting the reviewed shared reader and
typed HTTP body limits to this staged code, then validating the
actual protected route and browser workflow. Root owns the later
guide and release evidence.

## Protected provider and standalone HTTP routes

The authorised second stage adds four paths, listed in
`/private/tmp/modellab-microscope-prompt-provider-owned.txt`. Its patch
`/private/tmp/modellab-microscope-prompt-provider.patch` has SHA-256
`46c1b82e678220a45036963dc5968a7054ab0393143d87b5e636e94d69f2ce06`.
The per-file receipt is
`/private/tmp/modellab-microscope-prompt-provider-hashes.txt`. The reader
delta starts from the root-frozen projection reader at
`/private/tmp/modellab-frequency-projection-release-checkpoint.py`
(SHA-256 `e1c335ac7fcaee16ddd367de5fb43c6046f037c5a4ad302ca5aeff77a2ab9240`).
Forward apply-check against that reader and reverse check from this checkout
passed. All previous twelve staged hashes still match.

- `checkpoint.evaluation_admission()` yields an evaluation callback under
  the existing shared nonblocking semaphore. The reader factors the existing
  selection/final-recheck scope into a context manager. Old observation
  callers go through that scope by default. The new callback checks both
  selected archive sizes before either payload, uses verified metadata and
  `prepare` before native decode per arm, and runs the approved CPU loader
  and disposable model. It processes one model at a time and calls
  `finish` while the shared slot and selected identities remain in scope.
  It rechecks both descriptors and current authorisation after bounded JSON
  assembly, with stop/deadline checks before and after those rechecks.
- `model_prompt_host.prompt_admission(data_dir)` binds that exact reader
  to the confirmed preparation, native evaluation or generation and final
  JSON calculation. `POST /api/model-prompt/observe` and
  `POST /api/model-prompt/generate` stream-bound the request before strict
  typed JSON parsing and return prepared bytes. Both set `Cache-Control:
  no-store` on success and handled failure. Validation and unexpected
  native diagnostic text is reduced to fixed public messages in these
  routes. Shared saved-source errors retain their safe common conversion.
  The original 1 KiB model-state transport and global handlers keep their
  existing behaviour.
- The integrated authored route fixture compares real initial A and later
  snapshot B to separately opened native CPU logits and complete softmax.
  The explicit generation route accepts the exact retained IDs and returns
  the actual native greedy choice. Missing private confirmation, deleted B
  and oversized B fail before the first payload. The API never returns an
  A-only result in those cases.
- The actual serializer was held after producing bounded JSON. A second
  reader was refused until the worker settled. Replacing the saved B file
  with byte-identical new storage, corrupting the original run record,
  changing its private policy, advancing the deadline or delivering a
  scripted ASGI disconnect prevented the encoded values from being returned.
  Unreadable metadata and unexpected exceptions contained no authored host
  details. The real ResetMiddleware in a disposable lab refused a reset while
  the encoding request was in flight. A subsequent read succeeds after a
  timed-out/disconnected lease settles. These checks exercise gate and
  pathname identity at the documented boundaries.

Verification from repository root:
```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -n0 -q server/tests/test_model_prompt_routes.py server/tests/test_model_prompt_forward.py server/tests/test_model_prompt_generation.py
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q server/tests/test_model_state.py server/tests/test_model_targets.py server/tests/test_model_debugger_integration.py
git diff --check
```

The first command passed **27 in 12.12 s**
(`/private/tmp/modellab-microscope-prompt-protected-final.log`). The new
route tests originally failed on the missing production module. The first
reset fixture appended its route after the running lab's web fallback;
mounting it ahead of that fallback fixed the test setup. The inherited
reader regression command passed **99 in 74.10 s**
(`/private/tmp/modellab-microscope-prompt-reader-regression.log`).
Production app/router registration, shared navigation and actual browser
verification remain for the next authorised stage.

## Registered application and browser proof

The production app registers both prompt POSTs ahead of the web fallback. Its
`PromptWork` owns the app-local `occupied` predicate across the shared reader
lease. The real reset check uses that predicate as well as the existing active
response gate. The routed tests prove the private prompt request is refused
while cancellation or encoding still holds the reader, and reset yields while
the app is busy. The new lazy Prompt inspector view appears only with verified
saved selections. The stage links from IDs, embeddings, transformer layers
and predictions retain the chosen steps and revisions. The scope starts with
attention when coming from layers and activations when coming from embeddings.
The earlier embedding extra-pin reopen flow and token-frequency stage link
are exercised unchanged in the shell suite.

The production registration test originally reached the web fallback, and the
two new shell cases failed on unavailable prompt navigation. Final focused
runs:

```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -n0 -q server/tests/test_model_prompt_routes.py server/tests/test_reset_data.py
pnpm --dir web exec vitest run src/features/microscope/MicroscopeScreen.test.tsx
pnpm --dir web typecheck
```

**40 server/reset passed in 6.18 s**. The verified screen suite passed
**37 tests**, plus type checking. The prior 27 prompt, 99 default reader and
51 existing sampler/Chat test evidence is above.

Browser plugin discovery found no configured browser tool. Chromium ran
the normal built-app Playwright server on loopback in the frozen
`/private/tmp/modellab-prompt-browser-source.chSXDD` tree. It is a c465ccb
archive overlaid with the exact recorded prompt/frequency/projection paths.
Unfinished metrics edits were left out. Existing dependencies were reused.

```sh
frozen=/private/tmp/modellab-prompt-browser-source.chSXDD
PYTHONPATH="$frozen/server" pnpm --dir "$frozen/e2e" exec playwright test model-prompt.spec.ts --trace off --output=/private/tmp/modellab-microscope-prompt-browser
```

**1 passed in 10.5 s**, including the production build. Log
`/private/tmp/modellab-microscope-prompt-browser.log`. Evidence screenshots
and `prompt-numerical-receipt.json` are together under
`/private/tmp/modellab-microscope-prompt-browser/model-prompt-follows-actua-8e86b-generates-from-verified-IDs-chromium/`.
The twelve screenshots show the predictions, attention and activation
readouts at 1440/390 px in both themes. Document width equalled viewport width
on each layout and after generation on 390 px. The 390px attention and scores,
and 1440px activation images were visually checked.

Private authored run `fd2c0bb09944` used T15, V33, two layers, two heads and
width 32. The test independently loaded its native full step 0 and snapshot
step 2, and compared all selected logits/probabilities, token lookups, the
entire layer-2/head-2 matrix, and the activation row after GELU. The top
shared candidate ID 17 had probability 0.04342819005250931 in A and
0.041521742939949036 in B. The native query 4/key 2 weights were
0.2018200159072876 and 0.20121414959430695. The first selected post-GELU
activation values were -0.04531634598970413 and -0.049055203795433044.
Focus and exact value checks agreed between the matrix, weighted connection
and row table. The vocabulary and feature tables showed native raw values.

Both click-to-generate actions from the exact retained IDs produced the
native greedy choices, including context rollover. The second action read
the exact last sixteen sequence IDs beginning at absolute position 2.
Changing the saved step and revoking consent disposed the previous prompt
evidence. The browser observed only four explicitly requested prompt reads
and two explicit generation requests. Its off-origin guard and browser
console/page error check passed. The separate seeded actual sampler oracle
covers adjusted probabilities, actual choice interval and the per-action
new seed stream.

### Final prompt-only source receipt

The 23 owned paths are named in
`/private/tmp/modellab-microscope-prompt-integrated-owned.txt`. Final hashes
are in `/private/tmp/modellab-microscope-prompt-integrated-hashes.txt`.
All 23 match the exact passing browser tree
(`/private/tmp/modellab-microscope-prompt-browser-hashes.log`).

- Full prompt-only patch `/private/tmp/modellab-microscope-prompt-integrated.patch`
  SHA-256 `bc43a75b2f656ce3febecc5697f1caadbc502c20fc6e5770653db88f2fe933e7`.
  Its baseline is the explicitly preserved shared frequency/projection
  sources, the reviewed frequency ProcessDiagram and unchanged committed
  sampler. The baseline files are retained at
  `/private/tmp/modellab-microscope-prompt-integrated-before`.
- Final registration/browser delta after the staged and provider patches:
  `/private/tmp/modellab-microscope-prompt-app-integration.patch`,
  SHA-256 `382909d3ea708d01f6657a16a3a125ded3e611d559b905aadecb31acd56f1e4d`.
  Its exact starting files are retained at
  `/private/tmp/modellab-microscope-prompt-provider-result`.

Forward apply checks against both baselines, reverse checks from the
prompt-only working source and `git diff --check` passed. Any subsequent
metrics shell hunk is a separate delta built on this recorded prompt-only
snapshot. The terminal guide, glossary, README and whole release freeze
belong to root. Independent review and the root-owned manual check remain.

## Review correction 1

This revision addresses all six Important findings and the narrow boundary
checks in `/private/tmp/modellab-microscope-prompt-review.md`.

1. The prompt-only reader rechecks current authorization and its exact saved
   descriptor after preparation and before decoding model weights. The final
   pair check still runs after encoding the complete JSON answer. A real
   saved-run callback changes its dataset to private after preparing the
   input. The observed result is HTTP 403 and zero CPU weight decode calls.
2. The private input starts a 15-minute lifetime at explicit submission.
   Stopping, an error, editing controls or viewing a readout leave that
   deadline in place. Expiry clears the input and result, aborts an active read
   and unmounts an active generation, which aborts its request. Changing
   saved selection or leaving the panel clears the session immediately.
   A fake clock covers stopped, failed, working, post-control-edit and active
   generation states.
3. Generation failures indicating a stale or unverifiable saved source enter
   the parent error and reopen flow. The old prediction, old choices and
   continuation control are discarded. The request transport verifies the
   exact source, retained IDs, supplied positions and returned settings.
   The visible provenance reads the completed result's mode, step count and
   recorded settings. Tests edit the current seed after generation, and
   separately exercise saved deletion and an invalid successful HTTP body.
4. Matrix cells, connection focus/hover labels and the exact row table
   identify the key position, visible piece and vocabulary ID. The selected
   query and key readout provides both endpoints. Retained strips and
   candidate labels distinguish a character unknown from a partial Unicode
   piece. Generated strips use native partial-kind evidence and generated
   marks. Separate kind fixtures exercise both labels in the panel. The
   existing native BPE test supplies actual partial-byte evidence.
5. The panel links to `/guides/follow-a-prediction`. Short disclosures
   explain vocabulary lookup, why attention mixes positions, the activation
   and weight distinction, layer normalisation, the MLP and GELU, the score
   ordering and its two tie rules, and temperature and top-k. Same-ID A/B
   comparison describes this input. The source disclosure labels both saved
   training dropout rates when paired and explains dropout is inactive in
   native CPU evaluation.
6. The queued worker now races dispatcher completion with an independent
   ASGI disconnect and deadline. Either stop disposes an unused lease under
   the existing thread lock and cancels queued dispatch. A started worker
   keeps its lease until its cooperative work exits. Two deliberately parked
   real route tests exercise both pre-dispatch outcomes and show subsequent
   reader admission succeeds with no decode. Existing live-worker and
   publication guards are included in the focused server gate.

The minor offset guard refuses a generation starting near the JavaScript
safe-integer limit when any resulting offset would overflow. The maximum
representable end remains accepted. The top-k tie test independently
calculates native Torch top-k membership and the seeded choice in a tied
distribution. The histogram test independently counts every recorded bin of
the native GELU values and includes the last right endpoint. The earlier
conflicting color variables were runner noise. The final Chromium command
omits the inherited NO_COLOR variable and its log has no such warning.

### Frozen verification

The reviewed original is `/private/tmp/modellab-prompt-browser-source.chSXDD`.
The corrected prompt-only tree is
`/private/tmp/modellab-prompt-fix1-source.le2zwwjy`. It excludes the separate
metrics shell patch and unfinished timeline work. These commands ran against
that tree with the existing local dependencies.

```sh
frozen=/private/tmp/modellab-prompt-fix1-source.le2zwwjy
(cd "$frozen/server" && env PYTHONPATH="$frozen/server" .venv/bin/python -m pytest -q tests/test_model_prompt_forward.py tests/test_model_prompt_generation.py tests/test_model_prompt_routes.py tests/test_reset_data.py)
(cd "$frozen/web" && pnpm exec vitest run src/features/microscope/prompt/PromptPanel.test.tsx src/features/microscope/MicroscopeScreen.test.tsx)
(cd "$frozen/web" && pnpm typecheck)
(cd "$frozen/e2e" && env -u NO_COLOR PYTHONPATH="$frozen/server" pnpm exec playwright test model-prompt.spec.ts --trace off --output=/private/tmp/modellab-microscope-prompt-fix1-browser)
```

**61 server passed in 12.48 s. 46 web passed in 3.68 s. Type checking
passed. Chromium passed in 9.3 s**, including the production build and
clean disposable server shutdown. Logs are
`/private/tmp/modellab-microscope-prompt-fix1-{server,web,typecheck,browser}.log`.
The original failing regressions are preserved at
`/private/tmp/modellab-microscope-prompt-fix1-{red,web-red}.log`.

The browser proof exercises a real authored private GPT run `79797b0cd827`
and exact CPU outputs from separately reopened native files. In attention,
query position 4 was `a` (ID 17), key position 1 was `s` (ID 28), and the
measured A/B weights were `0.19956746697425842` and
`0.19867780804634094`. The keyboard-driven matrix description, focused
connection, and exact table also agreed on the largest connection's
position, piece, ID and weight. After a successful generation from snapshot
step 2, the test deleted that fixture's file. The next explicitly requested
continuation returned `409 checkpoint_changed`, and the panel showed
**Reopen step 2** with prior scores, generated pieces and continuation
cleared. The off-origin guard passed. The console assertion allows only
the expected source endpoint's 409 message during this deletion check.

All twelve readout screenshots and the numerical JSON receipt are under
`/private/tmp/modellab-microscope-prompt-fix1-browser/model-prompt-follows-actua-8e86b-generates-from-verified-IDs-chromium/`.
The tests assert document width at 1440 and 390 pixels in both themes.
Screenshots exclude the sticky system header only during capture. The
390px attention and activation and 1440px scores images were checked.
The browser asserts the point-of-use guide link target. The guide's
registration and manual program checks belong to root. This correction
does not add full-cap performance evidence.

### Exact correction receipt

- Fix-only patch against the original reviewed prompt-only tree
  `/private/tmp/modellab-microscope-prompt-fix1.patch`, SHA-256
  `69d4a9ad889789d85ea4b00c9aa44d1b4a02575b574f9a908bab57d74f6ad7aa`.
- The 14 corrected paths are listed in
  `/private/tmp/modellab-microscope-prompt-fix1-owned.txt`. Per-path hashes
  are in `/private/tmp/modellab-microscope-prompt-fix1-hashes.txt`; all
  25 final prompt-only hashes are in
  `/private/tmp/modellab-microscope-prompt-corrected-hashes.txt`.
- Forward application with strict whitespace and reverse application
  checks passed against their respective frozen trees. The original
  report and reviewed patch have been preserved. No commit was created.

## Review correction 2

- An archive above the prompt reader's 32 MiB cap returns
  `checkpoint_revision_unavailable` with HTTP 413 before reading any archive
  payloads. The existing generation source invalidation handles that code
  and removes old scores, generated pieces and continuation. A normal
  generation output budget still returns `prompt_budget`. The panel keeps
  the verified result and can retry. `test_model_prompt_routes.py` generates
  successfully from a saved file, verifies the ordinary output refusal, then
  replaces the same saved file with an oversized disposable fixture and
  checks both the code and absence of payload reads. A second route test
  verifies both source sizes are checked before reading either payload.
- Editing prompt text discards that readout and gives the new draft its own
  15-minute expiry. Scope edits stay tied to the original submission's
  expiry. A fake clock replaces the text one millisecond before the old
  deadline and checks the replacement is cleared at its new deadline.
  The existing archive and plain budget responses have separate panel tests.
- The attention scale labels are compact percentages with extra spacing.
  A legend-only formatter on `Heatmap` preserves its default behaviour for
  other callers and preserves exact matrix hover, focus and table values.
  `Heatmap.test.tsx` checks the legend/readout separation. Chromium checks
  the accessible scale, exact native readouts and at least four CSS pixels
  between adjacent labels on the same line in all four shown layouts.

The pre-timeline correction applies to
`/private/tmp/modellab-prompt-fix1-source.le2zwwjy`, with final isolated source
at `/private/tmp/modellab-prompt-fix2-source.8ks5012r`. The shared worktree
also carries the timeline branch's frame inventory and saved draft deadline.
Its cap change is the same one-line code selection plus the new hint. Its
text change renews the timeline deadline state unconditionally. The frozen
standalone session uses the original timer ref with the same lifetime.
The timeline implementer received both exact pre-timeline shared files
for that task's separate patch.

```sh
frozen=/private/tmp/modellab-prompt-fix2-source.8ks5012r
(cd "$frozen/server" && env PYTHONPATH="$frozen/server" .venv/bin/python -m pytest -n0 -q tests/test_model_prompt_routes.py)
(cd "$frozen/web" && pnpm exec vitest run src/features/microscope/prompt/PromptPanel.test.tsx src/components/Heatmap.test.tsx)
(cd "$frozen/web" && pnpm typecheck)
(cd "$frozen/e2e" && env -u NO_COLOR PYTHONPATH="$frozen/server" pnpm exec playwright test model-prompt.spec.ts --trace off --output=/private/tmp/modellab-microscope-prompt-fix2-browser)
(cd web && pnpm exec vitest run src/features/microscope/prompt/PromptPanel.test.tsx)
```

**15 route tests passed in 5.08 s. 28 focused web tests passed in 767 ms.
Type checking passed. Chromium passed in 9.3 s**, including the production
build and clean disposable server shutdown. **12 panel tests passed in
661 ms** on the combined current worktree. The red logs show two intended
route failures and two intended web failures before the code changes.
The corresponding logs share the prefix
`/private/tmp/modellab-microscope-prompt-fix2-`, with suffixes
`server-red.log`, `web-red.log`, `server.log`, `web.log`, `typecheck.log`,
`browser.log` and `combined-web.log`.

The replacement attention images are the four `prompt-attention-*.png`
files under
`/private/tmp/modellab-microscope-prompt-fix2-browser/model-prompt-follows-actua-8e86b-generates-from-verified-IDs-chromium/`.
The 1440 px dark and 390 px light images were visually checked. The browser
asserts document width and legend spacing at both widths in both themes
with the authored native numerical fixture.

- Fix-only patch `/private/tmp/modellab-microscope-prompt-fix2.patch`,
  SHA-256 `bfcc5fd2d67e50421fe86ad9df101af37792d480b587648deb7590c8a481acf3`.
- Nine corrected paths and hashes in
  `/private/tmp/modellab-microscope-prompt-fix2-{owned,hashes}.txt`.
  All 27 final prompt-only hashes in
  `/private/tmp/modellab-microscope-prompt-fix2-corrected-hashes.txt`.
- Forward strict-whitespace and reverse apply checks passed. Prior
  evidence remains in place. No commit or broad gate was run.
