# Captured training-step debugger (lab-g3c.7)

Baseline `2e3334c`. Agent source is the explicit 29-path list in
`/private/tmp/modellab-microscope-debugger-owned.txt`. Root owns the separately
written guide, catalogue/source registrations, glossary, ledger and release.
Review this report with `docs/inspect-training-update.md` and the exact patch.
No training writer or live continuation policy was changed.

## Implementation and boundary

The existing Model microscope selection now offers a lazy Training debugger
view. It requires an authenticated and, where applicable, private-consented
exact saved selection. This experiment uses the primary saved step. The panel
labels this when a comparison exists and requires the requested comparison to
have been verified before the panel appears. Its help links to the guided
short CPU experiment and the terminal guide, and names its model limits.

- POST `/api/model-debugger/start` takes the pinned `source` (run ID, step,
  expected revision, consent) and one bounded `probe`, reserves the shared
  checkpoint observation slot before worker dispatch, and returns an opaque
  192-bit capability with 202. POST `/status` and `/cancel` under the same
  prefix take the same source and token. Request bodies are bounded to 1,024
  bytes and replies carry `Cache-Control: no-store`.
- The same checked checkpoint descriptor supplies the metadata, revision and
  <=8 MiB archive used by the child. Capture preserves original storage-device
  tags and validates the saved CPU generator members without changing the
  process RNG. Weights-only snapshots, terminal steps, incompatible devices,
  missing required RNG, malformed history and sizes outside the limits refuse
  the experiment. Read-only readers keep their existing policy.
- The production targets path measures the logical prepared train split, checks
  the recorded dataset and frozen tokeniser, and digests the same immutable
  IDs subsequently passed to the native batch loader. It draws the complete
  saved B×T batch for N+1 from the saved dedicated random generator or the
  native numbered epoch. The capture contains X/Y, starts and the selected
  row's decoded token text. No map from stream tokens to exact original
  document coordinates is inferred.
- An opt-in descriptor receipt records the version of the actual prepared
  legacy or Parquet files and the encoded manifest, named placement (where
  present), and train shards whose reads produced that evidence. The claim
  keeps bounded filename/version tuples, pinned location identity, a digest
  of the checked catalogue, and the checkpoint identity. It retains no model,
  optimiser, generator, raw text or shard buffer outside the bounded record.
  The host rechecks current privacy, catalogue, linked originals, those
  descriptor versions and the checkpoint both after the child and at
  consume-once claim. Claim uses descriptor checks and byte-limited dataset
  catalogue, token manifest and token placement reads. It checks versions
  of prepared files and token shards without rereading their payloads. The
  inherited run reader used at the time read config.json and status.json
  without a byte ceiling, and storage placement lookups used their existing policy. The
  follow-up lab-fg3 covers those inherited metadata limits. Its subsequent
  implementation gives exact inspection separate config and status limits.
  See the [run metadata handoff](../2026-12-02-backlog-fg3.md) for the new
  limits, checks and coverage. Storage placement inventories remain separate.
  Descriptor versions detect replacement and ordinary changes at the recheck
  boundaries. They cannot stop independent filesystem edits after a check.
- The fixed child uses the installed interpreter and trusted module lookup,
  private bounded IPC, the native CPU trainer and saved AdamW state. It applies
  one training-mode forward/backward, clipping and AdamW step and a separate
  evaluation-after forward. The record includes actual attention before and
  after dropout, individual target losses, exact gradient and weight windows,
  moments and learning-rate schedule, plus the immutable checksum. There is
  no model download or live pause. Capture uses CPU time and memory.
- One in-memory job is admitted per app. An accepted cancellation wins over
  ready publication or an in-progress ready claim. Cancellation polls while
  reading prepared data or hashing tokens and terminates/reaps the calculation
  child. Worker/reader leases remain occupied until released. Expiry, reset,
  run forget and shutdown clear server-held values and revoke capabilities.
  Unclaimed results are retained up to 120 seconds. Browser history controls
  read local state, with no requests. Navigating away or changing the selected
  source, consent or access drops that record, and it expires after 15 minutes.
  Its provenance stays the originally verified revision. A new experiment is
  a separate action.
- The browser shows nine recorded operations, native probability bars,
  actual attention/embedding/loss and signed gradient/weight/delta maps,
  exact cell tables, raw record and checksum. Each stage has an expandable
  source/persistence note. The final stage distinguishes training dropout
  from evaluation-after. Replay pacing describes presentation.

## Numerical and isolation evidence

The staged core report at
`/private/tmp/modellab-microscope-debugger-core-report.md` contains detailed
primitive-by-primitive independent arithmetic evidence, process protocol and
cleanup checks. Its original six-file patch precedes the independent review
correction. The original patch SHA-256 is
`708d8961e42babfc79b0ae715f815aa6d04b1de518f8851f07fc9e843ca889c8`.
The reviewed correction-only SHA-256 is
`f4dc9fb5142c2525f9b08f26c9ecdbd21048222b2693eb8462ce7f3f292f2d6e`.
The new full patch supersedes those only as an integration snapshot.

The integration tests go further than the staged core reference fixture.
They separately open the saved native checkpoint and immutable dataset
fixture, independently draw X/Y and offsets, then compare them with the real
API record and run a native PyTorch training/evaluation reference. Cases
cover initial active dropout with recorded CPU RNG, mature ordinary dropout-0,
mature guided active dropout, and the first batch of a second epoch including
offset and int32 shuffle, with optional model branches disabled in the latter.
Core comparisons include train and evaluation logits and losses, position
losses, clipping, gradient/first and second moments, decayed/nondecayed groups,
before/after/delta and dormant parameters. Numeric comparison uses the saved
native state as the oracle.

One controlled live built-in CPU-dropout training run reached its real
`training_step` while the separate calculation child was alive. Its per-step
loss/norm, controlled CPU global RNG states, final parameter arrays, AdamW
moment arrays and saved batch RNG were bitwise equal to an uninterrupted
control. Checkpoint/shard SHA-256 values and an already cached adapter object
and its parameters stayed the same. In this barrier fixture control was
0.188 s, concurrent training 1.034 s and capture plus training 2.502 s.
The wait at the barrier is part of those numbers, so they are not a throughput
estimate. A separate unfenced parent RNG canary also matched its expected
draw sequence during a subprocess capture. The capture host uses no live
training lock and makes no promise of resource-free operation.

## Measured limits

The admitted model/batch ceilings are 262,144 unique parameters, 512 vocabulary
IDs, 4 layers and heads, width 128, batch 4, context 64 and 100,000 scheduled
updates. The archive, pipe packet and immutable record caps are 8 MiB, 24 KiB
and 256 KiB. The selected parameter window is at most 8×8. The inherited
prepared split cap is 16 MiB logical text and 32 MiB physical files, with
4 MiB catalogue/token manifest reads, 8,388,608 IDs, <=128 file version
receipts per prepared split or token shard inventory and bounded linked
original checks. Named storage goes through its registered identity. The
compute child's deadline is 20 s; the job deadline is 45 s with periodic
stop checks. OS I/O may delay a check.

`/private/tmp/modellab-debugger-integration-profile.json` records one authored
native B4×T64, three-layer, four-head width-80, 279-ID model at step 0 and a
full 8×8 probe. Archive 1,075,941 bytes, packet 2,497 bytes, result 45,679 bytes.
Input validation and batch preparation 1.125 s, isolated exchange plus
calculation 1.730 s, admission through claim 2.883 s. Darwin peak RSS was
427,720,704 bytes for the entire host harness including fixture training. The maximum child RSS during the
harness was 369,295,360 bytes, including imports. These are single fixture
measurements, not a hard process-RSS cap or a claim about other hardware.
The earlier tiny-core measurements and scope are in the staged report.

Ordinary older mature checkpoints with active dropout and no compatible
saved CPU RNG remain unavailable. An eligible ordinary dropout-0 mature save
does not need dropout draws. GPU source files are refused even with a CPU-mode
decode available. CPU results refer to the isolated calculation from the
saved state and build.

## Teaching and independent manual check

Root recorded the guide proof in `/private/tmp/modellab-debugger-manual-proof.json`.
The guide programs ran verbatim on a frozen disposable source tree and
authored private guided run. The first captured real step 0→1 at B4×T64 and
wrote 32,879 bytes. Training loss 4.06254529953, evaluation-after loss
3.84289646149. Root stopped the server before opening all nine stages from
the local JSON with the second program. Review glossary coverage for training
debugger, capture/replay, batch RNG, dropout, gradient clipping, gradient norm,
AdamW bias correction, epsilon, nats per token and CPU/MPS.

## Final verification and review snapshot

- Combined server run from repository root. It covered the arithmetic/process,
  lifecycle fixture producers, real integration, unchanged targets/model state
  consumers and reset. **157 passed in 86.30 s**.
  ```sh
  PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q server/tests/test_model_debugger_capture.py server/tests/test_model_debugger_jobs.py server/tests/test_model_debugger_integration.py server/tests/test_model_targets.py server/tests/test_model_state.py server/tests/test_reset_data.py --maxfail=2
  ```
  Receipt `/private/tmp/modellab-debugger-final-focused.log`. The later
  additional real privacy-change regression passed independently. Its source
  still receives the same combined result for the original cases.
  ```sh
  PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -n0 -q server/tests/test_model_debugger_integration.py -k 'new_private_policy'
  ```
  Receipt `/private/tmp/modellab-debugger-privacy.log`.
- `pnpm --dir web exec vitest run src/features/microscope src/features/guides`
  yielded **77 passed**. `pnpm --dir web typecheck` passed. Playwright built the
  production web bundle.
- Browser plugin unavailable. Used ordinary Chromium against this project's
  disposable built-app fixture, with local loopback permission. **1 passed
  in 13.7 s**. Receipt `/private/tmp/modellab-debugger-browser.log`.
  ```sh
  PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-debugger.spec.ts --trace off --output=/private/tmp/modellab-debugger-browser
  ```
  The browser checked private consent and explicit startup, actual step 0→1
  with warm-up and dropout, every stage and exact gradient keyboard readout,
  target probability/position loss, previous/next, automatic replay/pause,
  zero model requests while replaying, unchanged raw record and checksum
  including signed zero, a separately requested repeat with the same checksum,
  selection change and consent disposal. It intercepted off-origin requests
  and found none. Browser console/page errors were empty. Document width at
  390 px was 390 px. The 1440px light and 390px dark weight views are captured
  and visually checked in these authored fixture screenshots:
  - `/private/tmp/modellab-debugger-browser/model-debugger-captures-a--2ec23-e-locally-with-the-keyboard-chromium/debugger-weights-light.png`
  - `/private/tmp/modellab-debugger-browser/model-debugger-captures-a--2ec23-e-locally-with-the-keyboard-chromium/debugger-weights-dark-390.png`
- Patch `/private/tmp/modellab-microscope-debugger.patch`, SHA-256
  `c76fe89d3b397718b99ed6955d248bf5486a76349a5fffcb16a7b4f2bfc78f2b`.
  Source-by-source receipt `/private/tmp/modellab-microscope-debugger-hashes.txt`.
  The exact patch reverses cleanly against the shared checkout and
  `git diff --check` passed. Root’s separate docs/cross-slice changes are
  outside those 29 paths. Independent integration review and frozen whole-app
  gates remain with root.

## Independent integration review correction 1

The correction routes preparation and delayed-claim failures through a shared
public status conversion. An unreadable run, unavailable named location or
changed linked source returns its cause code with safe recovery text. A real
corrupted run record and disconnected authored named token location exercise
both phases. Each returns the same public diagnostic and withholds the capture.

The opt-in encoded capture path now checks the declared inventory is a list of
at most 128 entries before opening the named token location or calling the
shard validator. The boundary regression observes the validator on a valid
native named inventory; an oversized list and malformed object both refuse
before validation. An ordinary target request retains its validator path.

The red and corrected checks used the same focused command:
```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -n0 -p no:cacheprovider -q server/tests/test_model_debugger_integration.py -k 'named_token_placement_is_pinned or ready_claim_keeps_unreadable or checks_named_shard_inventory'
```
Before the correction, all 3 failed on the expected exposed label/path and
premature validation. After the correction, **3 passed, 21 deselected in
19.48 s**. Logs `/private/tmp/modellab-microscope-debugger-integration-fix1-red.log`
and `/private/tmp/modellab-microscope-debugger-integration-fix1-green.log`.

Additional focused gates used the same environment and pytest flags:
- `server/tests/test_model_debugger_jobs.py` **7 passed in 4.29 s**.
- `server/tests/test_model_targets.py -k 'named_token_location or shards_cannot_be_rebuilt'`
  **2 passed, 26 deselected in 3.92 s**.

The shared browser build encountered an unfinished projection test importing a
forthcoming component. The passing build and browser check ran on a frozen
`4c5b5a5` archive overlaid with all 29 corrected debugger paths and the active
guide catalogue, guide loader and guide Markdown. All 29 hashes matched in
that disposable checkout. It excluded the unfinished projection and any
other separate pending product slice.
```sh
frozen=/private/tmp/modellab-debugger-fix1-browser.4RpoxQ
PYTHONPATH="$frozen/server" pnpm --dir "$frozen/e2e" exec playwright test model-debugger.spec.ts --trace off --output=/private/tmp/modellab-debugger-browser-fix1
```
**1 passed in 14.0 s**, including the production build and type check.
Receipt `/private/tmp/modellab-debugger-browser-fix1-frozen.log`. The same
authored capture and weight frame had matching document and viewport widths
in both themes at 1440 and 390 px. This verifies that frame in those four
layouts. All nine operations were replayed in the wider browser session.

Supplementary images in
`/private/tmp/modellab-debugger-browser-fix1/model-debugger-captures-a--2ec23-e-locally-with-the-keyboard-chromium/`:
- `debugger-weights-dark-1440.png`
- `debugger-weights-light-390.png`

The original 29-path snapshot remains at
`/private/tmp/modellab-microscope-debugger-integration-fix1-before`, verified
against its original hash receipt. The correction touches five existing
owned paths and adds no paths:
- `e2e/model-debugger.spec.ts`
- `server/modellab/datasets/encoded.py`
- `server/modellab/inspect/model_debugger_host.py`
- `server/modellab/inspect/model_debugger_jobs.py`
- `server/tests/test_model_debugger_integration.py`

Correction-only patch
`/private/tmp/modellab-microscope-debugger-integration-fix1.patch`,
SHA-256 `ae2780ba309455028a30ddc92aa79bcd2532d7b96de6b1c891f1e43404a1f1e2`.
Full corrected patch `/private/tmp/modellab-microscope-debugger-corrected.patch`,
SHA-256 `534505533a69c399ed5333bb92f839a33d8083e4402aadb81d1ac63186ae5e50`.
Final per-file receipt
`/private/tmp/modellab-microscope-debugger-integration-fix1-hashes.txt`.
Forward correction check against the saved prior tree, reverse checks
against the current tree and `git diff --check` passed.
