# Training debugger numerical core

This is the new-files-only prework for lab-g3c.7. The numerical core is ready for independent review. The application route and browser workflow are pending their shared integration. `/private/tmp/modellab-microscope-debugger-contract.md`

The core reads a bounded native GPT archive and an internal packet with already verified X, Y, split starts and exact source identity. A fresh Python child restores the known model and AdamW layout, validates relevant generator bytes and executes one training forward, one backward and one AdamW step. One separate evaluation forward uses the same input and updated weights. The nine frozen frames retain selected actual CPU arrays, always with position, scope and source. Hooks cover the tensors immediately before and after embedding and attention dropout. The ordinary training functions supply the gradients, clipped values, scheduled update and final weights. Evaluation-after is recorded separately from the training loss.

The child uses a fixed local module, one CPU thread per PyTorch lane and bounded memory-only pipes. The returned record is capped at 256 KiB and has a SHA-256 checksum over its immutable frame bytes. The parent confirms the checksum, source, vocabulary, input batch and probe against the submitted packet. The parent can cancel and reap the spawned child. Repeated identical captures produced identical frame bytes and checksum.

## Owned files and evidence

`/private/tmp/modellab-microscope-debugger-core.patch` · `/private/tmp/modellab-microscope-debugger-core-owned.txt` · `/private/tmp/modellab-microscope-debugger-core-hashes.txt`

The patch SHA-256 is `708d8961e42babfc79b0ae715f815aa6d04b1de518f8851f07fc9e843ca889c8`. Five new modules cover immutable types, capture, pipe supervision, the fixed worker and its safe error protocol. One new test file exercises the staged core. The patch passed a forward apply check with whitespace errors enabled against an empty tree and a reverse apply check in the shared checkout. Existing production files and app state were untouched.

## Exact numerical verification

```sh
cd server
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q -n 0 tests/test_model_debugger_capture.py
```

16 tests passed in 17.26 seconds. The first test-first execution failed because the core module was absent. A first native maturity check caught the distinction between read-only optimiser moment field names and the debugger's output names. A fixture setup used the catalogue's `val` split name on the subsequent successful run. `/private/tmp/modellab-microscope-debugger-red.log` · `/private/tmp/modellab-microscope-debugger-core-final.log`

The source data was disposable authored private estuary text. The tests trained actual GPT files with one layer, two attention heads, width 32, context 16 and batch 2. The initial and guided examples used dropout 0.35. The ordinary mature example used dropout 0, position embeddings off and MLP off with normalisation on. A trusted fixture used the existing guided writer and real trainer with nonzero dropout to produce a mature full save containing CPU RNG. Fixture preparation drew one actual batch with the saved generator and retained its X/Y in the packet. The independent reference opened the native save separately, restored its own GPT and PyTorch AdamW, used that same packet X/Y and recorded its own train/backward/clip/step/evaluation values. This proves numerical parity on identical supplied X/Y. Independent batch-generation and epoch-rollover checks belong to target-reader integration. The test packet's revision field uses an archive digest as a fixture stand-in. The application's actual descriptor revision belongs to the pending exact-reader seam.

| Native CPU source and probe | Training mean in nats | Matched AdamW counter |
| --- | ---: | --- |
| Ordinary saved step 0 with dropout, tied output weight | 3.445709228515625 | Absent → 1 |
| Ordinary mature step 1 with dropout disabled, final norm scale | 3.3889081478118896 | 1 → 2 |
| Same mature MLP-off build, unused block `ln_2.weight` | 3.3889081478118896 | Absent throughout, no gradient and no value change |
| Guided mature step 1 with actual active dropout state, token embedding | 3.424381971359253 | 1 → 2 |

On saved step 0 the actual pre-clipping combined norm was 1.9304122490451172 and the applied factor was 0.0362616657519449. The first selected gradient changed from -0.007418611086905003 to -0.0002690112160053104. The same selected weight changed from 0.008483046665787697 to 0.00998171791434288. The first attention probability 0.16747991740703583 became 0 in the actual dropout call. Independent same-input evaluation after the update gave 3.3525891304016113 nats. `/private/tmp/modellab-microscope-debugger-core-profile.json`

The suite checks selected logits, probabilities, per-position loss, clipping, weights and moments on both AdamW parameter groups. The direct call-count test saw train → backward → AdamW → eval. It also checks absent active-dropout state, missing mature moments, unchanged checkpoint bytes and the parent's CPU random stream, including parent draws while the child runs. Cancellation tests cover launch, a deadline and an accepted cancellation after a successful child exit. Pipe tests cover over-budget archive and output plus malformed or unexpected child replies. No ready record is returned in those cases.

Four numerical child captures sampled 1.468–1.519 seconds end to end on this machine. Archives were 77,101–204,829 bytes and the immutable records were 7,932–8,937 bytes. Darwin reported child `ru_maxrss` of 355,418,112 in the standalone measurement. These samples include Python and PyTorch launch and the numerical core. They precede the final centralised error-message refactor. Live training contention and exact reader/dataset-validation costs remain to measure during integration.

## Pending application seams

- Capture admission should retain the original stored device in the checked metadata, enforce the 8 MiB archive ceiling before reading the descriptor, verify CPU/full format and the exact training settings before the child, and assemble the internal packet from the same admitted bytes. Use one callback under the existing observation slot and final recheck. A lightweight private ready-claim handle should reauthorise the current source and check the exact version/configuration without model decode or bytes exposed to the browser. The staged child checks the saved declared device and relies on that reserved parent seam for actual native storage placement.
- Once the target reader is reviewed, share its protected evidence, exact batch start computation, privacy rechecks and immutable token reader. The capture needs full configured X/Y via the same native `get_batch`, bounded to B ≤ 4 and T ≤ 64. Propagate cancellation into input and digest reads. The verified parent packet owns actual ID-stream provenance.
- App registration, reset-aware start/status/cancel and consume-once ready claim, viewer lifetime, source and consent changes, nine-stage browser replay, accessibility and actual training-overlap tests remain ahead. The current focused evidence covers the child supervisor and parent RNG canary. The final application must still prove real training interleaving and zero model calls on browser replay.

No app endpoint, native writer or continuation behavior was enabled by this patch. Current tensor, target and architecture ownership boundaries remain intact.

## Independent review correction 1

Before restoring AdamW, the capture now checks every saved group rate. An actual step 0 must carry the constructor's base rate. A mature save must carry the native schedule at its selected step. The isolated update separately obtains the native schedule for the next step. Read-only moment inspection retains its permissive rate policy. The numerical fixture now saves through step 4 and covers a real decayed mature step 3 and its independently derived step-4 rate.

The fixed worker launch uses Python's safe-path option `-P` with the explicit resolved lab source directory in `PYTHONPATH`. A test launches from another disposable checkout containing a fixture module of the same name and sees the intended worker's real captured result. The parent also checks for cancellation immediately after output parsing, checksum and identity validation. The deterministic test accepts cancellation during checksum calculation and receives the cancellation. Application-level publication still needs its planned atomic claim and cancellation rule.

```sh
cd server
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q -n 0 tests/test_model_debugger_capture.py \
  -k 'mismatching_saved_group_learning_rate or worker_import_uses or cancel_during_result_checksum'
PYTHONPATH="$PWD" .venv/bin/python -m pytest -q -n 0 tests/test_model_debugger_capture.py
```

Before the correction, all eight focused regressions failed for the reviewed reasons. Each mismatching group reached the forbidden restore sentinel. The alternate-directory launch selected the fixture module. Cancellation during checksum returned success. After the correction, all 25 focused cases passed in 25.76 seconds. `/private/tmp/modellab-microscope-debugger-core-fix1-red.log` · `/private/tmp/modellab-microscope-debugger-core-fix1-green.log`

The original six-file patch and hashes are preserved. The three-file fix-only patch passed a forward apply check against the originally reviewed source with whitespace errors enabled and a reverse apply check against the fixed checkout. Owned paths are unchanged. All changed files belong to the new debugger core. `/private/tmp/modellab-microscope-debugger-core-fix1.patch` · `/private/tmp/modellab-microscope-debugger-core-fix1-hashes.txt`

Fix-only patch SHA-256 `f4dc9fb5142c2525f9b08f26c9ecdbd21048222b2693eb8462ce7f3f292f2d6e`.
