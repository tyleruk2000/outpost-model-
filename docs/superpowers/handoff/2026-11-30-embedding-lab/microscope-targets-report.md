# Training data and targets explorer

Task lab-g3c.6 is implemented on the shared worktree at base cbb043502791b2aab905f4960de8cfd2be34b645. Ready for independent review. The authorised workspace provides the `view=targets` shell owned by the architecture author.

## Delivered

- The selected text example encodes up to 256 actual prepared code points with the frozen tokeniser from the exact saved step. It identifies the current dataset and compares the measured split hash with the run's recorded text hash. Checked prepared origins preserve document separators and coordinates. A verified copied, uncleaned pasted span can also show its retained original.
- A verified stream read checks prepared split identity, the saved tokeniser identity, shard descriptors and checksums, and the canonical ordered IDs against the recorded run. It assembles selected rows using native `get_batch` on the same immutable token reader. Stored windows carry split token offsets. Decoded token text, unknown character IDs and partial UTF-8 bytes are explicit.
- A full save with a scheduled next update can reproduce that batch using a fresh CPU generator restored from the validated native uint8 state. Random starts share the native training helper. Epoch sampling uses native `EpochOrder`, including rollover. Actual B × T is preserved, with up to four rows and 24 input positions displayed at once. A weights-only or terminal save offers selected stream windows.
- The input observation shares exact save selection, admission and revision rechecks and returns its own input-only facts. It does not materialise weights, optimiser tensors or a live model. The standard initial workspace verification still checks saved weights on its existing path.
- The explorer has aligned X/Y blocks, a labelled final expected piece, keyboard position and row controls, allowed-input highlighting, the actual mask switch, a mask table, raw IDs and shapes. Sampled columns account for any readable input outside the display. Validation is labelled separately.
- No target read starts through navigation. Current private input is checked before linked or split reads and rechecked before further asset reads or publication. Changed private data needs a new explicit action. The browser aborts pending requests and drops data when the shared run, step, revision or consent changes. The target POST responses use `Cache-Control: no-store`.

## Owned patch and exact hashes

- One patch of all 16 owned files (`/private/tmp/modellab-microscope-targets.patch`) SHA-256 `74d5438bec0125f21832e2c0a1a252b5e8ab068ba3f12745bd915db1d8f86317`.
- Per-path SHA-256 manifest (`/private/tmp/modellab-microscope-targets-sha256.txt`) SHA-256 `0a1d5a3e7150260e80142d18cf09f0678ea4aa9656ea45551fd140efb661d774`.
- Shared backend paths `server/modellab/app.py`, `server/modellab/datasets/store.py`, `server/modellab/inspect/checkpoint.py`, `server/modellab/inspect/checkpoint_decode.py`, `server/modellab/training/loop.py`.
- New backend paths `server/modellab/inspect/checkpoint_inputs.py`, `server/modellab/inspect/model_target_routes.py`, `server/modellab/inspect/model_target_text.py`, `server/modellab/inspect/model_targets.py`, `server/tests/test_model_targets.py`.
- New web paths `web/src/features/microscope/targets/TargetPanel.tsx`, `TargetPanel.test.tsx`, `TargetReadout.tsx`, `targets.css`, `targetsApi.ts`. Browser test `e2e/model-targets.spec.ts`.
- The reverse patch check passed against the current workspace. Shell integration, source documentation, the glossary and Beads belong to their designated owners.

## Verification

- Server RED with the real initial-saved-run comparison. It failed because the target route was absent. `cd server && PYTHONPATH="$PWD" MODELLAB_THREADS=1 .venv/bin/python -m pytest -n 0 -q tests/test_model_targets.py tests/test_model_state.py tests/test_model_tensors.py` later passed **96** (15 target and 81 exact/tensor cases). The selected raw source was additionally restricted to an unambiguous copied source order before the final browser run.
- Web RED on absent target panel import. `cd web && pnpm exec vitest run src/features/microscope/targets/TargetPanel.test.tsx src/features/microscope/MicroscopeScreen.test.tsx && pnpm typecheck` passed **32**, plus typecheck. The final expected-piece wording and shared whitespace legend were exercised by the following browser run.
- `PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server pnpm --dir e2e exec playwright test model-targets.spec.ts model-architecture.spec.ts --trace off --output /private/tmp/modellab-microscope-targets-final-playwright` ran the built app, then shut down the disposable server. **Four passed** (two targets, two architecture). The Browser connector was absent. The restricted run could not bind localhost and the approved local fixture subsequently ran. An early fixture run without explicit PYTHONPATH used an installed older server package. Its disposable data identity remained separate, and the corrected command used this workspace's package.
- Chromium exercised actual saved initial, intermediate and final files. It checked authorisation before reads, revocation clearing the private view, storage without private text, a real mask-off build, native B × T and returned row/column pages, arrow and Enter keys, matrix and exact IDs, snapshot unavailability and verified stream fallback, empty and error views, both themes at 1440 and 390 CSS pixels, and no horizontal page overflow. Every screenshot uses authored public data.
- `git diff --check` and `git apply --reverse --check /private/tmp/modellab-microscope-targets.patch` passed. The root will run the full repository gates on the combined frozen changes.

## Native numerical examples

The test fixture used native training saves with authored character and BPE input. The API and native loader results were compared independently using the original saved settings, files and generators. Native numerical receipt (`/private/tmp/modellab-microscope-targets-native.json`).

- Random, saved step 0, B = 6 and T = 32. Starts were `[39, 170, 47, 62, 125, 237]`. In zero-based row 4, positions 24–31 had X `[5, 3, 4, 2, 5, 3, 4, 2]` and Y `[3, 4, 2, 5, 3, 4, 2, 5]`. The last Y came from stream offset 157. The checkpoint file and global RNG were unchanged.
- Epoch sampling, saved step 1, next update 2 at the start of pass 2. Starts were `[226, 66, 130, 2, 194, 258]`. First row X began `[3, 4, 2, 5]` and Y began `[4, 2, 5, 3]`. The disabled causal mask admitted all 32 input positions.
- BPE stream began `[256, 257, 257, 257, 257]`; the independently encoded excerpt starting inside the first merged piece began `[98, 257, 257, 257, 257]`. A held-out continuation-byte piece was ID 159 (hex `9f`), displayed as a partial UTF-8 piece with the actual raw byte.
- Release screenshots show actual step 0 reproduction on a separate public authored run. Batch B = 6, T = 32, shown shape 4 × 24. Displayed row 2 starts at stream offset 162. Its first three visible inputs at prediction 3 have IDs 20, 33 and 2. The expected next piece is `f`, ID 22.

## Public browser evidence

- 1440 light (`/private/tmp/modellab-microscope-targets-final-playwright/model-targets-real-saved-s-628af-cessible-public-screenshots-chromium/training-targets-1440-light.png`)
- 1440 dark (`/private/tmp/modellab-microscope-targets-final-playwright/model-targets-real-saved-s-628af-cessible-public-screenshots-chromium/training-targets-1440-dark.png`)
- 390 light (`/private/tmp/modellab-microscope-targets-final-playwright/model-targets-real-saved-s-628af-cessible-public-screenshots-chromium/training-targets-390-light.png`)
- 390 dark (`/private/tmp/modellab-microscope-targets-final-playwright/model-targets-real-saved-s-628af-cessible-public-screenshots-chromium/training-targets-390-dark.png`)

## Scope and decisions

- A selected read checks one whole split because native run evidence hashes the ordered stream as a whole. Work is explicit and capped at 16 MiB logical text, 32 MiB prepared files, 8,388,608 IDs, 32 MiB token files, 65,536 random batch starts, 1,048,576 epoch windows and 16 KiB saved RNG storage. The prepared reader runs in the repository's isolated dataset reader with its own deadline. An abandoned browser request can leave bounded server work finishing.
- The raw display is available for the verified supported copied pasted span. Other prepared files remain labelled prepared, and encoded windows remain labelled decoded. Stored token positions carry no inferred document offsets. A chosen window has no historical-batch claim. Old runs with no verified input evidence get the exact reader's unavailable error.
- Teaching terms added by root are self-supervised learning, teacher forcing and target. Unknown token was already present. The panel links the actual loader, concept section, short training experiment and the manual training-input guide. The root's verbatim guide proof is recorded in `/private/tmp/modellab-target-manual-proof.json`.

## Independent review fix round 1

The five accepted findings and the concept wording correction are implemented. The original reviewed patch is preserved.

- A private run's existing consent carries forward when the current catalogue fingerprint, declared split hash and measured split hash agree with the exact run. A changed declaration prompts before the prepared read. A change discovered by measurement prompts before linked originals, retained source, token shards or response publication. Tests cover both stale-fingerprint cases and normal one-confirmation use.
- The target route opts into a 4 MiB registered regular-descriptor catalogue read. File size is checked before allocation or JSON parsing, and descriptor version and length are checked before parsing. Admission and both rechecks use the same reader. The default dataset reader retains its existing path. Tests cover initial and midway oversized metadata and a rejected catalogue link.
- Converted flattened rows with the writer's synthetic split-document marker retain their prepared text and exact X/Y, with document and original associations withheld. Converted intact documents with recovered provenance keep their coordinates. Older conversions with an ambiguous placeholder name are treated conservatively.
- A single immutable Byte buffer supplies the Parquet physical checksum and the native decoder. The target checks native row and group counts, the 262,144-record split budget, and 8 MiB expanded group/selected-column budgets before Arrow batches. UTF-8 scanning uses bounded chunks after an initial code-point lower-bound check. Tests cover materialisation guards, a larger selected column than its group claims, immutable decode after on-disk replacement and early encoding refusal. Other Parquet readers retain their existing preflight policy.
- Target admission reserves the shared slot on the event loop before dispatch. A busy request is refused before the worker callback is reached. The inputs-only reader and normal weight observations continue to share the same slot.
- The concept guide now says “With the causal mask disabled”. The existing public screenshots remain valid and new authored public captures were produced by the corrected browser run.

Separate review-fix patch (`/private/tmp/modellab-microscope-targets-review1.patch`) SHA-256 `5eabefbe9e73d8c028a9dbb8d3dd6b7e6a293f373569ace5b9fb11e143de3c16`. Updated per-path hashes (`/private/tmp/modellab-microscope-targets-review1-sha256.txt`) SHA-256 `de4d2f4c2c80b07b168de470b0185e5ce5b7980091d2c38e552da56c31214605`. The new shared opt-in bridge is `server/modellab/datasets/export_read.py`. The only edit to root's concept file is the approved wording correction.

- RED run used `cd server && PYTHONPATH="$PWD" MODELLAB_THREADS=1 .venv/bin/python -m pytest -n 0 -q tests/test_model_targets.py -k 'changed_split_needs_current or catalogue_cap or converted_excerpt or parquet_limits or same_immutable_bytes or logical_size or busy_targets'`. Ten affected tests failed on the old code, the intact conversion passed, and five teardown errors came from assertions in forbidden async callbacks. The old failing output is in `/private/tmp/modellab-target-review-red.log`.
- Focused compatibility run used `cd server && PYTHONPATH="$PWD" MODELLAB_THREADS=1 .venv/bin/python -m pytest -n 0 -q tests/test_model_targets.py tests/test_model_state.py tests/test_model_tensors.py tests/test_records.py tests/test_dataset_exports.py tests/test_dataset_pages.py`. **160 passed** before the final opt-in parser cleanup and two additional regressions.
- Final focused server run used `cd server && PYTHONPATH="$PWD" MODELLAB_THREADS=1 .venv/bin/python -m pytest -n 0 -q tests/test_model_targets.py tests/test_model_state.py tests/test_model_tensors.py`. **109 passed**, including all 28 current target cases.
- Final UI run used `cd web && pnpm exec vitest run src/features/microscope/targets/TargetPanel.test.tsx && pnpm typecheck`. **4 passed** and typecheck passed.
- Final Chromium run used `PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server pnpm --dir e2e exec playwright test model-targets.spec.ts --trace off --output /private/tmp/modellab-microscope-targets-review1-playwright`. **2 passed**. The authorised disposable test server shut down. Screenshots in this directory are authored public data.
- `git apply --reverse --check /private/tmp/modellab-microscope-targets-review1.patch` and `git diff --check` passed. Scope remains the focused target review fixes. Whole-repository release gates and the verbatim manual guide rerun belong to root.
