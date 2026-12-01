# Shared model microscope workspace

Task lab-g3c.3. The patch is ready for independent review. It adds the shared selection and teaching workspace, with the browser-side verification and tests below.

## User-visible behaviour

- Open **Model microscope** next to Explore, from a saved Runs checkpoint, or from Train. Each saved-checkpoint link names its exact run and step. Without a selection, the workspace explains how to make a saved model. The latest actual save is the default once a run is chosen. The address records that choice so new saves cannot move it.
- Step 0 receives **Before training — saved step 0** only when it is available. A final full save receives the finished label when both the current run status and its step history support it. Positive legacy, in-progress, stopped, absent and requested steps have separate states. Scratch encoders keep a route to their own inspector.
- The wrapping keyboard diagram has nine stages and one visible lesson. Each lesson explains what happens, why, what goes in, what comes out, what is fixed or trained, and what changes between before training, training and inference. Where the inspected build supplies a real fact, it is shown next to that lesson. Dataset and tokeniser links point at current catalogue entries by recorded IDs. The raw manifest shows the frozen tokeniser identity for the inspected file.
- The verified card explains saved format, file size, unique parameters and weight data beside their exact values. Comparison shows the build and file details for two independent verified revisions, with compact help for architecture settings. The page links to Explore as a separately calculated view and offers expandable original JSON, source and terminal links. Tensor slices and numerical weight/gradient comparisons belong to subsequent panels.

## Selection and privacy

The workspace uses the existing read-only run catalogue and its live invalidation. It submits only run ID in the path plus exact step, private consent and any already pinned revision in the POST. A and B requests run serially. Requests abort on model, step, comparison or consent changes. The rendered result belongs to its mounted selection. Busy responses have a manual retry. A replacement, unavailable revision or missing file has an explicit reopen action, while retry preserves a pin. Run events can change the available options but cannot replace the address's selected step or its revision.

The shared context exports an immutable run, step, revision and private confirmation for each verified selection. Manifest data lives in the active view, with only expected revision strings held in a workspace-local map keyed by run and step. The active manifest remains scoped to the current consent. Nothing goes into durable browser storage. The address keeps only a valid run ID, safe step numbers and known stage. The shared client extension preserves JSON response text through the existing API error handling. A test exercises the literal seed `4611686018427387903` in the raw disclosure. The rounded parsed JavaScript number is never displayed.

The initial route and nav tests failed because the new page did not exist. A focused keyboard test caught a remount when evidence arrived, and now verifies that the same diagram retains focus through the state change. The repository's installed Vitest harness uses its own fake-fetch helper.

## Verification

| Check | Result |
| --- | --- |
| `pnpm --dir web test` | 99 files, 1,258 tests passed |
| `pnpm --dir web typecheck` | Passed |
| `pnpm --dir web build` | Passed |
| `git diff --check` and reverse apply-check of exact patch | Passed |
| `PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-microscope.spec.ts initial-checkpoint.spec.ts learning-journey.spec.ts --output=/private/tmp/modellab-microscope-browser-final` | 3 Chromium tests passed |
| `PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-microscope.spec.ts --output=/private/tmp/modellab-microscope-release-proof` | 1 Chromium test passed on the final patch, including export of the proof JSON |

The Browser plugin was not available. The repository's installed Playwright launched Chromium and a temporary localhost server on a disposable data directory with explicit `PYTHONPATH`. Its first restricted execution refused opening a localhost listening socket. Local permission let the same test run. The test accepted only same-origin browser requests and passed with zero browser console warnings or errors. Scoped screenshots were inspected in light and dark at 1440 px and 390 px. The narrow comparison table scrolls by keyboard inside its own focused region. The document stayed within the viewport. Firefox and Safari were outside this verification.

## Real CPU fixture

The authored harbour notebook used a character tokeniser, 32 vocabulary entries, one layer, two heads, width 32, context 16, batch 2, dropout 0.35 and seed 71. The browser started the actual run using the ordinary Train screen. Native CPU file loads independently gave 14,304 unique parameters and 57,216 float32 weight bytes per save. The route matched the file sizes, parameter counts, payload, vocabulary and digest. The three native values below are verification evidence and do not appear in this workspace.

| Step | Format | Exact file bytes | First three values in token embedding row 0 |
| --- | --- | ---: | --- |
| 0 | Full checkpoint | 77,549 | 0.013049272820353508, −0.027267979457974434, −0.0030811934266239405 |
| 2 | Snapshot | 66,355 | 0.00974575150758028, −0.023959066718816757, −0.006378993857651949 |
| 3 | Full checkpoint | 199,264 | 0.009446032345294952, −0.023659255355596542, −0.006678564939647913 |

Final fixture run `82db0a8426d1`, tokeniser `0ab210094139`, frozen SHA-256 `fce35654ff8c01acd67a579e319b703734b025dd0a9dc3101e1c1ce29de49d9c`. Exact revisions and JSON are in the evidence file. Browser proof covers Runs → exact step 0 → diagram by keyboard → snapshot/final comparison → back/forward → raw disclosure → Explore → exact microscope return link. The disposable server removed the fixture data after shutdown. The cropped screenshots omit the lab host and disposable filesystem path.

Evidence directory `/private/tmp/modellab-microscope-release-proof/model-microscope-follows-r-f1893-hrough-the-model-microscope-chromium/`

- `actual-saved-step-observations.json`
- `model-microscope-1440-light.png`
- `model-microscope-1440-dark.png`
- `model-microscope-390-light.png`
- `model-microscope-390-dark.png`

## Integration

Exact 21-file patch (`/private/tmp/modellab-microscope-workspace.patch`) and all owned paths and content hashes (`/private/tmp/modellab-microscope-workspace-hashes.txt`). Patch SHA-256 `821699dc2b62bf566826b3d21960ccde92c3b584dbfc03f1a331b2af2a25964d`. Files cover the new feature directory, local Playwright fixture, focused API client extension/test and minimal app/nav, Explore, Train and checkpoint links.

Glossary terms introduced or surfaced prominently include model microscope, checkpoint revision, manifest, weight data (weight payload), unique parameters, vocabulary entries, transformer layers, context length, dropout, causal mask, residual connections, layer normalisation, feed-forward layer, shared input/output weights, gradient clipping, inference and cross-entropy. The terminology work is assigned to root. No commit, backend implementation, owner data, external service, or deployment was changed by this workspace task.

## Review corrections, round 1

The three P2 findings in the independent review were reproduced and corrected.

1. The revision is pinned by run and step. The observation is still recreated on consent changes. A step that was verified before a private-data refusal now sends the prior revision after consent. A replaced file remains behind the explicit **Reopen step 0** action.
2. When the only remaining save is the primary, the comparison selector still offers **No comparison**. Clearing the unavailable step removes its address parameter and warning while the verified primary stays visible.
3. The private warning describes the training data used by the run and what weights trained on that writing may retain. It remains accurate for step 0 and for comparisons that include later weights. The tests cover the reported dataset and the generic server-refusal warning. Consent remains required in both cases.

The new route tests failed on the old code because it omitted the expected revision after confirmation, described step 0 as already trained, and disabled the only comparison-clearing control. After correction:

| Command | Result |
| --- | --- |
| `pnpm --dir web run test src/features/microscope/MicroscopeScreen.test.tsx` | 24 passed |
| `pnpm --dir web test` | 99 files, 1,261 tests passed |
| `pnpm --dir web typecheck` | Passed |
| `pnpm --dir web build` | Passed |
| `PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-microscope.spec.ts --output=/private/tmp/modellab-microscope-fix1-browser` | 1 Chromium test passed in 7.5 s |
| `git diff --check` | Passed |

The second authored run `5db652a940a7` independently reproduced the same values for all three file sizes and unique parameter counts. The updated JSON and same four screenshot views are in `/private/tmp/modellab-microscope-fix1-browser/model-microscope-follows-r-f1893-hrough-the-model-microscope-chromium/`. The Chromium journey covers the ordinary public flow. The corrected privacy and unavailable-comparison cases are exercised through the routed React tests.

Fix-only patch (`/private/tmp/modellab-microscope-workspace-fix1.patch`), SHA-256 `386ae4823df2b4f7174ca41b582252f5ae29b49ecdfa7d46edb8322e52229951`. This applies after the original 21-file patch above. The fix-only diff passed the forward check on the reviewed source and the reverse check on the corrected workspace. Updated file hashes follow. The other 18 owned files retain their original hashes.

- `3bb81c286e8fab2bd004d613356702dff383d3285a80ddf6e54eb0f5ac42d31a`  `web/src/features/microscope/MicroscopeScreen.test.tsx`
- `b94c14a4e3e1f86fd1794081307f4a22253ee77b958401080be4c3cf2a0503c5`  `web/src/features/microscope/MicroscopeScreen.tsx`
- `010e79eeb68972014ef6d37244218399cd8937b661da4514249858722f62ceb2`  `web/src/features/microscope/useSavedObservations.ts`

## Private CPU browser proof

The original public case remains. The same Playwright fixture now also creates an authored private dataset and fits its character tokeniser. The test starts a fresh ordinary CPU run via Train and independently opens the resulting native files. An actual HTTP POST without consent returned 403, `private_training_data`, and `Cache-Control: no-store`. Before consent the browser displayed the run-scoped warning at step 0, made no model-state request, and showed no saved model state. Pressing Space on the consent checkbox opened the verified starting weights. The browser then independently checked the real snapshot and final checkpoint, with affirmative private consent on each model-state POST and no consent in the URL. Keyboard, back/forward, exact manifest disclosure and both themes and viewport sizes ran for both cases.

The first browser attempt's build included the neighbouring in-progress tensor test and failed before the server started. The passing run used a temporary copy of committed foundation `fcc2ccb`, the original 21-file workspace patch, the round-1 patch, and this test-only delta. It reused the installed dependencies and explicit server `PYTHONPATH`, with no packages downloaded. From the source copy:

```sh
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-microscope.spec.ts --output=/private/tmp/modellab-microscope-private-proof
```

Both Chromium cases passed in 10.0 s. The authored private run `02d387f46af2` had 14,304 independently counted parameters, 57,216 weight bytes and 32 vocabulary entries in each save. Independent file sizes and the actual API/UI agreed at 77,549 bytes for full step 0, 66,355 for snapshot step 2, and 199,328 for full step 3. The public run `23a7018bd481` independently measured 77,549, 66,355 and 199,264 bytes. The tests compare each fixture to its own native files.

- Private run observations (`/private/tmp/modellab-microscope-private-proof/model-microscope-follows-r-06a62-hrough-the-model-microscope-chromium/actual-saved-step-observations.json`)
- Private initial step consent screenshot (`/private/tmp/modellab-microscope-private-proof/model-microscope-follows-r-06a62-hrough-the-model-microscope-chromium/model-microscope-private-consent.png`)
- Public run observations (`/private/tmp/modellab-microscope-private-proof/model-microscope-follows-r-f1893-hrough-the-model-microscope-chromium/actual-saved-step-observations.json`)

The test-only patch (`/private/tmp/modellab-microscope-workspace-private-proof.patch`) has SHA-256 `ff5d8795ab89a4216cfef0e22292d1d30adb168e082fc0ab9c5506f49db80d28`. The only changed file, `e2e/model-microscope.spec.ts`, has SHA-256 `63021df0ecd237baf5813a10d4fa230d10087f584306c4549c0d78ee2d3ef2a4`. The delta passed forward and reverse apply-checks and `git diff --check`.
