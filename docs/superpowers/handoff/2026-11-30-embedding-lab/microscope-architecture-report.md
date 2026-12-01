# Actual GPT architecture

Task `lab-g3c.5` adds a saved-build Architecture view to Model microscope. The shared routing changes also mount the Training data and targets panel under the already verified selection. The targets implementation and its API are reviewed in their own patch.

## Workflow

Open **Architecture** or follow **Inspect this architecture** from the verified transformer stage. The map follows token IDs, actual embeddings, each real block, final normalisation and vocabulary scores. It uses the complete saved topology, with explicit parallel heads and residual shortcut steps. Each map card opens and focuses its corresponding component. The ordered outline contains independent keyboard disclosures down to projections, attention heads, the mask, norms, feed-forward operations and saved arrays. Each disclosure explains why the operation helps, what goes in and out and what training can change. The map supports keyboard and pointer panning, zoom, fit and an expanded dialog that returns focus on Escape.

Architecture reads the exact saved GPT manifest and unique tensor descriptions through the existing catalogue. It makes no prompt, replay, weight-window or statistics request. The existing catalogue still checks the native optimiser mapping where available. No separate optimiser field, route, reader or backend changes are included. The catalogue identity is checked against the current pinned step, and its request is cancelled when consent or selection changes. The native schema verifies shapes and alias storage. The model map rejects an inconsistent inventory and obtains numerical parameter counts and bytes from the actual catalogue. An unavailable requested comparison suppresses the detail view rather than silently displaying a single save.

Learning help distinguishes array payload bytes from file bytes and temporary activations. Stored-but-unused feed-forward normalisation is shown with its arrays and contributes to model storage when norm is enabled but the feed-forward branch is off. It has no active graph path. Disabled position, mask, residual and feed-forward switches change the diagram and leaf explanations. Tied output cites the exact `head.weight` alias, counts zero additional output storage and links to its canonical `tok_emb.weight` array. Untied output shows the separately stored table. A head gives the exact query/key/value row and bias ranges without double-counting the parent arrays.

Array links retain the verified workspace selection and select the canonical tensor. The learner can choose or export an exact window after an explicit **Show values** action. Unknown native arrays show an unavailable state rather than defaulting to a different one. The URL only holds supported GPT tensor names, view and saved identifiers. Explore links identify the existing independently read, currently available step and do no work on the architecture page. Revision-pinned prompt, per-head activation and raw intermediate data are the later prompt-inspection tasks.

Root updated the terminal guide (`/Users/tylerallen/Documents/projects/outpost-model-/docs/inspect-model-numbers.md`) to print the actual architecture/catalogue and added the joint projection explanation in the glossary (`/Users/tylerallen/Documents/projects/outpost-model-/docs/glossary.md`). These documentation changes are review context and are excluded from this owned patch. The Architecture help opens the terminal guide, parameter lesson and native GPT source.

## Authored evidence and verification

The browser fixtures train a genuinely saved private Tiny GPT (two layers, two heads, width 64, context 64) and an open custom GPT (three layers, four heads, width 48, context 24, untied output and mask, position, residual and feed-forward disabled). Both make real full saves at 0 and 3 and a weights-only snapshot at 2. A fresh Python process reads the disposable native files with CPU weights-only PyTorch. The browser checks actual total values/bytes/file bytes, native tensor shapes, alias identity, exact head row ranges and the numerical window on each linked tensor. Both fixtures have 32 vocabulary entries.

| Fixture | Unique parameters | Weight data bytes | Linked array |
| --- | ---: | ---: | --- |
| Tiny tied | 106,240 | 424,960 | `head.weight` shares the [32, 64] token table |
| Custom untied | 31,968 | 127,872 | `head.weight` owns a [32, 48] array |

The linked Tiny window starts at −0.017767010256648064 at step zero and −0.0208789873868227 at snapshot two. The custom untied head starts at 0.0061717829667031765 before training. The test reads the full displayed 8 × 8 windows independently, and confirms exact equality. The custom fixture’s unused `blocks.2.ln_2.weight` has 48 numbers and 192 bytes. The Tiny second layer’s second head uses inclusive Q/K/V rows 32–63, 96–127 and 160–191.

The authored Chromium checks cover private refusal before catalogue access, explicit consent and revocation, keyboard open/collapse, Escape focus restoration, pointer and keyboard pan, fit, pinned pair navigation, locally bounded map/detail overflow at 390 px, both themes, and no unexpected requests or console warnings/errors. The Browser plugin is unavailable in this session, so the repository’s isolated Chromium workflow was used.

The first desktop screenshot showed the chart extending 36 px beyond the 1,440 px viewport’s map region. The new viewport assertion reproduced it. More compact card and map inset spacing now fits the full Tiny data flow at its default desktop zoom. Narrow screens retain local panning, including after disclosures are expanded. No file is saved to the repository by the browser proof itself.

- Owned paths (`/private/tmp/modellab-microscope-architecture-owned.txt`)
- Exact patch (`/private/tmp/modellab-microscope-architecture.patch`)
- SHA-256 of each owned file (`/private/tmp/modellab-microscope-architecture-hashes.txt`)
- Focused web results (`/private/tmp/modellab-architecture-focused-web.log`)
- Whole web results (`/private/tmp/modellab-architecture-full-web.log`)
- Web typecheck (`/private/tmp/modellab-architecture-types.log`)
- Final Chromium results (`/private/tmp/modellab-architecture-release-browser.log`)

The independent review and release decision remain with root. Browser verification covered Chromium. The per-head numeric bound links select the whole shared parameter array, with exact coordinate ranges shown in Architecture. The learner controls the window coordinates.

## Exact review package

The 14 owned files in the patch have SHA-256 `cddff1a08b7fba9b9422d090814d33479ecd6150fd1adaff24858fe63254d6cc`. `git apply --reverse --check` and `git diff --check` passed.

| Gate | Result |
| --- | --- |
| Fresh focused architecture, shared route and tensor tests | 43 passed across 4 files |
| Fresh web typecheck | Passed |
| Fresh production build through Playwright and Chromium | 5 passed in 20.5 s |
| Whole web suite before the final help/guide additions | 1,284 passed across 103 files |
| Current checkout server suite | Root is running the combined release gate. This patch owns no server changes. |

- Final screenshot hashes (`/private/tmp/modellab-microscope-architecture-screenshots-sha256.txt`)
- Tiny 1,440 px light (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-8049e-opology-and-its-real-arrays-chromium/architecture-tiny-1440-light.png`)
- Tiny 1,440 px dark (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-8049e-opology-and-its-real-arrays-chromium/architecture-tiny-1440-dark.png`)
- Tiny 390 px light (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-8049e-opology-and-its-real-arrays-chromium/architecture-tiny-390-light.png`)
- Tiny 390 px dark (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-8049e-opology-and-its-real-arrays-chromium/architecture-tiny-390-dark.png`)
- Custom 1,440 px (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-6aab1-opology-and-its-real-arrays-chromium/architecture-custom-1440.png`)
- Native Tiny values and verified catalogue requests (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-8049e-opology-and-its-real-arrays-chromium/architecture-native-evidence.json`)
- Native custom values and verified catalogue requests (`/private/tmp/modellab-microscope-architecture-release-browser/model-architecture-inspect-6aab1-opology-and-its-real-arrays-chromium/architecture-native-evidence.json`)

## Independent review fix round 1 of 5

Addressed the two P2 and three P3 findings in the independent review (`/private/tmp/modellab-microscope-architecture-review.md`).

- Retain one bounded, syntactically valid array name for lookup in the exact verified catalogue. Both `unknown.weight` and `blocks.12.attn.qkv.weight` stay in the routed address and show **Requested tensor unavailable** without choosing a substitute.
- Add separate attention and enabled feed-forward output dropout in the native order after each output projection and before the corresponding residual addition or replacement. The component explains the actual saved rate and inference pass-through. Disabled feed-forward has no output dropout, and rate zero passes values through.
- Render native independent metadata disclosures for each array with its exact Saved tensors link beside the disclosure. Keyboard inspection opens and closes individual array descriptions.
- Record the Expand map event's button as the focus restoration target. Chromium also exercises a pointer click whose mousedown suppresses the normal focus change. The prior-focus case is separately reproduced in the focused test with the native dialog events simulated.
- Type the saved tensor element count as a number in the browser fixture.

The focused red run reproduced seven failures. Fresh focused web verification passed all 48 tests in four files. Typecheck passed. The latest production build and both real, authored Chromium fixtures passed in 12.2 s. The five screenshot SHA-256 values are byte-for-byte identical to the previous accepted captures. The WebKit runtime remains outside the tested browsers.

```sh
pnpm --dir web test src/features/microscope/architecture src/features/microscope/MicroscopeScreen.test.tsx src/features/microscope/tensors/TensorPanel.test.tsx
pnpm --dir web typecheck
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-architecture.spec.ts --output=/private/tmp/modellab-microscope-architecture-fix1-browser
git diff --check
git apply --reverse --check /private/tmp/modellab-microscope-architecture-fix1.patch
git apply --reverse --check /private/tmp/modellab-microscope-architecture-fix1-combined.patch
```

The nine-path fix-only patch has SHA-256 `7a0049d509906ddc8a88037f86b66fc4fa2a0960fabda6bcc42c81023c5e76e6`. Its forward check also passed against a copy of the original reviewed files. The combined 14-path product patch has SHA-256 `0dfdcc30072b34618097ac52ea6de35ddb08b75901739aab6c61d0cf9ad11c4c`. The original patch and its file hashes were preserved.

- Fix-only patch (`/private/tmp/modellab-microscope-architecture-fix1.patch`)
- Combined patch (`/private/tmp/modellab-microscope-architecture-fix1-combined.patch`)
- Final per-file hashes (`/private/tmp/modellab-microscope-architecture-fix1-final-hashes.txt`)
- Nine changed paths (`/private/tmp/modellab-microscope-architecture-fix1-owned.txt`)
- Focused red (`/private/tmp/modellab-architecture-fix1-red.log`) and green (`/private/tmp/modellab-architecture-fix1-focused-web.log`)
- Current typecheck log (`/private/tmp/modellab-architecture-fix1-types.log`)
- Current Chromium log (`/private/tmp/modellab-architecture-fix1-browser.log`)
- Current screenshot hashes and locations (`/private/tmp/modellab-microscope-architecture-fix1-screenshots-sha256.txt`)
