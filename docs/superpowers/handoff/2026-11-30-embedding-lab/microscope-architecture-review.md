# Independent review of lab-g3c.5

Reviewed the exact 14-file architecture and shared-shell patch on `cbb0435`. The patch SHA-256 was `cddff1a08b7fba9b9422d090814d33479ecd6150fd1adaff24858fe63254d6cc`. All 14 file hashes and five screenshot hashes matched. `git apply --reverse --check` and the scoped `git diff --check` exited successfully.

**Spec verdict — changes required.** The verified flow, tensor accounting, optional topology and numerical evidence match the contract. Two gaps affect the exact tensor link and the explanation of native training operations. The per-array disclosure is a smaller interaction gap.

**Quality verdict — changes required.** The current route can silently replace a requested array with the default. The review also found a pointer focus restoration issue and a fixture type error. The existing focused suite completed with 43 passes across four files.

## Findings

1. **P2 — Validly formatted missing array names show the default tensor.** The route uses an exhaustive list of today's recognisable GPT names. With `view=tensors&tensor=unknown.weight` or `tensor=blocks.12.attn.qkv.weight`, `readMicroscopeRoute` drops the tensor and `microscopeSearch` rewrites the address to `view=tensors`. `VerifiedTensorPanel` then chooses its first array. I reproduced both rewrites by importing the actual route functions in Node. The agreed bounded syntax accepts both requests, and the verified catalogue should resolve them to **Requested tensor unavailable**. Use the agreed syntax, retain a single syntactically valid name until catalogue lookup, and test the real route with a missing name outside the previous allowlist. paths.ts (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/paths.ts:31`) TensorPanel.tsx (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/tensors/TensorPanel.tsx:305`)

2. **P2 — The component outline omits dropout on the outputs of the two block branches.** The attention-head explanation covers dropout on the attention pattern and the embedding explanation covers GPT's embedding dropout. Native `Block.forward` also applies the saved rate to the projected attention output before adding or replacing incoming rows, and to the feed-forward output before that branch's add or replace. With the tested nonzero rates the omission changes the training path described by the outline. Explain both active connections with the verified rate and inference behaviour. The inactive feed-forward branch has no dropout step. architectureModel.ts (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/architecture/architectureModel.ts:113`) gpt.py (`/Users/tylerallen/Documents/projects/outpost-model-/server/modellab/model/gpt.py:314`)

3. **P3 — Tensor details lack their own disclosure.** The outline gives blocks, attention, heads and feed-forward branches independent native disclosures. The saved-array metadata is always open within its owning component. Give individual tensor details a keyboard-operable native disclosure, as the contract asks, while keeping the exact link easy to reach. ArchitecturePanel.tsx (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/architecture/ArchitecturePanel.tsx:33`)

4. **P3 — Expanded map remembers the active element instead of its trigger.** The Escape path returns focus to the element active when the click handler ran. Pointer activation can leave focus on an earlier element, particularly in WebKit. Pass the Expand map button from the click event and restore focus to that element. Existing Chromium evidence exercises keyboard activation. A local WebKit probe could not launch because the Playwright pin's required WebKit build was unavailable. ArchitecturePanel.tsx (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/architecture/ArchitecturePanel.tsx:108`) ArchitectureMap.tsx (`/Users/tylerallen/Documents/projects/outpost-model-/web/src/features/microscope/architecture/ArchitectureMap.tsx:108`)

5. **P3 — The native fixture types an element count as an array of numbers.** `values` receives `tensor.numel()` from Python and is printed as the count in browser expectations. Declare it as `number` or use an unambiguous `elements` field. The rerunnable fixture successfully used the actual count at runtime. model-architecture.spec.ts (`/Users/tylerallen/Documents/projects/outpost-model-/e2e/model-architecture.spec.ts:42`)

## Verified coverage

- The existing reader matches model config and supported shapes, checks native key and alias inventory against GPT's meta schema, validates the materialised CPU state and returns the exact revision. The view requests the primary pinned catalogue with consent, `no-store` and an abort signal. Sequential manifest checks and the shared workspace guard hold the architecture, tensor and target views until the selected comparison is verified. A selected missing B remains explicitly unavailable. The architecture reuses the existing catalogue and retains its optimiser-inspection cost, as permitted by the fallback ruling.
- Catalogue arrays supply each counted element and byte. The builder checks assignment against the manifest, aliases the tied `head.weight` to `tok_emb.weight` at zero additional cost, and retains dormant `ln_2` storage. Known absent arrays produce an unavailable screen. The UI links whole arrays with the pinned steps carried through the same workspace. A separate click reads a window. Explore links identify the run and step and explain the independently read save.
- The final Tiny desktop screenshots show the complete default map at 1,440 px in both themes. The 390 px views show local map clipping with a readable outline. The wider custom flow scrolls within its map and has a complete outline. The five retained Chromium runs cover real fixtures and expected map interactions, exact linked windows, private consent, narrow layout and no unexpected browser requests. The focused fresh review run covered architecture, shared routes and Saved tensors.
- The committed-guide candidates point to the verified architecture and existing numerical inspector. The README screenshot files match their release captures. The numerical documentation hash matches the terminal-proof receipt. The private disposable lesson, run `29381d495e1e`, reported the actual step 0 catalogue with two layers, vocabulary 57, 107,840 parameters and 431,360 weight bytes. Its terminal program compared steps 0 and 12 and reopened the corresponding 2 × 4 NPZ offline. The guide and new glossary entry describe the native operations and keep runtime memory separate from stored payload.

## Numerical evidence

I independently recomputed the totals from the two retained browser fixture JSON records. They came from a fresh native PyTorch process opening each real save on CPU with `weights_only=True`. Across steps 0, 2 and 3, every unique array contributed four bytes per element. The alias was counted once. The Playwright source verifies the exact 8 × 8 response against those native values after selecting the displayed tensor link and activating **Show values**.

| Build | Unique parameters | Array bytes | Step 0 file bytes | Linked array and first value |
| --- | ---: | ---: | ---: | --- |
| Tiny tied, 2 layers × 2 heads, width 64 | 106,240 | 424,960 | 449,033 | `tok_emb.weight` [32, 64], −0.017767010256648064 |
| Custom untied, 3 layers × 4 heads, width 48 | 31,968 | 127,872 | 152,009 | `head.weight` [32, 48], 0.0061717829667031765 |

The tied step 2 value at the same coordinate was −0.0208789873868227. The custom dormant `blocks.2.ln_2.weight` contains 48 elements and 192 bytes. Tiny's second head uses inclusive Q, K and V output ranges 32–63, 96–127 and 160–191. Each range follows the native split into three width-64 groups and width-32 heads.

I reviewed release evidence read-only. Full combined release gates and review of the separate targets implementation are tracked elsewhere.

## Fix round 1 rereview

**Spec verdict — pass. Quality verdict — pass.** All five findings are addressed. The scoped diff revealed no new actionable defect.

| Original finding | Verdict | Reviewed behaviour |
| --- | --- | --- |
| P2. Requested tensor falls back to default | Addressed | `paths.ts` retains a single name matching the agreed 80-character syntax. The two original failing examples survive address canonicalisation. Tests through the actual workspace show **Requested tensor unavailable**, no tensor picker and a single exact catalogue request. |
| P2. Block output dropout omitted | Addressed | The outline places zero-storage dropout after the corresponding projection and before add or replacement. The attention and enabled feed-forward branch explain the saved rate and inference pass-through. Rate zero is labelled pass-through and the disabled feed-forward path omits this operation. The helper and placement match both native `Block.forward` calls. |
| P3. Individual tensor disclosure | Addressed | Each array has independent native `<details>`/`<summary>` for its metadata with the exact array link separately reachable. Link identity, independent keyboard disclosure and actual array shape and bytes are covered. |
| P3. Expanded map focus restoration | Addressed | The click's `currentTarget` supplies the actual Expand map button. Unit and Chromium scenarios cover activation while focus remains on the map. Keyboard Escape still closes the modal and returns focus to the trigger. |
| P3. Fixture count type | Addressed | `NativeArray.values` is typed as `number`, matching `tensor.numel()`. The field still supplies the browser assertion for the displayed count. |

The fix-only SHA-256 matches `7a0049d509906ddc8a88037f86b66fc4fa2a0960fabda6bcc42c81023c5e76e6`. The combined SHA-256 matches `0dfdcc30072b34618097ac52ea6de35ddb08b75901739aab6c61d0cf9ad11c4c`. Both patches reverse-check cleanly on the reviewed checkout. All 14 product file hashes and five screenshot hashes matched. The original and fix-round screenshot hashes are identical. A fresh scoped diff check was clean.

I independently reran the four focused test files, with 48 passes, and ran nine checks against the actual route parser. They cover both accepted missing names, valid exact names, the maximum length, and malformed, duplicated and off-view names. The retained logs show seven relevant failures with the original implementation, green typechecking and both real Chromium fixtures passing in 12.2 seconds. I compared the fresh native evidence with its predecessor. Every tensor shape, sampled value, alias status and total matched at steps 0, 2 and 3 in both fixtures. The WebKit interaction remains outside the browser evidence. Full combined gates remain with root.
