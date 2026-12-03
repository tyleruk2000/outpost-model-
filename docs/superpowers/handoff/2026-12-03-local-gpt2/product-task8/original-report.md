# Task 8 frontend candidate

Status: implementation ready for independent review; not registered in root and not real-API browser accepted.

Private tree: /private/tmp/gpt2-product-task8, archived from a905aae. Patch: task8.patch SHA256 8a1705c1dd601231a6b24cefb96564ecb0e89bfec1a301237bad8ede2ceb4827. Ten owned files; root unchanged. Generated gpt2Types.ts is copied byte-exact from root's additive saved-state contract and excluded from the patch; prerequisite digest is recorded separately.

## Behaviour

FineTuning wraps the unchanged native branch with the saved-lab/local-model choice. The existing route must register this wrapper; no duplicate route is introduced. Local mode is `?origin=local`; passive saved-child revisit is `?origin=local&gpt2_run=<opaque id>`. Root-owned Runs capability links can use this target. NativeFineTuning changes only obsolete pending copy.

Sources/datasets are passive metadata reads. Explicit scan → admit → prepare → Start uses generated DTOs, exact recorded revisions and per-action operation UUIDs. Synchronous guards suppress double clicks; an identical transport retry retains its UUID. Selection, source metadata/revision, dataset fingerprint/privacy/availability, refresh and session changes discard obsolete results and abort waiting. Stop cancels the active server job with that action's captured consent; changing selection alone does not claim cancellation. Private confirmations are independent for scan, admission, preparation, Start, saved read, comparison and Continue. Sensitive results stay in component state; access denial clears them.

Ready-source revisit uses only recorded asset IDs/revision and says “Model details are not loaded in this visit.” Statistics appear only from actual explicit admission. No unsupported GET asset endpoint exists. Preparation renders actual IDs, pieces, unshifted labels, ignored padding, whole-document split, exclusions and held-back counts. Start explains new adapter/fresh optimiser versus Continue's restored optimiser/random state. A successful Start returns focus to its new-child link.

Saved access is explicit POST read. It checks returned run/lineage before presenting committed steps. Compare submits exact zero/selected publication revisions and written prompt; display requires matching run, step, zero_revision and revision (root ruled revision is the selected publication receipt). Results show actual losses including worsening, observed timing/sampled memory, prompt IDs and next-token probabilities; no generated text or general quality claim. Continue sends lineage revision towards the original goal, never the reader's selected step; saved metadata shows exact last committed step and remaining updates. Missing/archived/disconnected/pending-publication states refuse truthfully. Active runs/comparisons have explicit Stop controls.

## Verification

- Full private web suite before the final three test additions: 152 files, 1787 tests passed in 21.23s; log retained.
- Final scoped frontend/native regression suite: 4 files, 41 tests passed. Includes passive selectors, complete explicit pipeline, precise Start identity/focus, ready revisit, independent private acknowledgements, duplicate suppression/stale discard, empty state, transport retry identity, action-scoped Stop, real result rendering, exact saved revisions, mismatched-result refusal and Continue lineage.
- Final TypeScript and production build passed. Components remain unregistered, so the build validates source/type integration without claiming a live route.
- Browser plugin not available: installed Playwright Chromium used for an isolated fixture preview. 1440/390 in light/dark had page scroll widths exactly equal to viewport widths. Keyboard focus and horizontal table ArrowRight scrolling verified (364px region, 624px content, scrollLeft40). Zero page errors; selectors caused no POST. Screenshots and evidence explicitly label this mocked UI, not actual API acceptance. Visual inspection caught and fixed cramped numbered-step spacing. Preview listener was stopped; temporary harness moved into this package, excluded from delivery.
- e2e/gpt2-fine-tuning.spec.ts is an unrun real-server passive empty-state draft, ready after root registration. It does not claim model admission/training acceptance.

## Remaining integration/acceptance boundaries

Root registers the existing route wrapper and Runs links. Backend prepare/Start/saved/compare and Continue capability integration must exist before the real API browser flow. The approved disposable-source admission → prepare → Start → Stop → Continue → server restart → compare proof, 1440/390 themes and keyboard/access review remain mandatory after source-locked backend acceptance. No model job, acquisition, owner-data edit, native proof or activation occurred here. This candidate remains unreviewed until a second agent checks it.
