# Native own-model fine-tuning release

The native branch now has its browser workflow, verified copied starting
weights, original dictionary, fresh optimiser, child-owned saved states and
explicit matched before/after calculations. The parent remains unchanged.
This does not complete downloaded GPT-2, custom Qwen or the broader backlog.

Independent backend and final UI/teaching reviews accepted the change. Root
verified all frozen file hashes before integration. The Guide includes real
screenshots and an executed Terminal exercise; its four-update child finished
with saves 0 and 4, with all seven original parent files unchanged.

## Final joined gates

- Server: **3,794 passed, 21 skipped**, 486.92 seconds. One existing
  multithreaded-fork deprecation warning in the retention reader test.
- Web: **1,738 passed across 147 files**, 26.40 seconds.
- TypeScript and production build passed; build 1.41 seconds.
- Docs/Guides: **23 passed**, 5.75 seconds.
- Native Chromium: **three passed**, 29.0 seconds: native adaptation,
  Run/Follow/reply identity and saved/imported/expired reply states. The temporary
  application shut down normally.

The first joined browser run correctly exposed an ambiguous test assertion:
the earlier native test left a stopped run whose evaluation was also “none
yet”. The controlled zero/missing test expected only one such value on the
whole page. Root bound both assertions to their exact intended run links,
supporting both list and table layouts. Independent rereview confirmed this
strengthens identity rather than weakening assertions; the identical joined
suite then passed. No product behaviour was changed to satisfy the test.

Logs are `/private/tmp/modellab-native-release-{server,web,build}.log` and
`/private/tmp/modellab-native-release-browser-fixed.log`. The original failed
browser log remains `/private/tmp/modellab-native-release-browser.log`.
`native-browser-proof.json` and `native-terminal-proof.json` retain the exact
root receipts. Backend nonzero-dropout restart and privacy proofs remain in
this folder; browser public-data stop/reopen is a separate narrower check.

## Boundaries

Native CPU only, within the existing bounded exact reader. Missing/changed
dictionary, stale saves, unsupported source and unusable text remain refusals.
Child zero is the selected parent's weights before this child's updates.
Matched new-validation scoring uses child zero and child final, not a parent
with a different historical validation identity. Original base overlap remains
unknown. The two measured fixtures include both a slight loss increase and a
decrease; neither establishes general answer quality.

The fixed Qwen contract is reviewed and committed but has no enabled model
execution path. Its assets and worker, GPT-2 input/restart proof, custom Qwen
rows and export are unfinished. Retention correction stays inert, with the
recorded recovery defect and automatic worker-review interruption unresolved.
Owner deployment and exact file preservation are recorded separately after
restart; this document alone does not claim deployment occurred.
