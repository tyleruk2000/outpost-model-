# Native fine-tuning UI candidate

Task 2 is implemented in the private archive only and awaits independent review. No repository edits, commits, pushes, deployments, downloads or owner-data operations were performed. The archive copied the working tree including the reviewed uncommitted Task 1 backend before root committed it. The patch contains only the twelve owned UI/test paths; shared Guides, glossary and CompareRuns prose are not included.

## Frozen candidate

- `native-fine-tuning-ui.patch`: SHA-256 `6e327c53850af89b9f81b1a0918eda6aedbd693174390c5d38d998ca20e7e8d7`.
- `native-fine-tuning-ui.sha256.json`: root HEAD plus before/after SHA-256 for every candidate file.
- `git apply --check --whitespace=error` passed against the current root workspace without applying it.

## User-visible behaviour

Train has a **Fine-tune a saved model** tab at `/train/fine-tune`. Saved full checkpoint rows link **Fine-tune from step N** with explicit run/step/format. The route also accepts pinned snapshots, including when a full checkpoint shares that step. Source and dataset choices remain in the URL. Unavailable requested choices never fall back to a different save.

**Preview new text** explicitly verifies the exact model-state, then previews the new text with that revision and original dictionary. The screen shows actual architecture, parameter/weight-byte counts, dictionary size/context, measured train/validation unknown coverage and prefix input/next-piece IDs. It identifies these as prefix pairs, not the randomly drawn update batch. Unusable preparation shows backend reasons and no Start button. Selection changes, access loss and stale-operation errors revoke readiness and pending results. The preparation digest has no invented clock expiry: the backend validates current identity at Start.

**Start new learning run** submits the exact preparation and bounded Updates/Learning rate/Seed. Values must be present, finite, in server-reported bounds; updates and seed must be safe integers. Private preview and training use separate acknowledgements; the preview acknowledgement is consumed, and changing selection or numerical settings removes the relevant approval. A private refusal asks for deliberate consent before another operation. Private inheritance is described explicitly.

The created child opens on this route through `child=<id>`. Its live read-only catalogue refresh shows status, Stop and later available saves. **Open child** leads to ordinary Runs/Continue. Runs also has **Open fine-tuning before and after**. **Verify before and after** reads child zero and the exact later save only. Existing **Compare this input** and **Score the matched validation prefix** then explicitly recalculate evidence. Their existing receipts, budgets, consent/source checks and errors are reused. Verification expires after the existing fifteen-minute observation window. The child's zero contains the selected parent weights with this child's new validation identity; parent-vs-child validation is not substituted. The page explains unknown parent training overlap and excludes claims about answer quality.

The shared microscope step label now says **Before this run’s updates — saved step 0** for native descendants, retaining **Before training** for ordinary initialisation. Child zero is never presented here as random initialisation. Local downloaded GPT-2 own-model product lifecycle and custom Qwen examples remain explicitly pending.

## Verification

- `scoped.log`: **167 tests passed in six files** (27 new fine-tuning/label tests plus Runs, TrainingLesson, MicroscopeScreen and CompareRuns integration coverage).
- `typecheck.log`: `pnpm --dir web typecheck` passed.
- `build.log`: `pnpm --dir web build` passed.
- Initial eleven behavioural tests failed on the absent real route (`red.log`), then passed. Child comparison, dual-format snapshot selection, descendant-zero wording and consumed private preview consent have separate observed red logs. Additional unavailable, late response, source changes, invalid numeric fields, catalogue error/empty and private-refusal cases pass in the final scoped gate.
- Root owns full server/web gates; this task intentionally did not duplicate them.

Browser plugin not available. Used the repository's existing installed Playwright/Chromium harness, not a new browser dependency. The sandbox denied a loopback bind; an approved escalated localhost run used only the harness-created private disposable data directory. The private archive was selected with `PYTHONPATH=/private/tmp/modellab-native-fine-tuning-ui/tree/server`.

Flow: actual authored dataset → fitted character tokeniser → actual two-update native CPU parent → explicit saved snapshot selection → Preview → actual four-update child → reopen → verify zero/four → matched validation → same written prompt → separate child → Stop → reopen → missing requested step.

The flow checks page URL/title, meaningful content, no browser runtime/console errors, keyboard Enter activation, 1440 px and 390 px in Light/Dark, no page overflow, no implicit POST on entry/reopen and no generation requests. Eight screenshots cover the real preview and matched score across widths/themes. The first browser test caught a four-pixel overflow from an intrinsic grid column. A local `minmax(0, 1fr)` track fixed it; no global overflow hiding was introduced. Tables keep their existing local keyboard-scroll container.

Real numerical evidence (`browser-results/*/native-browser-evidence.json`):

- 2,700 training tokens, 270 unknown IDs; 300 validation tokens, 30 unknown IDs. Every displayed prefix input and next-piece ID is checked against the actual preview response.
- All child-zero named weight arrays exactly equal the selected parent snapshot. Its optimiser has zero moment records and its embedded tokeniser bytes equal the parent's. Four updates change 17 named arrays (including the tied output view).
- The original parent's complete file inventory and SHA-256 values remain identical after both child runs and comparisons.
- The eight matched new-validation targets have mean loss 2.0837396597186455 before and 2.0471596771274476 after, in nats per target. The browser checks the rounded displayed actual mean. This fixture result is not a general promise of improvement.
- Same-prompt comparison recalculates two actual next-token observations using `abc`; no `/generate` request occurs.
- A second child requested 1,000 updates, was explicitly stopped, saved zero plus its stopping boundary, and reopened as stopped without a new POST. The exact stopping step is timing-dependent and recorded in the evidence JSON.

## Scope and remaining limitations

This is the native CPU branch only. Private acknowledgement and refusal cases were exercised through the real React/network boundary with fixtures; Task 1 owns real private model/admission coverage. Browser data were public and disposable. No accelerator, remote/network deployment, external source download or owner model was used. The UI comparisons are recalculated observations, not persistent new training metrics. The browser reopens a stopped child but does not invoke Continue; the reviewed backend has exact stop/restart/Continue evidence. Full joined tests and independent review remain root release gates.

Working directory for reproduction: `/private/tmp/modellab-native-fine-tuning-ui/tree`.

```sh
pnpm --dir web test src/features/fineTuning src/features/runs/Runs.test.tsx src/features/train/TrainingLesson.test.tsx src/features/microscope/MicroscopeScreen.test.tsx src/features/runs/CompareRuns.test.tsx
pnpm --dir web typecheck
pnpm --dir web build
PYTHONPATH=/private/tmp/modellab-native-fine-tuning-ui/tree/server pnpm --dir e2e exec playwright test native-fine-tuning.spec.ts --output=/private/tmp/modellab-native-fine-tuning-ui/browser-results
```
