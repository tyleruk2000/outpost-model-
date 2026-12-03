# Independent native UI and teaching review

Reviewed the approved own-model design, native Task 2/global constraints/review focus, prior independent backend verdict, frozen UI patch `6e327c53850af89b9f81b1a0918eda6aedbd693174390c5d38d998ca20e7e8d7`, its twelve candidate files, and root's current native Guide, training-measurements paragraph, glossary and Guides catalogue changes. Verified the patch SHA-256 and all twelve candidate file hashes against the manifest. Root source, index and branch were not modified.

## Strengths

- Native preparation keeps explicit run/step/format/dataset selection; a missing requested save does not silently select another save. The dual-format snapshot case stays pinned. Preview verifies model-state and passes its revision into preparation, then Start passes the exact preparation ID and bounded numerical recipe. Selection/access changes unmount and abort preparation; stale/refused operations remove readiness.
- Private preview and new-run acknowledgements are separate. Preview consumes its acknowledgement; source and numerical changes clear the relevant permission. Child comparison is independently scoped to that child's selected saves, and stale/private reader failures clear verified evidence.
- No training or generation request occurs on entry or selector changes. Explicit comparison uses verified child zero and a later child save, retaining shared new-validation identity. The existing readers bind subsequent calculations to revisions, distinguish matched targets from a written prompt, and report actual bounded observations rather than fabricated training metrics.
- The teaching distinguishes copied parent weights from random initialisation, fresh optimiser from Continue, fixed dictionary and unknown targets from refitting, prefix pairs from randomly selected training batches, and child holdout from unknown parent exposure. The shared descendant step-zero label fixes the important adjacent microscope wording.
- The Guide's numerical example matches the independent backend receipt (a small loss increase); the browser fixture is separately a decrease. Neither is advertised as general improvement or instruction-following ability. The exact Guide Python block matches the executed disposable practice script byte for byte; the recorded terminal result finished with checkpoints 0 and 4 and unchanged parent files.
- Real browser evidence covers original input/target IDs, exact parent/child-zero arrays, empty initial optimiser moments, changed final arrays, parent-file preservation, explicit Stop and passive reopen. The inspected screenshots show readable native controls and contained tables at 390 px, plus clear desktop layout, in light and dark themes.

## Issues

### Critical

None found.

### Important

None found.

### Minor

None requiring a correction in this native slice.

## Independent verification and evidence limits

Ran in the frozen private tree:

```sh
pnpm --dir web test src/features/fineTuning
```

Result: **27 tests passed across 2 files**, exit 0, 1.71 s. Read the behavioural tests, native browser journey and reused `ComparedPrompts`, `MatchedValidation`, model-state selection and catalogue contracts. Inspected the recorded native browser JSON and four full-page screenshots spanning preview/comparison, 390/1440 px and both themes. The JSON records child zero equal to the parent, zero optimiser records, 17 changed named array entries (including the tied head view), matched mean losses 2.0837396597186455 and 2.0471596771274476, and a stopped second child at step 9. The supplied browser test checks keyboard Enter activation, horizontal overflow and absence of implicit writes/generation; I inspected this implementation/evidence rather than claiming a new browser execution.

The supplied scoped 167-test/type/build and browser logs are implementer evidence. Joined full-suite and release validation remain root-owned; this review did not repeat full suites, train owner models, contact external services or inspect live owner data.

## Recommendations

Integrate this exact frozen UI candidate with the reviewed native backend and current Guide changes, then complete the root-owned joined release gates. Keep local GPT-2 product lifecycle and custom Qwen examples explicitly pending.

## Declined to judge

- Re-auditing backend storage/admission/Continue fault injection: independently reviewed in `native-backend-review.md`; no UI-driven backend defect was found to justify repeating that audit.
- Native accelerator operation: this recipe explicitly uses CPU.
- Downloaded GPT-2 and custom Qwen workflows: separate approved branches, correctly labelled pending here.
- Live deployment, owner-data backup, post-restart inventory and live read-only acceptance: root-owned release operations outside this read-only candidate review.
- A fresh browser or complete screen-reader audit: reviewed the actual browser harness, numerical receipt, screenshots and native semantics; did not claim assistive-device execution. Existing shared table keyboard-scrolling behaviour is reused.

## Assessment

**Ready to merge? Yes, for native UI and teaching integration; release remains subject to joined gates.**

No actionable correctness, privacy, teaching or lifecycle defect was established in this candidate. The native-only boundary is explicit and the UI/Guide agree with the independently accepted backend semantics and measured evidence.

## Final release follow-up

Reviewed the root-only correction at `e2e/saved-reply-states.spec.ts:115–118`, its preceding controlled response mapping, the recorded strict-mode failure, and RunList's table/list structures. **Approved: no assertion weakening.** Each exact visible text assertion now belongs to the specific run whose `last_val_loss` was deliberately controlled: A must display `0.000`, B must display `none yet`. The previous global selector became ambiguous because another legitimate native child lacked an evaluation. Selecting the containing `li` or `tr` via the exact `/runs/<id>` link supports both responsive renderings and checks the intended identity more precisely. It does not use `.first()`, hide other runs, drop assertions or modify the fixture response.

Also reviewed the final README native-entry context and Guide screenshot captions. The preview caption's 270 unknown IDs among 2,700 tokens agrees with the reviewed browser receipt. The comparison caption explicitly distinguishes the browser fixture's loss decrease from the earlier backend fixture's increase. The README retains the native-only scope and marks downloaded GPT-2/custom Qwen browser workflows unfinished. No new findings. No further test run or root mutation was performed for this narrow follow-up; the joined browser rerun remains root-owned.
