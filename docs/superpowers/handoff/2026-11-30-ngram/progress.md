# SDD ledger — plan: docs/superpowers/plans/2026-11-30-ngram-baseline.md

## Authority and starting point

Owner explicitly approved the proposed design on 30 November 2026, alongside
Qwen3 0.6B preparation and a UI download action. Branch
`claude/friendly-edison-ja2seg`; starting commit `a338b00d909025d8da43e903913f6cd0a286a93f`.
No PR or changes to Outpost. Owner preview serves a frozen reviewed snapshot
at http://192.168.1.232:8321; preserve it while building and testing privately.

Ruling: use this tracked handoff for task briefs, reports and ledger, as in the
existing repository handoff — survives compaction and is reviewable — more
tracked development documentation.

Ruling: the isolated count core may be implemented alongside the approved
recorder asset UI — owner explicitly requested parallel agents and the files
and runtime state are disjoint — root coordinates CPU-heavy checks and freezes
all writers before complete gates. Shared app integration remains sequential.

## Preflight conflict scan

| Tasks | Producer / consumer or internal agreement | Finding and ruling |
| --- | --- | --- |
| 1 | Sparse counts, inspection, sampling, benchmark | Exact arithmetic agrees; full corpus required. Determine web caps by measurement, not arbitrary small input ceilings. |
| 2 | Input evidence and strict GPT reload | Checks precede rewind; legacy remains legacy; no contradiction. |
| 3 | Validated saved collection and asynchronous operations | Publication competes with Stop; actual sources bound before counting; no contradiction. |
| 4 | Fixed target range and matched GPT modes | Same target IDs across all modes; limited evaluation is labelled separately from complete-data fitting. |
| 5 | Page, links and actual source excerpts | Excerpt markers and registrations land together; no contradiction. |
| 6 | Example, guide and actual browser acceptance | Uses completed public API; no simulated inference claims. |
| 1 / 3 | CountModel rows and portable encoding | Task 3 consumes actual task 1 report; persistence peak must be measured before final web caps. |
| 1 / 4 | Fitted probabilities and exact histories | Trigram first target uses bigram row; unseen full history remains uniform. |
| 1 / 5 | Inspection fields and incremental continuation | Exact IDs retained; UI must not re-encode generated text. |
| 1 / 6 | Public core and arithmetic | Example uses real implementation, independently checked numbers. |
| 2 / 3 | Evidence capture over opened streams | Same reader and frozen tokeniser bytes used for fitting and identity. |
| 2 / 4 | Verified checkpoint payload | Model and evidence loaded from one opened payload; old checkpoints refused for paired comparison only. |
| 2 / 6 | Outside-app evidence | Public helpers reused; no separate canonical hashing algorithm. |
| 3 / 4 | Job service, routes and collection | Evaluation adds to established service; protect model deletion while in use. |
| 3 / 5 | API fields and limits | Stable report precedes UI implementation; refuse unsupported inputs explicitly. |
| 3 / 6 | Portable validated artefact | CLI reads same format; privacy preserved after original dataset removal. |
| 4 / 5 | Three scores and target digest | Labels distinguish short/native context; no comparison to random run-chart batches. |
| 4 / 6 | Scoring public API | Fresh-process reproduction checks identical target digest and arithmetic. |
| 5 / 6 | Catalogue, excerpts and browser | Documentation registration and real serving routes verified together. |

## Tasks

1. Count core: ready for dispatch; not implemented or reviewed.
2. GPT evidence: not started.
3. Saved baseline service: not started.
4. Evaluation: not started.
5. UI lesson: not started.
6. Documentation, examples and acceptance: not started.

Beads created:

- Task 1: `lab-4gh.1.1.1`.
- Task 2: `lab-4gh.1.1.2`.
- Task 3: `lab-4gh.1.1.3`.
- Task 4: `lab-4gh.1.1.4`.
- Task 5: `lab-4gh.1.1.5`.
- Task 6: `lab-4gh.1.1.6`.

Task 1 dispatched to ngram_core (sol/high), new pure-core files only.

Ruling: benchmark the full pinned documentation with the stock 1,024-entry BPE
tokeniser, plus separate high-diversity 8,192-ID count and generation cases —
training an 8,192-entry vocabulary is a distinct existing tokeniser workload,
not baseline fitting, and exceeded the bounded preparation estimate — the
exact full-corpus/8,192-trained-tokeniser timing remains unmeasured. Do not
write an alternate BPE trainer merely to produce a benchmark. Keep the entire
chosen training stream in each count fit and disclose the measured cases.

Task1 frozen and sent to review_ngram_core (sol/high). 73 focused core/shared-sampler tests passed. Full pinned corpus fits in both orders with char178 and stock BPE1024. High-diversity2m/500k count reached957MiB; generation with Torch reached1144MiB. Persistence measurement remains Task3 before final web caps. Stock8192 vocabulary learning timed out, disclosed as a separate preparation limit; no alternate trainer.

Task1 review found two Important numeric sampling defects, tracked in lab-4gh.1.1.1.1, lab-4gh.1.1.1.2. Original implementer assigned fix round1/5. Ownership extends minimally to shared model/sampling.py and its focused test for an optional draw dtype; existing GPT defaults preserved. Refresh generation measurements only; unchanged count/BPE preparation evidence remains valid. Reviewed source copies at /private/tmp/modellab-ngram-core-pre-fix.

Task1 fix round1/5: two addressed, zero open. Independent scoped review approved
both numerical corrections, all five hashes matched. Reviewer additionally
compared previous/current GPT choices and generator states with both global
random dtypes; defaults identical. Corrected 4096-draw maximum stream689466bytes,
slowest0.893460s; full count measurements unchanged. Report task-1-rereview-1.md.
Task1 awaits controller full gates and explicit-path commit before completion.

Controller complete gates green:2198server/5platform-or-opt-in skips,1009web, typecheck/build,19real browser journeys passed (52.6s). Browser temporary server shut down. All frozen product hashes match. Evidence2lunhh00 and modellab-model-assets-browser-my07hawd.

Task1: complete (commits a338b00..fd379f4, review clean). lab-4gh.1.1.1 closed. Task2 GPT input evidence is next; no n-gram page is claimed complete yet.

Task2 input-evidence implementation starts from ed28d91. Owner preview is now
frozen at that reviewed commit; its approved Qwen download runs separately.
Ruling: Task2 may proceed while the controller verifies the recorder from the
frozen snapshot — no shared product writes or live server imports — pause heavy
tests for acceptance if requested, then freeze before complete gates.

Task2 fix round1/5: three findings addressed, none open; complete restore before rewind, per-invocation evidence and Timeline bad-frame isolation. Independent task-2-rereview-1.md approves spec and quality; 261 focused passes. Changes remain uncommitted pending shared gates; full gate g4tzkxn0 previously failed six Timeline fixtures, now covered by passing focused tests. Task3 may build on reviewed Task2 interfaces.

Task3 dispatched to ngram_service (astra/high) after Task2 independent approval. New ngram store/service/routes plus narrow app/reset integration; disjoint from code-context UI and Outpost dataset work. Expensive benchmarks held during root candidate gates.

Reviewed candidate gates passed:2248 server tests/5 skips,1010 web tests,typecheck,build;19 browser journeys passed53.7s. Evidence /private/tmp/modellab-handoff-gates-a7onr7mo and /private/tmp/modellab-model-assets-browser-sfat9b4d. All candidate source hashes match. New code-context/MCP/ngram-service work excluded from this frozen candidate.

Task3 frozen and sent to review_ngram_service (astra/high),69focusedtests pass. Actualcomplete pinnedcorpus/char+BPE fit-reopen-export measured; 1.3M diversity persistence peak873MB,2M1.24GB. AdoptmeasuredHTTP1.3Mtrain/500kval/4MiBsource/vocab8192/4096draw; coreunrestricted. Ruling: navigationreadsbounded storedmetadata only, explicitmodelactions validatefullbody; this honoursmetadata-onlynavigation globalconstraint withoutclaimingcurrentfullintegrity.

Task3 review found4Important issues:datasetmanifest identity/privacy, actualencoderstream bytebudget, boundedcurrenttokeniser recheck, alphaJSONnumbernormalisation. Fixround1/5 assignedoriginalngram_service with reviewedprefixcopied /private/tmp/modellab-ngram-service-pre-fix1. Narrow optional sharedencoder/evidence limits allowed; GPT defaultbehaviour mustremain unchanged and regressionchecked. No nexttaskdependsuntil reviewedfixes.

Task 3: fix round 1/5 approved (four addressed, zero open); see task-3-rereview-1.md. Frozen source in /private/tmp/modellab-code-context-candidate-4m3m8dwz for root combined gates. Task 4 dispatched to ngram_evaluation (astra/high); narrow read-only encoded.py reopen extension approved to avoid rebuilding missing saved inputs during evaluation.

Task 3 root integration approved: guide API inventory now lists the four actual GET routes; root compared it with router decorators. Combined frozen gates passed 2,347 server tests (5 skips), 1,036 web tests, typecheck and build. Evidence /private/tmp/modellab-handoff-gates-ma_n2zht and /private/tmp/modellab-handoff-gates-nbhasvia. Task 4 calibration numbers live in its report until Task 6 publishes the complete guide, avoiding an incomplete public chapter.

Task 4 review requested two important fixes: evaluation must not recover pending placed-checkpoint writes/deletions, and strict reference loading must reject contradictory catalogue/checkpoint architecture. Two minor corrections cover complete external shard inventory and useful oversized-manifest errors. Original author assigned fix round1/5; snapshot /private/tmp/modellab-ngram-evaluation-pre-fix1. Root permits narrow read-only lookup extensions while preserving normal recovery callers. Task5 awaits reviewed fixes.

Task 4: fix round 1/5 approved (all four findings addressed, zero important open). Minor follow-up: normalise equivalent dropout0/0.0 values in the strict loader; original author owns that isolated change. Full frozen gates underway.

Ruling: run Task 5 UI and the independent example/documentation portion of Task 6 in parallel on the reviewed Task 4 contracts. Task 6 browser acceptance waits for the real UI. ngram_ui owns route, components, explanation contexts and snippet markers; ngram_docs_example owns guide/glossary/catalogue/example/tests and later e2e. Both astra/high, no shared source edits. Runtime algorithms and owner preview remain unchanged during this build.

Task 4 fully approved, including numeric dropout follow-up. Frozen combined gates passed 2,384 server tests (5 skips), 1,037 web tests, typecheck and build in /private/tmp/modellab-handoff-gates-7y1zpiaz. Root then verified the final numeric follow-up with eight targeted tests (2.15 seconds) and rebuilt the frontend source reader. Scoring arithmetic and resource limits are unchanged. Task 5/6 main-workspace edits are excluded from this frozen checkpoint.

Task 5 review requests four important corrections (read-only catalogue including mounted shell, cancelled destructive retry, terminal missing-job recovery, valid long-token layout/count visibility) and three minor UI explanations/link/focus corrections. Original author receives one consolidated fix round. Prefix /private/tmp/modellab-ngram-task5-pre-fix1. Ruling: permit a narrow read-only run catalogue used by N-gram and its mounted header/hardware readers, preserving ordinary Runs recovery. Include shared query cache/live-event behaviour and pending references in regressions. No change to normal checkpoint recovery elsewhere is authorised by this fix.

Task 6 example and export evaluation approved. Two guide corrections (adapter batches versus underlying forwards; new glossary terms) and the real browser journey were independently approved in task-6-rereview-1.md. The real journey passed in9.9 seconds. Root combined pre-fix UI/docs gates passed 2,391 server tests (5 skips), web tests, typecheck and build; Task5 findings still block its release.

Task 5 fix round 1 approved independently: all seven findings addressed, none open. The mounted lesson and shell leave pending checkpoint journals unchanged; the ordinary Runs workflow still recovers them. Actual browser coverage includes a valid 256-byte token at 390 px. See task-5-rereview-1.md.

Final frozen Task 5/6 integration gates passed 2,391 server tests (5 skips), 1,056 web tests, typecheck and build. Evidence: /private/tmp/modellab-handoff-gates-t7mc6jaf. Final full browser gate is underway before the whole-plan review and owner rollout.

Final full browser gate passed all 21 real journeys in 60.93 seconds, including actual N-gram fit/inspect/generate/score/GPT comparison/export/delete, pending-checkpoint immutability and long-token phone layout. Evidence: /private/tmp/modellab-model-assets-browser-63f30z_g. Task 5/6 are ready for the final whole-plan review; the owner preview remains on its previous reviewed snapshot until that review finishes.

Whole-plan review at adb20c7 found two important admission gaps: a same-size local token-shard edit before first evidence capture can be accepted by both new models, and direct N-gram fit can pair a dataset with another dataset's tokeniser. Both are held for one consolidated final fix wave, tracked as lab-4gh.1.1.7 and lab-4gh.1.1.8. Preview rollout is blocked on these fixes and the scoped independent re-review.

Ruling: verify the actual opened cached bytes against the encoder-recorded checksums and vocabulary for new verified evidence and evaluation reopen; enforce the existing picker's tokeniser ownership condition in fit admission. These strengthen the plan's actual-input and privacy contracts without changing legacy model claims. A digest check detects accidental or partial changes; it does not authenticate an attacker who can rewrite every source and manifest consistently.

Final review declined items: accept the separate reviews for unrelated interleaved features; retain the disclosed unmeasured trained-8192-BPE capacity case; local consistency is not hostile-manifest authentication; GPU, physical touch devices and remote installations remain unverified, with no release claims for those checks.

Final fix wave, adb20c7..cfaaf27: both important findings independently addressed, no new breakage. Root reproduced all nine new cases passing (2.10 seconds); author focused gate passed 289 with one platform skip. Re-review checked additional differing physical-shard and immutable-buffer boundaries in uint16 and uint32. See final-fix-report.md and final-rereview-1.md. No further fix wave needed.

Complete frozen gates on cfaaf27 passed 2,400 server tests (5 skips), 1,056 web tests, typecheck and build. Evidence: /private/tmp/modellab-handoff-gates-gp6q6hhw. Final browser gate is underway; release follows that result.

## Completed slice

All six tasks, their follow-up findings and lab-4gh.1.1 are complete. The broader lab-4gh.1 remains open for other model families. Final full browser gate passed all 21 journeys in 61.2 seconds, including both N-gram journeys, on the exact reviewed product bytes of cfaaf27. Evidence: /private/tmp/modellab-model-assets-browser-08zf0l8y. No unresolved review findings. The branch and workspace are preserved; no PR, merge or push. Owner preview rollout is the last operational step.

Supported measurements and limitations remain those in the guide: complete pinned documentation with character and stock 1,024-entry BPE tokens, measured sparse-count capacity, adjustable bounded interactive generation, and up to 128 identical held-back targets for comparison. These do not establish answer quality or a production Outpost improvement. The embedding design remains proposed and awaits the owner's separate agreement.

Owner rollout complete: PID 66977 serves frozen commit f5efaa47931043116cca64d0b2a62568b7380af8 from /private/tmp/modellab-owner-preview/f5efaa479310, preserving repo/data, access-token and protected network settings. Local URL http://127.0.0.1:8321; home-network URL http://192.168.1.232:8321. Post-rollout browser checks passed at 1440 and 390 px in light/dark themes: lesson and four guide diagrams loaded, no page overflow, browser errors, writes or off-origin requests. LAN route returned HTTP 200. Evidence /private/tmp/modellab-owner-app/ngram-smoke.json. No owner models/datasets were created by the smoke check; Outpost remains untouched.
