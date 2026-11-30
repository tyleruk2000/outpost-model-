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
