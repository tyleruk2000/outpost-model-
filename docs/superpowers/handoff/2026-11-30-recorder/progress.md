# SDD ledger — plan: docs/superpowers/plans/2026-11-30-outpost-chat-recorder.md

Owner approved recorder design and execution, then n-gram baseline and embedding
lab. Latest steering: detailed teaching/visuals and file follow-up Beads. Questions
about Industry/Agents/RAG are status/clarification, not additions to current scope.
Initial HEAD c29a29a. Preserve untracked 2026-11-29-outpost-connection-design.md.
New slice Beads: lab-5rj.5.1 and lab-4gh.1.1; embedding parent lab-lf3.

Ruling: work in the existing owner-named branch/checkout — explicit branch and
preservation instructions govern the generic worktree workflow — no new worktree.
Ruling: owner approved the concrete design with “build the recorder” and already
specified agent execution; proceed through implementation without another routine
plan approval prompt — existing authorisation governs — plan remains reviewable.
Ruling: two network-none Docker namespaces linked only via helper Unix socket —
single namespace would let Outpost access raw Ollama and compromise capture — four
owned containers and lightweight control/relay helpers instead of one shared net.
Ruling: root owns full gates and commits, implementers focused tests — server must
run alone and shared checkout must remain stable for measured gates — serial commit
and review checkpoints; no weaker verification.

## Preflight scan

| Tasks/interface | Result |
| --- | --- |
| 1 internal | Durable manifests, exact raw stream, bounded parser; tests cover incomplete rather than fake success. |
| 2 internal | Runtime preparation separated from offline launch; missing assets actionable, not automatic pulls. |
| 3 internal | Turn control and background ownership/reset share one service; correlation uses actual returned reply ID. |
| 4 internal | Visual teaching uses actual data; token totals distinct from section character counts. |
| 5 internal | Fixtures cannot substitute for real Ollama acceptance; unavailable assets left open until choice. |
| 1→2 | CaptureSession begin/finish/cancel/status, Unix RecorderServer; task-1 report freezes exact signatures before helper integration. |
| 1→3 | Same durable store; host reads after service-owned session boundaries, no competing manifest writers. |
| 2→3 | DockerRuntime control/outpost operations and recorded RuntimeHandle; API cannot supply arbitrary URLs or Docker arguments. |
| 3→4 | Route/report is web contract; types derived after review. Reset changes include capture counts and active task refusal. |
| 1–4→5 | Controller owns aggregate gates, source-state comparison, independent final review and actual live evidence. |

Reconnaissance: Docker Desktop available; cached Outpost image has no source SHA
label and cannot establish source provenance. No tagged Linux Ollama image or model
weights in default local store. Do not pull models implicitly. Actual inference
prerequisite remains pending while implementation and isolation checks proceed.
Sibling source HEAD 2ff2e7f16f9c621bedce2c154d15fdc171b2ce92; pre-existing staged
.beads/issues.jsonl export belongs to owner; never alter it.

Baseline before Task1 passed at c29a29a: server1,923+4 platform skips, command137.18s; web969, command11.04s; typecheck0.71s/build1.22s. Logs /private/tmp/modellab-handoff-gates-xanqhx37/. Task1 dispatched to recorder_core (astra/high), bounded leaf module ownership. Root gathers preparation evidence while it implements.

Plan work Beads created: lab-5rj.5.1.1 through .5, mapped to Tasks1–5.
Ruling: manifests hold bounded metadata and raw bodies live separately — a long
conversation must not force list views to read hundreds of MiB — explicit bounded
preview/detail accessors and exact exports, with view clipping labelled.
Ruling: recording limits (8MiB request,256MiB response,256MiB free reserve,30s
connect/120s idle/20min total) protect finite local resources without modifying
Ollama input/options; explain refusals/incomplete records, never imply unlimited
storage or silently cut model context. These are builder choices, not measurements.

Owner steering: add detailed explanations/examples of common patterns across
labs; for projects not currently being built, update Beads. Recorder Task4,
n-gram slice and embedding parent now explicitly require pattern diagrams,
worked/runnable examples, use/avoid cases and failure modes. Future Agents/RAG/
Industry pattern material receives separate child tickets; current sequence stays.

Owner expanded current work with a deep visual real-world AI manual (lab-4gh.3),
beyond follow-ups. Brief manual-brief.md; delegated to real_world_manual (sol/high),
exclusive docs/real-world/**, glossary additions and Guides catalogue group. It
can proceed alongside core because no runtime files overlap. Root must wait for
manual stable/paused before full gates if reader checks inspect its files. Manual
gets independent reader review. No new app dependencies or future lab builds.
Future pattern tickets lab-lsz.2, lab-djc.2, lab-4gh.2 created; active recorder
Task4, n-gram slice and embedding parent amended for pattern pedagogy.

Preparation completed: source SHA2ff2e7f image
sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe,
tag modellab-recorder-outpost:2ff2e7f; labels include source/archive provenance.
Original Dockerfile unchanged, source HEAD/status/index/working diff identical,
existing images unchanged, zero running containers. See preparation-report.md.

Task1 stable: focused21 passed0.39s, actual Unix/TCP sockets; exact contracts in
task-1-report.md. Full pre-commit gate:1944 server passed/four platform skips in
137.06s (138.42s command), web969 pass (10.97s command), typecheck0.71s and clean
build1.22s. Logs /private/tmp/modellab-handoff-gates-kb285hzq/. Manual drafts were
parked under /private/tmp/modellab-manual.peKZrU so unfinished reader links could
not pollute gates; no test weakened. Commit then independent Task1 review.

Task1 committed48bbdfc (basec29a29a); review_recorder_core independent astra/high
review dispatched with /private/tmp/modellab-recorder-task1-review.diff. No runtime
task implementation starts until review is clean. Manual writer released from
gate pause and continues its independent reader files.

Task1 independent review at48bbdfc: five Important findings, no approval yet.
Filed lab-5rj.5.1.1.1–.5, exact review saved task-1-review.md. Original recorder_core
resumed fix round1: setup/turn failure attribution, terminal/recovery metadata
capacity, post-replace fsync rollback, incomplete session creation, status-write
capture-loss truthfulness. No downstream runtime implementation until clean.

Browser validation routing: advertised in-app Browser skill path is missing
(/Users/tylerallen/.codex/plugins/cache/openai-bundled/browser/26.1111.21308/skills/control-in-app-browser/SKILL.md);
search of plugin cache found no replacement. Use the repository's existing pinned
Playwright workflow, explicitly required by owner/repository, for manual and UI
checks. No browser dependencies added and no automatic web calls from the app.

Task1 round1 stable: six regression failures before fixes; final30 passed0.54s.
Original implementer preserves public signatures; near-cap final Outpost result
omission is explicitly partial with result_error. Full gates now running before
fix commit and scoped rereview; no independent approval claimed yet.

Manual rendered QA passed: pinned Chromium, index+9chapters,21 diagrams at1440x900
and390x900 inlight/dark; zero pageoverflow/consoleerrors/warnings/externalrequests.
Keyboard Guides→index→search chapter and H2 focus, codecopy/clipboard verified.
Private port18367server stopped and temporary data cleaned. Evidence scripts
/private/tmp/manual-qa.cjs and manual-keys.cjs; shots /private/tmp/manual-*.png.
Separate technical reader review raised first-project identifier navigation,
stop/resume wording and runnable approval/idempotency evidence; final report pending,
then original manual writer will correct. Manual files stay stable during gate.

Manual reader review found3Important and2worthwhileminor fixes; filed lab-4gh.3.1–.5,
saved manual-review.md and frozenoriginals in/private/tmp/modellab-manual-reviewed-baseline/.
Originalwriter preparing privately until currentgate release; nochangesduringgate.

Task 1 fix round 1 pre-commit gates: 1,953 server tests passed with four platform
skips in 136.16 seconds (137.43 seconds including startup); all 969 web tests,
typecheck and warning-free build passed. Logs:
/private/tmp/modellab-handoff-gates-7eae5_cq/. The corrected implementation and
report will be committed for the independent scoped recheck. The manual remained
unchanged during this gate; its separate review findings are still open.

Task 1 complete: c29a29a..faa609a, independent scoped review approved all five
findings. Closed the task and its five findings. Remote named branch verified at
faa609a92425ec7711b17bf52b891a089712e4ec. Hidden interrupted-creation staging
folders are documented; they do not enter history/recovery and reset can remove
lab-owned captures. Task 2 dispatched to recorder_runtime (astra/xhigh), initially
read-only while the manual's gate runs, then implementation proceeds.

Manual round 1 stable: all five findings corrected; 29 focused server and 21 web
Guides tests pass, all 13 runnable blocks checked. All 21 Mermaid blocks unchanged
from browser QA. Scoped reader recheck dispatched with
/private/tmp/modellab-manual-fix-review.diff against the frozen original pages.

Manual scoped reader review approved all five corrections with no new issue.
Closed its five findings. Full gates running at /private/tmp/modellab-handoff-gates-ncztx9v3/.
Runtime implementer remains read-only/private scratch until gate and commit release.
Root also inspected the rendered mobile system diagram from the recorded QA image.

Manual complete: independent reader review approved. Full server gate: 1,953
passed, four platform skips in 136.53 seconds (137.79 seconds with startup).
All 969 web tests, typecheck and build passed. All 13 browser journeys passed
in 44.7 seconds; the temporary app shut down cleanly. Separate rendered manual
QA covered all 21 diagrams on desktop/mobile in both themes. Closed lab-4gh.3.
No runtime changes or new dependencies were needed for these reader pages.
Runtime Task 2 may resume after this explicit-path manual commit.

Manual committed and pushed at 2134ba2b2467554b8bf8f266565d1b4dbe7caef6;
remote named branch verified at the same revision. Runtime implementer released.
Read-only n-gram reconnaissance delegated to ngram_design_recon (sol/high); this
is design preparation only, with no application changes or new design approval.

Task 3 brief prepared pending the reviewed Task 2 contract. Ruling: add bounded
explicit text-document import and safe raw-body access to the route outline, as
necessary to make the approved local-document and exact-evidence journey usable.
No arbitrary host paths or URLs. Original source documents remain untouched.
The cost is focused lifecycle/API coverage; wider corpus adapters remain future work.

N-gram design reconnaissance recommends a focused saved-model lesson, avoiding
GPT-specific shared-screen assumptions. Draft proposal added; not approved or
implemented. Fresh builder check identified exact training-input provenance and
standalone scoring decisions. Ruling: strict comparison requires tokeniser/input-ID
evidence bound to new GPT checkpoints, verified on start/continuation; old GPTs
remain usable but cannot claim that evidence retrospectively. Baseline scoring is
available without a GPT. The proposal includes equal- and longer-context GPT scores
on identical targets so the short-context benchmark does not hide the distinction.
Owner agreement will be requested after recorder work that can proceed independently.

The n-gram builder's scoped recheck confirms both design questions are resolved;
proposal remains awaiting owner agreement. Recorder runtime integration has verified
the four-container offline topology with a labelled local protocol fixture. Docker
Desktop path translation and known down/unrouted kernel tunnel interfaces are
handled narrowly; exact evidence and refusal tests belong in Task 2's report.
Document import exposed Outpost's storage reserve; runtime builder is correcting
disposable capacity before finalising tests. This is not actual model inference.

Task 2 stable: 53 focused tests passed in 17.91 seconds, including the opt-in
real Docker protocol fixture. No owned containers/volumes/processes remain; source
and existing image tags match their baseline. Full gates: 1,975 server tests passed,
five skips (four platform checks and the separately executed Docker fixture) in
138.70 seconds, 140.24 seconds including startup. All 969 web tests, typecheck and
build passed. Logs /private/tmp/modellab-handoff-gates-3j9h0p3x/. Commit and fresh
independent Task 2 review follow; Task 3 has not started implementation.

Task 2 committed locally as 95a6f54, base 2134ba2. Independent reviewer
review_recorder_runtime (astra/xhigh) has the scoped full diff at
/private/tmp/modellab-recorder-task2-review.diff. Recorder_service (astra/high)
is reading Task 3 and existing app/reset/task interfaces only; no implementation
until explicit release after a clean Task 2 review. No task completion or live
inference claim yet. The named remote remains at the reviewed manual commit.

Task 2 independent review at 95a6f54 found four Important issues; recorded in
task-2-review.md and child Beads. Fix round 1 goes to original recorder_runtime:
missing handles, capture-store recovery ownership, independent mount-policy
assertions and bounded/portable fixture preparation. Task 3 remains read-only.

Task 2 round 1 ruling: permit an additive optional session-scoped CaptureStore
recovery method, with unchanged default behaviour and direct core regressions.
A legacy owned journal can exclude and recover its exact session only; it cannot
prove that another session in an unclaimed store has no writer. Unknown unpaired
non-empty stores must not be silently adopted for whole-store operations. Include
this small core change in the scoped runtime re-review. No automatic migration of
unknown stores is required for this unreleased runtime.

Updated future pattern tickets lab-lsz.2, lab-djc.2 and lab-4gh.2 with the completed
manual chapters and evidence. Their remaining scope is measured interactive lab
lessons and verified feature links; they should reuse, not duplicate, the manual.

Task 2 fix round 1 focused verification: 68 passed in 18.74 seconds, including
real Docker and scoped core recovery. Full gate at
/private/tmp/modellab-handoff-gates-f4he5_tr/ stopped with 1,989 passed/five skipped
and one existing dataset-publication race assertion. It expected saved-run wording
while a paired run still held the dataset; deletion was correctly refused.
publication_test_race (sol/high) is fixing synchronisation in that test only, with
focused evidence and separate review. No suite weakening or blind retry.

Ruling: run the scoped runtime re-review against a frozen working-tree patch and
SHA-256 manifest while the unrelated test fix proceeds. Runtime files stay fixed.
This saves waiting without changing the reviewed bytes. A new full green gate and
hash verification are still required before the explicit-path commit. Patch:
/private/tmp/modellab-recorder-task2-fix-review.diff; hashes:
/private/tmp/modellab-recorder-task2-fix-sha256.json.

Task 2: fix round 1/5 (four original findings addressed, two new Important
findings open: interrupted pairing publication and fixture negative-path cleanup;
frozen working patch based on 95a6f54, not yet committed). Round 2 returns to the
original runtime builder. The small additive core recovery API is reviewed.
lab-72k test synchronisation fix has independent approval and exact deterministic
red/green evidence in gate-publication-test-report.md; fresh full gates pending.

Task 2 round 2 stable: both new failures reproduced, then four focused regression
cases and all 72 combined focused tests passed (19.48 seconds including Docker).
An intentionally failed real startup assertion also proved cleanup before fallback.
Scoped re-review is reading /private/tmp/modellab-recorder-task2-round2-review.diff
against the frozen round 1 files. New hashes are in
/private/tmp/modellab-recorder-task2-round2-sha256.json. Full gates running at
/private/tmp/modellab-handoff-gates-7wel_gpk/. No concurrent agent tests permitted.

Task 2: fix round 2/5 (both new findings addressed, zero open). Independent scoped
review approved. Final full gates passed: 1,994 server tests/five expected skips
in 138.32 seconds, all 969 web tests, typecheck and build. Reviewed hashes matched.
Logs /private/tmp/modellab-handoff-gates-7wel_gpk/. Closed Task 2 and its six findings,
and the independently reviewed test-only lab-72k. Task 3 is now in_progress; release
its original prepared agent only after the explicit-path commit below.
