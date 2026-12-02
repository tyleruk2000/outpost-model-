# Knowledge-base lab ledger

Design: `docs/superpowers/specs/2026-12-01-knowledge-base-lab-design.md`.
Plan: `docs/superpowers/plans/2026-12-01-knowledge-base-lab.md`.
Baseline: main at `0be7056`. Epic `lab-djc.7`, tasks `lab-djc.7.1`–`.6`.

## Authority and current state

Owner asked to work on the connected business knowledge-base assistant after
confirming manual imports, their own models/other supported models and a deep
visual teaching experience. Automatic Notion synchronisation is cancelled
(`lab-djc.6`); no live/sibling Outpost changes. Existing data must be preserved.
The new project's concrete design has now been written and independently checked.
Approval requested through the asynchronous question on 1 December. **Do not
implement until that design approval arrives.** This is the explicit AGENTS.md
new-lab design gate, not a new permission request for routine coding. Once it
arrives, execute the six tasks, review and release without further routine stops.

No application code changed, no runtime started, no model downloaded and no
owner dataset mutated during this preparation. Current deployment remains the
combined-dataset reader release. All new files here describe proposed work.

## Code audits

Two read-only agents inspected corpus/data reuse and model providers. Reuse
checked saved dataset records in the existing bounded child reader. Keep origins
split-scoped because portable imports can reuse document indices. Bind shard
digests as well as logical text; archive paths are labels, never read targets.
Existing PairBundle training/family rules and Markdown exclusions are unsuitable
as the arbitrary-business-document snapshot format. Reuse safe-store patterns.

Scratch search encoder is real and inspectable: 32-dimensional vectors, at most
64 input characters, batches of at most 32. Preserve unknown/omitted input and
exact checkpoint identity. No reusable BM25 implementation exists in the lab.

Native GPT generation should reuse checked checkpoint observation and the native
sampler. Chat's line-oriented wrapper/newline stop is unsuitable. The prompt
microscope has tighter 128-token/eight-step inspection bounds; gate links and
retain original evidence. A 256-context authored test fixture must feed a real
passage to generation; 64-token user models may legitimately fail strict fit.

Installed Ollama 0.40.16 and local Qwen3 0.6b files were observed; existing
read-only model-asset verification passed. No host default-port listener was
observed. Recorder's Ollama is Docker-private and coupled to Outpost: do not
start it for this lab. Native `/api/chat` exposes submitted messages/reported
counts, not an exact internal tokenised template. Tag digest checks are observed
identity, not cryptographic proof of weights executed by a separate daemon.

## Independent builder check

Reviewer raised five important design ambiguities; resolved in the design and
plan before presenting approval:

1. Operator-configured loopback endpoint only, no arbitrary LAN-selected port;
   operator startup attestation for local/cloud-disabled operation.
2. Strict native input-plus-output capacity, genuine nonempty-evidence fixture,
   explicit model-only mode for empty evidence and honest tiny-model limits.
3. Stop/completion race under one lock; cancelled terminal attempt is not a
   completed comparison. Hold the lease through finalisation/reset exclusion.
4. Snapshot has lexical corpus; dense vectors/ranks are frozen in SearchReceipt
   keyed by encoder revision. Compare never silently reruns retrieval. Historical
   copied evidence reopens without the original dataset or checkpoint.
5. Ollama observed tag identity, submitted versus consumed context, separate
   thinking/output, and version-tested fit claims.

Rereview found the decisions resolved; final plan incorporates explicit
model-only mode, microscope limits, unverified Ollama fit fallback and startup
attestation. No further owner design question was identified. Independent review
does not substitute for the owner's required agreement of the concrete design.

## Next action

Read the approval reply. If approved, mark the design agreed and begin Task 1
(`lab-djc.7.1`) with failing source/job lifecycle tests, then implement and review.
Keep unrelated automatic interaction audit and old untracked Outpost design out
of commits. Full adaptation comparisons, hybrid/reranking, generic model servers
and advanced resource attribution remain separate Beads.


## Approval and preflight

Owner approved the concrete design on 1 December ("Yeah I approve") and
confirmed "With rag". The earlier pending-approval gate is satisfied. Execute
all six tasks; no additional routine design question is needed.

Ruling: keep the existing owner-authorised main checkout rather than creating
another branch/worktree. Preserve the two unrelated dirty items; agents own
explicit files, and root alone stages/commits/deploys.

| Task/pair | Contract checked | Ruling |
| --- | --- | --- |
| 1 | Snapshot bounds, child reader, jobs and safe storage | Implement no partial snapshot publication; cancelled attempts are a separate terminal state. |
| 2 | Real lexical/dense data and immutable search receipts | Dense receipt owns encoder-version vectors; no mutable unversioned index. |
| 3 | Strict fit, saved GPT identity, actual answer | Full input plus output must fit unless explicit rolling mode; never claim hidden evidence was read. |
| 4 | Local Ollama and observed identity | Operator configuration owns endpoint; tag checks are observed identity, not proof. |
| 5 | Four connected stages and historical state | Use server receipts as evidence, not mutable form values. |
| 6 | Real acceptance and release | Native fixture actually includes evidence; Qwen smoke must be real and use installed files. |
| 1/2 | Snapshot -> SearchReceipt | Strict immutable schemas reviewed before integrating search. |
| 1/3/4 | Service, storage and cancellation | Shared lease/status/publication contract; root resolves integration edits. |
| 2/3 | SearchReceipt -> prompt | Selected IDs must belong to frozen receipt; no silent search replay. |
| 3/4 | Two answer providers | Common comparison schema but different observability; optional fields remain unknown. |
| 1–4/5 | Public HTTP schemas -> typed UI | Freeze API contract before delegated UI integration. |
| 5/6 | Visual flow -> browser acceptance | Reopen original evidence, not a new inference; shared docs use measured behaviour only. |

No contradictory requirement remains after the builder-check resolutions.
Task 1 begins with source and job lifecycle tests. Agents use the existing
repository skills, with root integration and independent review gates.


Ruling: implement the independent Ollama transport portion of Task 4 alongside
Task 1; it uses only existing HTTP/error utilities, with no integration against
unreviewed foundation code. Task order/review still gates integration. This saves
idle time without allowing one unfinished subsystem to build on another.
Owner further clarified the core lesson: search-only vs model-only vs RAG,
multiple models and extensive actual visuals. Search receipt is the search-only
baseline; no third generation request is needed. If a database is needed use
SQLite; immutable file storage remains appropriate for this release.

## Backend implementation and review, 1 December

Task 1: foundation implemented; 31 focused checks green. Independent review
found canonical cascade validation and interruption-safe deletion gaps; both
were reproduced and fixed before integration. Task 2: 12 retrieval checks green,
including actual saved encoder and immutable receipt round trip. Task 4: 70
provider checks green and independent provider review found no blocking issue.

Root native generation: actual 256-context GPT evidence, unchanged checkpoint
hash, strict fit, exact tokens and cancellation verified. Native reviewer found
suffix-mode evidence visibility, whole-vocabulary finite checking and preserving
a finished first arm. Regression tests cover the corrected behaviour. Native
input now reuses actual byte spans from the saved tokeniser, distinguishes
full/partial/omitted passages, and refuses a RAG input with no complete passage.
Markers for wholly absent passages are separate from valid mapped markers.

Root integration: prepare/search/pin/preview/compare/reopen routes are wired.
Public native test trains a real small GPT, includes a complete source passage,
records both actual answers and reopens without generating again. Every answer
attempt is marked private because questions and outputs can themselves contain
private material. This is conservative export protection, not an assertion that
all source datasets were marked private.

Independent integration review reproduced late-expiry data loss and a pending
journal surviving deletion. Regression fixes preserve actual completed arms in
a failed expiry receipt, count hidden private recovery bytes, and refuse deletion
while any recovery intent remains. Pending input is durably recorded before
inference, restored as interrupted after a crash, and never automatically rerun.
Lost in-flight tokens are explicitly unavailable. Publication and job exclusion
stay coupled until final cleanup. The planned /prompt route is also supported.

A real full API smoke used a disposable app/data folder and cloud-disabled
Ollama 0.40.16 with existing Qwen3 0.6b files (no download or Outpost changes).
The no-evidence answer invented Falcon Games; the RAG arm answered three
servers from the supplied note but failed to cite it correctly. Both exact
payloads, outputs, reported counters and measured lab wall times were retained
and reopening returned the original evidence. This is one observed experiment,
not an accuracy claim. The temporary app/daemon were stopped afterwards.

Ruling: the owner's new screenshots add a linked actual 2D PCA passage map to
this release. Fit on valid saved passage vectors only and project the question
with the same basis. Full-vector cosine scores remain authoritative; no invented
semantic clusters or percentage-correct interpretation. Degenerate data must
show an unavailable reason. A database is not required for these bounded
immutable snapshots; any later database work starts with SQLite, per owner.

Verification note: the first full server invocation lacked local socket access,
so its loopback server tests could not run. A fresh full gate with local socket
permission is in progress; do not report that first invocation as a passing gate.

## Owner-requested source checkpoint

On 2 December the owner explicitly requested all changes committed and pushed
and README updated with actual screenshots. This authorises preserving the
unfinished source checkpoint, not declaring release acceptance complete.
Fresh web suite: 1,455 passed; typecheck/build passed. Vector browser passed;
native browser synchronisation and narrow Technical table layout remain in
lab-djc.7.6.1. README uses verified desktop dark/light vector captures.
Deployment remains unchanged. See RESUME.md for current next actions.

## Approved resumption, 2 December

The owner explicitly resumed the main RAG work after the small table fix.
Continue the approved six-task release on main; do not restart Deeper look or
expand into the deferred integrations. Browser plugin unavailable; use the
repository Playwright workflow on disposable data.

Initial resumed native/vector journeys passed. The earlier native flakiness
was addressed by waiting for enabled keyboard controls and the saved snapshot
before search. All four stages now have 1440/390px light/dark captures. The
complete browser suite passed: 64 tests, three skips, 4.1 minutes before review
fixes. Post-fix gates are required before release.

The independent whole-change review and five important fixes are recorded in
final-review.md. Red-to-green tests cover historical-answer labels, late encoder
pins, actual first-window decoding, interrupted journal publication, and accepted
Stop with one or two write failures. Minor findings stay in lab-djc.8.

Ruling: keep earlier saved prompt receipts readable without rewriting their
digests. A missing decoded first-window field is unavailable; full source and
saved token IDs remain inspectable. Fabricating a decoded suffix would imply
evidence the historical receipt never recorded.

## Final release gates, 2 December

All post-review gates passed: server 3,365 passed/nine skipped (396.74s);
web 1,462 passed, typecheck and production build passed; full browser suite
64 passed/three optional skips (4.1 minutes). Updated docs checks: 23 passed.
Native and scratch-vector RAG browser journeys use actual models, preserve
original replies across reload and capture all four stages at 1440/390px in
both themes. README answer and first-window screenshots were visually checked.

The browser gate initially exposed rapid navigation overlapping an aborted
saved-model read. Instrumentation reproduced the original step-0 read followed
5–10ms later by its replacement; stopping browser delivery does not cancel the
server CPU read. The affected tests now wait for the displayed private view or
verified primary before their next action; ten repeated microscope checks and
the final full suite passed. These small test-only changes were root-reviewed,
not independently agent-reviewed. Product navigation coordination remains
lab-guw. No production reader or retry behaviour was changed.

All 81 pre-existing owner data files match their pre-release size and SHA-256.
The home app is idle with one dataset, one tokeniser and one run. Local Ollama
0.40.16 was started on numeric loopback with OLLAMA_NO_CLOUD=1, using existing
Qwen3 0.6b files. Final deployment and post-restart checks follow below.

## Deployment accepted, 2 December

Pushed main and deployed reviewed release df9eaa6 through the committed-snapshot
script. Previous runtime metadata remains available for rollback. The app binds
the existing home-network address, access-token requirement remains off, and
the operator-configured Ollama endpoint is numeric loopback with local-only
attestation. Live browser check opened /knowledge, found all four stages,
connected to installed Qwen3 0.6b, and found no page errors or desktop overflow.
No prompt was generated and no test dataset was added to the owner store.
System is idle; catalogue counts remain one dataset, one tokeniser and one run.

Preservation qualification: before restart all 81 original files matched. After
restart, all 27 saved owner/configuration files still match exactly, including
dataset source copies, records, tokeniser, model checkpoints and metrics. The
existing startup call to clear_stale_uploads removed 18 expired temporary
upload folders (54 files) under its 24-hour last-use policy. Those temporary
receipts are gone; do not report all 81 files as preserved or reconstruct their
metadata. No changed surviving file was found. lab-i6r records expiry teaching
and private staging preservation in future deployment procedures.

Closed lab-djc.7, its six tasks and release follow-up .7.6.1 after live acceptance.
Remaining work: lab-djc.8 (small teaching polish), lab-guw (rapid microscope
navigation coordination), lab-i6r (temporary uploads), and the previously
detailed larger embedding/RAG integrations including lab-djc.2.1.
