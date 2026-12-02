# Approved RAG lab — release handoff, 2 December 2026

## Current release pass

The owner resumed the main work on 2 December after the small layout task.
The stop instructions below are historical, superseded by that explicit request.
The whole-change independent review is complete; five important findings have
regression fixes, recorded in final-review.md. Full server gate: 3,365 passed,
nine skipped; web: 1,462 passed with typecheck/build. Full browser acceptance passed: 64 tests, three optional skips. Release df9eaa6
was deployed and checked at http://192.168.1.232:8321/knowledge. The four-stage
page connects to the existing local Qwen3 0.6b through cloud-disabled Ollama.
Exact current runtime metadata is /private/tmp/modellab-owner-app/process.json;
subsequent documentation/Beads-only commits do not change the tested app logic.
README includes actual answer-comparison, first-window and vector screenshots.

Minor teaching polish is tracked in lab-djc.8. Rapid microscope navigation can
cancel a browser request while its CPU read finishes, yielding an explicit busy
state; product coordination is tracked in lab-guw. Browser acceptance now waits
for the displayed private view and primary saved state before the next action.
No production retry loop was introduced. All 27 saved owner data/config files
are unchanged. Existing startup cleanup expired 54 temporary upload files
(18 folders unused for over 24 hours); those temporary receipts are not claimed
to survive. Dataset source copies remain unchanged. Follow-up lab-i6r covers
clear expiry teaching and deployment staging preservation. Outpost is untouched.
The release epic and six tasks are closed; larger integrations remain parked.

## Historical stop checkpoint

The owner explicitly asked to stop soon because tokens were low and to file all
remaining work in detailed Beads. Work is now stopped at a saved implementation
checkpoint. Do not resume automatically without a new owner request.

**The owner subsequently requested committing and pushing this checkpoint on
2 December, together with README screenshots.** Source and documentation are
being preserved on main; check the latest Git commit and remote status. The
implementation is still **not deployed** and is not a completed release. No
other branch or worktree was made. The earlier plan commit is fa02805.

Current home app remains the earlier f9a05c129b71 snapshot, PID recorded in
/private/tmp/modellab-owner-app/process.json, http://192.168.1.232:8321, owner data
in this repository's data directory. Access-token requirement remains disabled
as requested. No owner data or live/sibling Outpost was changed. Temporary real
Ollama/app smoke instances and browser test servers were stopped. Never reset
owner data for acceptance tests.

## Tickets and authority

- lab-djc.7: approved connected RAG teaching release; six existing child tasks.
- **lab-djc.7.6.1**: exact remaining browser acceptance, review and safe-release
  work, with current failures and next diagnostic steps.
- **lab-djc.2.1**: detailed future linked pretrained/scratch/word vector-search
  comparison, 3D inspection, tracing and teaching requirements from the latest
  screenshots and tool references. Reuse current actual 2D PCA work.
- lab-lf3: existing pretrained-encoder/adaptation programme; do not duplicate it.
- Automatic Notion synchronisation remains cancelled. Manual import/reimport.

Approved spec: docs/superpowers/specs/2026-12-01-knowledge-base-lab-design.md.
Plan: docs/superpowers/plans/2026-12-01-knowledge-base-lab.md.
Task reports and independent reviews are in this handoff folder. The owner
approved the concrete design on 1 December; no repeat approval is necessary to
resume its existing scope. Current owner stop supersedes continuous execution.

## Implemented and saved

Backend server/modellab/knowledge/: strict immutable snapshots, actual Unicode
record/chunk spans and provenance, checked file reads, BM25 contributions,
actual saved scratch-encoder vectors/cosine, deterministic passage-fitted 2D PCA
with the question projected using the same basis, exact native GPT inputs and
actual generated-token events, local-only Ollama provider with exact submitted
payloads, jobs/cancellation/deadlines, saved comparisons/history/export/cascade
and crash recovery. Integrated app/reset/tasks/storage. Existing data remains
untouched. Numeric-loopback model endpoint is operator configured; page loads
do not contact it. A database is not required for bounded immutable snapshots;
owner says SQLite first if later needed, PostgreSQL later.

Frontend web/src/features/knowledge/: four stages (prepare/search/input/answer),
Beginner/Technical/Developer, search-only/model-only/RAG comparison, real vector
and score tables, chunk spans, PCA map with linked source/rank/vector selection,
exact input and context-limit evidence, actual answers and token probabilities,
private-data controls, history, compare, export/delete. Nav, Storage and Downloads
integration included. No new packages. Guide catalogue/source/API inventory
updated. Owner's screenshots are visual inspiration, never fabricated evidence.

Teaching/CLI: docs/knowledge-base-lab.md, examples/knowledge_base.py, authored
Falcon notes (three then five servers, missing/conflicting evidence), glossary,
architecture, README and real-world RAG/search/serving guides. Explain why RAG,
why plain search can be enough, two separate model roles, no weight changes at
inference, private/current notes, index updates and real deployment gaps. Cosine
is not correctness probability; a 2D point is a projection of the full vector.

## Verified evidence

- Full server gate with local socket permission: **3359 passed, 9 skipped** in
  410.77 seconds. Log /private/tmp/knowledge-server-gate-approved.log. An earlier
  restricted run failed to open loopback sockets; do not mistake it for a code
  regression or count it as a passing run.
- Foundation 31 focused; provider 70; actual dense/PCA/retrieval/workflow group
  27; native and recovery/publication regression tests green. See task reports.
- Docs/CLI/provider group 100; Guides 17; final doc/link/GET inventory 23 passed.
- Web typecheck passed. Eight knowledge interactions + Layout =33 focused tests
  passed after fixing nav expectations. Earlier full web suite: 1454 passed,
  one nav-inventory failure; fixed in Layout.test.tsx, but **fresh full web gate
  still needed**. Build passed before last small visual refinements, so rerun.
- e2e/knowledge-vectors.spec.ts: **1 passed in 10.8s**, actual trained encoder,
  real saved SVG coordinates, raw vectors/ranks, repeated keyboard movement,
  1440/390 light/dark screenshots and reopen without repeating search.
- e2e/knowledge-base.spec.ts: **not passing yet**. Fixture request envelope,
  sample_prompt and finished status were corrected. Latest attempt timed out
  at getByLabel('Ready dataset',{exact:true}).selectOption(notes.id). The saved
  accessibility snapshot shows that combobox AND the correct named options.
  First investigate locator semantics (implicit label wrapping select includes
  option text; try getByRole('combobox',{name:'Ready dataset',exact:true})) and
  selected ID before declaring an app bug. Later text checks should scope to
  visible Search only region; visited stages remain mounted hidden. Wait for
  asynchronous work before next actions. Reopen via Link to this saved attempt.
  Log /private/tmp/knowledge-e2e.log; error context under e2e/test-results/.
- A full real isolated Ollama 0.40.16 / installed Qwen3 0.6b API experiment passed
  source→snapshot→BM25→preview→two replies→reopen. Model-only invented Falcon
  Games; supplied notes produced three servers but failed proper citation.
  Exact payloads and original answers were retained; this is one observation,
  not an accuracy claim. /private/tmp/modellab-rag-full-smoke.log and script.
  The smoke copied verified existing blobs into disposable storage, no downloads.

## Review fixes already made — do not redo

Foundation: canonical payload verification for cascade refs, interrupted deletion
staged privately and recovered, strict catalogue summaries, portable asymmetric
split provenance. Native: real token byte spans, full/partial/omitted passage
visibility, reject all-hidden RAG, separate omitted citations, full-vocabulary
finite checks, retain a completed first arm if the second stops. Integration:
late publication expiry retains actual arms in a failed receipt; durable intent
before inference; hidden intent bytes counted; deletion fails closed while a
recovery intent could resurrect evidence; recover on non-crash publication
failure where possible; shared blank-question rejection, correct progress,
/prompt alias, separately measured preview and provider wall times. Fresh
whole-change release review remains required.

## Resume order

1. Inspect git status and this handoff; preserve all new files. Read each report.
2. Finish native browser journey and run it with the vector test in **one**
   Playwright invocation. Do not run concurrent suites sharing web/dist and
   test-results. Use disposable data only. No owner dataset writes.
3. Inspect actual 1440/390px, light/dark, keyboard/reduced-motion renders. The
   UI report mentions a possible SVG focus concern; the real vector browser
   test already passed repeated navigation, so validate rather than assume.
4. Fresh web test/typecheck/build and full browser suite. Server full gate is
   recorded above; repeat after substantive backend fixes, not mechanically.
5. Independent whole-change review and meaningful regression fixes. Add real
   screenshots to README/docs/screenshots. Do not ship unreviewed changes.
6. Explicit-path commits, Beads export, push and safe deployment after checking
   owner idle state/catalogues. Preserve unrelated .beads/interactions.jsonl
   and untracked docs/superpowers/specs/2026-11-29-outpost-connection-design.md.
7. New provider production startup still needs checking: current home app does
   not yet have MODELLAB_OLLAMA_LOCAL_ONLY=1 configured. Check existing listeners;
   any new local daemon must use OLLAMA_NO_CLOUD=1. Do not modify Outpost. Existing
   safe deployment script /private/tmp/modellab-deploy-built-snapshot.py checks
   committed source/build/idle state and preserves owner data and rollback.

Commands: server `UV_CACHE_DIR=/tmp/modellab-uv-cache uv run pytest`; web `pnpm
 test && pnpm typecheck && pnpm build`; browser `pnpm --dir e2e exec playwright
 test knowledge-base.spec.ts knowledge-vectors.spec.ts --trace off`. Socket/
 browser tests need local execution permission in the restricted environment.

No release ticket is closed on the strength of implementation alone. Latest
Beads JSONL is exported. The owner explicitly authorised a committed and pushed
source checkpoint while browser acceptance and final review remain unfinished.

## README and commit follow-up, 2 December

Owner requested all changes committed and pushed, with README screenshots.
Fresh web suite: 1,455 passed; typecheck and production build passed. Vector
browser test passed again; clean component screenshots now hide the sticky app
header during capture and are included in README (dark/light desktop).
README also includes an ingestion/search/model-input diagram and explains two
model roles, unchanged weights and why cosine is not correctness probability.

Native browser selectors now use accessible combobox roles and scope source
text to the visible Search only panel. It advanced beyond dataset selection,
but subsequent attempts failed waiting for reviewed input/search results.
Likely test synchronisation still needs explicit enabled/response waits for
all background actions; diagnose before changing application behaviour. Do
not claim this native journey passed. New log:
/private/tmp/knowledge-checkpoint-native.log. Earlier combined run:
/private/tmp/knowledge-checkpoint-browser.log.

Visual inspection also identified a real narrow-layout issue: the Technical
PCA coordinate table wraps its first-column buttons vertically at 390px. Keep
readable column widths and horizontal table scrolling rather than squeezing
labels to one character. Desktop screenshots are accurate; no narrow screenshot
is advertised in README. This is recorded in lab-djc.7.6.1 for the release pass.
The production app and owner data have not been changed.

## Small layout follow-up, 2 December

After a delayed approval, the owner requested one small task rather than resuming
the release. The Technical PCA table now keeps button labels and exact numerical
values on one line, using the existing keyboard-accessible sideways table scroll
on narrow screens. The real vector browser regression failed on the original
390px wrapping and passed after the scoped CSS fix, at 1440/390px in both themes.
The narrow screenshot was visually inspected. The web gate also exposed the
README handoff link missing from the local source catalogue; it is now included.

The earlier source checkpoint and README were committed and pushed as 5541aed
and 11e79e5. This small follow-up has not had independent agent review; include
it in the pending whole-change review. Native browser acceptance and the other
release checks remain parked in lab-djc.7.6.1. No deployment or owner data changes.
