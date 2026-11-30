# Task 4: Visual inspector and beginner-to-advanced teaching

Preparation only until Task 3 is independently reviewed. Read this plan's global
constraints, approved design and Task 3's final API contract. The owner wants a
learning tool first, with detailed practical explanations, real content and many
useful diagrams. Do not show unavailable application features as implemented.

## Files and integration

Create the recorder feature under `web/src/features/recorder/`, with local CSS and
tests. Extend the actual existing routes/navigation, API helpers/types and events
as required. Reuse theme tokens, state components, plain SVG charts and the bundled
diagram renderer. Create `docs/outpost-recorder.md`; update glossary, Guides,
architecture, README and relevant real-world manual activity links once verified.
The manual index is `/guides/real-world`; link to chapters for broader patterns.
No new dependencies or external assets. No Outpost edits.

## Learner journey

1. Explain the three jobs: Outpost chooses documents and builds messages; Ollama
   runs the selected model; the recorder saves what passes between them. The lab
   displays that evidence. Use an offline-boundary diagram. A live Outpost URL is
   not this isolated setup. Show source revision, image/model identity, saved-data
   location, current operation and actionable missing-asset states.
2. Explicit Prepare, Start, Check and Stop actions. Reading the page initiates no
   downloads or container startup. Explain preparation downloads separately from
   runtime isolation. Display measured isolation checks and unavailable checks;
   never substitute a static green badge for runtime evidence.
3. Import named local text into this isolated Outpost through the reviewed action.
   Explain original versus copy, extraction versus search readiness, and whether
   retrieval is enabled for the question. Do not allow submission before documents
   are ready when the user expects a grounded question. Show import failures.
4. Ask a question or continue an owned conversation. A visible Stop action cancels
   actual generation. Clearly separate running, stopped, partial, interrupted,
   failed and completed turns. A zero-call refusal explains why no model was asked.
5. Select a saved capture, including after reload or runtime shutdown. Inspect the
   journey and each actual model exchange. Export exact evidence; delete stopped
   captures with clear selection/focus handling. Explain what the saved data holds.

Controller ruling: provide a clearly named **Test an empty library** activity for
the deliberate grounded question before import. It knowingly sends the real action
to the isolated empty instance and shows the observed result, which may be a
refusal without a model call. Ordinary library questions still require a usable
imported document. This is an explicit lesson, not a fabricated expected answer
or a bypass of server ownership/isolation checks.

## Inspector evidence and visuals

Show question → supplied passages → instructions/history/tools → Ollama exchanges
→ final Outpost answer. These stages are navigation into evidence, not invented
trace spans. A retrieval stage must say when it represents passages supplied to
the model or final source metadata; the recorder does not see every search candidate.

Use a chronological exchange timeline with setup separate from selected turns.
Open a request's messages, system instructions, prior replies, tool definitions,
tool calls and results where actually present. Show the actual protocol and any
native/compatibility change. Explain each new term where encountered. Preserve the
raw request as authority, including unknown fields. Parsed sections should never
replace the original. Any locally recognised passage boundary needs its parser
and Outpost source revision labelled; ambiguous text remains an unclassified message.
Treat all document/model text as untrusted text; no unsanitised HTML.

Show a size chart with exact UTF-8 bytes or explicitly defined Unicode character
counts. Do not add message text sizes and label the sum as the full JSON body's
size. Do not estimate per-section tokens. Backend-reported prompt/generated totals
are separate, name their source and remain unavailable when absent. Stream chunks
are not tokens. Hidden reasoning, activations, exact model tokenisation and rendered
backend templates remain unavailable unless the backend supplies verifiable evidence.

Timing charts label observed first-body-byte/elapsed timing separately from Ollama's
reported nanosecond timings. Null is unavailable, not zero. Units and denominators
are explicit. A fast empty response does not become a zero-time token-speed claim.

Compare raw model reply with saved Outpost text and displayed citation blocks.
Show used, unsupported, repointed and omitted citations as evidence supplies them.
A citation marker is not proof of factual correctness. Explain how to read the
passage and test whether it supports the claim. Preserve failure/notice fields and
partial-result warnings. Safe previews disclose truncation and link to exact export.

## Detailed teaching and practice

Cover the actual patterns here: retrieve then answer; streamed responses; tool
rounds; cancellation; tracing and provenance. Each needs a problem, diagram,
worked observed example, runnable outside-app equivalent, when useful/unsuitable,
failure modes and a concrete evaluation activity. Reader text can link to the
substantial manual, but the screen still needs enough context to make its next
action understandable without prior knowledge.

Provide practical experiments: same question with/without a supplied passage;
question absent from the library; compare backend text and final citations; stop
mid-reply and inspect retained evidence; reload a stopped capture; inspect a real
tool round only when the selected model supports it. Never pretend that a fixture
is real model output, or that a particular model must choose a tool.

## Verification and report

Write focused failing component tests then implement. Cover loading/empty/error,
missing images/models, operation failures/retry, offline checks, document readiness,
active and stopped states, capture selection/reload, disjoint query identities,
zero calls, partial/cancelled/failed turns, safe raw preview, citation evidence,
unavailable measurements, delete/export and keyboard/focus transitions.

Check all new screens at 390 px without page overflow, both themes, keyboard only,
and actual browser lifecycle/capture/reload using clearly labelled protocol fixtures.
Use local pinned Playwright if the browser plugin remains unavailable. No automatic
off-machine requests. Root owns full gates, commit and independent review; do not
run broad suites concurrently. No subagents. Write `task-4-report.md` with exact
files, red/green test evidence, screenshots, remaining limitations and active tasks.
