# Outpost chat recorder implementation plan

> For agentic workers: use subagent-driven-development with independent task review.

**Goal:** Capture and explain real offline Outpost/Ollama chat without changing Outpost.
**Architecture:** Two network-none Docker namespaces. Outpost reaches a restricted
recorder over a Unix-socket relay; the recorder alone reaches offline Ollama. Host
control uses fixed Docker exec commands, never general network APIs. Saved evidence
feeds the lab's local interface.
**Tech stack:** Python standard-library helper, existing FastAPI/React app, Docker,
unchanged Outpost and Ollama runtimes. No new application dependency planned.
**Spec:** `docs/superpowers/specs/2026-11-30-outpost-chat-recorder-design.md` (approved).

## Global constraints

- All new code in outpost-model; sibling checkout and live Outpost unchanged.
- Outpost and Ollama offline. Lab internet use cannot become their egress proxy.
- Preserve real native Ollama bodies/options/streams; no scratch-GPT reply limit.
- No automatic model pulls. Runtime uses prepared images and local model weights.
- Actual data, observed timings, backend-reported counts and unavailable values
  must remain distinct. Stream fragments are not tokens.
- British spelling, detailed zero-knowledge teaching, diagrams, source links,
  glossary, keyboard access, both themes, 390 px without page overflow.
- Existing branch `claude/friendly-edison-ja2seg`, no PR/merge. Explicit-path commits.
- Controller runs full server suite alone/private (240 s), web tests/typecheck/build
  before each commit; browser after web tasks and final relevant fixes. Implementers
  run focused tests and report red/green; controller owns commits and review dispatch.
- Preserve Python3.15/Torch2.15 environment. Existing Guides licence question remains
  separate. No new dependencies outside MIT/BSD/Apache without owner decision.
- Owner approved build then n-gram then embeddings; no repeated execution permission.

## Review focus

1. Setup calls or overlapping activity must not be mislabelled as the selected turn.
2. A partial stream, disk failure or restart must not become an empty success.
3. Outpost cannot reach host/lab APIs, raw Ollama, public HTTP or public DNS.
4. Cleanup must prove ownership; malformed records cannot select arbitrary resources.
5. Token counts, citation postprocessing and missing backend internals stay truthful.

## Task 1: Durable capture and restricted native Ollama proxy

Files: create `server/modellab/recorder/{__init__,capture,protocol,proxy}.py` and
`server/tests/test_recorder_capture.py`, `test_recorder_proxy.py`.
Stdlib-only leaf modules for reuse in a lightweight helper image.

Interfaces: `CaptureStore(root: Path)` stores sessions under `root/<session_id>`;
`create(session_id, metadata)`, `get(session_id)`, `list()`, `delete(session_id)`,
`recover()`; one `CaptureSession` per running isolated instance with
`begin(turn_id, question)`, `finish(turn_id, outcome, outpost_result=None)`,
`cancel(turn_id)` and `status()`. Sessions own immutable selected model and source
revision. Store JSON-serialisable manifests with schema_version, id, created_at,
metadata, state, turns and exchanges. Exchange records identify setup versus
turn_id, method/path, request body, response body file, status, state, byte counts,
observed first-byte/elapsed times, error and backend-reported usage. Keep raw bodies
on disk; response summary parses NDJSON/SSE without confusing fragments with tokens.

`RecorderServer(socket_path, session, upstream_host='127.0.0.1', upstream_port=11434)`
is a threaded Unix HTTP server; production only permits this fixed loopback upstream.
Allow GET `/capture/<session>/api/version`, `/api/tags`, `/api/ps`, `/v1/models`
and POST `/api/chat`, `/v1/chat/completions` under the same prefix. Reject other
paths/query/redirect/credentials/transfer ambiguity, and POST model mismatches.
No auth headers stored or forwarded. Preserve status and content bytes, strip
hop-by-hop headers and use correct downstream framing for partial streams.

Builder-selected documented bounds: 8 MiB request, 256 MiB captured response per
exchange, 256 MiB free-space reserve, 30 s connect, 120 s idle, 20 min total.
They limit recording resources, never silently truncate model inputs or options.
Before-forward failures refuse safely; mid-stream capture failure marks incomplete
and terminates transparently rather than fabricating success. Cancellation closes
active connections; late completions cannot attach to a different turn.

- [ ] Write failing tests for exact native/options/tool-body parity, stream fragmentation,
  successful/failed setup separation, mismatched model/path, body limits, failure
  before forwarding, mid-stream failure, cancellation and restart recovery.
- [ ] Show expected failures; implement store/proxy/parser with atomic metadata,
  regular-file/path checks and bounded buffering. Saved content is local sensitive
  data; session deletion never follows supplied or symlinked paths.
- [ ] Verify focused tests, record exact results and module contracts in
  `docs/superpowers/handoff/2026-11-30-recorder/task-1-report.md`.
- [ ] Controller full gates, commit, independent scoped review and fixes.

## Task 2: Enforced offline runtime and fixed control adapters

Files: create `server/modellab/recorder/{runtime,worker,relay}.py`,
`runtime/recorder/{Dockerfile,outpost-control.mjs,README.md}`,
`server/tests/test_recorder_runtime.py`, `test_recorder_worker.py`.
Consume Task 1 exact modules; runtime must not mount the Docker socket anywhere.

`DockerRuntime.prepare()` prepares only explicitly requested image assets from an
immutable `git archive` of the configured Outpost revision, never writes its source.
Startup configuration selects trusted source/model/image locations; web input must
not select arbitrary build contexts, commands or mounts. Existing unrelated image
without provenance is not represented as verified source.
`start(session_id, model, capture_dir, model_root) -> RuntimeHandle`,
`check(handle) -> IsolationReport`, `outpost(handle, operation, payload) -> dict`,
`control(handle, operation, payload) -> dict`, `stop(handle)` are the host contracts.
Use Docker argument arrays, recorded image IDs, `--pull=never`, local Unix Docker
context only; exact owned container IDs/labels and socket volume identity.

Outpost anchor: network none, real image, own data, local copied corpus, no production
volumes, loopback8080. Ollama anchor: separate network none, already local weights
read-only, writable ephemeral HOME, loopback11434, no cloud. A relay shares Outpost's
namespace and forwards loopback11435 to `/exchange/model.sock`. Recorder shares
Ollama's namespace and exposes that Unix socket, not a host-published port. Only
helpers mount exchange volume; only recorder mounts capture data. Private control
uses `/run/recorder/control.sock`; `worker control` receives bounded stdin JSON.

Worker commands: `serve`, `relay`, `control`, `probe`. Control operations `status`,
`begin`, `cancel`, `finish` call Task 1 session methods. The Outpost Node shim is a
fixed operation allowlist, loopback origin, correct request header, no arbitrary URL:
health, settings for this isolated instance, model setup, create/read conversation,
send message, stop message, document import. Keep bounded responses and timeouts.
Setup calls occur before arming a turn. Record selected model only after real local
Ollama tag verification; don't advertise missing assets as a running setup.

- [ ] Failing tests: command arguments and exact ownership, cleanup refusal for
  altered handle, startup rollback, restart recovery, unsupported Docker context,
  missing images/models, relay byte parity/half-close, control socket isolation.
- [ ] Implement and verify four-container topology with no privileged/host PID,
  published ports, host gateway, Docker socket, arbitrary writable mounts or egress.
- [ ] Real Docker isolation test with protocol fixture: inspect topology first,
  prove only loopback/no default routes; then public numeric HTTP and real DNS
  queries fail, raw Ollama/control inaccessible from Outpost, positive relay works.
  Fixtures are protocol/isolation evidence only. Stop/remove only owned artifacts.
- [ ] Report exact runtime/image evidence; full gates, commit and independent review.

## Task 3: Lab API, real Outpost turn coordination and reset integration

Files: create `server/modellab/recorder/{service,routes}.py` and corresponding tests;
modify `server/modellab/{app,reset_data,tasks}.py` only as needed.

Service owns runtime state per app and serialises setup/turns/stop/reset. Routes:
GET `/api/recorder` setup/status/history;
POST `/api/recorder/prepare`, `/start`, `/check`, `/stop` explicit lifecycle actions;
POST `/api/recorder/sessions/{id}/turns` with text/use_library and optional existing
conversation_id from that session; POST its `/cancel`;
GET session detail, DELETE session, GET session `/export`.
Model and source chosen from trusted prepared setup, not arbitrary network URLs.
Create IDs server-side and bind conversation/reply IDs to owned session.

Before asking Outpost reserve capture turn, then create/send through real Chat API.
Poll saved reply ID to finish even if stream observer misses fast completion. Store
Outpost sources/blocks/citation decisions apart from backend text. Include zero-call
refusal and cancelled/failed turns. Cancellation invokes Outpost stop, not SSE close.
Long operations use owned background tasks, bounded stop and crash reconciliation.
Shutting lab stops owned runtime; data reset refuses active work, then includes
captures and disposable metadata without deleting source/model stores.

- [ ] Failing route tests: actual Outpost protocol fixture with fast done/zero calls,
  stale IDs, double-send, start failure, stop/cancel, final citations, partial capture,
  restart and reset/export/delete safety. Existing scratch `/v1` remains unchanged.
- [ ] Implement endpoints, lab-owned task/state wiring and lifecycle.
- [ ] Focused tests plus reset/network route coverage; API contract report for web.
- [ ] Full gates, commit and independent review before UI depends on contract.

## Task 4: Visual inspector and beginner-to-advanced teaching

Files: `web/src/features/recorder/{RecorderScreen,RecorderSetup,CaptureDetail,
ExchangeTimeline,ContextSections}.tsx`, local CSS/tests/API types;
`web/src/app/{routes,nav}.tsx` or existing actual extensions; API query helpers;
`docs/outpost-recorder.md`, glossary, Guides catalogue, architecture and README.
Reuse theme tokens, state components, local chart/flow patterns.

- [ ] Failing component tests: setup availability/action errors, explicit Prepare,
  models empty, offline proof, running/stopped, capture selection/reload, disjoint
  old/new query identities, zero calls, failed/partial/cancelled states, deletion.
- [ ] Build flow diagram question→passages→messages/tools→Ollama rounds→Outpost answer.
  Each stage opens actual content, exact bytes/characters, measured timing chart,
  backend token totals labelled as such, citation decision view, raw JSON/code.
  Display request versus final answer distinctions and unavailable internals.
- [ ] Teach common patterns actually used here: retrieve-then-answer, streaming,
  tool rounds, cancellation and tracing. For each provide problem, diagram, worked
  observed example, runnable outside-app example, use/avoid cases and failures.
  Broader RAG/agent alternatives stay in their separately filed future tickets.
- [ ] Teach each new term with practical try/observe/explain exercises and relevant
  source/doc links, self-contained reproducible outside-app control example.
- [ ] Verify keyboard, focus, both themes, 390px and browser lifecycle/capture/reload;
  fixture output labelled test data. Full gates, commit, independent review/fixes.

## Task 5: Actual offline conversation, final review and handoff

Files: add focused live verification script under `scripts/`, browser specs under
`e2e/`, measured report under this plan's handoff. No changes to Outpost.

- [ ] Prepare immutable real Outpost image; select locally available Ollama image
  and weights. If none exist, ask owner for an explicit preparation/download choice
  after unrelated work, leave live inference acceptance open until actually checked.
- [ ] Run isolated real conversation with local documents and compare captured body
  versus upstream, tool rounds where supported, final IDs/citations and cancellation.
  Record actual versions/hash/model/durations; no quality claim from a single answer.
- [ ] Full server/web gates and e2e twice; verify sibling baseline unchanged, no live
  service changes, stop owned resources. Whole-slice independent review/fixes.
- [ ] Close implemented/reviewed Beads, file concrete follow-ups, export; explicit
  commit/push named branch and verify remote hash. Keep licence decision separate.
- [ ] Continue n-gram design/build/review, then embedding design/build/review. Do not
  silently expand to all Industry/Agents/RAG projects during status questions.

## Owner addition M: Real-world AI systems manual

The owner explicitly added this to current work after approving the recorder.
Brief: `docs/superpowers/handoff/2026-11-30-recorder/manual-brief.md`.
Bead `lab-4gh.3`; independent writer owns `docs/real-world/**`, glossary additions
and one Guides catalogue group. It may run alongside runtime tasks because files
are disjoint, with stable reader tree during controller gates.

- [ ] Write a detailed linked manual with real systems, common patterns, diagrams,
  worked examples, source/standard-tool code links and practical exercises.
- [ ] Verify primary-source claims and illustrative arithmetic; distinguish Try in
  this lab, Run outside the lab and Planned lab. No future feature availability claims.
- [ ] Add accessible entry point through Guides and link from current learning path;
  keep missing future application work in separate Beads.
- [ ] Independent reader/technical review, relevant docs/catalogue/browser checks,
  full repository gates and explicit-path commit before marking complete.
