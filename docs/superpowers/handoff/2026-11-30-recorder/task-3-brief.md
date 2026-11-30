# Task 3: Lab API, real Outpost turn coordination and reset integration

Read this plan's global constraints, approved design, `task-1-report.md`,
`task-2-report.md` and `outpost-api-contract.md`. The Task 2 report is a prerequisite;
this brief is preparation, not permission to build against an unreviewed runtime.

Runtime contract clarification: `start(..., capture_dir, model_root)` takes the
configured capture **root**, not a session subdirectory. Runtime creates the new
capture after verifying the local tag. Control returns a compact receipt; host
reads the complete manifest through `CaptureStore`. Setup accepts an exact typed
local model tag and verifies it at Start; it has no general host-model inventory.
Explain that selection clearly instead of inventing discovered model choices.

## Scope and files

Create `server/modellab/recorder/service.py`, `routes.py` and corresponding focused
tests. Modify `server/modellab/app.py`, `reset_data.py` and `tasks.py` only as needed.
Do not change the approved recorder core or runtime without coordinating with the
controller. No changes to Outpost, its checkout, dependencies, data or live service.

The app owns a recorder service which serialises preparation, start, import, turns,
stop, recovery, deletion and reset. Use the reviewed runtime's fixed operations;
never add an arbitrary Docker command or network URL route. Preparation and start
are explicit user actions. A history GET or app import must not build, pull, start
containers or contact external services. Missing prepared assets are actionable
status, not an automatic download. Only an already local, verified Ollama model
can be used; record immutable source/image/model provenance.

## HTTP surface

- `GET /api/recorder`: setup, current operation/runtime status and saved history.
- `POST /api/recorder/prepare`, `/start`, `/check`, `/stop`: explicit actions.
- `POST /api/recorder/sessions/{id}/turns`: text, use_library and optionally an
  existing conversation ID belonging to this same session.
- A turn cancellation action under its session. Bind all IDs server-side.
- `GET /api/recorder/sessions/{id}`; `DELETE` the same stopped session;
  `GET /api/recorder/sessions/{id}/export`.
- A bounded raw-body preview/download under a validated session/exchange. Use
  `CaptureStore.open_body`; previews must state total bytes and whether truncated.

Provide a usable way to supply documents to the isolated instance through the lab:
an explicit session document-import action accepting a name and UTF-8 text is
sufficient for this slice. Do not accept arbitrary host paths. Use Outpost's fixed
multipart import operation, inspect per-file status even on HTTP 200, and wait for
usable extracted text before reporting readiness. Import is serialised with turns.
Persist supplied document identity/provenance in lab-owned session metadata separate
from the capture worker's manifest. No live library mutation. Large dataset adapters
and live corpus sync remain future work.

Controller ruling: document import and safe raw evidence access complete the
approved design's local-documents and exact-content flows, which the plan's route
outline did not enumerate. They do not authorise wider source browsing or new
network destinations. Implement route names consistently and document exact schemas
for the next web task. Bound inputs/responses by existing capture/control budgets;
never silently truncate a submitted question or document.

## Turn coordination and failures

Reserve a fresh capture turn before creating/sending the real Outpost Chat request.
Keep one live turn per dedicated instance. Record conversation and assistant IDs,
then poll the exact saved assistant row, including replies that finish before the
send response returns. Do not wait on a late SSE subscription for completion.
Existing conversations must be session-owned, still exist in the current disposable
Outpost instance, and have their library setting updated before sending.

The Outpost send route is not idempotent. After an uncertain response, reconcile the
owned conversation; do not blindly repeat the POST. Keep setup/discovery separate
from generation and never run a setup generation while a captured turn is armed.
Check native discovery and selected model readiness before arming. Preserve the
actual per-exchange protocol; never label compatibility output as native.

Save final Outpost text, blocks, source/citation decisions, omissions, state and
failure/notice separately from raw backend replies. A `nothing-found` turn with no
model calls is valid. A backend call ending without enough capture evidence is not
an empty success. If final Outpost metadata does not fit, retain the core's explicit
partial/result_error state. Finish may need a bounded retry while sockets drain.

Cancellation must invoke the actual Outpost stop operation and stop capture streams;
keep the reservation until both settle. A cancellation/completion race must preserve
the truthful final state. A stuck control or poll cannot leave the API hung forever:
mark the outcome, stop owned runtime if necessary, retain evidence and allow recovery.
Stopping the runtime preserves history. Restart cannot resurrect conversations whose
disposable Outpost database was removed; create a new session for a new instance.

## Lifetime, reset and storage

Use background operations for slow preparation/start/turn work, with explicit busy,
success and failure states. Expose them through the existing task list without
inventing token progress or time estimates. Graceful app shutdown stops owned work
before capture recovery. Recovery may write capture state only after the runtime has
excluded its workers. An ownership mismatch or inability to prove a worker stopped
must fail closed; never repair/delete captures underneath a possible live writer.

Extend the existing reset allowlist and idle checks with captures and disposable
recorder metadata. Active containers, pending cleanup or a still-running background
thread block reset even if a task row has disappeared. Clear in-memory recorder
state after a successful reset. Never remove the Outpost source, original documents,
Ollama weights, images or unrelated Docker resources. Use the existing local-only
reset confirmation flow and existing access middleware for every new API.

Exports contain exact raw bodies plus durable manifests, never arbitrary paths or
credentials. Define consistent behaviour for active exports/deletion (refusing active
sessions is acceptable). Stream exports or bounded temporary files; do not load
256 MiB bodies into a JSON response. Failed export/delete must leave original
evidence intact and clean up only lab-owned temporary output.

## Required verification and report

Write failing tests, then use a real loopback Outpost protocol fixture through the
fixed adapter where possible. Fixtures must be clearly labelled protocol evidence.
Cover fast completion, older assistant rows, zero calls, citation transformations,
uncertain sends, wrong/stale session IDs, double sends, import rejection/extraction
failure, cancellation and completion races, partial capture, startup/stop failure,
restart recovery, export/delete boundaries and reset while workers still exist.
Include access/network route regression checks. Do not substitute fake inference
for the later real Ollama acceptance task.

Run focused tests only; root owns broad gates, commits and independent review. No
subagents. Write `task-3-report.md` with red/green evidence, exact API response shapes,
state/event contracts, source/image provenance, data layout, remaining limits and
whether any tests/processes are still active. The web implementer must be able to
build from that report without guessing endpoint behaviour.
