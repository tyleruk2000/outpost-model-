# Task 1 brief

Read the approved design and plan global constraints.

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


Root owns commits/full gates. No full-suite concurrency or subagents.
