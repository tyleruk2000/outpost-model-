# Independent provider portion of Task 4

Approved spec and plan are in docs/superpowers/{specs,plans}/2026-12-01-knowledge-base-lab*.md.
Root authorises parallel implementation of this provider because it depends only
on existing HTTP/error utilities, not unreviewed Task 1 interfaces. Integration
and release still wait for foundation/native review. No other task's files owned.

Own `server/modellab/knowledge/ollama.py` (split into `ollama_transport.py` if
needed), `server/tests/test_knowledge_ollama.py` and a private disposable smoke
script under /private/tmp. Root owns service integration. Do not change __init__,
types, service, routes, app or reset files. No subagents, commits or deployment.

Implement an independently tested `OllamaProvider` configured once from operator
environment: MODELLAB_OLLAMA_URL default http://127.0.0.1:11434 and
MODELLAB_OLLAMA_LOCAL_ONLY=1 required for generation. Only numeric loopback,
root URL, no credentials/query/fragment/redirect/environment proxies. No calls
at construction; explicit methods only. Allowed API paths are fixed internally.

Suggested public contracts (send final signatures to root):
- `discover(check_stop=...) -> dict`: observed version, endpoint label, attestation
  state and local completion-capable model names/digests/metadata, bounded. No pull.
- `describe(model, digest, check_stop=...) -> dict`: validate installed local tag
  and observed digest, completion capability, context/template metadata; reject
  remote model/host before text can be submitted. Only bounded metadata leaves.
- `generate(model, digest, messages, settings, check_stop, on_piece) -> dict`:
  model checked before and after; exact ordered role/content payload; stream real
  native /api/chat messages, preserve thinking separately and final content,
  done reason and provider-reported counters/timings (missing != zero).
  settings keys max_new_tokens (1..2048), temperature, top_k, seed, num_ctx;
  only validated allowlisted fields; no tools/images/cloud features. Request
  think:false for supported Qwen. Output on_piece(dict) receives actual text and
  distinct thinking so comparison worker can retain partial evidence on error.
  Return payload, output, observed identity and metrics, not an assertion about
  exact internal tokens or which passages were consumed.

Apply spec connect5s/idle60s/overall180s deadline, max output bytes 1MiB, line256KiB,
metadata2MiB, and prompt64KiB. Cancellation must interrupt a stalled read without
waiting60s; an async HTTP task with an event-check monitor is acceptable inside
the worker. No global client/thread leaks. Preserve original unexpected errors as
safe LabErrors, never echo private text. Model tag changes invalidate comparison.
Do not claim metadata attests an untrusted daemon or assume unsupported template
tokenisation. Test no-shift/no-truncation behaviour against real runtime when used.

TDD: mock transport tests for no calls on construct, destination validation,
private-generation attestation, remote tags, identity changes, malformed/oversize
streams, timeout/cancel, distinct thinking/final answer, counters and payload.
Use installed Ollama/Qwen for a small real smoke in an isolated cloud-disabled
loopback process if feasible; no downloads or owner daemon/Outpost changes.
Record evidence and final interface in task-4-provider-report.md in this folder.
