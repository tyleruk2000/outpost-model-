# Task 4 provider report

The provider and focused tests are ready for independent review and integration.
Integration owns comparison publication, cancellation receipts and the Connect
route. No branch, daemon installation, model files, owner data or Outpost
configuration changed.

## Worker interface

- `OllamaProvider(*, transport=None)` captures operator environment once. The
  optional in-process HTTP transport is for boundary tests. Construction is
  offline. Invalid operator URLs fail on provider use and leave lab startup
  available.
- `discover(*, check_stop=None)` returns `endpoint`, `version`,
  `local_only_attested`, `listing_truncated` and `models`. Model entries contain
  `model`, `digest`, `architecture`, `capabilities`, `context_length`, `template`,
  `template_sha256` and `details` (`family`, `format`, `parameter_size`,
  `quantization_level`). It inspects up to 32 eligible listed tags and limits
  displayed template text to 16 KiB. The digest binds longer templates too.
- `describe(model, digest, *, check_stop=None)` returns the same model entry
  plus `kind: 'ollama'`, `endpoint` and `version`. This metadata operation is
  available with operator generation attestation off. It sends only the model
  tag and rechecks the observed digest after reading details.
- `chat_payload(model, messages, settings, identity)` is offline and builds the
  exact native chat JSON from the `describe` identity using the same logic as
  `generate`.
- `generate(model, digest, messages, settings, *, check_stop=None, on_piece=None,
  deadline=None, expected_payload=None, expected_identity=None)` refuses to send
  text when supplied preview evidence differs from the request or model metadata.
  It returns `payload`, `output`, `thinking`, `identity`, `metrics`,
  `done_reason` and `context`. `payload` is the submitted chat JSON and `identity`
  has the `describe` shape. Metrics keep Ollama's names and units (`*_duration`
  in nanoseconds); an absent counter or duration is `None`, a measured zero is
  `0`. `context` has `fit: 'unverified'`, `configured_num_ctx`,
  `reported_truncation` and the boolean `truncate_disabled` and `shift_disabled`
  flags recording which tested controls the provider requested. The caller's
  `on_piece` receives real `{'content': str, 'thinking': str}` as it arrives and
  can retain pieces that precede an error or cancellation. On terminal errors
  the provider raises instead of returning completed evidence.

Use these methods from a worker thread. `check_stop()` may raise the worker's
cancellation exception unchanged. Polling while waiting for Ollama bytes
interrupts an idle read and closes the connection. `deadline` is an optional
absolute `time.monotonic()` instant to share across both comparison variants.
Connect, idle and overall bounds are 5, 60 and 180 seconds. Transport accepts
fixed loopback-only API operations, refuses redirects and disables environment
proxies. The prompt text cap is 64 KiB. The decoded content and thinking share
a 1 MiB bound. NDJSON lines are capped at 256 KiB, metadata objects at 2 MiB and
the whole NDJSON wire body at 2 MiB.

Only the named sampling settings are accepted. `max_new_tokens` is 1–2048
(default 256) and becomes `num_predict`. Optional values are `temperature` 0–2,
`top_k` 0–2048, `seed` 0–2³¹−1 and `num_ctx` 256–32768. Omit an optional setting
or pass `None` to use the daemon default. System, user and assistant messages
carry only `role` and `content`. The provider sends `think:false` for Qwen models
whose completion metadata advertises thinking.

The generation gate requires `MODELLAB_OLLAMA_LOCAL_ONLY=1`, checks the pinned
list entry and completion metadata before sending text, and checks the tag
again after completion. The endpoint and attestation are startup configuration.
They establish neither a hostile daemon's behaviour nor which weight file it
actually used. Remote host or model metadata, cloud aliases and model or digest
changes are rejected. The recorded messages and reported input count do not
establish the internal token sequence or which passages a model used.

## Installed runtime evidence

A temporary `ollama serve` instance used a spare numeric loopback port,
`OLLAMA_NO_CLOUD=1`, `OLLAMA_NOPRUNE=1` and a disposable model directory. The
existing `qwen3:0.6b` manifest and blobs were copied into that directory, and
each copied blob was checked against its SHA-256 manifest entry. The reported
digest matched the SHA-256 of the copied manifest,
`6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f`.
Ollama `0.40.16` reported cloud disabled and identified Qwen3 architecture,
completion/thinking capability, a 40,960 context length and a 1,723-byte
template. The script stopped the temporary daemon and removed its copy.

| Authored case | Observed result |
| --- | --- |
| Native streamed chat with `think:false`, 1,024 configured context and a 24-token output allowance | `The bridge is painted violet.`, empty separate thinking, `stop`, 44 reported input tokens and 7 output tokens. Concatenating the actual content pieces recovered the final answer. |
| Overflow with a 256-token context and the runtime's defaults | Daemon logs recorded a 390-token prompt cut to 130. HTTP 200 reported 130 evaluated input tokens and supplied no truncation flag. |
| Same overflow with `truncate:false` | HTTP 400 reported 390 tokens exceeding the available size of 256. The guarded provider mapped the rejection to `ollama_context_overflow`. |
| A 202-token evaluated input, 256-token context and a 60-token output allowance | Default flags reached 60 output tokens and logged a context shift that discarded 125 positions. `shift:false` stopped at `length` after 54 output tokens without that shift. The guarded streaming provider retained the same 54-token stop. |

The provider requests `truncate:false` and `shift:false` only for the observed
runtime version and model digest above. Other combinations use an explicitly
unverified fallback. All results retain `fit: 'unverified'` because these
controls and counters do not expose the token sequence or prove passage use.

## Verification

`UV_CACHE_DIR=/private/tmp/modellab-rag-uv-cache uv run --no-sync --offline pytest -q -n 0 tests/test_knowledge_ollama.py`
passed all 70 focused tests. The mocked transport tests cover offline
construction, explicit metadata calls, destination and private-text gates,
model changes before and after streaming, exact payload and output separation,
malformed/large replies, stalled-read cancellation and deadline closure, safe
error handling, the exact preview gate and the version-specific context controls. The isolated runtime
smoke script (`/private/tmp/modellab-rag-ollama-smoke.py`) exited successfully.
The full repository gates and independent provider review remain part of Task 4
integration.
