# Explain a real Chat reply implementation report

Implements part 4 of the connected teaching batch. The work used disposable
lab data. The running service, owner data and branch history were untouched.

## Reply and saved-model evidence

- The live Chat explanation and the temporary receipt show the original user
  message, formatted prompt and full displayed reply with their whitespace.
  Explore, Chat and the model microscope use the one existing tab receipt.
  The URL carries the opaque key. Going back to Chat restores the selected
  decision and the corresponding action's focus. The receipt still expires
  after 15 minutes and is cleared on unrelated navigation or revocation.
- Native Chat adds `reply_prefix` to each token event. The server derives it
  from the cumulative generated IDs using the same formatting as the final
  reply. The browser preserves the latest prefix on Stop. A split UTF-8
  character displays a replacement character until its remaining bytes
  arrive. An older stopped reply keeps its original display and identifies
  the missing cumulative evidence.
- Recorded Explore checks the exact checkpoint revision and current
  permission when the learner explicitly asks for a calculation. The
  `/api/chat/inspect-token` and `/api/chat/check-point` readers use the
  descriptor-checked save without the ordinary live cache and check it around
  the readout. A pending placed-weight operation stays pending. The original
  transcript stays readable when reconstruction is unavailable. The
  microscope retains its separate checked prompt and saved-state paths.
- The prior manual Explore continuation now has a checked starting-ID
  action followed by explicit token generation. Its generation requests
  carry `expected_revision`. Ordinary prompt-only Explore remains its own
  inspection, and navigation generates no tokens.

## Portable records and measurements

- Version 1 portable JSON is deliberately downloaded and opened, with a
  2 MiB limit, schema and nested field checks, plain-text rendering and
  fresh file permission. It omits the tab key, session state and model
  consent. Import reads only the chosen browser file. The imported label
  makes provenance explicit. An independent private-model confirmation can
  allow a later reconstruction with matching current saved weights.
- The native Chat API and interface opt into process-level measurements.
  The record distinguishes a model file load from adapter cache reuse.
  It carries token preparation, first-token, later generation and reply-work
  wall timings, process CPU-time delta, exact prompt/generated counts,
  baseline/highest sampled RSS and observed concurrent activity. The process
  metrics include other work in that process. A different process has its own
  resources. The trace samples at a minimum interval of 100 ms, retains up to
  600 rows and aggregates later observations. A stopped stream can retain its
  last summary without the final rows. GPU readings are inapplicable for
  native CPU Chat. Ollama counters remain at their separate Knowledge view.

## Checks so far

- Scoped server gates passed 60 tests across `test_chat_walkthrough.py`,
  `test_generate_api.py`, `test_chat_microscope_handoff.py` and `test_docs.py`.
  Coverage includes real forced split-UTF-8 output, cold and warm model
  access, the RSS cap, exact continuation, refusal of stale revisions and
  private data, and preservation of a real pending placement journal.
- Scoped Chat, Explore and recorded microscope component tests passed 317.
  This includes confidence/selection evidence, the latest decoded prefix
  on cancellation, read-only retention on stale revision, strict local
  portable import, fresh private-model consent and revocation, and
  opt-in measurement progress.
- Chromium's first-model scenario passed with a real native reply, explicit
  readout, keyboard focus restoration, local export, reload and import.
  It checked both themes at 1440 and 390 CSS pixels and observed one generation
  request for the full navigation round trip. The test used the repository
  browser runner because the browser plugin was unavailable.
- Three existing real private Chat browser scenarios passed. Chromium's
  debugging protocol discarded the streamed body when the endpoint
  switched to `Cache-Control: no-store`. The test runner now captures a copy
  of the actual four-token response and delivers those same bytes and headers
  to the browser. The production endpoint retains the privacy header.
- Section captures from that disposable fixture are
  `docs/screenshots/chat-reply-explore-1440-dark.png`,
  `docs/screenshots/chat-reply-import-390-light.png` and
  `docs/screenshots/chat-native-measurements-1440-dark.png`.
  The screenshots show the selected section rather than the app's
  machine label or data-folder path.

The independent Chat implementation review and repository-wide release gates
are coordinated separately. Real cancellation between the bytes of a character
was verified through a real server prefix and a component stream stop. The new
browser path verifies a real completed reply and captured/imported record.
