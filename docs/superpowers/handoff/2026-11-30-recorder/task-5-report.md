# Task 5 recorder acceptance

**Real Ollama inference and real-generation socket parity are open.** The selected Mac had no installed Ollama model manifest or local Linux Ollama image at the controller’s prerequisite check. No asset download was performed. The observations below use real isolated Outpost, the recorder and its browser interface with a deliberately constructed protocol backend. Its generated wording, timings and counts are synthetic.

## Repeating the real acceptance

From the repository root, build the current web app, then run the server environment’s Python. Supply the prepared local helper’s immutable image ID, the owner-selected local Ollama image and its exact installed model tag. For example, the following uses the historical helper still present on this Mac. Set the three shell variables to the explicitly selected, already installed assets first.

```sh
pnpm --dir web build
server/.venv/bin/python -m scripts.recorder_acceptance \
  --helper-image sha256:d4922b0e71796e683a8d25175cf4bf62563c9fbf696f662ebc7fd0371a587639 \
  --ollama-image "$OLLAMA_IMAGE" --model "$OLLAMA_TAG" --models "$OLLAMA_MODEL_STORE"
```

The command creates a new private evidence directory under the system temporary directory and prints its path. It needs the existing Chromium and e2e packages, the server environment, a local Unix Docker engine, and at least 512 MiB available for evidence and the capture reserve. Its only browser host is an ephemeral loopback port. It uses the repository’s pinned Outpost image ID `sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe`. Outpost’s source revision is `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92` and its archive hash is `32a18aaf9921766f50bcfd93487ce1a4461d1a3b07e06291ebe2afecf27ae621`.

The CLI validates the selected local manifest, checks the bytes of its declared blobs, refuses this repository’s protocol fixture image, and compares the manifest digest with native discovery. Each accepted real session must expose an Ollama release version. It records the installed image ID, helper parent and instrumented image, source hashes, tag, digest, size and settings. The runtime still requires the scoped native check and the separate compatibility generation during startup. No registry build, tag change, model pull or alternate endpoint is part of the command.

The service starts a new session, checks isolation, admits the empty-library turn, imports and reads back the distinctive passage, and accepts a grounded question submitted by keyboard in Chromium. The runner retrieves the exact turn, assistant and conversation identities and reads the actual row from Outpost. It continues the same conversation, then observes a writing row for the precise new assistant ID and a turn-owned POST with returned HTTP status before requesting cancellation. There are two attempts at most. A marker question checks the next turn’s requests and rechecks the earlier exchange IDs and body hashes. A second session enables tools only with support reported in both native discovery and Outpost’s model list. The evidence keeps the actual requests, options, tool fields, visible model replies and saved citation fields, including an unsuitable or unsupported answer.

The run deadline is 45 minutes, with bounded per-action and per-command waits. On stop, startup failure or recovery, the harness collects the available socket records before normal nonce- and identity-checked runtime cleanup. It removes its own untagged image by ID with Docker’s `--no-prune`. It checks the unchanged source and resource inventory after cleanup. Evidence, including partial results and a private lab data directory for replay, stays in the printed folder. A failed check produces a non-zero exit and an explanation in `outcome.json`.

## Independent socket observations

The two instrumentation anchors are in an acceptance-only copy of the regular lab helper. At the relay, the observer measures reads from the Outpost-facing TCP connection and successful write slices towards it. At the recorder, it measures successful writes to the fixed Ollama socket and receives raw TCP bytes below the production buffered reader. The send loop accounts for actual return values even when a later write fails. A Linux abstract address on the existing *connecting* Unix socket carries a random per-connection ID. The peer reads that identity and associates it with the recorder exchange ID. This adds no listener, HTTP header or routing option. During the session the same four roles share the same two network-none namespaces, mounts and privileges.

A separate incremental HTTP/1 decoder removes transfer framing, retains raw representation bytes and calculates SHA-256. It handles fixed-length, chunked and close-delimited responses, interim status, trailers, fragment boundaries and incomplete transfers. Successful socket writes describe kernel acceptance. The exact terminal Outpost row supplies separate application evidence. A cancelled connection gives no measurement of when backend computation stopped.

The helpers retain at most 4 MiB per representation and 48 MiB per helper, across at most 256 connections. After the exchanges settle, an owned helper command snapshots the existing private tmpfs. The host verifies its hash and reads bounded 512 KiB blocks. The two connection inventories must match the manifest one-to-one, including repeated identical exchanges. Completed messages require exact body bytes, length and framing. For interrupted messages the shorter bodies must be byte-for-byte directional prefixes, and each boundary keeps its own length, hash and completion state. Unknown, unfinished, missing or ambiguous evidence cannot pass as complete parity.

## Focused verification

```sh
cd server
.venv/bin/python -m pytest -n 0 -q tests/test_recorder_acceptance.py
```

All 19 focused checks passed on the final run. The first run failed to collect because the observer module did not exist. Subsequent failing regressions caught conflation of a partial capture with complete HTTP framing, the missing selected-manifest check, missing protection for untagged parent images, tmpfs snapshot handling, interrupted upstream request writes and empty transfer encoding. The final suite exercises an actual socket pair with a forced short successful send followed by a broken pipe. It compares what arrived on the peer socket with the actual observed bytes. It also exercises fragmented chunks/trailers, ambiguous identities, identical retries, corrupt bodies, unequal partial lengths and the ownership checks for cleanup.

## Synthetic rehearsal on the Mac

The first rehearsal reached a real stopped Outpost row and its subsequent turn, but Docker Desktop’s container-copy operation could not see the running helpers’ private tmpfs. The resulting missing observations correctly failed parity. Removing the newly created child image by ordinary Docker image removal also auto-pruned a pre-existing untagged Task 2 helper, `sha256:17c0a9c644f21235a685a24a4a48ca3ca0bf5d7e1eddbc086582ddf95ec0f4f7`. This was a harness defect. All original tags, container/volume inventories and the sibling checkout matched. The exact removed ID was absent by image inspection. A controller restoration attempt using the original Task 2 source, labels, arguments and available local build cache produced the already-present `d4922b0…` helper. The old image ID has not been restored. First evidence is under `/private/tmp/modellab-task5-SYNTHETIC-1lybkmp1/`; restoration evidence is under `/private/tmp/modellab-restore-helper-3u8gpvt4/`.

After fixing readback and image removal, this local fixture rehearsal passed:

```sh
server/.venv/bin/python /private/tmp/recorder-task5-fixture.py
```

The harness used the cached Node image to construct a disposable synthetic backend. The command above is the preserved machine-local rehearsal driver. The repository command in the first section is the reproducible real-asset entry point. Rehearsal evidence is under `/private/tmp/modellab-task5-SYNTHETIC-7juje0gf/`. Its synthetic backend image was `sha256:ca9fe1f4c0ed146f234097a622902fde059624aeae7e117e872204733703c9d2`; the observed helper was `sha256:05385037f8ccd4664c8e44c073f88650798def9d24ac1e16eceb438c72605a66`. The reported model was `fixture:local`, 17 synthetic bytes, version `fixture`. No weights were used.

| Observation | Measured in this rehearsal |
| --- | --- |
| Empty library | Outpost saved `nothing-found`; zero turn-owned generation POSTs. |
| Imported text | Outpost returned document `01m8p0v856eqg0p5rk66wce5n5` and the exact supplied text, “The lantern locker’s paint code is TURQUOISE-731.” |
| Grounded request | 1,484 request bytes contained the supplied passage. The deliberately scripted visible text was “Synthetic test response TURQUOISE-731 [1].” Outpost saved it, marked 1 used, recorded no unsupported or repointed markers, and did not decline. Recorded exchange elapsed time was 52.38 ms. The synthetic backend reported 1,234,000 ns. |
| Follow-up | Same Outpost conversation `01m8p0vcss2gvgmftghkjd1rrh`, native POST with 869 request bytes and earlier user question present. |
| Cancellation | Writing assistant row, native POST begun, exact terminal row `stopped`, capture outcome `cancelled`. Both observed sockets and the saved file retained the same 101-byte incomplete response prefix. A new completed request contained the marker question. Earlier exchange membership and bytes stayed unchanged. |
| Multiplicity | 41 separately identified exchanges. The 36 discovery GETs comprised 15 tags, 9 compatibility models, 8 versions and 4 process-list checks. One compatibility setup POST and four native turn POSTs followed their actual routes. All 41 requests and 40 completed responses matched. The remaining response was the cancellation prefix. |
| Browser restart | Private lab PID 8013 stopped. A new private lab PID 8814 reopened the same state. In light and dark at 390 and 1440 px, Chromium checked identities, final answer, capture outcome, measured units and unavailable internals. All four raw download pairs and four ZIP exports matched their saved evidence. Keyboard form submission and navigation worked; there was no horizontal page overflow. |
| Cleanup | Synthetic backend, helper overlay, containers and exchange volume removed. All inventories matched this rehearsal’s own baseline, including the surviving untagged helper by exact ID. Sibling HEAD `c3d1af799ad3e4553be8629592f758d867764f5f`, status and both patch hashes matched before and after. |

Session `25ba40a3b4c64aa38b3d789cfdce26e9/parity.json` records each observation; `grounded.json`, `follow-up.json`, `cancel-1.json` and `after-cancel.json` retain request fields, visible response projections and exact Outpost rows. The helper snapshots, original capture files, process receipts, browser screenshots, downloaded archives, and `before.json`/`after.json` are in the same private evidence folder. The tools-disabled rehearsal’s synthetic model did not advertise tools.

A final rehearsal ran `server/.venv/bin/python /private/tmp/recorder-task5-fixture-tools.py` against the finished harness. The constructed backend advertised tool support. Its helper image was `sha256:14dbc643bf0ce4206fc240a08e7e167d2692ad7b116146e83876f6f9e3314ffd`. The ordinary session preserved 41 exchanges and the same 101-byte interrupted response. The extra tools-enabled session preserved 19 exchanges; its native request offered 12 tools and the constructed reply chose zero calls. The four browser profiles and archive checks passed again. Before/after inventories matched, including the pre-existing untagged parent. Both sessions’ records and all four profile receipts are in `/private/tmp/modellab-task5-SYNTHETIC-4j53hjqe/`. This second-session observation is still protocol-fixture evidence.

## Remaining checks

Actual Ollama generation, model provenance, document grounding and follow-up with real model output, cancellation of real inference, real-turn parity and real-evidence replay remain open pending the owner’s asset choice and a successful run. Fixtures cannot establish model answer quality, factual citation support, hidden states, per-message tokenisation or backend computation-stop time. Full repository gates, final independent review/fix work and the protected owner-app startup remain with the controller.

## Consolidated final technical review fixes

1. Grounded, follow-up, post-cancellation and tools-enabled cases now record a failed acceptance check unless the correct turn completed with a successful final generation POST, complete exchange and independently decoded backend terminal evidence. A failed retry can precede a successful final generation. Answer wording, citation correctness and whether the model chose a tool are observations. A deliberately incorrect completed answer with an unsupported citation passes the technical-generation test. A claimed tools-enabled session also requires a captured request offering tools. Cancellation requires a 2xx response on a still-recording generation for the exact turn while its identified assistant row is writing.
2. Creating the tmpfs readback directory, transferring either observation and saving its error receipt can each fail. The acceptance override always invokes ordinary ownership-checked runtime cleanup in a finalisation path. The operation reports the observation error, including when cleanup succeeds. If ownership-checked cleanup also fails, its failure remains visible with the observation error and its recovery journal remains available. If the CLI cannot write its final verdict file, it reports the failure to standard error. The focused tests inject a full disk at directory creation, and at both snapshot and diagnostic writes, and exercise repeated failures. A separate injected cleanup refusal preserves the simulated journal.
3. The earlier Task 2 protocol fixture now re-inspects its child’s exact image ID, ownership label and absence of tags before removing it with `--no-prune`. A fake engine models an untagged parent. Its tests verify the actual removal arguments, parent survival, and refusal to remove a tagged, foreign-labelled or differently identified image.
4. The acceptance response projection dispatches compatibility server-sent events only on a blank line and joins every data field in a dispatched event. The JSON record now has `unreadable_remainder` and `backend_terminal` alongside the visible text and tool fields. It preserves the completed prefix if an event is unfinished or unreadable, and the raw file retains every observed byte. The regression uses a multiline event with both text and tool fields, followed by an undispatched event whose data line is valid JSON.
5. Confirmed-result reads and exact ZIP exports check the conversation and assistant IDs against each available durable turn binding. A substituted conversation or assistant is refused, including when the substituted assistant ID agrees with the altered embedded row. A receipt saved before its assistant binding reached the sidecar remains readable and exportable.
6. The guide’s executable terminal exercise prints a failed admitted receipt, follows the specific turn ID and displays its surviving independent result or its absence. It stops its own settled runtime, exports available evidence and exits with a failure status. Two isolated tests execute the Markdown code itself with the same failed receipt and the different result outcomes.

The initial regression runs produced 16 failures and one passing crash-window case across findings 1–5, then two failures from the unmodified terminal example raising before checking the turn. The first focused integration run inside the restricted shell could not bind its test sockets (23 failures). With local test socket access the final command completed with **197 passed, one opt-in Docker test skipped, in 9.72 seconds**:

```sh
cd server
.venv/bin/python -m pytest -n 0 -q --tb=short \
  tests/test_recorder_service.py tests/test_recorder_runtime.py \
  tests/test_recorder_acceptance.py tests/test_recorder_capture.py \
  tests/test_recorder_proxy.py tests/test_recorder_worker.py tests/test_docs.py
```

The final isolated rehearsal ran `server/.venv/bin/python /private/tmp/recorder-task5-fixture-tools.py` with only existing local images. Evidence is in `/private/tmp/modellab-task5-SYNTHETIC-0c3gp0z3/`. The grounded, follow-up, post-cancellation and tools-enabled responses all had HTTP 200, a terminal event in the raw protocol bytes, complete capture and a complete Outpost row. The tools-enabled request offered 12 tools and the constructed backend chose none. The two sessions verified 41 and 19 exchanges respectively, including the 101-byte cancelled response prefix. The four browser replay profiles and exact downloads passed. The before/after inventories were byte-identical. The backend replies in this rehearsal were synthetic. Real-model acceptance and the independent scoped recheck remain open.

## Real Ollama acceptance — 30 November 2026

The real-asset entry point completed successfully against reviewed commit
`8e1c0dd578918d966569952d3b85a555f5b8ec3b`, with actual Qwen3 0.6B weights and the
official installed Linux Ollama image. This supersedes the earlier pending-model
status; the synthetic rehearsals above remain labelled as synthetic.

Command: the documented `python -m scripts.recorder_acceptance` entry point, using
helper `sha256:d4922b0e71796e683a8d25175cf4bf62563c9fbf696f662ebc7fd0371a587639`,
Ollama `sha256:34220ba7ee5f8a51e697dd24d80500aa2dc886baaceb6a1b96725e8f7d31f2fc`,
model `qwen3:0.6b`, and the read-only `/Users/tylerallen/.ollama/models` store.
The frozen source and built UI were used, with their Python path explicitly set.
No model or image pull occurs in this acceptance command.

Evidence is private at
`/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-real-recorder-p4we_yj_/`.
`outcome.json` reports `passed: true` and an empty failure list. Both independently
observed sockets matched the saved captures for 41 exchanges in the main session
and 19 in the tools-enabled session. Before/after inventories are identical.

| Check | Actual observation |
| --- | --- |
| Empty library | Outpost returned nothing-found and sent no generation request. |
| Imported passage | The isolated instance extracted the synthetic lantern-locker document; real Qwen returned `[1] TURQUOISE-731.` and Outpost recorded the supplied source as used. |
| Follow-up | A second native generation completed with the earlier conversation in its request. |
| Stop and continue | An active native request was stopped. The 22,757-byte captured response prefix was incomplete and had no terminal event. No visible answer had yet been written; the test does not claim cancellation of visible prose. A subsequent turn completed. |
| Tools | Outpost offered 12 real tool definitions. Qwen chose none on this question; tool execution by this model is not established. Its unsupported `[3]` text was preserved by the inspector, not presented as verified grounding. |
| Restart and browser | A new private lab process reopened saved evidence. Light/dark at 390/1440 px checked identity, units, unavailable internals and exact raw/ZIP downloads. Keyboard submission and navigation passed with no page overflow. |
| Isolation and cleanup | Both runs passed the network-isolation assertions; owned runtime resources were cleaned. Live Outpost was never contacted by the harness. Outpost source, container/image inventory and volume names match the baseline. The model directory was mounted read-only; a second full model-store hash was not part of the after-inventory. |

The recorder slice already passed independent technical review and correction in
`final-technical-rereview.md`; current model-format changes passed
`model-assets-compat-rereview-1.md`. Current full gates: 2,248 server tests with five
platform/opt-in skips, 1,010 web tests, typecheck/build and 19 browser journeys.
This is evidence for these selected versions and conversations, not a guarantee of
answer quality or every model's tool behaviour.
