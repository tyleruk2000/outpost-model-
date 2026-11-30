# Task 3 implementation report

The lab now coordinates a dedicated Outpost instance through the reviewed Task 2 runtime. The service, routes and focused tests are in `server/modellab/recorder/service.py`, `server/modellab/recorder/routes.py` and `server/tests/test_recorder_service.py`. Integration changes are in `server/modellab/app.py`, `server/modellab/reset_data.py` and `server/modellab/tasks.py`. Task 1 capture and Task 2 runtime files were not edited. Base commit `e4338e3363e6ebc3ddff26360b5ea155b28fb758`.

## HTTP contract for the web screen

All paths below start with `/api/recorder`. The bodies shown are JSON. Unknown body fields are refused. Boolean switches require JSON booleans. All recorder routes pass through the lab's existing Host, Origin, reset and network authentication middleware. The service accepts no host path, Docker command, image name or remote URL from the browser.

| Method and path | Body or query | Success |
| --- | --- | --- |
| GET the base path | none | 200 `{setup,runtime,operation,history}` |
| POST `/prepare` | `{}` or no body | 202 `{operation}`. Explicitly prepares both the Outpost and helper images. |
| POST `/start` | `{model:string,tools_enabled?:boolean}` | 202 `{operation}`. The receipt carries a fresh `session_id`. Tools default off. Enter the full installed local Ollama tag. Start verifies that tag in the offline instance. |
| POST `/check` | `{session_id:string}` | 202 `{operation}`. Rechecks isolation, native model identity and Outpost's selected model. |
| POST `/stop` | `{session_id:string}` for a running handle. Use `{}` or no body to retry cleanup when there is no live handle. | 202 `{operation}`. Preserves saved evidence. Stop the current turn through its cancellation route first. |
| POST `/sessions/{sid}/documents` | `{name:string,text:string}` | 202 `{operation}`. One multipart upload to isolated Outpost. Checks each file result and waits for extraction. |
| POST `/sessions/{sid}/turns` | `{text:string,use_library:boolean,conversation_id?:string|null}` | 202 `{operation}`. The receipt includes `turn_id`. Omit the conversation ID to create a new conversation after arming capture. |
| POST `/sessions/{sid}/turns/{tid}/cancel` | `{}` or no body | 202 `{operation}` for the same turn, with `cancel_requested:true`. Final settlement is asynchronous. A turn whose terminal reply was already observed returns 409. |
| GET `/sessions/{sid}` | none | 200 `{capture,session}` with the full durable capture and host metadata described below. |
| GET `/sessions/{sid}/exchanges/{eid}/{kind}` | `kind=request\|response`; optional `limit` in bytes (1–262144, default 65536) | 200 `{total_bytes:number,shown_bytes:number,truncated:boolean,base64:string}`. Decode base64 before text display. |
| GET the same exchange path | `?download=true` | 200 attachment `application/octet-stream`, the bytes available at open. `Content-Length` fixes the snapshot size even during recording. |
| GET `/sessions/{sid}/export` | none | 200 ZIP attachment `recorder-{sid}.zip` for a settled session with proved ownership. |
| DELETE `/sessions/{sid}` | none | 200 `{deleted:true,cleanup_pending:boolean}` for a stopped, settled session. |

Request JSON is bounded at 4 MiB before parsing. A question must contain text and fit in 16,000 UTF-16 code units. A supplied document must contain text and fit in 1,048,576 UTF-16 code units and the fixed 4 MiB control envelope. A filename must match the runtime's plain ASCII text/Markdown basename rule, case-insensitive, beginning with a letter or digit and ending in `.txt`, `.md` or `.markdown`. The service preserves the submitted question. For reply identification it compares against Outpost's ECMAScript-trimmed saved user text. Browsers should send UTF-8 JSON.

Synchronous errors use the lab shape `{error:{code,message,hint}}`. Expect 409 for conflicts, stale ownership, unsettled captures or an unsafe evidence file, 404 for missing saved evidence, 413 for excess bytes and 422 for invalid input. Existing network-mode and Host/Origin refusals keep their normal status. A 202 confirms admission. Read the later operation and capture to learn the outcome.

## Status, events and tasks

`setup` holds `source_revision`, `capture_root`, `model_selection:"exact_local_tag"`, `prepared` and `missing_prepared_assets`. The two possible missing asset keys are `outpost` and `helper`. A preparation receipt can supply `revision`, `outpost`, `helper` and `archive_sha256` in `prepared`. This is the latest saved preparation receipt. Runtime start re-inspects prepared image IDs and the installed Linux Ollama image. There is no background Docker check or host model inventory.

`runtime` holds `{state,session_id,isolation,error}`. State is `stopped`, `running` or `cleanup_required`. The ID is null without an owned live handle. Isolation is null until a successful check or pre-turn check. The check result has `{outpost,ollama,version,model,digest,checked_at}` with measurements defined in the Task 2 report. A failed recheck clears the current in-memory result. The last successful timestamped reading remains available in the saved session. The error field is nullable text. A separately running host app, failed recovery, or foreign ownership can require cleanup.

`operation` is null before work, after a fresh launch, and after reset. Otherwise its shape is:

```ts
type RecorderOperation = {
  id: string
  kind: "prepare" | "start" | "check" | "stop" | "import" | "turn"
  session_id: string | null
  turn_id: string | null
  state: "running" | "succeeded" | "failed"
  started_at: string
  finished_at: string | null
  error: string | null
  cancel_requested: boolean
}
```

Hold the ID from the action receipt when polling the base path. Only the most recent operation is retained in memory. UTC timestamps are ISO 8601 strings. An operation can succeed at recording a failed, partial or cancelled reply. Read the turn's durable state and the saved Outpost message state. Import and turn work are mutually exclusive on the instance. Background setup/start and recovery never fabricate percentages or token progress.

The existing event bus emits `{type:"recorder.operation",id,kind,state,session_id,turn_id,cancel_requested}` on admission, accepted cancellation and settlement. It carries invalidation/identity only. Refetch status and the selected detail. An in-flight raw exchange can grow between reads without a separate event. Poll while running when live evidence is wanted. Existing `GET /api/tasks` rows have `id:"recorder:"+operation.id`, `kind:"recorder"`, a human-readable `title`, `state:"running"`, `stage:operation.kind`, `subject:{session_id?,turn_id?}`, and timestamps. `label,done,total,unit,rate_per_second,eta_seconds` are null. A finished row leaves the board.

## Saved evidence and turn identity

`history` is the Task 1 CaptureStore summary array, in store identifier order. Each summary has the manifest fields except `turns` and `exchanges`, with numeric `turn_count` and `exchange_count`. For newest first, sort by `created_at`. A live instance can have an idle capture window. Use `runtime.session_id` to identify the instance. Each new Start creates a different database and capture.

`detail.capture` is the Task 1 manifest with its original exchange protocol, observed byte/timing fields, backend summaries, uncertainty and lifecycle state. Capture metadata from a real start includes the pinned Outpost revision, the immutable Outpost/helper/Ollama image IDs, the local model digest and installed size, Ollama version, confirmed settings (including the session's tools switch), and the worker ownership digest. The runtime used here defaults to Outpost revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Each actual session records its own production values. This host task did not build or inspect a new product image.

For a confirmed assistant reply, `turn.outpost_result` is `{conversation_id,assistant_id,message}`. The message is the actual saved assistant row, including `id,role,text,blocks,state,failure,notice,model,grounded,sources,searchedFor,declined,used,unsupported,repointed,citesAll,omitted,tookMs` when supplied. Outpost's text and display blocks remain separate from each model exchange's raw response bytes. No late SSE subscription is needed. The host proves the pre-send history prefix and the one new user/assistant pair, then reads precisely that assistant ID. Compatibility exchanges retain their compatibility protocol. A confirmed `nothing-found` can have no generation exchanges. Another otherwise-successful reply without a completely captured successful generation is partial. Source state `cut-short` is retained even when its capture is complete.

When the capture manifest cannot hold the final row, the core can leave `outpost_result:null` and `turn.result_error`. If the final control envelope itself exceeds 4 MiB, the host sends `{conversation_id,assistant_id,result_error}` without `message` and requests partial for an otherwise complete outcome. A failure before a confirmed final row can also leave the result null. Use the saved binding to show the available IDs and error.

`detail.session` has `schema_version:1, session_id, documents:[], turns:{}`, optional `source_archive_sha256:string|null` and optional `last_isolation` as above. The `turns` object is keyed by capture turn ID. Each binding has `{conversation_id:string|null,assistant_id:string|null,use_library:boolean,error:string|null}`. The names are distinct from manifest `turns`, which is an array. A stopped instance keeps these IDs as evidence only. New sessions reject them as conversation inputs. The host checks continued conversations still exist and verifies the library switch Outpost returns before sending.

Each document entry holds `{id,name,sha256,bytes,supplied_at,state,document_id,upload_status,extraction,text_chars,error}`. The host-generated ID identifies this submission. Accepted and duplicate files keep Outpost's document ID. Fields not yet known are null. States are `importing`, `ready` and `failed`; a stopped historical import without a saved extraction outcome is displayed as `interrupted` with `saved_state:"importing"` and an explanation. The latter is a derived view of the unmodified sidecar. Upload status is the per-file Outpost value, including HTTP-200 rejection. Readiness requires matching document ID, extraction `done` and positive `textChars`. The sidecar retains the SHA-256 and byte count of the exact supplied UTF-8 text. The disposable Outpost database holds the imported copy. Captured raw requests may contain supplied passages.

## Failure, storage and reset

The service reserves a fresh turn before creating/sending. A lost send receipt triggers an owned-conversation read against the pre-send IDs. There is no automatic repeat. A known pre-write Outpost refusal records a failed turn. An unconfirmable send, missing target reply or stuck poll stops the owned runtime, then runtime recovery settles its evidence. Cancellation calls the actual Outpost stop and uses its terminal row. A completed reply wins over a concurrent stop. A stopped reply also cancels remaining capture streams before finish. The reservation remains until the capture worker settles or verified runtime shutdown excludes it. Poll intervals are 300 ms, with a 20-minute turn deadline, a 120-second extraction deadline and up to 10 seconds for capture settlement, plus the timeout of an already running fixed command.

Lab data directories are `captures/<session_id>/` and `recorder/`. Host metadata is the separate atomic `session.json` beside the worker's `manifest.json` and exchange files. It is private, bounded at 16 MiB, and written only by the host. Preparation receipts, ownership records and the runtime journal remain in the reviewed runtime layout. A separate nonblocking exclusive lock on the lab data directory inode keeps a second app from recovering a still-running first host. App startup checks persisted runtime state. Construction and history reads do not build, pull, start or discover models. Runtime recovery touches only its verified journalled session after excluding the worker. An unpaired or foreign store can be inspected. Without proof of writer exclusion the service refuses a stable export, deletion and reset. Keep both paired directories together.

Graceful shutdown signals a turn to stop. A cleanup thread waits for its owned host worker to finish before invoking runtime stop/recovery. App shutdown waits up to three seconds. A fixed Docker operation can outlast this wait; the service retains the ownership lock while the process survives. After abrupt process exit the durable runtime journal is recovered on next startup. A cleanup failure retains evidence and the journal. Reset checks the live handle, actual thread, journal, pending cleanup, export assembly and unfinished manifest state even when a task row has disappeared. The reset preview lists both allowlisted folders and the number of captured sessions under `captures`. Idle reset removes both directories and clears the service state. Overlap with the configured model store or Outpost source is refused.

Export copies only the exact manifest, sidecar (empty versioned metadata for a session without one), and validated exchange request/response files, in 64 KiB blocks, to an anonymous ZIP temporary file. Raw bodies open through `CaptureStore.open_body`. The archive has `manifest.json`, `session.json`, `<exchange-id>.request` and `<exchange-id>.response` at its root. The source files and unknown siblings are never used as destinations. Space checks keep the capture reserve while copying bodies. File descriptors close on failure, normal transfer and client disconnect. A private rename commits an explicit session deletion before file reclamation, so a failed admission or rename retains the original session intact. If reclamation fails after the rename, the response says `deleted:true,cleanup_pending:true`, and the hidden lab-owned directory remains in the reset scope. Model weights, original documents, Outpost source and Docker images are outside session deletion and idle reset.

## Verification

The first focused run had one missing-route assertion and fifteen missing-service setup errors. The first implementation passed all sixteen cases. The next red run found four distinct defects in foreign store exclusion, interrupted import display, Unicode trimming and stale isolation readings. Another three failures caught late cancel admission, missing saved isolation evidence and handling of a known non-idempotent pre-write refusal. Two additional red cases found unpaired history deletion and a configured model path overlap. A final regression found an unconfirmed library switch could reach generation. These cases passed after their respective fixes.

The loopback fixture invokes the unchanged Node Outpost control shim against a local HTTP fixture. A test-only fetch preload maps its fixed origin to an ephemeral loopback port. It checks the multipart file, mutation header, create/send/read paths, exact question, immediate saved reply, citation evidence and durable raw capture. Other cases use the real CaptureStore/CaptureSession with deliberately constructed Outpost protocol data to exercise both cancellation outcomes, uncertain sends, missing calls, partial/draining streams, wrong or stale conversations, size limits, ownership/restart, raw ZIP and reset paths. The existing network-route audit walks every new route anonymously. These tests do not perform Ollama inference or constitute the Task 5 real-model acceptance.

Final focused command, run in `server/` with permission to bind the temporary loopback port:

```sh
.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py tests/test_reset_data.py tests/test_access.py tests/test_tasks.py
```

**108 passed in 10.21 seconds** on Python 3.15.2. This includes 37 recorder cases and 71 existing reset/access/task cases. The final test process exited successfully, the fixture HTTP server and Node subprocesses exited, and no Task 3 build, model download, container or worker remains active. Full gates, commit and independent review belong to the controller.

## Full-gate integration fix

The controller’s first server gate found one failure in the Guides API catalogue guard, alongside 2,030 passes and five skips. The server registered four new GET paths which the Guides link checker did not yet recognise. Added those exact four paths, with the registered parameter names, to `web/src/features/guides/guideApiPaths.json`. The existing guard compares the complete list with the app’s OpenAPI GET routes.

The focused server check `tests/test_guides.py` passed both tests in 0.31 s. The web check `pnpm exec vitest run src/features/guides/catalogue.test.ts` passed all three tests in 2.64 s. Both processes exited. This eighth Task 3 file changes the Guides catalogue only. No recorder code or API contract changed in this fix.

## Independent review fixes, round 1

This section amends the result, export, reconciliation, reset and shutdown contracts above. The four findings in `task-3-review.md` were reproduced against the reviewed code. The first focused regression run produced nine failures. A child exiting normally left its fixture lease behind, three scenarios lost access to a confirmed answer, all three protected paths under other reset collections were deleted, and both late/conflicting history cases failed their assertions.

### Confirmed Outpost result API

The service atomically publishes a separate `<turn_id>.outpost.json` in the session directory as soon as it observes the exact assistant row in a terminal Outpost state. This happens before a subsequent conversation read, cancellation, capture finish or cleanup. The disposable Outpost instance can then stop or fail recovery without erasing that observation. `GET /api/recorder/sessions/{sid}` now adds `session.confirmed_turn_ids:string[]`, in manifest turn order. This index lists the validated regular result files for admitted turns. It is computed from disk and does not require loading every answer in the detail response.

`GET /api/recorder/sessions/{sid}/turns/{tid}/result` is a new exact GET route, included in the Guides catalogue. It returns the following JSON:

```ts
type ConfirmedOutpostResult = {
  schema_version: 1
  session_id: string
  turn_id: string
  conversation_id: string
  assistant_id: string
  source: "send" | "read" | "stop"
  observed_at: string
  state: "complete" | "cut-short" | "nothing-found" | "failed" | "stopped"
  message: OutpostAssistantRow | null
  result_error: string | null
}
```

The timestamp is the host UTC observation time. The source names the fixed Outpost operation that returned this exact stored terminal row. A reconciled send is observed by `read`. A later complete observation can replace an earlier observation. A later oversized observation preserves a previously saved full row and its original source and timestamp. If the independent result exceeds 4 MiB plus 4 KiB for its envelope and no full observation was saved, the file retains IDs, source, timestamp and terminal state with `message:null` and an explicit `result_error`. This limit is separate from the core's capture-manifest and control limits. The endpoint validates both IDs against the manifest and the private result, checks the assistant identity and terminal state, and reads only a bounded, single-link regular file. A missing observation returns 404. Unsafe or malformed evidence is refused with 409. Exact stopped-session ZIP export includes each indexed `<turn_id>.outpost.json` verbatim. Unknown sibling files are excluded.

For the web inspector, show the Outpost final result separately from `capture.turns[].state`. A confirmed Outpost answer can coexist with an interrupted raw capture or a recording capture awaiting verified cleanup. Those capture states retain their original meanings. An original-schema session can still supply `capture.turns[].outpost_result` without an independent receipt. A successful capture whose core result exceeded a limit can now also have a full independent Outpost observation.

### Shutdown, reset and uncertain sends

The host operation and shutdown coordinator are non-daemon threads. The app lifecycle still waits up to three seconds synchronously. A normal Python process exit keeps the coordinator alive until the bounded worker exits and runtime stop/recovery completes or explicitly fails. On failure, the server log reports the unconfirmed cleanup and the ownership journal remains for recovery. Abrupt process termination still uses the reviewed runtime's startup recovery. Child-process tests return naturally from main during a delayed fixture start that has already acquired a lease. Cleanup executes a real bounded local subprocess in that child. One case confirms removal of the exact lease before interpreter exit. Another case confirms the explicit failure log and preserved lease. No Docker containers were created for these tests.

After inventory and confirmation-token validation, reset checks every actual target in the deletion plan against the resolved configured Ollama model root and Outpost source. Both directions of overlap are refused before stopping the scheduler or deleting any file. This also protects a configured source symlink resolving inside another allowlisted collection. Regressions cover models in datasets and Outpost source in runs and downloads in addition to the existing captures case.

A send with an uncertain receipt still issues exactly one message POST. Subsequent reads may report the exact unmodified pre-send message list while that POST settles. The service polls that unchanged list for up to five seconds, at up to 300 ms between reads, plus the duration of an already-issued bounded control call. It accepts only the exact old messages followed by the one matching new user/assistant pair. Changed earlier content, even under the same message IDs, or conflicting appended rows fail closed immediately. Persistently unchanged history at the deadline also fails closed and stops the instance.

### Focused verification

Initial red command from `server/`:

```sh
.venv/bin/python -m pytest -n 0 -q --tb=line tests/test_recorder_service.py -k 'normal_host_process_exit or terminal_message_remains or protected_originals or reconciles_late'
```

Nine failures reproduced the findings. The same nine cases then passed in 1.72 s. Further failing cases exposed a symlink being described as an indexed result, a malformed result not being reported as a controlled evidence error, and an oversized later observation replacing the previously saved full row. The follow-up checks cover those boundaries, explicit bounded omission, a failed shutdown, and byte-for-byte result inclusion in a stopped-session export.

Final focused server command in `server/`: `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py tests/test_reset_data.py tests/test_access.py tests/test_tasks.py tests/test_guides.py`. **124 passed in 12.93 s**. The local socket fixture had permission to bind only for the test run. In `web/`, `pnpm exec vitest run src/features/guides/catalogue.test.ts` passed **3 tests in 2.29 s**. `git diff --check` passed.

Six files changed relative to the frozen Task 3 review: `server/modellab/recorder/{service,routes}.py`, `server/modellab/reset_data.py`, `server/tests/test_recorder_service.py`, `web/src/features/guides/guideApiPaths.json` and this report. The full Task 3 patch also includes the earlier `server/modellab/{app,tasks}.py` integration. All focused tests, loopback listeners, child processes and fixture workers have exited. No Task 3 commit, runtime/core edit, model download or live Outpost action was performed. Controller gates and independent re-review follow.

## Independent review fixes, round 2

The scoped review found that export could write the manifest, session metadata and all independently confirmed Outpost results before checking free space. A session with zero model exchanges skipped the reserve check entirely. Four focused regression cases initially received HTTP 200 when the export should have refused to consume the 256 MiB reserve.

All ZIP members now use the same budget, including each raw request and response, manifest, session sidecar and confirmed-result file. Member admission checks the next payload against both the initial export allowance and current free space. The temporary ZIP is unbuffered. Its writer also checks growth from every write, including ZIP headers and the final directory. An in-place header update only consumes the budget when it grows the file. A refusal closes the temporary file and leaves the original capture available. The HTTP response and ZIP formats are unchanged.

Red command in `server/`: `.venv/bin/python -m pytest -n 0 -q --tb=line tests/test_recorder_service.py -k 'reserve_before_each_metadata_member or budget_includes_cumulative'`. **4 failed, 51 deselected in 0.56 s**. The zero-exchange fixture has a confirmed terminal Outpost result. The regressions reduce available space before each of its three ZIP members, verify refusal before that member starts and compare every original file before and after. The cumulative-budget case also checks an allowance of exactly the measured archive size and an allowance one byte smaller.

Green export check: `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py -k 'export or reserve_before_each_metadata_member'` gave **7 passed, 48 deselected in 0.61 s**. Final focused suite, including the exact-size boundary and local protocol fixture: `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py`, **55 passed in 6.80 s**. `git diff --check` passed. This round changed only `server/modellab/recorder/service.py`, `server/tests/test_recorder_service.py` and this report. The test process, child processes and loopback fixture have exited. The separate minor receipt/binding identity observation remains with the controller for final review.

## Full-gate cancellation status race

The controller’s gate recorded 2,048 passes, five skips and one failure in the stopped/cancelled case. The polling helper indexed `operation` without checking the HTTP status and hid the error response. It now reports both status and response body.

A deterministic HTTP regression holds a real capture cancellation immediately before manifest publication. It opens the existing manifest for the concurrent history GET, lets the worker atomically replace it, then continues the reader’s file validation. The already-open old regular inode now has zero links. The old single-link guard returned HTTP 409 with code `recorder_evidence`. This reproduces a production status failure during normal atomic publication. It does not require a scheduling delay or a longer test timeout. A second regression forces the same interleaving for an atomic host session sidecar.

The coordinated core change adds a bounded metadata snapshot read. It closes a descriptor without reading it when its first `fstat` identifies a regular file with zero links, then opens the same basename relative to the same directory and validates the new file. It allows four opens in all. Single-link, regular-file, byte-limit, no-follow and nonblocking checks remain enforced. Special files and multiple links do not trigger a retry. Four consecutive replaced inodes return an explicit error. CaptureStore.get and the host’s metadata reads use this primitive. Raw body opens and file creation retain their existing strict validation. There are no HTTP schema changes.

The red command in `server/` was `.venv/bin/python -m pytest -n 0 -q --tb=line tests/test_recorder_service.py tests/test_recorder_capture.py -k 'status_reads_a_valid_manifest or detail_reopens_published or reopens_replaced_inode or reopened_metadata_keeps or raw_body_does_not_reopen'`. **7 failed, 1 passed, 65 deselected in 0.34 s**. After the fix, the same selection with `--tb=short` gave **8 passed, 65 deselected in 0.30 s**. It checks the actual new manifest value, successful HTTP status during cancellation, newly published sidecar content, refusal of symlink/hardlink/FIFO replacements, bounded repeated replacement and immediate refusal for an unlinked raw body.

Final focused command in `server/`: `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py tests/test_recorder_capture.py tests/test_recorder_proxy.py tests/test_recorder_worker.py`. **108 passed in 8.61 s**. `git diff --check` passed. Five files changed relative to the round 2 snapshot: `server/modellab/recorder/{capture,service}.py`, `server/tests/test_recorder_{capture,service}.py` and this report. The test process, child processes and local socket fixtures exited. No build, container or model download was started.

## Independent review fixes, round 4

The history regression opens a session manifest through `CaptureStore.list()` and checks the exact descriptor after the read fails. A real directory at the manifest path and an injected stream-construction error both left that descriptor open on the reviewed code. An injected `fstat` error already closed it. The test checks for `EBADF` in all three cases. The first test draft also intercepted a descriptor used by the test runner. The verified red run below scopes the injected failure to the manifest.

`read_metadata` now owns the descriptor from a successful `os.open` through a `finally` that closes it. The stream borrows the descriptor with `closefd=False`. This covers stream construction, validation, the bounded read and each retry. The existing four-open limit applies only to a just-unlinked regular file. The reviewed validation order, size limit and rejection of symlinks, hardlinks and special files still apply.

The following commands ran in `server/`.

| Check | Command | Output |
| --- | --- | --- |
| Red on reviewed code | `.venv/bin/python -m pytest -n 0 -q --tb=line tests/test_recorder_capture.py -k history_closes_manifest_descriptor_on_failure` | `2 failed, 1 passed, 16 deselected in 0.04s`. Both failures reported `History left the manifest descriptor open`, one after `directory` and one after `fdopen`. |
| Green on fixed code | `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_capture.py -k history_closes_manifest_descriptor_on_failure` | `3 passed, 16 deselected in 0.09s` |
| Capture, service, proxy and worker | `.venv/bin/python -m pytest -n 0 -q --tb=short tests/test_recorder_service.py tests/test_recorder_capture.py tests/test_recorder_proxy.py tests/test_recorder_worker.py` | `111 passed in 8.75s` |

All focused test commands exited. A process check found no matching recorder test runner or recorder worker. The round changes `server/modellab/recorder/capture.py`, `server/tests/test_recorder_capture.py` and this report. The other seven files in the ten-file round 3 snapshot retain their reviewed hashes. The minor result-binding observation remains with the controller for final review.
