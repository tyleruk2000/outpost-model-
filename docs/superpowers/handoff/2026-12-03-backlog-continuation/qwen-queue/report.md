# Qwen Task 3 queue and exact saved lifecycle — review candidate

Status: implemented candidate, **unreviewed; Task 3 is not declared complete**. Work took place only in `/private/tmp/modellab-qwen-queue/tree`; no root source, live app, owner data, branch, download, package installation or full repository gate was changed/run. Root owns app/reset registration, independent review and release gates.

## Frozen delivery

Ten paths are in `queue.patch`; exact before/after SHA-256 values are in `deliverable-hashes.json`. Base is `b3b2a91` (reviewed admission amendment). The independently accepted six device-helper files were overlaid after exact hash verification but are **not** part of this patch. Native numerical source, pinned supervisor, assets and contracts are unchanged.

Patch SHA-256: `c93104a57089f18b7a58d605bae57c6d90739348d03a58a31f0c0b00a7d43fdb`.

New files: `chat_admission.py`, `chat_run.py`, `chat_saved.py`, `chat_run_routes.py`, `kinds/chat_tuning_kind.py`, and `tests/test_chat_tuning_runs.py`. Narrow existing changes: kinds base/registry and training worker/routes. There is no app/reset/storage-retention redesign or new native numerical implementation.

## Behaviour and ownership

- Historical device checks belong to a new app-instance registry (at most CPU/MPS and one running explicit check). The injected accepted dependency reader authenticates source/history/helper/runtime/platform/assets before and after checking, and on subsequent use. Missing helper/tools/assets never become ready. Failed recheck, close or dependency replacement removes eligibility. No GET starts a helper, model or forward pass.
- Installed tools readiness is independent from cached device eligibility: fresh verified tools/assets permit the first explicit check and tokeniser preparation while both devices remain unavailable. `snapshot()` reuses each device's passive dependency read for the two status decisions.
- `ChatInputs` crosses `admit_run`, which checks capacity before preparation and again at creation. Cross-kind/generic inputs refuse. Heavy open, actual boundary probe, fresh profile/session admission and native restore occur after the existing worker owns its shared slot. Existing queued continuation does not rewind Qwen history before this owned execution.
- Continuation binds preparation, fixed recipe, source/device, latest complete file, digest, cursor and native restore; current assets/preparation/check and exact file are checked again before rewind. Missing/corrupt latest state cannot silently fall back. Final-step continuation refuses optimiser replay. Stop is checked at completed update boundaries; force/shutdown uses the immediate event callback. Pause waiting occurs outside watchdog callbacks and observes native failure every 125 ms.
- Native construction is preallocated and registered before `__init__`, retaining the actual object if construction cannot confirm child exit. Early platform/tool refusal before any job/child releases the unowned object honestly. Partial child failures retain custody through repeated confirmed-reap attempts. Shared queue custody, service busy state and reset protection are not cleared while a native child is unconfirmed.
- Publication validates the checked native output, size, source, identity, manifest and digest; streams to exclusive `RunStore.save_step`; checks health/assets through copy and before emitting bounded `run.checkpoint`. Events include exact complete-file bytes, digest and actual resource observations. A complete valid file remains authoritative if rename succeeded before its event; it is not overwritten. Dedicated readers check exact catalogue revision and individual checkpoint revisions and perform no native work.
- Native-open inventories are stored as the strict direct observation mapping with a digest. No base dtype or parameter count is invented. Preparation's canonical bytes/digest and native safetensors bytes remain unchanged. Internal catalogue files remain `step_N.pt` with format explicitly reported as safetensors. No export/download capability is added by this task.
- Kind capabilities/abilities/panels are empty. Generic creation, model adapters, GPT losses/provenance, archive/restored mutation and snapshot mutation paths refuse; Runs/UI uses the dedicated `/train/chat-tuning` lesson link.
- Evaluation remains explicitly pending/unavailable until Task 4. Verified training files are readable independently. Task 4's later integration must close/reap training before opening evaluation arms while retaining the shared slot, and publish `run.status` on every durable comparison phase/result change even if ordinary status is unchanged.

## Root wiring and shutdown/reset contract

Construct `ChatRunService(data_dir, worker, assets, device_helper=check_training_device, dependencies=dependency_fingerprint)`. It assigns `worker.chat_runs`. Then assign `assets.prepare_authored = service.prepare_authored`; that callback performs the same accepted tokeniser-only command and canonical validation inside the managed job root. Set `app.state.chat_runs` and include `chat_run_routes.router`.

Keep the existing sole `/prepare` route. Root changes the existing assets `/setup` handler to call the service's synchronous `setup()` when wired; do not add a second `/setup`. New device-check response is strict `DeviceCheck`, after which UI refreshes passive Setup. Dedicated steps require the `RunEvidence.revision` query and then bind the selected checkpoint digest internally.

Roots: accepted `chat-tuning-assets` (including preparations); new `chat-tuning-jobs`; normal run folders with `chat-open.json`, checkpoints and existing metrics/status. `roots = ('chat-tuning-jobs',)` names this service's additional root. The final owned Prepare callback prevents unmanaged temporary jobs in product wiring.

`busy` is a **property** and covers active native custody plus device checking. `close(timeout=5)` is the **final** close: marks service closed, cancels/joins the helper and waits native custody; raises a structured 409 if custody remains. Root ordering is: cancel/wait `assets.close()` and confirm its `busy()` is false; existing downloads close; existing `worker.shutdown()` honours its normal stop boundary and force/reap window; then `chat_runs.close()`. Do not invalidate device checks before training's final legitimate publication. Helper reads immutable checked files independently of DownloadService; asset close changes cancellation/lifecycle flags and does not remove those files. Root reset must refuse unconfirmed busy state, create fresh service/registry after actual reset, and call `service.rebind_downloads(new_downloads)` after an aborted reset reopens downloads. Root owns joined app-order/reset tests.

## Verification

Final new focused tests cover 41 cases, including typed/cross-kind refusal, genuine TrainingWorker queue ordering, same-step active intervention, queued payload replacement, saved exact revisions, missing latest state, file-before-event recovery/no overwrite, stream cancellation, restore mismatch/stop/dependency changes before rewind, resource persistence, capability refusals, failed recheck/invalidation, initial Setup bootstrap, pause lifetime failure, close refusal, early actual NativeWorker construction refusal and partial construction custody.

The named Task 3 regression command is run in `final-focused.log` using the existing server interpreter and private PYTHONPATH (no environment changes):

```
pytest tests/test_chat_tuning_runs.py tests/test_minilm_training_api.py tests/test_runs.py tests/test_runs_api.py tests/test_storage_runs.py tests/test_reset_data.py -q -n 0
```

An optional pre-existing MiniLM test is skipped; no full server/web gates were run by this agent. Final exact result is recorded in the log and delivery message.

Actual isolated API proofs used the approved existing Qwen bundle, accepted native tools and disposable `api-data`, through FastAPI TestClient without the owner's app/port. For CPU and MPS: explicit device check; tokeniser-only Prepare; uninterrupted 12 updates; second run stopped at step 1; fresh child Continue to 12; all five exact saved reader responses; bytes/digests/events; and explicit pending comparison response. Final CPU additionally verified fresh actual Setup before any check and the final constructor-custody path. See `api-proof-final-cpu.json`, `api-proof-mps.json`, their logs, and `api_proof.py`.

All **449 CPU** and **450 MPS** named adapter/AdamW/RNG tensors match exactly between uninterrupted and freshly continued runs. Identity, cursor, targets and loss match. Complete-file hashes differ because real timing observations differ. CPU differences are four timing fields; MPS additionally differs in observed driver bytes and observation time. Every difference is listed in `final-cpu-parity.json` / `mps-parity.json`.

MPS proof preceded the later generic custody preallocation and passive Setup corrections; final CPU covers those generic changes. Afterwards, custody allocation/reaping was extracted without changing its logic so the final tokeniser-only callback shares it. `owned-prepare-proof.json` verifies that final allocation path with a real guarded tokeniser child: identical canonical preparation revision `4f266e8c698c47871093b8ca2abd8f95b00e543f94aa7a7756aa0c235baf56e8`, canonical JSON hash `3e591e60baa269265ed9ddedb9d4cfa579f4c9829bdd6b5139fcacadfa91242e`, and a job inside `chat-tuning-jobs`.

All **16** retained device/model/preparer jobs exited 0, confirmed reaped, with no supervisor failure; `owned-job-summary.json` includes their exact receipt hashes. Three earlier API preparers used Task 2's default system temporary root; those exited cleanly and are included in this inventory. The final callback uses the managed root. No owned process remains running.

## Findings corrected before review / limitations

- Root caught initial tools readiness being incorrectly derived from an existing device check. Independent passive tool readiness and a regression now remove that bootstrap deadlock.
- Self-audit and root confirmed the constructor-failure cleanup boundary. Partial-child and early-no-job tests cover both branches without changing the pinned supervisor.
- One attempted final API proof failed before any helper/model launch because its disposable harness tried to replace `/setup` after FastAPI router inclusion. The corrected harness excludes that original setup route before inclusion and registers service Setup exactly once. `api-proof-harness-setup-failure.log` is retained. Product root wiring edits the existing handler instead.
- The supplied FastAPI/Starlette TestClient emits an existing `httpx` deprecation warning; no dependency upgrade was attempted.
- This candidate has not received independent review, joined app/reset/browser acceptance or root's full gates. Task 4 evaluation, export and custom examples remain separate work. No release or completion claim is made.
