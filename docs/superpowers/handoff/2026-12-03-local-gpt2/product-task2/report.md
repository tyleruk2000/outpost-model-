# GPT-2 product Task 2 — private review fix 1

This fixes all three findings in `original-independent-review.md`, plus the root-requested bounded unsupported-format reasons and the agreed scheduler/preparation interfaces. The original reviewed checkout and package remain preserved. No root files, owner data, proof sources, accepted policy or Task 1 DTOs were changed. No native/model job was launched in this fix round.

## Frozen artefacts

- Candidate: `/private/tmp/gpt2-product-task2-fix1`
- Full Task 2 patch against accepted Task 1: `full.patch`, SHA256 `3ca3c00875698e15e46d402d01c54d3410f9ca3d77a22ce184dc3a879c23e4a9`
- Incremental patch against reviewed Task 2: `incremental.patch`, SHA256 `b7a906c0f70408dca3c52223e35da9653638c30f9452e8273aa34b4344b378fb`
- Worker source revision: `5d9f8e185451728f26fcb6d535921750f0541c68e8b873bc314dd914c47c2a99`
- Baselines: root `768830d30efcd1531c7a0f880c0442e66ee28da7`; accepted Task 1 patch `a4d5598420752e1fb1b7f446f4bd31e294a09b8d5cfe460862b5321a987b9271`; reviewed Task 2 patch `4ea3aef84221ddd9fb5b8eb3077a36eafab54f9b982ac17f717254b73808aed3`.
- Fourteen explicit files, three-way hashes and full replacement copies: `hashes.json`, `files/`.

## P1: retain the actual worker and lease until teardown settles

The product-local `construct_owned` now allocates the actual instance before `__init__`, registers it with the lease before any constructor work, and confirms cleanup on all exceptions. Its registered zero-argument callback returns false while construction is in progress; afterwards it checks the same `worker_unsettled` predicate used by cleanup. That predicate inspects the actual child process, inherited `lock_fd` and watchdog; the `closed` flag alone is never settlement. Poll uncertainty is treated as unsettled.

`cleanup_owned` raises `CleanupUnconfirmed(worker)` carrying the concrete instance and original exception chain while any process/lock/watchdog is unsettled. JobService retains that worker, its owner thread and the entered scheduler context, publishes `interrupted` with `cleanup_unconfirmed`, and retries cleanup at a bounded cadence. It does not leave the context on that exception. Stop and close cannot declare success or release ownership while unsettled. Only actual settlement reaches `lease.confirm_teardown()` and context exit. If scheduler confirmation/release itself is uncertain, the context remains strongly retained and active; subsequent work is refused. Restart treats `interrupted/cleanup_unconfirmed` as requiring explicit ownership reconciliation, just like prior running/queued work.

The product supervisor no longer depends on `JobDirectory.__del__`. Normal close/abort and the explicit custody owner close retained descriptors after settlement. Testing this exposed a new race between a late receipt write and descriptor close. A deterministic barrier test reproduced descriptor closure during `os.replace`; JobDirectory descriptor operations and the supervisor's receipt-write/closed check now share a re-entrant lock. The race tests pass with unhandled thread warnings promoted to errors.

Concrete RED→GREEN: three tests launch actual harmless sleeping Python children with an inherited isolated flock. They reproduce constructor failure, returned-worker abort failure and closed-but-real-watchdog-alive failure. Initially all three became ordinary failed jobs and released ownership. They now retain the lease/activity, preserve the original exception chain, refuse Stop/close completion, and release only after explicit settlement. The constructor itself verifies the durable job record is already running, the lease is held, and registration happened before initialisation. A second RED demonstrated missing pre-init registration; it now passes. No model/native guard result is inferred from these harmless-child tests.

## P2: revalidate current approval on publication and saved-result responses

`AssetService.asset_view` returns a passive current-readiness view from the immutable owned receipt. Saved lineage bytes are never rewritten. A previously available asset becomes unavailable with a bounded reason if the service policy, trusted approval or execution dependencies no longer match. Both direct admission retries and JobService GET/idempotent results use this view, including after restart. The passive catalogue checks the same current policy condition.

The admission `checked()` callback now rechecks current activation after execution has returned, including during the original-source rehash and immediately before exclusive final rename. Revocation after receipt metadata has been staged refuses publication. Cancellation at that barrier produces a cancelled job with no result and no published asset. Tests cover successful completion followed by revocation, GET/retry/restart, unchanged historical receipt bytes, revocation after metadata write, and cancellation before rename.

## P2: enforce retained-scan, installation and execution policy equality

Before copying or allocating, admission requires the retained scan policy to equal the current service policy and, for the production executor, the trusted installed policy's bounded file digest. After execution it additionally requires the execution policy to match, and repeats these checks at the final publication barrier. Known obsolete scans fail before reaching the executor and request a fresh explicit scan. Mismatched execution refuses without publishing a receipt.

The four approval/policy regression tests were observed RED before implementation, then GREEN. Existing lease-revocation coverage remains green; ownership is checked before activation so a revoked lease cannot be masked by another readiness failure.

## Bounded, actionable error categories

A product-local allowlist maps `unsupported_inventory`, `unsupported_bundle`, `preflight_failed`, `activation_unavailable`, `policy_changed`, `access_required` and generic `work_refused` to bounded explanatory messages. Inventory refusal explicitly explains the supported GPT-2 safetensors/original-tokeniser format and that GGUF/Ollama are unsupported. No raw source path, OS exception, child stderr or source content is used as public text.

The guarded child emits only fixed structural/preflight error codes for expected inspection/load/finite-forward refusals. The parent maps these codes through the allowlist. Tests observed the generic scan reason and uncaught private-path inspection error RED, then prove actionable bounded output and no echoed private path. This does not broaden supported formats or trigger downloads.

## Exact scheduler interface agreed with root

JobService calls:

```python
lease_factory(operation_id=job.info.operation_id,
              kind=job.info.kind,
              check_stop=check_stop)
```

The factory returns a context manager yielding the concrete shared-worker lease. Root uses `kind='scan'` for reset ownership without claiming the heavy slot; admit/prepare/compare require the heavy owner. Task 2 currently submits only scan/admit. The lease supplies:

```python
lease.assert_active()
lease.register_owner(worker, zero_argument_settled_callback)  # before __init__
lease.confirm_teardown()  # after proven cleanup, also for no-child scan
```

`GuardedExecutor(production_lease_verifier=...)` still defaults to deny and requires root's verifier to authenticate the concrete currently held lease. Root's implementation evaluates registered settlement callbacks outside its worker condition. This candidate adds no alternative queue or root worker implementation. Normal failed/cancelled work confirms teardown before leaving the context; unknown teardown stays active. A new no-child scan test verifies confirmation before exit and correct operation/kind propagation.

Job snapshot schema remains exactly `{info, request, source_id, effective_private}`. Native children remain under `gpt2-work/<operation UUID>/gpt2-worker-<hex>/`; supervisor terminal receipt shape is unchanged. Root's predecessor guard conservatively handles terminal admit records with no child receipt through its separate reconciliation policy; this patch adds no bypass or fabricated no-child native receipt.

## Task 3 authority interface agreed with its implementer

`open_asset(asset_id, revision, consent)` now yields its existing held ProductAssetReceipt with frozen internal:

```python
receipt.authority = AssetPreparationAuthority(asset_id, asset_revision, base_digest)
```

The strings are strictly checked; `base_digest` comes from immutable `execution.preflight.base_digest`, not from `AssetInfo.revision`. The authority value grants no access itself. Task 3's mandatory authorisation callback must call `receipt.recheck(check_stop)` on every invocation and retain the receipt through its publication boundary. No optional import or public DTO was added. RED→GREEN verifies the distinct identities and frozen dataclass.

## Validation and preservation

Final scoped commands (private checkout, existing installed interpreters, no network):

```sh
PYTHONPATH=/private/tmp/gpt2-product-task2-fix1/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_assets.py server/tests/test_gpt2_jobs.py server/tests/test_gpt2_routes.py server/tests/test_gpt2_activation_rechecks.py server/tests/test_gpt2_custody.py server/tests/test_gpt2_contracts.py -q -W error::pytest.PytestUnhandledThreadExceptionWarning -o addopts='' -p no:cacheprovider
MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3 PYTHONPATH=/private/tmp/gpt2-product-task2-fix1/examples/standard_tools /Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest examples/standard_tools/tests/test_gpt2_product_admission.py examples/standard_tools/tests/test_gpt2_product_supervision.py examples/standard_tools/tests/test_gpt2_tuning_inputs.py examples/standard_tools/tests/test_gpt2_tuning_probe.py -q -W error::pytest.PytestUnhandledThreadExceptionWarning -o addopts='' -p no:cacheprovider
```

Final results: **101 parent tests passed** and **132 optional tests passed**, with unhandled thread warnings promoted to errors. Result files: `parent-final.log`, `optional-final.log`. Detailed RED/GREEN logs are preserved under `logs/`. Two earlier optional runs reported passing assertions but unhandled thread warnings; those were not accepted as clean evidence. Their race was reproduced and fixed as described above; the final commands fail on such warnings.

All accepted Task 1 policy/validator/contracts/generated types and all original proof/runtime-proof/train files remain byte-identical, checked by the preservation manifests. All seven original Task 1 source-lock entries retain their exact accepted values. Only product execution hashes were refreshed. No owner data, root code, native training, downloads, PR, release or activation change was performed. Full repository gates remain root-owned; no full-suite claim is made here.

## Independent review and final-source guarded evidence

Scoped independent re-review accepted the frozen fix: `independent-review.md`. The reviewer independently ran 45 parent tests and three targeted harmless-child supervisor race/lock checks, verified all patch/file/source-manifest hashes, and confirmed all three original findings addressed.

Root subsequently authorised one final tiny guarded run after its shared test lane was clear. The run completed successfully against **this exact frozen source revision** `5d9f8e185451728f26fcb6d535921750f0541c68e8b873bc314dd914c47c2a99`. Frozen raw evidence and their hashes are in `native-evidence/`: driver, transcript, result, source manifest, unchanged policy and child launch/profile/supervisor/stderr records.

Actual observations: all outside-read/outside-write/network probes refused; exact supplied authored development bundle loaded; 3,016 parameters; eight original-tokeniser prompt IDs; CPU FP32; finite logits and loss (5.576285362243652); zero updates. The exact loaded weights hash matches the original inventory; all original file hashes remained unchanged. Supervisor wall time 2.225256667 seconds; observed child CPU 1.871275296 seconds; peak sampled child RSS 339,148,800 bytes across 19 samples at the 125 ms interval. Child exit was 0, process/lock/watchdog settlement was checked through the registered callback, and no native job remains active.

This evidence uses an explicitly isolated fake probe lease and is labelled `unavailable_fake_lease_probe_only` / `actual_shared_scheduler=false`. It is guard/structural/finite-preflight evidence, **not** production admission, actual shared-scheduler acceptance, full-size acceptance, training, model quality or activation approval. No receipt enabling product availability was installed. The earlier source's native measurements remain separate and have not been relabelled.

Task 2 is ready for root integration within its reviewed scope. Root app/reset/shared-lease integration, extension of the execution source lock for later tasks, and the later complete product acceptance/activation gates remain separate work.
