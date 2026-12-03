# Qwen queue comparison hook candidate

This six-file incremental patch extends accepted Task 3 queue fix1 with the accepted Task 4 evaluator and its separately reviewed custody amendment. It is not yet independently accepted. No root checkout, owner data, app registration, reset implementation, shared training worker, numerical source, evaluator, device helper, runtime lock, or contract is changed by this patch.

## Behaviour

After update 12 is saved, the training child closes and reaps. While the same shared queue slot remains owned, the service evaluates fresh base and tuned arms through the production evaluator. Service allocation registers each actual native object before its constructor runs. Device checks use the same ownership allocator through an explicitly injected factory. Constructor cleanup failures retain strong references and service busy state until cleanup is confirmed. The service's existing bounded close refuses rather than reporting idle.

Every durable comparison phase emits run.status with the current ordinary status, including when that status is still running. Evaluation completes or fails before the ordinary run becomes finished. Saved results are published exclusively using the production publisher; the mandatory final callback rechecks run inputs, exact final checkpoint identity/revision, assets, runtime and sources. Comparison failure or Stop preserves training checkpoints. Evaluation Stop callbacks read only cancellation Events and the existing worker Stop boolean; they never acquire the worker condition or wait for pause. Normal Stop is acknowledged by the existing driver after unwinding. Pause waits occur at arm boundaries outside native callbacks.

The comparison GET and RunEvidence use the accepted passive verifier and aggregate comparison_status helper. Available partial replies remain available, while aggregate status is incomplete. A durable phase sidecar supports honest interrupted/failed status without inference on reads. Its location is the existing run directory; no new reset root is introduced. Checkpoint catalogue revision remains independent of comparison state.

## Ownership and app seams

Root app construction remains responsible for a single setup/prepare route and binding assets.prepare_authored to service.prepare_authored. The service now injects allocate_device into DeviceRegistry automatically. allocate_evaluation(receipt, identity, saved, arm, check_stop, *, job_parent) and allocate_device(receipt, device, check_stop, *, job_parent) are the agreed custody factories. Both use the accepted register-before-initialisation allocator.

Shutdown ordering remains assets.close / wait until no asset writer, downloads.close, worker.shutdown, then service.close. The shared worker retains the run slot until comparison execution, publication and child cleanup finish. No training/worker.py change is needed here; root's separately reviewed unsettled-job guards remain a dependency of full app integration.

## Verification

focused.log records the named queue, comparison, custody, evaluator, contract and assets checks. New orchestration tests use explicitly structural fixtures, not invented native measurements. Real harmless-child injection verifies device and evaluator constructor failures: child remains alive, service remains busy, bounded close refuses, explicit child reap permits custody release, and the original failure remains in the exception chain. Every harmless child is explicitly cleaned up. Production HTTP comparison reads are exercised with a verifier fixture and subprocess launch forbidden.

The actual native proof is pending custody amendment acceptance. api_proof.py is the retained disposable harness; it uses production routers, production device/evaluator helpers, the managed tokeniser preparer, and a single full 12-update CPU run. Its expected five jobs are device check, tokeniser preparation, training, base evaluation and tuned evaluation. Source is frozen before that run. Original accepted Task 3 Stop/Continue numerical parity remains separately retained under /private/tmp/modellab-qwen-queue; this hook does not alter training numerics or checkpoint restoration.

## Package

hook.patch SHA256: 2d438534e7a0f22790880c977a8f5a1e381527aedd6c4d269de987edd2989c32.

deliverable-hashes.json records all before and after hashes. The patch dry-applies to the accepted queue before-images. The private tree additionally contains the custody owner's source/locks/tests and root's setup delegation solely as dependencies for testing; none is included in this patch. The new test imports the accepted custody injection fixture from test_chat_tuning_custody.py.

Remaining acceptance: independent scoped hook review and the joined CPU API proof after custody review. MPS is not newly claimed complete: the evaluator's accepted partial MPS result must remain labelled incomplete.
