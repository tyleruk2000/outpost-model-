# Run zero-owner terminal receipt component

Frozen private candidate: `/private/tmp/gpt2-run-no-child`. Incremental patch relative to accepted Task5b plus frozen job no-child component: `run-no-child.patch`, SHA256 `81fd155db95cb266071215e8369321f85ed7a264dc71448b0444286916636431`. Five files only; exact before/after hashes and source-lock requirements are adjacent. Read-only `git apply --check` against current root succeeded. The original nine-file job candidate remains unchanged. Root's seven custody docstrings are independently reviewed and are not overwritten by this patch.

This is implementation evidence, pending independent review. No model job, guarded native job, download, optional model import or source-proof run was performed.

## Behaviour

The existing `Gpt2RunLease` retains its ordinary worker generation; no auxiliary slot or pending job ticket is added. Before the initial run record is written, the lease binds the immutable operation record. Registration is protected by a private lock shared with sealing. Every accepted concrete-owner registration increments a monotonic count, including a constructor that never reaches Popen. Closing registration is permanent. Only an exact zero-ever-owner generation can create its registered witness; revocation stops work but preserves cleanup authority.

`Gpt2Training.close` seals registration. If an operation directory exists and the generation has never registered an owner, it validates the original binding, writes phase `interrupted`, and publishes an exclusive immutable `no-native-owner.json` before confirming teardown or closing the retained input stack. The writer requires the actual `TrainingWorker` and `Gpt2RunLease`, original `Gpt2Training` object and immutable operation binding, and exact scheduler data-root operation path. A released generation cannot issue proof. The receipt hashes run id, lineage revision and operation id and requires the terminal interrupted phase. Receipt publication follows the job writer's bounded, no-follow, exclusive-link and fsync discipline; exact retries flush the directory again. Conflicts are not overwritten.

Publication failure propagates from close. The existing original worker cleanup loop retains its generation and input descriptors and retries until publication succeeds; queue handover cannot proceed in the meantime. Registered-owner cases never receive affirmative zero-owner evidence, even after clean exit. Existing supervisor receipts remain authoritative for those cases, and incomplete constructors without a supervisor receipt remain conservative refusals.

The shared guard recognises the strict run receipt, retains its single-link no-follow descriptor across the operation scan, includes its bytes in the aggregate budget, and refuses any receipt-plus-child contradiction, even a terminal child. Existing queued/no-receipt and terminal-child rules are otherwise unchanged. No recovery, deletion or guessed process action is added.

## Tests

Final exact frozen source: **300 passed in the focused joined suite**, with unhandled thread warnings treated as errors (`final-exact-source.log`). This includes run ownership/guard/training, no-child jobs, auxiliary leases, both ownership guards, jobs/services and reset. Full server suite remains root-owned.

TDD first run: 7 failures / 1 pass demonstrated missing run receipts, missing atomic seal and stale/mismatched receipt authority. Second red run: 2 failures / 17 passes demonstrated mutable execution identity could rebind proof and a copied operation directory could receive proof. Both were corrected with immutable pre-disk lease binding and exact owned path checking.

Additional regression checks cover actual harmless stdin-child constructor failure and confirmed exit0; construction before Popen still counted; revoke then cleanup; witness refusal after release; fake scheduler refusal; malformed receipt types/schema; hardlinks; receipt mutation during the guard scan; registration-versus-seal race; durable-write failure with original worker thread retaining custody/input handles; and exclusive receipt retry after directory-fsync failure. The child test uses only an owned Python stdin reader and reaps it; it does not execute model code.

One disposable test fixture initially consumed the `_entries` generator while testing membership, preventing its intended mutation. This was corrected to materialise the bounded iterator; the corrected race test passes. One earlier expanded run had 12 setup errors because the private runtime policy directory had not been copied; copying the immutable existing private runtime fixture resolved those setup errors. These are recorded here rather than presented as production findings.

## Integration boundaries

Root must update the evolving source-lock union and hashes for the four production files listed in `source-lock-required.json`, adding `gpt2_run_no_native.py`, while retaining all job/activation/comparison entries. This source identity has no native proof yet. The new module reuses the frozen job receipt constants/canonical encoder but does not modify that module. No worker.py, custody.py, auxiliary.py, jobs/service dispatch or comparison publication changes are included.

There is deliberately no inference for malformed interrupted directory creation, missing run records, old constructors without supervisor receipts, or registered owners without terminal evidence. Such cases still refuse through the shared guard. The new receipt is only issued from the live sealed scheduler ledger.
