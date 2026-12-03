# Affirmative no-native-owner receipt: job component

Status: frozen candidate for independent review, not integrated or independently accepted. No root edits, native/model jobs, owner-data writes, outward calls or commits. Tests used disposable data, real TrainingWorker ownership and one harmless stdin-waiting child that was explicitly reaped with return code 0.

Private tree: /private/tmp/gpt2-no-child. Nine delivery files frozen under files/. Patch SHA256: 2d08ea55089066189cb9388809aed899be339db8c967d984c60fdaf7e8025acf. Read-only git apply --check passes against current root.

## Baseline and boundaries

Base is db38f8a. At root's request, worker.py and chat_ownership.py were rebased onto the exact accepted Task5b versions currently in root. Their original hashes and all other before-hashes are in baseline-hashes.json; the baseline copies are retained /private/tmp/gpt2-no-child-baseline. Parent Task5b and Task6 fix3 dependency files are copied for joined tests, hash-bound in dependency-hashes.json and excluded from this patch. Root's preparation timing correction is not owned or modified by this component. Compare dispatch remains root-owned.

This is the job-record receipt path only. The accepted run.json guard and run-owned scheduling branches are preserved byte-for-byte apart from the narrow worker bookkeeping hooks. Parent run-before-step0 witness integration remains a separate change using its existing Gpt2RunLease, never an auxiliary slot or fake pending-job ledger.

## Contract implemented

TrainingWorker issues PendingCustody before the first queued job save/thread registration. It is visible to work_status/reset and shutdown but does not claim the model slot or alter _busy/FIFO rules. The actual auxiliary lease attaches this exact ticket once. JobService refuses foreign/duck-typed/mismatched lease factories before work; uncertain factory identity permanently prevents affirmative evidence.

The ticket retains strong concrete owners and an ever-registered counter. Registration and permanent sealing share a private lock. Sealing forbids all later registration/acquisition; only a zero-ever, exact live scheduler-issued ledger returns an opaque NoNativeWitness. Even a constructor that fails before Popen counts as an owner and cannot receive this receipt. A fake scheduler, rebound job identity, different generation or finished ledger cannot supply proof. Native health callbacks stay lock-free; no callback/file I/O is added under TrainingWorker._changed.

Terminal job persistence precedes receipt publication. no-native-owner.json binds canonical immutable job/request/source/privacy identity plus actual ledger generation. Its strict versioned payload states sealed_without_native_owner, ever_registered integer0 and registration_closed true. The writer verifies current held terminal metadata, creates/fsyncs an exclusive temporary, links without overwrite, fsyncs the directory and verifies exact bytes before lease/ledger release. Exact retry also fsyncs directory; conflicting generation bytes are never overwritten. Failure retains conservative unresolved job state and pending/model ownership. There is no automatic recovery/kill policy.

The single shared guard reads this <=4KiB single-link/no-follow receipt while retaining its identity across the whole operation check. It checks exact schema/types/binding and terminal status. Any actual native child contradicts no-owner evidence, even if that child's receipt is terminal; missing/invalid evidence never relaxes old conservative refusal. Aggregate guard limits and existing Qwen errors remain unchanged. Restart only consumes durable evidence and never issues a new witness from file absence or status.

Initial record failure, thread registration failure, cancellation before thread/lease, lease rejection and preparation prevalidation can now finish with affirmative evidence when the actual ledger proves zero owners. The existing missing-approval service test was updated to expect that evidence rather than permanent poisoning. No-lease test factories without the production custody hook continue to issue no receipts.

## Verification

TDD stages captured in logs: missing scheduler API (7 RED), missing job/receipt wiring, hardlink and in-place guard race, initial-save/fake-scheduler refusal, interrupted exclusive-link retry durability, foreign/duck-typed lease mismatch and rebase shutdown ordering. Test-fixture corrections are not production claims: disposable assets live under tmp/data; permission-locked receipt mutation uses explicit replacement; foreign test creates its real empty data root before lease acquisition.

Final joined command covers test_gpt2_no_native, training_auxiliary, gpt2_jobs, gpt2_ownership, chat_ownership, gpt2_services, reset_data, accepted gpt2_run_guard and gpt2_run_ownership, with unhandled thread warnings treated as errors: **255 passed in 4.40 seconds**. Evidence: gpt2-no-native-rebased-final.log. Includes real worker seal/register race, reset refusal with pending ticket and no thread, shutdown retention plus preserved GPT2 run revocation, constructor-before-Popen refusal, actual harmless child blocking all kinds despite no-owner evidence, malformed/link/oversize/rebound receipts, original receipt identity held through enumeration, immutable request/generation binding, exact restart/no-new-witness, publication failure and no early handover.

## Integration required

Root must preserve its current accepted Task5b worker/guard branches and merge later compare JobService work with these narrow custody hooks. Source-lock-required.json lists seven production files that must be present with these hashes in the combined source inventory; add the new custody/receipt helper and guard where absent, preserve every existing dependency, update supervisor SOURCE_FILES/manifest/expected-set test and exercise actual checked_sources. This package deliberately does not overwrite root's evolving combined lock or claim guarded execution under it. Fresh native acceptance is required after joined execution sources freeze.

Independent component review is still required. Run-lease no-native receipt hookup and final native/API/browser acceptance are outstanding. Pending bookkeeping introduces no general orphan recovery, lease bypass, process guessing or inference from child-file absence.
