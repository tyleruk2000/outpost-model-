# Task4 auxiliary lease review (partial integration)

Verdict: one actionable P2 gap in the direct preparation reservation. The auxiliary lease component otherwise has no confirmed finding in the reviewed scope. This is not final Task4 acceptance: JobService, app/reset integration and its full contract tests remain pending.

## P2: protect a direct preparation reservation from deletion and movement

`TrainingWorker.start` now reserves `_starting` before releasing `_changed` for input/checkpoint preparation, but `check_can_delete` checks only `_run_id` and stored running/paused/queued status. A continued stopped run remains stored as stopped while restoration owns its files. Consequently `delete`, `delete_snapshots`, and `storage_operation` can pass this shared guard during restoration. Stop marks the run stopped immediately while deliberately retaining the reservation, so Stop followed by Delete has the same issue until preparation actually exits.

Confirmed with a harmless barrier probe against the current root source: create stopped DummyKind run; block `_prepare_continuation` on an Event in a separate `start` thread; assert `_starting == run.id`; call `worker.delete(run.id)` on the main thread. Deletion succeeds while `work_status()` remains `(None, 0, True)`. Releasing preparation then makes start fail with LabError because its owned run disappeared. No model or native child was used.

Include the exact `_starting == run_id` reservation in the existing per-run deletion/movement refusal, and test both before Stop and after Stop but before preparation settles. This preserves ownership until the reservation's owner releases it. Other unrelated runs need not be blocked by that check.

## Verified behaviour and boundaries

Independently ran `server/.venv/bin/python -m pytest server/tests/test_training_auxiliary.py -q -n0 -p no:cacheprovider`: **16 passed**.

The lease verifier requires the exact concrete currently registered heavy lease, worker identity and same process. Scan ownership contributes to work_status without consuming the model slot. Unconfirmed context exit retains the owner reference and busy state. Confirm/release both inspect settlement, and predicates run outside `_changed`; watchdog-facing identity/cancel checks do not acquire the condition. Release clears only its own registration and triggers handover after unlocking. The direct-start token reserves before restoration and releases only its own claim, retaining busy through Stop and shutdown until preparation exits. Auxiliary admission respects the existing queued-run priority and prior-child guard.

The supplied cancellation callback is checked at acquisition; `assert_active` subsequently reads the lease cancellation Event and worker closing state. JobService must continue invoking its own check_stop for ordinary job cancellation (or explicitly revoke the lease Event); the lease does not poll the external callback. This is an integration obligation, not a confirmed defect without that wiring.

No edits to root or native/model work. Existing queued-preparation shutdown policy was treated as the stated boundary, not reopened.

## Scoped rereview: deletion and reset deltas

The added `_starting == run_id` check closes the confirmed direct-restore and Stop-before-settlement deletion gap. `_assert_idle` now reads `worker.work_status()[2]`, so both scan and heavy auxiliary ownership refuse reset even without a registered thread name. Independently reran the updated auxiliary tests: **18 passed in 0.45s**.

One compatibility issue remained in the first delta: combining `_starting` with the early run_in_progress branch changes a queued handover's existing refusal from `run_queued` to `run_in_progress`. Root's `/private/tmp/modellab-auxiliary-green4.log` reports **1 failed, 91 passed, 1 skipped**, specifically `test_queue.py::test_stopping_the_active_run_is_prompt_while_a_hand_over_waits`. Preserve `run_queued` when stored status is queued, while continuing to refuse a stopped direct preparation as `run_in_progress`. Reported immediately to root; acceptance awaits that small correction.

Production JobService must participate in retention_host admission for reset race exclusion, and preserve check_stop for ordinary job cancellation. These remain integration obligations; the direct lease busy snapshot does not itself register a host lifetime.

## Final scoped acceptance

**Accepted** the current auxiliary lease/direct-start/deletion/reset-busy component. Root changed the new `_starting` refusal to apply only when stored status is not queued, preserving existing `run_queued` behaviour. Inspected the exact correction and independently ran the complete auxiliary module plus the previously failing queue case: **19 passed in 0.71s**. Root's final joined green5 log reports **92 passed, 1 skipped in 8.89s** across auxiliary/queue/reset/MiniLM/storage. Both review findings are resolved; no outstanding confirmed finding in this component. Task2 JobService integration, host admission, cancellation and final Task4 acceptance remain outside this scoped verdict.
