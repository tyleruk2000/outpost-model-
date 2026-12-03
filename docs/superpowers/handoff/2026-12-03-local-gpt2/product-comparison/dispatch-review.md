# Independent comparison dispatcher review

Scope: root uncommitted dispatcher delta against edbd415: gpt2_jobs compare persistence/replay/view, explicit compare POST, typed compare shared guard. Accepted run-no-child guard changes reviewed separately. No model/native/owner work.

## P2: full metadata check still runs under publication status lock

`server/modellab/fine_tuning/gpt2_jobs.py:245`: final publication lock calls check_stop(), which resolves provider.metadata and current source/privacy via disk-backed run and asset metadata. Slow reads here block Stop/get/shutdown from acquiring the same lock. This violates the intended cancellation responsiveness despite moving the earlier provider recheck outside the lock. Independent deterministic probe `/private/tmp/test_comparison_dispatch_review.py` gates provider metadata only after final held-input recheck and verifies Stop can proceed: it fails (1failed1.57s), log `/private/tmp/gpt2-comparison-dispatch-review.log`. Move full metadata/current-authority check outside status lock and keep cheap current cancellation/closed/pending-ticket/lease assertions at final rename. Consider the need to refresh held evidence after any intervening lock wait.

Other reviewed properties: mandatory callback publishes while provider retains inputs, no extra save after returning, exact run/step/zero/selected/private identity, temp persistence before authority validation, memory completion after rename/fsync, strict CompareRequest restart and current view, explicit POST and guard type/derived-source handling. Whole real-provider joined integration remains pending provider fix/review.

Independent supplied dispatcher/jobs/routes/ownership/guard tests:136passed0.76s, log `/private/tmp/gpt2-comparison-dispatch-independent-suite.log`. Acceptance awaits cancellation-lock correction; supplied GREEN does not erase independent RED.

## Same-reviewer dispatch fix follow-up

Accepted dispatch delta with no remaining findings in scope. Full metadata/authority check now runs outside the status lock. Final publication acquires lock nonblocking; on contention it waits briefly and repeats held-input/authority validation. The critical section retains only cheap status/closed/cancel/pending-cancel and lease assertions, folder check, rename/fsync and memory visibility. Original independent slow-final-metadata Stop probe now passes. Added deterministic contention probe holds the status lock across repeated validation, revokes provider authority and observes refusal before releasing the lock; no completed result is exposed. An initial draft of that probe did not force actual lock contention and was corrected with explicit retry/refusal events before treating it as contention evidence.

Independent dispatcher/jobs/routes/ownership tests plus two review probes:139passed. Log `/private/tmp/gpt2-comparison-dispatch-fix-independent.log`. No heavy/native/model work. Joined actual provider/app registration, frozen source checks and real acceptance are still separate integration gates.

Final source snapshots:
- `server/modellab/fine_tuning/gpt2_jobs.py`: `eb161bdc2329d2d59b64cb01b2c0eff6ac9141f6d47e12b94771c6c763471de6`
- `server/modellab/fine_tuning/gpt2_routes.py`: `a1233ff2981fa3e878cc53b6bf329235cd2fa8504da68b9da458151be4c96f24`
- `server/modellab/tuning/chat_ownership.py`: `da9be90dc302ef247679df86ab6ef593cb2a1bcb3bdfccfd89d314ee57de01a1`
