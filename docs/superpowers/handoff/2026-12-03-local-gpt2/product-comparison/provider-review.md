# Task7 parent comparison independent review

Frozen patch `fd8c33729ca977dfea9af2e033cba2180f4fac40ac291f7e47c381325b926d32`; provider `6f648c4912480ee188e605a8e17207bcfce236c07ad1dd3bec6483e5486267a5`. All three package entries and eight dependency hashes independently verified. Review concerns parent provider only, independently authored from reviewer's native half; no edits to frozen source or root.

## P2: real scheduler lease is rejected before comparison can open inputs

`server/modellab/fine_tuning/gpt2_comparison.py:64` requires `lease.kind == 'compare'`, but actual AuxiliaryLease does not expose kind. The fake Lease in test_gpt2_comparison.py90 invents the attribute. Thus every real compare job refuses with Exact comparison ownership required before owned input boundary. Independent actual TrainingWorker.auxiliary_job(kind='compare') probe fails as predicted: `/private/tmp/test_gpt2_comparison_lease_review.py`, output `/private/tmp/gpt2-comparison-lease-review.log` (1failed1.89s). Fix by validating the actual scheduler-issued pending custody's kind and exact matches_lease/operation identity, retaining concrete verifier, and add an actual-worker regression. Root has ruled that exact pending-custody verification is the desired integration seam; author is fixing it.

## Other reviewed properties and verification

Supplied joined suite independently261passed19.46s, log `/private/tmp/gpt2-comparison-independent-tests.log`. Reviewed exact zero/selected saved revision, prompt IDs pinned across arms and exact UTF8 digest, heldout windows/target identity, bounded float32-le sidecar SHA/length/finite mass and measured union arithmetic, native-free metadata/view, current/inherited privacy, one budget, sequential clean reaping and indefinite ownership retention on uncertain cleanup, held source/output rechecks through mandatory publication callback, and explicit isolated activation label. No other actionable finding identified in this frozen provider review.

Component acceptance awaits real-custody seam fix. Mandatory root callback must atomically persist while inputs remain held and invoke recheck at its final write boundary; its implementation and comparison dispatch/guard are outside this two-file delivery. Existing supplied tests use harmless children and synthetic measurements; no actual model/guard/resource-cap/API/browser acceptance is inferred. Joined source manifest and new actual acceptance remain required.

## Same-reviewer fix1 acceptance

Accepted corrected provider, no remaining findings in scope. Frozen full patch `2a7c46d6230595044f804f74c622d2602e53df474d75458fa658d9567ce5d516`; provider `a94cf903e333309279979456dc9194e700bb688a9751f6d7a347594c2c4a4028`. All four package entries and nine dependency hashes verified. git apply --check against root passed.

The P2 is fixed by concrete PendingCustody, matching request/lease/custody operation_id, custody.kind and custody.matches_lease, alongside actual scheduler verifier. No artificial auxiliary.kind field added. All execution tests now use genuine scheduler pending tickets and actual auxiliary leases, including real wrong-kind/missing/foreign/operation-mismatch refusals. Native numerical runtime remains a clearly substituted harmless-child fixture.

Independent joined gate including adapted original real-lease probe:307passed30.69s. Probe now issues the mandatory pending ticket and reaches owned-input boundary with actual TrainingWorker lease; `/private/tmp/test_gpt2_comparison_lease_fix_review.py`. Log `/private/tmp/gpt2-comparison-fix-independent.log`. Parent provider component accepted; actual joined JobService publication, source-union and fresh guarded/API/browser acceptance remain separate.
