# Fault proof sampler: bounded settlement alignment

Private candidate `/private/tmp/gpt2-fault-settlement-wait/tree`; exact baseline in `BASE`. Two proof-only files changed: acceptance_faults.py and its tests. Main acceptance.py, all production files, model execution source, policy and source lock are untouched. No app/model/real fault/global-lock jobs ran.

Patch SHA256 `f36855f1b90b3aef9519c4d26aa2f3560a749d909281c8bdef2623ce62971de9`.
Fault runner before `0b1f71d024148be9aef596bd32f95ec4475349418705bd03a30bf68e49d09587`, after `47618f6f3d1f9392a2b47340d7bacee7a58c6576b38f09828cd129d220e8b2d7`.
All hashes in `hashes.json`; patch apply-check passed against exact baseline.

`EvidenceSampler.require_recorded_exits` now follows the independently accepted main sampler rule: one default5s monotonic bound, sleeps at most50ms, exact PID+creation checks every poll, zombies remain pending, disappeared identities count as exited, PID reuse is distinguished and unreadable identities refuse immediately. Invalid/NaN/boolean/out-of-range waits refuse. An empty identity set is not presented as exit proof. No process is signalled or excluded by name.

The existing shutdown path still joins the sampler and reaps the server before checking identities, then probes the actual existing native flock only after settlement. Success records elapsed/maximum wait and empty remaining identities. Any cleanup/refusal now appends `server-cleanup-unconfirmed` with server sequence, exception type and exact remaining/unknown identities plus elapsed/maximum wait. The sampler reference is retained and `server_settled` remains false; fault-byte restoration and later restart remain blocked. Only successful identity and lock checks clear the sampler and mark the server settled.

No broad cleanup or scenario changes were introduced. The evidence still does not establish unobserved short-lived processes or Python watchdog joins, and no old round is relabelled.

Actual verification:

- Four focused RED failures observed: natural delayed exit, persistent live-child timeout, unreadable identity details and missing cleanup journal details (`red.log`).
- Final focused suite: **36 passed in0.46s** (`final-tests.log`).
- Additional coverage verifies bound validation, PID reuse and empty-sample refusal. The genuine delayed harmless child exits naturally and is reaped by its test owner; the persistent child remains alive at the0.1s timeout and is terminated/reaped only by test cleanup. Temporary files/threads are settled; no native/global lock probe is called by this delta's new tests.

```sh
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
/private/tmp/gpt2-fault-settlement-wait/tree/examples/standard_tools/tests/test_gpt2_product_acceptance_faults.py -q -n 0
```

Independent review is required before later real fault stages. Root's immediate native retry does not depend on this fault-only package; the main bounded-wait patch was separately reviewed. All original fault-runner limitations and explicit memory-branch-only scope remain unchanged.
