# Queue hook fix round 1

The sole P2 in independent-review.md is fixed without changing pinned numerical, evaluator, helper or custody sources. Service reap_native now uses the accepted chat_custody.unsettled predicate together with the existing early-constructor/no-job handling. Closed is insufficient: live process, retained inherited lock or live watchdog keeps the object strongly registered and the owning call blocked until actual settlement. Bounded service.close continues to refuse while any object remains registered. Original constructor exceptions propagate after cleanup.

RED: fix1-red.log demonstrates closed=True/live-watchdog lost custody on the reviewed code. GREEN: fix1-green.log and fix1-focused.log. Added deterministic constructor watchdog and returned-worker watchdog/process/lock tests; each observes busy, retained registration, blocked owner, bounded close refusal, and eventual release only after settlement. Existing actual harmless-child device/evaluator constructor cases pass and clean up all children. Two old structural fake process objects now expose poll() reflecting exit, so they model the actual predicate rather than using opaque object(). This is a fixture fidelity correction, not a production exception.

Final focused set: 247 passed. The full patch now has seven files because the accepted queue test fake needed the poll() correction. All other original review boundaries are unchanged.

Full hook.patch SHA256 fd156f7030130426683c42ce9e58ff4a0b2e1b8d8b9049ad7dee2d33dd48e2c2.
Incremental fix1-incremental.patch SHA256 7ce41db80ef50b4a4e572dd8cd274dac6e9993a49e3b2e29cd0460c665b7f863.
Before/after hashes: deliverable-hashes.json. Original package/source/harness/log/proof retained unchanged in round0/.

Round-zero native proof (original source only): run 4c7c9493da58, CPU full12, complete/available comparison, five actual jobs exit0 and confirmed reaped. api-data remains in place, with its original source association retained by round0/api-proof.json. The frozen original source proved training-before-evaluation reap, unchanged-running phase events base/tuned/measured/published, and ordinary finished only after durable comparison publication. This proof is not relabelled as fixed-source evidence.

Final fixed-source CPU proof awaits scoped fix rereview, as directed by root. No native job is currently running.
