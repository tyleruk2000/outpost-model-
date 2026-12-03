# Independent lightweight Qwen device-probe review

**Verdict: accepted for component integration.** The six-file candidate implements the separate historical queue-eligibility check without turning it into live model admission. No actionable correctness or security finding arose within this scope. Task 3 routing, registry ownership/invalidation, reset/shutdown and live-worker admission remain required.

## Candidate and verification

Reviewed patch SHA-256 `4f7d547dd3c7684d335c100d18f11f031e36352ee174be0f635cc9d80d9579bf`, all six new files, the amended DeviceCheck contract at root `b3b2a91`, the helper's borrowed supervisor and the numerical history provenance. Root files were not edited. No downloads, heavy model jobs, full suites or new native probe launches were performed.

- Independently verified all **7 deliverable hash entries** and **16 evidence hash entries**. Full patch apply-check passes.
- Ran **14 new focused tests: 14 passed**. Because the private copy of the contract predates three unrelated strengthened validators now in `b3b2a91`, explicitly injected the current root contract into the private test process and reran: **14 passed**, with both real DeviceCheck records and observations validating against the current contract. The DeviceCheck shape itself is unchanged between those copies.
- Independently reloaded the original accepted fix1 CPU/MPS checkpoint files. Both file digests and independently computed canonical tensor digests match the compact history for steps 8/12, including all **449 CPU / 450 MPS tensors** in uninterrupted and restored arms. Subsequent loss equality, both historical supervisor digests per device, origin evidence hashes and the archived independent-review digest match.
- Independently verified both actual lightweight completed proofs: canonical proof digest equals evidence_revision, supervisor file hash and actual profile hash match, exit is confirmed zero with no stored failure, observed arithmetic is 4.0 on the requested FP32 device, work flags remain false, and numerical/helper source identities bind to the declared files.
- Ran the actual passive dependency fingerprint twice on the approved disposable asset receipt with subprocess creation replaced by a rejecting stub. It produced identical nine-field bindings without importing torch or transformers or spawning a process. Source inspection confirms asset recheck opens checked descriptors without reading tensor payloads. The two calls took approximately 2.55 seconds combined on this machine; this is an observation, not a latency guarantee.

## Spec and code assessment

### What is sound

The helper and server wrapper have a separate source lock that also pins the borrowed lifetime supervisor/protocol and fixed numerical history. The accepted numerical worker lock and source identity `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3` remain intact. The numerical history is digest-pinned in code, checks current numerical source/runtime/recipe/asset/platform/policy bindings and has durable repository provenance; runtime verification does not need the temporary pilot directories.

The helper performs fixed tiny native arithmetic only. It checks actual tensor dtype/device, synchronises MPS, transfers only the result scalar, and refuses unavailable devices or fallback. Its read profile includes the fixed helper, policy, interpreter/environment and owned job; it does not grant model-asset directory access. It does not import the numerical worker or open model weights. Actual refusal probes cover network, outside read and outside write under the generated profile.

The subclass starts the accepted lifetime watchdog and applies its own 600-second verification deadline through the overridden immediate cancellation check. Idle deadline, cancellation and parent-pressure tests use real disposable children and confirm reaping. The reused supervisor is pinned byte-for-byte, so the prior independently accepted ownership, idle RSS enforcement, lock coordination and failed-close handling apply to the actual reused source. No heavy-model slot is claimed by this tiny operation.

MPS allocation sampling remains inside the owning child until close, with O(1) retained state and an explicit threshold refusal. RSS and native allocation are separate sampled observations, not summed or described as instantaneous quotas. The completed result requires confirmed zero exit, a stopped watchdog, nonempty RSS history, no stored failure and matching source/profile identities.

Dependency checks run before the probe and again after teardown. The passive fingerprint covers checked asset identities, numerical and helper source, fixed history, runtime recipe metadata, platform and the stat identity of the pinned installed distributions' recorded files. It is correctly described as an installation-change fingerprint, not cryptographic authentication of every dependency binary. No passive path calls the probe. The final DeviceCheck clearly marks queue-eligibility-only, carries app-instance and completed-session identities, and advertises neither training performed nor inference support.

### Issues

- Critical: none found.
- Important: none found.
- Minor: none requiring a code change in this component.

## Integration guidance and declined-to-judge items

- **Task 3 registry/action:** outside this patch. Authenticate these receipts and compare all dependency fields; invalidate on failed recheck, restart, reset/shutdown and source/asset/tool/platform changes. A DTO alone is not proof. Use a server-owned app identity and job root.
- **Live admission:** outside this patch. The helper's completed profile/session cannot authorise a later model process. Use the actual training worker's fresh profile/session, source/runtime checks and opened device/dtype for DeviceAdmission. The current root contract explicitly rejects passing a historical DeviceCheck to live admission verification.
- **Cancellation/publication/reset ownership:** Task 3 must recheck operation ownership/cancellation at its own registry publication barrier, provide a nonblocking cancellation callback and track the supplied probe job root for cleanup. A bounded helper file is not registry authority by itself.
- **Passive endpoint scheduling:** the actual fingerprint is passive but performs a substantial file-stat walk (about 1.27 seconds per call observed here). Task 3 should run that work away from the event loop and avoid needlessly repeating it within one request. Endpoint latency/concurrency was not judged because no route is included.
- **Broader installed environment authenticity:** the fingerprint deliberately covers the pinned distributions, interpreter/config and recorded source/binary identities, excluding disposable bytecode. It is not an adversarial integrity proof of the entire host or every transitive package. No stronger claim is accepted here.
- **Fresh native execution/full app gates:** existing real lightweight receipts were checked independently; no new native session was launched by this review. Full app lifecycle and browser tests remain the integration gate.
- **Inference, export, held-back quality, other platforms/hardware and live release:** outside scope and not implied by this acceptance.

**Assessment:** the exact candidate is suitable for Task 3 integration under the above retained ownership and live-admission requirements. Historical numerical proof and current lightweight evidence remain correctly separate.
