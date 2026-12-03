# Round 7 independent partial audit

Overall acceptance remains FAILED at standard comparison. Read-only auditing performed; no models, servers, signals or workspace changes.

Workspace: `/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-xyjc8t4v`. Frozen before/after receipts agree at source `551850ad7299d843e5d464f3375511a57d3d851ed31f7bd28e718cf39caea699` (root subsequently changed the numerical implementation deliberately).

Independent raw constructor auditor validates 14 operations and all 25 registered owners as child_exited, with zero registered-without-launch outcomes. It checks raw claim/binding/terminal digests, identities, generation coverage, source/request/run lineage and supervisor linkage. Failed comparison `9cc306e7-ae64-4223-bba1-2d9be377c988` has one owner, child `gpt2-worker-70ead616876f4ac7a92cb70054141819`, confirmed exit 1. Its actual stderr traceback ends in comparison.probability_bytes: Invalid bounded probability vector. The vector was not retained; attributing this particular failure to FP32 normalisation roundoff is inference.

The product's read-only assert_jobs_settled agrees. All three recorded server exits are 0; each custody receipt records sampled identities exited, no remaining/unknown identities and successful nonblocking native flock acquisition. A separate read-only process check found all 37 distinct recorded identities gone. Recorded watchdog/lock-release claims do not establish independently observed historical Python thread joins; sampler evidence does not cover unseen short-lived processes.

Raw numerical audit: development `32edba138bf4` versus resumed `a3b440aac6d7`, and standard `d57c1a462c51` versus resumed `1fb59ce5249e`, each finished goal 3 with all four committed checkpoints. All adapter/optimizer tensor hashes and normalised metadata agree pairwise at steps 0–3 (only run/lineage identity normalised). Step 0 has zero B and empty optimiser. First AdamW update reconstructed from saved moments: 128 development scalars, max absolute error 1.4953315252697053e-08; 147456 standard scalars, max absolute error 2.1573156108734004e-09, within rtol 1e-5/atol 2e-7. This is not independent backpropagation or measured-gradient reconstruction.

Original before/after inventories, current authored originals, workspace source copies and both runs' owned base files agree byte-for-byte for both fixture sizes. Random authored fixture quality is not evidence of pretrained model quality. No successful standard comparison or goal-40 acceptance is claimed.

Evidence: `/private/tmp/gpt2-round7-constructor-audit.json`, `/private/tmp/gpt2-round7-process-readonly-audit.json`, `/private/tmp/gpt2-round7-partial-numerical-audit.json`. Independent helpers perform bounded metadata/raw-array/hash reads and do not import model code.
