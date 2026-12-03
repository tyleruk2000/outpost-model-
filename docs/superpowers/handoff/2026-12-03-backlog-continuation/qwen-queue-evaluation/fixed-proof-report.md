# Final fixed-source CPU API proof

Frozen accepted hook patch: fd156f7030130426683c42ce9e58ff4a0b2e1b8d8b9049ad7dee2d33dd48e2c2. No deliverable source changed during proof. fixed-proof-source-hashes.json verifies 36 source/lock/harness hashes, including all deliverables and every entry in the training, device and evaluator source locks. The independently accepted custody amendment is included unchanged.

Production API sequence: local asset admission, passive setup, explicit CPU device check, passive ready setup, service-owned tokeniser-only Prepare, Start, await terminal status, GET saved RunEvidence and comparison. Only the approved existing local model bundle was used; no downloads, owner data, owner port or root app was touched.

Run: 09bedad8a982. Data: /private/tmp/modellab-qwen-queue-evaluation/api-data-fix1. Ordinary status finished, no error. Saved steps: 0, 1, 4, 8, 12. Aggregate comparison complete; comparison response available. Receipt revision: 3311078f0204015b4a37ab561dcc5d868fe29f0b38ee32e143742639334d2c12. Checkpoint revision: 9bb75fb936dd7e5b56dbcefc310cbb2b72b2e3e5f461c66bd3c61d42e7973f14.

The harness observed a closed training child with actual return code 0 before allocating base, then both closed training/base children with actual return code 0 before allocating tuned; active shared run ID stayed 09bedad8a982. Durable base, tuned, measured and published events each emitted run.status while ordinary status remained running. The ordinary finished status was observed only after the hook returned. Service busy was false after all cleanup. Five retained native supervisor receipts confirm exit0 and child reap:

| Job | Return code | Exit confirmed |
| --- | --- | --- |
| base-jkie0u10 | 0 | True |
| probe-kwe63s3k | 0 | True |
| tuned-sdft8u1w | 0 | True |
| worker-wgeudlmh | 0 | True |
| worker-ypjvn011 | 0 | True |

The five jobs are device probe, tokeniser preparation, training, fresh base and fresh tuned. No native job remains running and the heavy lane was released. The fixed service cleanup requires actual process/slot/watchdog settlement; its focused exceptional-boundary tests remain recorded in fix1-focused.log (247 passed).

## Browser and guide handoff

Use retained data root /private/tmp/modellab-qwen-queue-evaluation/api-data-fix1 with the integrated production app; selected run is 09bedad8a982. The existing run can be read without preparation or training. Dedicated GET endpoints are /api/chat-tuning/runs/09bedad8a982 and /api/chat-tuning/runs/09bedad8a982/comparison. api_proof_fix1.py is the exact isolated TestClient harness; it does not open a listening port. Root remains responsible for its separately reviewed app/reset wiring and any actual browser server lifecycle.

The root guide's wait-until-finished then read evidence/comparison sequence matches the verified hook ordering. This proof is CPU only. Do not relabel the accepted partial MPS comparison as complete. Task3 Stop/Continue numerical parity remains in its original accepted package, not remeasured by this hook proof.

Round0 source and proof remain distinct in round0/ and api-data; they are not relabelled as final-source evidence. fixed-proof-artifact-hashes.json binds the final harness, JSON/log, source manifest, full patch, focused results, all five checkpoint files, complete comparison and state files, and all five supervisor receipts. Artifact-manifest SHA256: 376363c183ab68f57d095139405cad5e60c4d2251653a28e67ec0784b6c8bdd6.

Final independent proof inspection remains with the existing reviewer. No full suite, deployment or completion beyond this candidate's authorised scope is claimed.
