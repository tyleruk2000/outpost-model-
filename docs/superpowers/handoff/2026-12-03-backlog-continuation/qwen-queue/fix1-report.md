# Task 3 fix round 1 — malformed checkpoint containers

Addresses the single P2 in `independent-review.md`. Candidate correction is ready for the same reviewer's scoped rereview; no acceptance/completion claim is made.

Only `server/modellab/tuning/chat_saved.py` and `server/tests/test_chat_tuning_runs.py` changed from round zero. Before mapping operations, the reader now explicitly requires object containers for the header, metadata, manifest, identity, named shapes and tensor records. Manifest encoding must be a string; named dimensions and tensor extents must be appropriately shaped arrays. Invalid structures raise the existing ValueError boundary and therefore the existing `chat_checkpoint_changed` LabError (409), rather than escaping as AttributeError. Existing size, digest, source, identity, tensor inventory/extent and complete-file authority checks remain in place.

TDD evidence: 21 malformed-container variants exercise actual HTTP catalogue GET, exact-step GET and Continue POST against a complete checkpoint with no checkpoint event, reproducing rename-before-event recovery. Root null/list/scalar headers, nested metadata/manifest containers, named-shape containers and tensor records are covered. Before the correction, six variants failed because HTTP 500 escaped; 15 already refused correctly (`fix1-red.log`). Afterward, all 21 variants receive structured 409 on all three entry points. They assert unchanged checkpoint bytes, unchanged metrics, unchanged stopped status and no active training worker. The entire candidate file passes **62 tests in 2.14 s** (`fix1-green.log`).

The existing named Task 3 regression command passes **154 tests, 1 optional skip in 20.07 s** (`fix1-focused.log`). Read-only checks also reopened all ten retained actual CPU/MPS step 0/1/4/8/12 files and verified the original recorded digests and byte counts (`fix1-native-saved-reads.json`). No native process, numerical calculation, download, package change, full repository gate, root edit or owner-data access occurred.

Original package is preserved byte-for-byte under `round0/`, including its ten source snapshots, patch, report, file/evidence hashes and gate log. The original top-level `queue.patch` and original manifests/report remain unchanged. Use the explicitly named fix-one artifacts for this rereview:

- Original patch: `c93104a57089f18b7a58d605bae57c6d90739348d03a58a31f0c0b00a7d43fdb`.
- Incremental patch `fix1-incremental.patch`: `345780007d7e312bccdafd89cffe6f798c23cadbaadf3493e59c4c1720ef2a2e`.
- Full patch `fix1-full.patch` against `b3b2a91`: `e2a0784a997fcce384e8b3674192cea8fe69b326dd93860707662be323519ec7`.
- `fix1-deliverable-hashes.json` contains full before/after hashes plus the two original-candidate-to-fixed pairs.
- `fix1-evidence-hashes.json` binds the new report, patches, manifest and verification outputs.

Both incremental and full patches are applied in separate disposable checks and their resulting ten file hashes compared with the fixed candidate. All other review boundaries, root lifecycle seams and retained numerical evidence are unchanged.
