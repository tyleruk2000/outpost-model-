# Contract amendment review fix 1 of 5

Candidate for same-reviewer scoped re-review. Root has not been edited. Original round0 source/fixtures, full/incremental patches, hashes, schemas/examples, report and final test log are preserved under `round0/`.

Addressed all three required findings from `independent-review.md`:

1. Live `verify_admission` now requires `isinstance(record, DeviceAdmission)` before comparing current IDs. A historical `DeviceCheck` with exactly matching completed IDs is refused. Tests retain acceptance of a real live record and independent session/profile staleness failures. Root explicitly authorised this narrow verifier-source preservation exception; DeviceAdmission field/schema source and Preparation source are unchanged. This does not replace the caller's responsibility to verify a real owned model-open before creating live admission.
2. `Setup` rejects a ready device unless tools are ready and assets are ready with the same asset revision as that checked device. Missing, candidate and invalid assets all refuse readiness; unavailable tools refuse it independently. Valid mixed ready CPU/unavailable MPS remains legal. All-unavailable default remains legal. External cache validity still belongs to the registry.
3. Native inventory validates payload-relative alias extents against the measured BF16 element payload, not the nine-file asset size. Unique live elements must contain the tied weight plus at least one element for every other unique tensor; stored counts must contain both aliases; their total stored extents must fit the measured payload, and each range end must be within it. Existing byte-length/equation/non-overlap validators remain. Both review counterexamples now fail. Real native open mapping remains unchanged.

TDD evidence: `fix1-red.log` records **7 failed, 84 passed** against preserved round0; all seven are the required new findings. `fix1-green.log` records **117 passed** for focused contract + asset suites. No full gates or native process/model runs. The same existing server interpreter and private PYTHONPATH were used:

```
PYTHONPATH=/private/tmp/modellab-qwen-admission-contract/tree/server \
  /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
  /private/tmp/modellab-qwen-admission-contract/tree/server/tests/test_chat_tuning_contract.py \
  /private/tmp/modellab-qwen-admission-contract/tree/server/tests/test_chat_tuning_assets.py -q
```

Regenerated/frozen deliverables:

- `admission-contract-full.patch`: complete amendment relative to 7f8dc3f. Apply check passed against current root (now includes independently accepted worker changes).
- `admission-contract-incremental.patch`: only fix1 relative to preserved round0 tree. Apply check passed in that tree.
- `deliverable-hashes.json`: base-to-final owned-file pre/post hashes and final artifact digests.
- `fix1-incremental-hashes.json`: round0-to-fix1 pre/post hashes, including unchanged fixtures.
- `contract-schemas.json`, `contract-examples.json`: regenerated; no field additions or wire-name changes in fix1. Validator semantics tighten only as above.
- `preserved-contract-sections.json`: unchanged Preparation and actual DeviceAdmission class source hashes. verify_admission intentionally excluded after the authorised correction.

The preservation regressions continue passing: actual preparation canonical revision `4f266e8c698c47871093b8ca2abd8f95b00e543f94aa7a7756aa0c235baf56e8`; illustrative preparation byte SHA-256 unchanged. Fixtures are byte-identical to round0. Native checkpoint manifest source was never edited.

`report.md` remains the original candidate report for history; this file supersedes its verifier-preservation statement, test count and incremental-patch relationship. Remaining migration notes are unchanged. Independent scoped re-review is required before integration.
