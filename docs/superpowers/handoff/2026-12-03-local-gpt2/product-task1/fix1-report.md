# Product Task 1 — review fix 1

Resolved the single accepted P2 in `/private/tmp/gpt2-product-task1-review.md`: product structural header admission now requires strict UTF-8 text without a BOM and Unicode scalar strings throughout decoded JSON. Parsing text prevents Python's byte-level UTF-16/32 autodetection. Iterative string validation rejects escaped lone surrogates; valid paired escapes and raw non-ASCII metadata remain accepted. Existing duplicate-key, nonfinite JSON, type, tensor-shape and coverage checks are retained.

Only three files changed from the preserved original package: new product admission, its tests, and its rehashed structural source lock. All eight original candidate files remain preserved at `/private/tmp/gpt2-product-task1-package/files`; the original report, logs and patch were not overwritten. Full replacement files, incremental/full patches, before/after hashes, original independent review/reproducer and new RED/GREEN logs are in this fix package. Accepted proof helpers/train and root sources remain byte-identical, verified in `unchanged-proof-hashes.json`. No policy, DTO, generated TypeScript or activation change.

Patch identities:

- Full patch SHA256: `a4d5598420752e1fb1b7f446f4bd31e294a09b8d5cfe460862b5321a987b9271`
- Incremental patch SHA256: `a54d65a13a9a609afcf76694be0c80088b98c710dad72c3ca1c9f45e9aa1767c`

## TDD and checks

Ten parser regressions were added before implementation. Eight malformed cases establish refusal by the pinned safetensors loader on tiny containers: BOM, UTF-16LE/BE, UTF-32LE/BE, high/low escaped lone surrogates and a surrogate metadata key. Structural inspection then runs under tensor/model loading sentinels. Two positive cases establish pinned-loader and structural acceptance of raw UTF-8 and escaped non-ASCII metadata, including supplementary scalar pairs, with exact source-byte preservation.

RED: **6 failed, 4 passed, 48 deselected**. BOM, both UTF-32 cases and all three surrogate cases reproduced invalid acceptance; the existing code already refused these particular UTF-16 containers. GREEN: **109 optional tests passed** (58 product + 51 unchanged inputs/probe); **56 contract tests passed**; strict generated TypeScript compilation exited 0. Logs are included.

Commands from `/private/tmp/modellab-gpt2-product-task1`:

```sh
/Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest examples/standard_tools/tests/test_gpt2_product_admission.py -k 'header_encoding_and_scalar or valid_non_ascii_header' -q -p no:cacheprovider
MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3 /Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest examples/standard_tools/tests/test_gpt2_product_admission.py examples/standard_tools/tests/test_gpt2_tuning_inputs.py examples/standard_tools/tests/test_gpt2_tuning_probe.py -q -p no:cacheprovider
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_contracts.py -q -p no:cacheprovider
/Users/tylerallen/Documents/projects/outpost-model-/web/node_modules/.bin/tsc --strict --noEmit --skipLibCheck --target ES2023 --module ESNext --moduleResolution Bundler web/src/features/fineTuning/gpt2Types.ts
```

No full suite, download, heavy model allocation or training ran. Existing authored v3 checks remain header/dictionary and streaming hash inspection only. Tiny tests allocate only their pre-existing small fixture models and explicitly forbid model/tensor loading during the structural validation being tested.

## Unchanged boundaries

Scan access/consent/rechecks, trusted activation, guarded finite forward/load and actual worker execution source locking remain Task 2/later dependencies. Structural success remains unavailable pending preflight and approval. `standard124m` describes the frozen listed shape/config fields; additional inherited accepted numerical config settings are not silently constrained to library defaults. Their actual finite behaviour still requires later guarded preflight. No expanded compatibility/readiness label or product acceptance claim is made. Same-reviewer scoped re-review is requested before integration.
