# Canonical dataset cleaning fingerprint correction

Frozen private candidate `/private/tmp/gpt2-cleaning-fix`; baseline `/private/tmp/gpt2-cleaning-baseline`. Patch SHA256 **be9059c1c222467c4a4ec2c38cea7ea88209674f4d21d909c864942f79a0ff75**. Exact files and before/after hashes adjacent. Three files only: sole production change gpt2_preparation.py, its tests, and one source-manifest hash. Readonly root apply-check passed. No root edits, proof-workspace writes, model or native product jobs.

## Root cause and correction

Real DatasetInfo.cleaning is Cleaner.funnel(): `{steps,passages_in,passages_out}`; nonempty steps include labels, statistics and examples. The dataset builder calls records.describe with Cleaner.recorded(), the ordered list `[{name,options}]`, to compute its fingerprint. Passing either the full funnel or unprojected funnel.steps to records.fingerprint is wrong. Existing GPT2 fixture used cleaning=[] and hid that difference.

`_metadata` now validates the current canonical funnel and projects only ordered name/options for the fingerprint, matching the builder and datasets/provenance.py pattern. CleaningStep.model_validate and options() reuse the existing canonical request/option semantics; exact JSON comparison refuses aliases/coercions or missing/defaulted/extra options masquerading as recorded canonical options. Duplicate or unknown steps, malformed funnel/step fields, boolean/negative counts, inconsistent passage chain/drop counts, malformed bounded examples and changed labels refuse boundedly before document reading. The full funnel remains unchanged in the DocumentReceipt payload and its metadata recheck; statistics are not incorrectly added to the builder's fingerprint definition.

No dataset builder, cleaning algorithm, split, document reconstruction, native preparation or model recipe changes. Current-format canonical datasets are admitted; malformed/list/None cleaning evidence is not converted into an assumed empty history. Synthetic Parquet fixture now carries the actual empty-funnel shape, and its assertion preserves full funnel provenance.

## TDD and validation

Two regressions call the real `store.create_dataset` → builder/read_files → records.describe path with authored small text: no cleaning, and nonempty whitespace+min_length cleaning. Both reproduced the actual fingerprint refusal RED before production modification. Both now reconstruct complete documents and preserve their actual funnel. Only the bounded Parquet reader seam runs inline in these tests; builder/cleaner/fingerprint generation is real, with no mocked metadata fingerprint.

Additional checks cover malformed containers/counts, changed name/options, boolean option alias, malformed step, duplicate step, malformed statistics, and post-capture cleaning metadata mutation. Rejection occurs before a document reader is called for invalid initial evidence. Existing Unicode, source privacy, file custody and saved-preparation rechecks remain.

Final exact source focused join: **171 passed in15.16s**, unhandled thread warnings treated as errors. Includes preparation, prepare jobs, training, harmless segment custody, comparison, job dispatch and canonical cleaning tests. Prior intermediate joins143 passed and77 passed are retained in logs; no additional broad gate is claimed. Full server and fresh native/API proof remain root-owned.

Command from candidate:

```sh
PYTHONPATH=server:server/tests /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_preparation.py server/tests/test_gpt2_prepare_jobs.py server/tests/test_gpt2_training.py server/tests/test_gpt2_segments.py server/tests/test_gpt2_comparison.py server/tests/test_gpt2_jobs.py server/tests/test_cleaning.py -q -o addopts='' -p no:cacheprovider -W error::pytest.PytestUnhandledThreadExceptionWarning
```

## Source identity and proof limits

The38-member inventory is unchanged from accepted O_SEARCH source5429ab…; only gpt2_preparation.py is rehashed. Actual `checked_sources()` verified canonical revision **74639af3dfab0cdcd41a58f2025ee68ed0a869f853bf0ae9db2725a6520d6e18**. This changes product identity and requires fresh actual proof after independent review. Earlier round1 prepare failure remains preserved as failure evidence. No actual proof source, model bytes or approval identity was rewritten to turn that failure into success.
