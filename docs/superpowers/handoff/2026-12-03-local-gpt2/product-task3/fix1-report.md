# Task 3 fix1 — bounded parent JSON reads

Addresses the independent review's sole P2 at `/private/tmp/gpt2-product-task3-independent-review.md`.

The three descriptor-backed parent reads now use one `_read_bounded(stream, limit)` helper. It requests exactly `limit + 1` bytes and rejects excess before JSON decoding. Limits remain 4 MiB dataset metadata, 64 KiB passive marker and 128 MiB prepared evidence. Existing preceding size checks, descriptor identity checks, privacy/authority order and publication semantics are unchanged.

Three deterministic tests append whitespace after `CompletedFile.open()` has checked the actual descriptor but before reading. Each uses a disposable genuine dataset/preparation, bounds its growth (metadata and prepared cap reduced to fixture size; marker stays 64 KiB), observes the requested/read byte counts and fails if excess reaches JSON decoding. All three were RED against the reviewed implementation, then GREEN with the helper. The tests assert `limit + 1`, not merely eventual refusal.

Verification in `/private/tmp/gpt2-product-task3/tree`:

- RED: `red.log`, **3 failed**, proving all three paths.
- GREEN: `PYTHONPATH=server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_preparation.py server/tests/test_gpt2_contracts.py -q`, **90 passed in 3.37 s**; `green-parent.log`.
- Optional implementation and tests are byte-identical to the previously reviewed candidate (11 passing tokenizer-only tests). No optional rerun needed for this parent-only fix.
- All 13 original proof namespace files remain byte-identical to `768830d`. All eight files from the accepted Task 1 full patch match their committed `ee74d6e` versions.
- Read-only `git apply --check` of the full patch against current root passed. No root/shared edits, models, native jobs or owner-data access.

Artifacts:

- `incremental.patch` applies over the original Task 3 candidate; SHA256 `81b53085ccf20a86dc3f899138204b0916f6a34345da912be8d661c92cf9982b`.
- `full.patch` replaces the original Task 3 patch; SHA256 `4650b0b5941384650528b59d3ee39bc03c338d340487f6e85f49625f2736549c`.
- `hashes.json` records all four resulting files and both patches. `source-lock-additions.json` refreshes the proposed parent source hash; accepted source-lock files were not edited.
- `before/` retains the two pre-fix files for scoped comparison.

No new features. Original Task 3 integration seams and Task 4/6 limitations remain as documented in `/private/tmp/gpt2-product-task3/REPORT.md`. Awaiting scoped independent rereview.
