# Saved catalogue tokeniser comparison · lab-g3c.8 A

This 14-file product slice on current main `4c5b5a5` has `/private/tmp/modellab-tokeniser-compare.patch` SHA-256 `2092e96b361d1d4f5458a0d5531e03e5fcb1c575d0a7863187c00a01bab47316`. `/private/tmp/modellab-tokeniser-compare-owned.txt` and `/private/tmp/modellab-tokeniser-compare-hashes.txt` accompany it.

## Learner workflow

Open **Compare saved tokenisers** from Tokenisers or a ready saved entry. A ready detail supplies only a catalogue ID as the initial A choice. Choose fitted Character or Byte-pair entries, submit one string and compare the actual cuts, IDs and decoded text. The result labels both encoding sides as saved catalogue tokenisers. Their current catalogue links deliberately read the available files independently. The compared file fingerprints remain available in disclosures. The page also links the terminal procedure.

The text area reports Unicode code points and UTF-8 bytes and keeps pasted text intact when it exceeds the comparison limit. The limit of 120 code points and 480 bytes concerns this paired interactive output. It does not describe a model's context or a tokeniser's fitting capacity. Empty input is a valid, explicit comparison with no per-token ratio. With nonempty input, the view uses the common counts and the actual token list length for both ratios. Pieces expose half-open zero-based byte spans. A Character unknown shows the submitted bytes, actual unknown ID and decoded replacement. A partial BPE token shows its actual bytes. The BPE's decoded whole combines its saved bytes first. Unknown pieces and exact decoded text are visible independently.

One completed response supplies both cards. Editing text or changing a selection immediately clears them and aborts pending browser work. A late result is ignored. Repeat comparison checks the previously observed file hashes for the same selections. A changed file prompts an explicit reload of both entries. Submitted text stays in the active form and request body, with no persisted query key or address data. Existing access and catalogue privacy behaviour applies. A private-linked catalogue entry can be compared without loading its linked writing or supplying new model consent.

## API and replay

`POST /api/tokenisers/compare` accepts strict JSON:

```json
{
  "text": " abab \té🙂\n� ",
  "a": {"id": "1e03dee8b830"},
  "b": {"id": "41b09eb426fd"}
}
```

These two IDs identify the captured disposable fixture. For a working lab, use its own ready catalogue IDs. The same response can pin each subsequent read by adding the arm's `revision` as `expected_revision` in that arm. Curl users can send the JSON file with:

```sh
curl --silent --show-error --fail-with-body \
  --header 'Content-Type: application/json' \
  --data-binary @compare.json \
  http://127.0.0.1:8321/api/tokenisers/compare
```

The API bounds the raw body at 4,096 bytes and replies with no-store for expected responses and refusals. One comparison runs at a time. The shared bounded catalogue-file reader admits 64 KiB metadata and 1 MiB rules before decoding and verifies status, type and vocabulary. The native validator bounds the vocabulary at 8,192 entries, an individual piece at 256 bytes and total BPE expansion at 1 MiB. At most 480 pieces per arm are possible within this input bound, and its JSON reply has a 256 KiB defensive cap.

Both files are captured before either encode. After both native encodings, the server rechecks each file's metadata and bytes and reopens both current names for a final descriptor check. A stale pin, removal or observed replacement returns one structured error. The checked N-gram caller shares the bounded-file routine and keeps its existing eligibility check before reading tokeniser rules. The ordinary catalogue paths keep their existing behaviour. The comparison performs no fitting, corpus or prepared ID reads.

## Verification

| Gate | Result |
| --- | --- |
| Server comparison, Character/BPE lesson and origin, N-gram service/evaluation and docs checks | 142 passed |
| Web Tokenisers directory | 53 passed across seven files |
| Web typecheck | Passed |
| Production build and two disposable Chromium flows | 2 passed in 14.8 s |
| Patch reverse check and diff whitespace check | Passed |

```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q -n 0 \
  server/tests/test_tokeniser_compare.py server/tests/test_tokeniser_origin_revision.py \
  server/tests/test_tokeniser_lesson.py server/tests/test_ngram_service.py \
  server/tests/test_ngram_evaluation.py server/tests/test_docs.py
pnpm --dir web test src/features/tokenisers
pnpm --dir web typecheck
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test \
  saved-tokeniser-compare.spec.ts saved-tokeniser-origin.spec.ts \
  --output=/private/tmp/modellab-tokeniser-compare-final-playwright
git apply --reverse --check /private/tmp/modellab-tokeniser-compare.patch
git diff --check
```

The server tests cover both sides with wrong expected hashes, same-size and restored-mtime modifications, same-content replacements, loss of ready status and removal. A forced A replacement during the final rehash of B originally returned a pair. The added descriptor recheck makes that test reject the whole pair. Independent rule reads check precise offsets, BPE fragments, Character replacement, Unicode and whitespace. The exact 480-byte edge returns 120 Character pieces and 480 BPE byte pieces with no truncation. Invalid Unicode and over-budget body/text are refused before the saved files are needed. The ordinary encode endpoint and N-gram fixture verify backward compatibility.

The initial Chromium run reached the empty result but its count assertion also matched hidden help prose. The final browser test scopes the exact ratio label and passed. The final dedicated fixture made real private-linked Character and Byte-pair tokenisers through the normal fitting API and compared the exact encodings against a fresh process opening their saved files. It checks no automatic comparison or corpus reads, no unexpected traffic, no console warnings or errors, keyboard selection, both independently labelled detail links and expiry of results on edits and at the limits. The existing saved-origin browser test also passed.

## Actual authored result

The accepted input used 12 Unicode code points and 18 UTF-8 bytes. Character produced 12 pieces, with unknown positions 6 and 8 and 1.50 bytes per token. Byte-pair produced 14 pieces and no unknowns, with 1.29 bytes per token. The emoji's submitted bytes were `f0 9f 99 82` at `/private/tmp/modellab-tokeniser-compare-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/saved-tokeniser-pair-proof.json`
- `/private/tmp/modellab-tokeniser-compare-screenshots-sha256.txt`
- `/private/tmp/modellab-tokeniser-compare-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-1440-light.png`
- `/private/tmp/modellab-tokeniser-compare-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-1440-dark.png`
- `/private/tmp/modellab-tokeniser-compare-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-390-light.png`
- `/private/tmp/modellab-tokeniser-compare-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-390-dark.png`
- `/private/tmp/modellab-tokeniser-compare-server-final.log`
- `/private/tmp/modellab-tokeniser-compare-web-green.log`
- `/private/tmp/modellab-tokeniser-compare-types.log`
- `/private/tmp/modellab-tokeniser-compare-final-browser.log`

Scope is current saved catalogue comparison in Chromium. The paired API was exercised over real local HTTP by the browser; the equivalent curl example above is for the manual guide and was not separately executed. Frozen run vocabulary and exact training/validation occurrence counts remain in the separately reviewed B increment. Independent review, full combined gates and any guide/release changes follow root ownership.

## Root guide for independent review

The product route links root-owned `/Users/tylerallen/Documents/projects/outpost-model-/docs/compare-tokenisers.md`, with guide-catalogue/source-loader changes owned by root. Review those together with this implementation and keep the separately staged captured debugger material outside an A-only release. The final link addition passed the full focused web directory, typecheck and 21 documentation checks. The existing Chromium captures show the exact unchanged result cards. Root will execute the guide program verbatim against a frozen authored release.

## Independent review correction round 1 of 5

The corrections address all findings in `/private/tmp/modellab-tokeniser-compare-review.md`.

- Partial UTF-8 now has a **Text preview** label, with exact hex beside it. The compare explanation and shared TokenStrip announcement describe a piece starting or ending inside a code point. The shared strip still distinguishes a generated unknown and an ordinary literal replacement character. Its existing lesson and saved-origin browser expectations were updated for the new accessible name.
- Independently fitted one-merge Byte-pair files verify a mixed piece across an input boundary. The native run encodes `aê` as IDs [256, 170]. ID 256 has all of `a` and the first byte of `ê`, an exact `61 c3` span [0, 2), and a text preview of `a�`. Re-encoding the cropped `ê` with the same fitted revision yields [195, 170]. Both combined decodes match their inputs.
- The guide distinguishes the two files' sequential checks within one observation from fitted-byte pins between requests. The server test confirms that an identical-byte replacement between calls matches the original pins, while a changed fitted file fails the same pins. The guide also identifies the separate frozen GPT vocabulary and its fingerprint.
- The bounded comparison JSON parser rejects duplicate object keys, including nested arm fields, using a small object-pairs hook before strict schema validation. Tests reproduced last-value-wins for three cases and now see one no-store validation refusal.
- Chromium exercises keyboard selection on both arms at 390 px in both themes. The capture of B shows the selected hex and preview in the viewport. A dedicated boundary capture shows the mixed `a�` piece. Keyboard focus and selection are asserted before capture; the pictures show the selected readout without its temporary focus tooltip.
- The README link names the separate terminal practice procedure. Its correction patch contains that one comparison line and excludes the debugger section. The guide uses explicit folder and network checks before fitting, names the alternate port argument and explains that rerunning replaces the practice result file. An optimised-Python harness verified that network mode or missing/wrong folder metadata exits before a simulated fitting write. The new positive-path guide proof remains root's verbatim run.

| Fresh correction gate | Result |
| --- | --- |
| Focused server and documentation | 147 passed in 19.49 s |
| TokenStrip and Tokenisers web tests | 74 passed across eight files |
| Web typecheck | Passed |
| Chromium comparison, saved origin and tokeniser lesson | 7 passed in 19.5 s |
| Fix-only forward check against before snapshot, fix-only and combined reverse checks, and diff whitespace | Passed |

```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q -n 0 \
  server/tests/test_tokeniser_compare.py server/tests/test_tokeniser_origin_revision.py \
  server/tests/test_tokeniser_lesson.py server/tests/test_ngram_service.py \
  server/tests/test_ngram_evaluation.py server/tests/test_docs.py
pnpm --dir web test src/components/TokenStrip.test.tsx src/features/tokenisers
pnpm --dir web typecheck
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test \
  saved-tokeniser-compare.spec.ts saved-tokeniser-origin.spec.ts tokeniser-lesson.spec.ts \
  --output=/private/tmp/modellab-tokeniser-compare-fix1-final-playwright
git apply --reverse --check /private/tmp/modellab-tokeniser-compare-fix1.patch
git apply --reverse --check /private/tmp/modellab-tokeniser-compare-fix1-combined-product.patch
git diff --check
```

The original patch and hashes are preserved. The 11-path `/private/tmp/modellab-tokeniser-compare-fix1.patch` has SHA-256 `c715acdeaf4857b7ef07986fd8ebf8bcb443548b5d6e8f5cafce4c0286e9da98`. The 18-path `/private/tmp/modellab-tokeniser-compare-fix1-combined-product.patch` has SHA-256 `c5d4a69051246fb082eaef3a229942e4ec69721dc5c765d2d2af7d5d0d59c006`. The `/private/tmp/modellab-tokeniser-compare-fix1-base` has a separate `/private/tmp/modellab-tokeniser-compare-fix1-before-hashes.txt`. The current `/private/tmp/modellab-tokeniser-compare-fix1-final-hashes.txt` and `/private/tmp/modellab-tokeniser-compare-fix1-readme-section-sha256.txt` establish the shared-worktree scope. The combined product patch excludes the root guide sources and README.

- `/private/tmp/modellab-tokeniser-compare-fix1-owned.txt` and `/private/tmp/modellab-tokeniser-compare-fix1-product-paths.txt`
- `/private/tmp/modellab-tokeniser-compare-fix1-server.log`, `/private/tmp/modellab-tokeniser-compare-fix1-web.log`, `/private/tmp/modellab-tokeniser-compare-fix1-types.log`, and `/private/tmp/modellab-tokeniser-compare-fix1-final-browser.log`
- `/private/tmp/modellab-tokeniser-compare-fix1-server-red.log`, `/private/tmp/modellab-tokeniser-compare-fix1-web-red.log`, `/private/tmp/modellab-tokeniser-compare-fix1-strip-red.log`, and `/private/tmp/modellab-tokeniser-compare-fix1-guide-guards.log`
- `/private/tmp/modellab-tokeniser-compare-fix1-screenshots-sha256.txt`
- `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-1440-dark.png` and `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-1440-light.png`
- `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-390-b-dark.png`, `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/compare-saved-tokenisers-390-b-light.png`, and `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-in-eabd2--with-the-same-fitted-rules-chromium/compare-saved-tokenisers-boundary-390.png`
- `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-co-70d49--two-fitted-catalogue-files-chromium/saved-tokeniser-pair-proof.json` and `/private/tmp/modellab-tokeniser-compare-fix1-final-playwright/saved-tokeniser-compare-in-eabd2--with-the-same-fitted-rules-chromium/saved-tokeniser-boundary-proof.json`
