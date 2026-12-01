# Actual saved model tensors

Task `lab-g3c.4`. Independent review passed after correction 1; see microscope-tensors-review.md. Owned changes are an uncommitted slice of main on top of `e61b91b`. The patch covers 17 files and has SHA-256 `b4620ebaf44862fef31599fcafb979ad685f1b4f713a27734b01c2dce5dd3faa`.

- Exact patch (`/private/tmp/modellab-microscope-tensors.patch`)
- Owned paths (`/private/tmp/modellab-microscope-tensors-owned.txt`)
- SHA-256 of each owned file (`/private/tmp/modellab-microscope-tensors-hashes.txt`)
- Focused server regression log (`/private/tmp/modellab-microscope-tensors-server-gates.log`)
- Whole server suite log (`/private/tmp/modellab-microscope-tensors-full-server-approved.log`)
- Web verification log (`/private/tmp/modellab-microscope-tensors-full-web.log`)

## Learner workflow

Open **Saved tensors** in Model microscope and choose an actual saved GPT. The ordinary shared selection establishes the exact saved revision for each selected step. Opening tensors rechecks the primary revision and retrieves one safe manifest with its native parameter catalogue. Array search includes native names, tied aliases and roles. Select an array, choose zero-based offsets and use **Show values** or the row and column paging controls. The grid, its exact keyboard and pointer readout, and the table represent the same small rectangle. Blue and red represent sign and strength. Only zero uses the neutral diverging colour. A pair shares a signed scale derived from the extrema of both full tensors. The B − A scale refers to the displayed rectangle. The distributions use all finite elements of their respective selected tensors. The page counts any NaN or infinities separately.

A weight window includes shape, dtype, exact coordinates, scope, row-major order and each save's run ID, step, format and revision. The parameter box shows the element count and actual bytes. Tied input/output names share one catalogue entry and count once. Native GPT naming maps the supported roles. With the array selector, a full save can show validated AdamW first and second moments and the parameter's saved counter. Starting saves can have empty state. Snapshots contain just model weights and frozen model metadata. The JSON disclosure preserves the exact original response text, including seeds outside JavaScript's safe integer range, and identifies itself as safe saved metadata.

JSON, CSV and NPZ contain the selected window. The NPZ archive has native-rank float32 arrays `a` and optional `b`, an optional float64 `delta_b_minus_a` and a scalar Unicode `metadata` JSON record, all readable with `allow_pickle=False`. An undefined difference is JSON null, a blank CSV field and NaN in NPZ. JSON and CSV preserve explicit non-finite value names. The CSV has exact coordinates and separate source identity columns. The download starts with fresh revision/privacy checks before any attachment is returned. No external requests are involved.

## Server contract and bounds

All new routes are POST under `/api/model-tensors/`. Every source names `run_id`, `step`, `expected_revision` and explicit `confirm_private`. The catalogue accepts `primary` and returns `manifest`, `tensors` and `optimiser`. The window accepts `primary`, optional `comparison`, `name`, `row`, `column`, `rows`, `columns` and `array` (weight, first_moment or second_moment). Export accepts the same selection plus `format` (json, csv or npz). Weight comparisons observe both sources in one admission. Both permissions and revisions are rechecked before publication. They require the same GPT architecture, the same frozen tokeniser type and digest, and the same named parameter description. The server supports pair requests across independently confirmed runs. The shared workspace's comparison picker currently chooses a second save of the current run. Moments refer to one verified full save.

The inherited one-slot admission, 1,024-byte request, 96 MiB native file and 32 MiB unique FP32 model caps remain. Each source rectangle is capped at 1,024 cells before numerical computation. A pair can emit 1,024 A values, 1,024 B values and 1,024 differences. A matrix uses row and column offsets, a vector uses column as index with row 0 and one row, and a scalar uses a single cell. Statistics visit the entire contiguous verified CPU tensor in chunks of 65,536 elements. Two bounded passes accumulate float64 finite moments and 32 equal-width histogram bins. Centred chunk variances are pooled for the population standard deviation. Bins include the lower edge, and the final bin includes its upper edge. Constants get one bin at their value. An entirely non-finite tensor has empty bins and null finite statistics. A finite difference is B − A in binary64. The maximum-pair native fixture stayed below 90,000 bytes in the window JSON and below 400,000 bytes in CSV. The actual 8 by 8 browser pair NPZ used 5,216 bytes.

The loader extension reuses the reviewed metadata parser, republished checked ZIP, weights-only loader and CPU mapping. Its ordinary caller still receives only weights. Opt-in moment inspection retains only the three checked AdamW fields per mapped parameter. It derives ordered stored IDs from the actual optimiser factory and allocation-free GPT schema, checks group membership and supported controls, distinguishes scheduled group rates from the base learning rate, and validates shape, dtype and disjoint storage of each present moment and counter. It releases the raw optimiser envelope, RNG and metadata before the observation callback. Malformed usable envelopes report moment inspection unavailable while the verified weights remain readable. Native file structure validation still applies to missing or damaged full-save envelopes. Tensor collection and calculation methods expire when the callback closes. Optimiser mapping describes the native saved layout. Training continuation requires further validation of inputs and random state.

## Verification

| Gate | Result |
| --- | --- |
| Whole server suite from `server/` with explicit `PYTHONPATH` | 2,899 passed, 9 skipped in 290.63 s |
| Selected server regression from the current checkout with explicit `PYTHONPATH` | 190 passed, including 34 tensor cases and all 47 reviewed observation cases |
| `pnpm --dir web test` | 100 files, 1,266 passed |
| `pnpm --dir web typecheck` and `pnpm --dir web build` | Passed |
| Playwright Chromium, serial build | 3 passed in 13.1 s |
| `git apply --reverse --check` and `git diff --check` | Passed for the owned patch |

Both server commands used the installed virtual environment and explicit checkout source. Playwright used the existing test server and disposable data wrapper.

```sh
PYTHONPATH="$PWD/server" server/.venv/bin/python -m pytest -q -n 0 \
  server/tests/test_model_tensors.py server/tests/test_model_state.py \
  server/tests/test_training_lesson_inspection.py server/tests/test_chat_walkthrough.py \
  server/tests/test_input_evidence.py server/tests/test_storage_runs.py server/tests/test_data_locations.py
(cd server && PYTHONPATH="$PWD" .venv/bin/python -m pytest -q)
pnpm --dir web test
pnpm --dir web typecheck
pnpm --dir web build
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-tensors.spec.ts model-microscope.spec.ts \
  --output=/private/tmp/modellab-microscope-tensors-final-browser
```

The first server test failed at the absent catalogue endpoint. A malformed nested AdamW beta tuple reproduced a runtime exception before its type validation was added. A paint regression demonstrated small signed values formerly used the neutral colour and now use their corresponding hue. The browser showed a 732 px document upon opening a 390 px table because the details content inherited an implicit grid track. Restoring normal details flow kept the 705 px table inside its own keyboard-focusable scroll region. Initial restricted browser and whole-server commands hit localhost bind permissions. The successful local tests use temporary authored data with local permission. One combined command also ran the web build concurrently with the Playwright server's build and removed a still-referenced Explore CSS chunk. The final browser command uses one build.

Numerical tests independently load real authored native CPU saves. They cover full steps 0 and 24, a real snapshot on the untied build with all six optional components off, rank-one constants, mixed and entirely non-finite values, exact paired deltas and full population statistics, dimension and request bounds, same-shape cross-run vocabulary mismatch, independently authorised sources, replacement of A while B is being read, verification-pinned exports in three formats, safe AdamW grouping and moments, unknown/partial state, observation expiry, CPU-only loading and preservation of training RNG.

The tensor browser fixture is a private authored estuary notebook, one layer, two heads, width 32, context 16, batch 2, dropout 0.2, seed 71 and real saves at 0, 2 and 3. It opens with private consent withheld, enters Saved tensors with the keyboard, confirms access, reads a pinned pair and rereads its downloaded archive independently. It reads the exact second cell by arrow key as `0.019453788176178932`. The first A and B values are `-0.001188462832942605` and `-0.004573412239551544`. Their delta is `-0.003384949406608939`. The snapshot's first corresponding value is `-0.004418377298861742`. The verified first moment at the final checkpoint starts at `0.000713770859874785` and carries counter 3. NumPy reopens the browser attachment with its archived IDs and revision metadata. The test also pages from rows 0–7 to rows 8–15 and back by keyboard, and checks the link to the terminal guide. The numerical view is cleared on comparison change, then on privacy revocation. Chromium checks light and dark at 1,440 and 390 pixels, no page-level horizontal overflow, and keyboard scrolling within the narrow table. Browser tooling was unavailable, so the repository's Playwright workflow used installed Chromium. Fixture browser traffic stayed on the local test server with zero browser console warnings or errors.

## Scope for integration

Native GPT float32 tensors are covered. Scratch encoder and non-native saved formats retain their existing separate entry points. The saved-tensor display uses the normal inline grid with keyboard interaction. Firefox, Safari, hardware training and other parameter dtypes are outside this verification. Root owns the glossary, guide sources, release and status records. New terms surfaced prominently include row-major order, non-finite value, population standard deviation and AdamW first/second moments.

## Browser evidence

Authored fixture run `62d689349a44`. The recorded revisions are `06114aae019a2bd90d7ad622f045a5fffd208271443727ab045bb104cab24f6f` for step 0, `e7833749ac37bb5d2430e0048910fc806757bb71bf23d5426d51be28557b2867` for step 2 and `d8047c34a9bfdfdabba79385b04e5a99c50b49f0c65085ae99f4b2fe27e819f0` for step 3.

- Exact native/window values, requests and moment proof (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/tensor-browser-proof.json`)
- Downloaded selected window (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/step-0-tok_emb.weight-weight.npz`)
- 1440 px light (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/saved-tensors-1440-light.png`)
- 1440 px dark (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/saved-tensors-1440-dark.png`)
- 390 px light (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/saved-tensors-390-light.png`)
- 390 px dark (`/private/tmp/modellab-microscope-tensors-final-browser/model-tensors-opens-exact--66614--download-and-AdamW-moments-chromium/saved-tensors-390-dark.png`)

## Independent review correction 1

A comparison named in the address can be missing from the saved steps. The workspace now keeps the primary checkpoint summary and the unavailable-comparison notice in view while withholding the tensor panel. This also unmounts any previously opened single-checkpoint window and its download controls when navigating back to that address. Choosing **No comparison** explicitly restores single-checkpoint inspection. A comparison present in the catalogue still has to pass both revision checks before tensors open.

The new route regression starts with a deleted comparison and one real choice in the test catalogue. It checks the primary summary, the retained comparison selection and the absence of tensor requests. It then clears the comparison, opens a numerical window with its download control, and goes back to the invalid address. The old window and all its actions disappear and the tensor request count stays fixed.

- `pnpm --dir web exec vitest run src/features/microscope/MicroscopeScreen.test.tsx -t 'withholds saved tensors'` reproduced the review finding before the correction. The regression found the tensor section mounted while the address still named the deleted comparison.
- `pnpm --dir web exec vitest run src/features/microscope` passed 29 tests across 2 files in 1.39 s after the correction.
- `pnpm --dir web typecheck` exited 0. The exact correction patch passed a forward apply-check against the originally reviewed files, a reverse apply-check in the fixed workspace, and the two-file whitespace check.
- The original 17-file patch remains at its original hash. This correction changes the workspace and adds its test file to the owned slice. No reader, API, or server files changed in this round.

Fix-only patch (`/private/tmp/modellab-microscope-tensors-fix1.patch`) · Updated 18 owned paths (`/private/tmp/modellab-microscope-tensors-fix1-owned.txt`) · Updated file hashes (`/private/tmp/modellab-microscope-tensors-fix1-hashes.txt`) · Failing regression before correction (`/private/tmp/modellab-microscope-tensors-fix1-red.log`) · Focused verification after correction (`/private/tmp/modellab-microscope-tensors-fix1-web.log`)

Fix-only patch SHA-256 `bc03df1541e8d26f6488256632bca3cdf744aed5244fe371ddc01d2ea76cebc5`.
