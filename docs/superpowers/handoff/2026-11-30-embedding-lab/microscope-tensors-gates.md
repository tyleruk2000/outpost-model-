# Saved-tensor release evidence — lab-g3c.4

1 December 2026. This slice adds actual saved parameter windows, distributions,
paired differences, validated native AdamW moments and JSON/CSV/NPZ exports.
The independent review passed after one correction: an unavailable requested
comparison now withholds tensor actions until explicitly cleared or replaced.
The complete findings and correction evidence are in microscope-tensors-review.md.

## Frozen source and review

Base `e61b91b04030e78f8754a3991449a01ac6529213`. Root froze only the 18 reviewed
implementation paths and the guide, glossary, catalogue, README and actual
screenshots at `/private/tmp/modellab-tensor-release-yv795ynr`. Concurrent target
and architecture work was excluded. The path/hash receipt is
`/private/tmp/modellab-tensor-release.json`.

Original implementation patch SHA-256:
`b4620ebaf44862fef31599fcafb979ad685f1b4f713a27734b01c2dce5dd3faa`.
Correction patch SHA-256:
`bc03df1541e8d26f6488256632bca3cdf744aed5244fe371ddc01d2ea76cebc5`.
Root verified all 18 frozen implementation files against the author's final
hashes. The reviewer independently verified them too. The correction changes
only the workspace and its regression test; server bytes are unchanged from
the author's complete server gate.

## Checks

| Check | Result |
| --- | --- |
| Full server suite from server directory, explicit checkout PYTHONPATH | 2,899 passed, 9 skipped; retained author gate, unchanged reviewed server |
| Focused server reader/tensor/privacy/storage regression | 190 passed; author evidence independently reviewed |
| Correction regression | Failed before the fix; 29 focused tests and typecheck passed after; reviewer independently reran the route regression |
| Root frozen full web suite | 1,267 tests across 100 files passed |
| Root frozen typecheck and production build | Passed |
| Root frozen normal Chromium suite | 39 passed, 3 optional-runtime cases skipped |
| Root documentation and bundled-guide checks | 23 passed before adding these evidence records; final link check repeated before commit |

Root browser command used the disposable server/data wrapper and one serial
build, with explicit frozen server source. Log:
`/private/tmp/modellab-tensor-root-browser.log`. This is the ordinary suite;
optional real Spark/recorder runtime acceptance was not repeated for this slice.
No owner data, live Outpost, Firefox, Safari or accelerated training was used.

## Numerical and manual evidence

The independent reviewer reopened the authored browser's NPZ with pickle
loading disabled. All 64 A values, 64 B values and 64 binary64 differences matched
the independently recorded native arrays. The full token embedding array had
1,056 values, while each visible window held 64. The screenshot captions retain
that distinction. A snapshot and saved optimiser moment were checked separately.

Root executed both Python programs in docs/inspect-model-numbers.md verbatim.
The first read real steps 0 and 12 of authored practice run `f5ad55095599` and
exported a 2 by 4 window from its [57,64] embedding table. Root then stopped the
practice server and ran the second program to open the 4,328-byte NPZ locally.
Both exited successfully; the arrays and exact source metadata were retained.
Receipt: `/private/tmp/modellab-tensor-manual-proof.json`.

These results verify actual model values and a usable manual workflow. They do
not establish language quality, semantic meaning for individual coordinates,
compatibility with unrelated model formats, or an exact training replay from
every structurally valid checkpoint.
