# Token frequencies and saved embedding maps: release checks

The release combines independently reviewed task8B exact token frequencies and
task9 actual 2D/3D embedding maps. It excludes unfinished prompt, measurements,
shared playback and retention changes. No owner data or Outpost was modified
by these tests.

## Tested source

Base `c465ccb86db471d5d5973d4f3dad87aa6dadcd90`; frozen source
`/private/tmp/modellab-frequency-projection-release-_7kp_70u`.
The explicit65-path manifest includes implementation, tests, guides, reports
and actual screenshots. This record is the66th path. Six shared files use the
reviewed pre-prompt bytes; the reviewed ProcessDiagram is also preserved.
Source hashes are verified before staging without replacing concurrent work.

| Gate | Result |
| --- | --- |
| Full server | 3,101 passed,9 skipped in370.20s. |
| Full web | 1,324 passed across107files. |
| Typecheck and production build | Passed. |
| Full normal Chromium | 51 passed,3 optional-runtime skipped in3.2minutes. |
| Final documentation and guide checks | 21 server documentation and22 guide tests passed; refreshed production assets built. |

Server commands explicitly select this source with PYTHONPATH; installed
packages are reused. Browser runs use temporary local data and authored actual
CPU models, not the owner's library. Their application console checks pass.
The Playwright runner emits its existing conflicting colour-environment warning;
that is a runner environment warning, not a browser application failure.
Logs are `/private/tmp/modellab-frequency-projection-{server,web,browser}-gates.log`.

The final browser run compares complete actual ID occurrence counts against
independently read saved streams. The projection test compares native rows,
PCA coordinates, retained fractions and full-dimensional cosine neighbours,
and verifies real saved frames0/2/3, actual tensor handoff, both themes,
1440/390layout, keyboard and explicit changed-reference reopen.
Final4embedding screenshots replace the earlier proof images. The4frequency
screenshots match final browser output byte for byte. Rebuilt documentation
assets and targeted guide checks cover the image refresh.

## Review corrections

Task8B round1/5: bothP2findings addressed,0open; safe actionable late/background
errors and contextual verified Tokeniser-stage navigation are reviewed. Task9
round1/5 addressed6findings; round2/5 fixes refused/unconfirmed-start cancellation
retry. All7 are addressed, with both specification and quality approved.
The precise task reports and independent reviews are beside this record.

## Execute the guides verbatim

`docs/count-saved-tokens.md` ran on practice2456f1276d8c:17,802training IDs,
1,977validation IDs and57frozen vocabulary entries. Counts/labels/identity checks
passed. The4,276-byte saved JSON is retained with its source/document hash in
`/private/tmp/modellab-frequency-release-manual-proof.json`.
Document SHA256fc51d04650100899b08db09b0dbda209e755d08e991b42eb1111bb40342d95fe.

Both programmes in `docs/inspect-embedding-movement.md` ran on practice75869e69927c,
real saves0/12/24 and57by64embeddings. The second recalculated selected coordinates
and vector lengths after the server stopped. Both exited0. Map JSON35,133bytes,
selected-token JSON6,892bytes. Receipt
`/private/tmp/modellab-projection-release-manual-proof.json` retains all source
hashes and outputs. Document SHA2567fe008ddc92c45bc921469d58a4909e285b9ec4b3786c3e1b4e34a70c35fe475.

The first immediate second-server attempt stopped at the scratch verifier's
port precheck: no listener remained, but macOS retained closed sockets. A focused
bind probe confirmed SO_REUSEADDR allowed the idle port, matching server socket
behaviour. The scratch precheck was corrected and the embedding guide rerun;
no product or guide change was needed. Each practice server stopped and its
temporary data was removed.
